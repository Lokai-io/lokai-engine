//! Exact packed Q4_0, Q5_0, and Q8_0 decode/projection primitives.

use std::error::Error;
use std::fmt;

#[cfg(target_arch = "aarch64")]
mod arm_integer;
#[cfg(target_arch = "aarch64")]
pub use arm_integer::{project_batch_q4_activations_neon, project_batch_q8_activations_neon};

#[cfg(all(target_arch = "x86_64", feature = "ordered-block-dot"))]
pub mod output_panels;

pub const BLOCK_VALUES: usize = 32;
pub const Q4_0_BLOCK_BYTES: usize = 18;
pub const Q5_0_BLOCK_BYTES: usize = 22;
pub const Q8_0_BLOCK_BYTES: usize = 34;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClassicQuantType {
    Q4_0,
    Q5_0,
    Q8_0,
}

impl ClassicQuantType {
    fn block_bytes(self) -> usize {
        match self {
            Self::Q4_0 => Q4_0_BLOCK_BYTES,
            Self::Q5_0 => Q5_0_BLOCK_BYTES,
            Self::Q8_0 => Q8_0_BLOCK_BYTES,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ClassicQuantError {
    EmptyShape,
    InputNotBlockAligned(usize),
    Avx2Unavailable,
    Avx512Unavailable,
    AvxVnniUnavailable,
    NonFiniteInput(usize),
    LengthMismatch {
        field: &'static str,
        actual: usize,
        expected: usize,
    },
    Overflow(&'static str),
}

impl fmt::Display for ClassicQuantError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyShape => write!(formatter, "classic quant shape must be nonzero"),
            Self::InputNotBlockAligned(values) => write!(
                formatter,
                "classic quant input {values} is not aligned to {BLOCK_VALUES}"
            ),
            Self::Avx2Unavailable => write!(formatter, "classic quant AVX2 is unavailable"),
            Self::Avx512Unavailable => write!(formatter, "classic quant AVX512F is unavailable"),
            Self::AvxVnniUnavailable => {
                write!(formatter, "classic quant AVX-VNNI is unavailable")
            }
            Self::NonFiniteInput(index) => {
                write!(
                    formatter,
                    "classic quant input at index {index} is non-finite"
                )
            }
            Self::LengthMismatch {
                field,
                actual,
                expected,
            } => write!(
                formatter,
                "classic quant {field} has {actual}; expected {expected}"
            ),
            Self::Overflow(stage) => write!(formatter, "classic quant overflow during {stage}"),
        }
    }
}

impl Error for ClassicQuantError {}

#[derive(Clone, Debug)]
pub struct BlockQ8Activations {
    values: Vec<i8>,
    scales: Vec<f32>,
    rows: usize,
    width: usize,
}

impl BlockQ8Activations {
    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn values(&self) -> &[i8] {
        &self.values
    }

    pub fn scales(&self) -> &[f32] {
        &self.scales
    }
}

fn product(left: usize, right: usize, stage: &'static str) -> Result<usize, ClassicQuantError> {
    left.checked_mul(right)
        .ok_or(ClassicQuantError::Overflow(stage))
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1);
    let exponent = u32::from((bits >> 10) & 0x1f);
    let mantissa = u32::from(bits & 0x3ff);
    let result = if exponent == 0 {
        if mantissa == 0 {
            sign << 31
        } else {
            let mut unbiased_exponent = -14i32;
            let mut normalized_mantissa = mantissa;
            while normalized_mantissa & 0x400 == 0 {
                normalized_mantissa <<= 1;
                unbiased_exponent -= 1;
            }
            normalized_mantissa &= 0x3ff;
            (sign << 31) | (((unbiased_exponent + 127) as u32) << 23) | (normalized_mantissa << 13)
        }
    } else if exponent == 0x1f {
        (sign << 31) | 0x7f80_0000 | (mantissa << 13)
    } else {
        (sign << 31) | (((exponent as i32 - 15 + 127) as u32) << 23) | (mantissa << 13)
    };
    f32::from_bits(result)
}

fn decode_q4_0_block(block: &[u8], output: &mut [f32; BLOCK_VALUES]) {
    let scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    for index in 0..16 {
        let packed = block[2 + index];
        output[index] = (i32::from(packed & 0x0f) - 8) as f32 * scale;
        output[index + 16] = (i32::from(packed >> 4) - 8) as f32 * scale;
    }
}

fn decode_q5_0_block(block: &[u8], output: &mut [f32; BLOCK_VALUES]) {
    let scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let high = &block[2..6];
    let low = &block[6..22];
    for index in 0..BLOCK_VALUES {
        let low_bits = if index < 16 {
            low[index] & 0x0f
        } else {
            low[index - 16] >> 4
        };
        let high_bit = (high[index / 8] >> (index % 8)) & 1;
        let quant = i32::from(low_bits) + (i32::from(high_bit) << 4) - 16;
        output[index] = quant as f32 * scale;
    }
}

fn decode_q8_0_block(block: &[u8], output: &mut [f32; BLOCK_VALUES]) {
    let scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    for index in 0..BLOCK_VALUES {
        output[index] = f32::from(block[2 + index] as i8) * scale;
    }
}

fn decoder(quant_type: ClassicQuantType) -> fn(&[u8], &mut [f32; BLOCK_VALUES]) {
    match quant_type {
        ClassicQuantType::Q4_0 => decode_q4_0_block,
        ClassicQuantType::Q5_0 => decode_q5_0_block,
        ClassicQuantType::Q8_0 => decode_q8_0_block,
    }
}

pub fn decode(
    quant_type: ClassicQuantType,
    payload: &[u8],
    value_count: usize,
) -> Result<Vec<f32>, ClassicQuantError> {
    if value_count == 0 {
        return Err(ClassicQuantError::EmptyShape);
    }
    if value_count % BLOCK_VALUES != 0 {
        return Err(ClassicQuantError::InputNotBlockAligned(value_count));
    }
    let block_bytes = quant_type.block_bytes();
    let expected = product(value_count / BLOCK_VALUES, block_bytes, "payload length")?;
    if payload.len() != expected {
        return Err(ClassicQuantError::LengthMismatch {
            field: "payload",
            actual: payload.len(),
            expected,
        });
    }
    let decode_block = decoder(quant_type);
    let mut output = vec![0.0f32; value_count];
    let mut block_output = [0.0f32; BLOCK_VALUES];
    for (block_index, block) in payload.chunks_exact(block_bytes).enumerate() {
        decode_block(block, &mut block_output);
        output[block_index * BLOCK_VALUES..(block_index + 1) * BLOCK_VALUES]
            .copy_from_slice(&block_output);
    }
    Ok(output)
}

pub fn project_batch(
    quant_type: ClassicQuantType,
    payload: &[u8],
    input: &[f32],
    batch: usize,
    input_dim: usize,
    output_dim: usize,
) -> Result<Vec<f32>, ClassicQuantError> {
    if batch == 0 || input_dim == 0 || output_dim == 0 {
        return Err(ClassicQuantError::EmptyShape);
    }
    if input_dim % BLOCK_VALUES != 0 {
        return Err(ClassicQuantError::InputNotBlockAligned(input_dim));
    }
    let expected_input = product(batch, input_dim, "input length")?;
    if input.len() != expected_input {
        return Err(ClassicQuantError::LengthMismatch {
            field: "input",
            actual: input.len(),
            expected: expected_input,
        });
    }
    let block_bytes = quant_type.block_bytes();
    let row_bytes = product(input_dim / BLOCK_VALUES, block_bytes, "row bytes")?;
    let expected_payload = product(output_dim, row_bytes, "matrix bytes")?;
    if payload.len() != expected_payload {
        return Err(ClassicQuantError::LengthMismatch {
            field: "payload",
            actual: payload.len(),
            expected: expected_payload,
        });
    }
    let decode_block = decoder(quant_type);
    let mut output = vec![0.0f32; product(batch, output_dim, "output length")?];
    let mut decoded = [0.0f32; BLOCK_VALUES];
    for batch_index in 0..batch {
        let input_row = &input[batch_index * input_dim..(batch_index + 1) * input_dim];
        for row in 0..output_dim {
            let weight_row = &payload[row * row_bytes..(row + 1) * row_bytes];
            let mut sum = 0.0f32;
            for (block_index, block) in weight_row.chunks_exact(block_bytes).enumerate() {
                decode_block(block, &mut decoded);
                let source =
                    &input_row[block_index * BLOCK_VALUES..(block_index + 1) * BLOCK_VALUES];
                for index in 0..BLOCK_VALUES {
                    sum += decoded[index] * source[index];
                }
            }
            output[batch_index * output_dim + row] = sum;
        }
    }
    Ok(output)
}

/// Experimental x86 Q8 projection candidate.
///
/// Independent output rows are distributed through Rayon and each packed Q8
/// block uses AVX2. Its reduction order differs from `project_batch`, so the
/// scalar route remains the authoritative reference until model-level quality
/// and performance gates accept this candidate on a hardware profile.
#[cfg(target_arch = "x86_64")]
pub fn project_batch_q8_avx2(
    payload: &[u8],
    input: &[f32],
    batch: usize,
    input_dim: usize,
    output_dim: usize,
) -> Result<Vec<f32>, ClassicQuantError> {
    use rayon::prelude::*;

    if !std::is_x86_feature_detected!("avx2") {
        return Err(ClassicQuantError::Avx2Unavailable);
    }
    validate_projection_shape(
        ClassicQuantType::Q8_0,
        payload,
        input,
        batch,
        input_dim,
        output_dim,
    )?;
    let row_bytes = input_dim / BLOCK_VALUES * Q8_0_BLOCK_BYTES;
    let mut output = vec![0.0f32; product(batch, output_dim, "output length")?];
    output
        .par_iter_mut()
        .enumerate()
        .for_each(|(index, target)| {
            let batch_index = index / output_dim;
            let output_row = index % output_dim;
            let input_row = &input[batch_index * input_dim..(batch_index + 1) * input_dim];
            let weight_row = &payload[output_row * row_bytes..(output_row + 1) * row_bytes];
            *target = unsafe { q8_row_dot_avx2(weight_row, input_row) };
        });
    Ok(output)
}

/// Exact PB1 Q8 projection with four independent output rows interleaved per task.
///
/// Each row retains the established block/lane reduction order. Interleaving
/// exposes independent accumulator chains to the CPU and reuses activation
/// loads without changing any row's arithmetic.
#[cfg(target_arch = "x86_64")]
pub fn project_pb1_q8_interleaved_avx2(
    payload: &[u8],
    input: &[f32],
    input_dim: usize,
    output_dim: usize,
) -> Result<Vec<f32>, ClassicQuantError> {
    use rayon::prelude::*;

    if !std::is_x86_feature_detected!("avx2") {
        return Err(ClassicQuantError::Avx2Unavailable);
    }
    validate_projection_shape(
        ClassicQuantType::Q8_0,
        payload,
        input,
        1,
        input_dim,
        output_dim,
    )?;
    let row_bytes = input_dim / BLOCK_VALUES * Q8_0_BLOCK_BYTES;
    let mut output = vec![0.0f32; output_dim];
    output
        .par_chunks_mut(4)
        .enumerate()
        .for_each(|(chunk_index, targets)| {
            let first_row = chunk_index * 4;
            let source_start = first_row * row_bytes;
            let source_end = source_start + targets.len() * row_bytes;
            unsafe {
                q8_rows_dot_avx2(
                    &payload[source_start..source_end],
                    row_bytes,
                    input,
                    targets,
                )
            };
        });
    Ok(output)
}

/// Exact PB1 Q8 projection for three disjoint matrices in one Rayon traversal.
///
/// Every output row still uses `q8_row_dot_avx2`, preserving the established
/// reduction order. The combined traversal removes two scheduler boundaries;
/// the returned vectors retain the ordinary independent matrix layouts.
#[cfg(target_arch = "x86_64")]
pub fn project_pb1_q8_disjoint_three_avx2(
    first_payload: &[u8],
    first_output_dim: usize,
    second_payload: &[u8],
    second_output_dim: usize,
    third_payload: &[u8],
    third_output_dim: usize,
    input: &[f32],
    input_dim: usize,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), ClassicQuantError> {
    use rayon::prelude::*;

    if !std::is_x86_feature_detected!("avx2") {
        return Err(ClassicQuantError::Avx2Unavailable);
    }
    validate_projection_shape(
        ClassicQuantType::Q8_0,
        first_payload,
        input,
        1,
        input_dim,
        first_output_dim,
    )?;
    validate_projection_shape(
        ClassicQuantType::Q8_0,
        second_payload,
        input,
        1,
        input_dim,
        second_output_dim,
    )?;
    validate_projection_shape(
        ClassicQuantType::Q8_0,
        third_payload,
        input,
        1,
        input_dim,
        third_output_dim,
    )?;

    let second_start = first_output_dim;
    let third_start = second_start
        .checked_add(second_output_dim)
        .ok_or(ClassicQuantError::Overflow("combined output rows"))?;
    let combined_output_dim = third_start
        .checked_add(third_output_dim)
        .ok_or(ClassicQuantError::Overflow("combined output rows"))?;
    let row_bytes = input_dim / BLOCK_VALUES * Q8_0_BLOCK_BYTES;
    let mut combined = vec![0.0f32; combined_output_dim];
    combined
        .par_iter_mut()
        .enumerate()
        .for_each(|(combined_row, target)| {
            let (payload, output_row) = if combined_row < second_start {
                (first_payload, combined_row)
            } else if combined_row < third_start {
                (second_payload, combined_row - second_start)
            } else {
                (third_payload, combined_row - third_start)
            };
            let row_start = output_row * row_bytes;
            let row_end = row_start + row_bytes;
            *target = unsafe { q8_row_dot_avx2(&payload[row_start..row_end], input) };
        });

    let third = combined.split_off(third_start);
    let second = combined.split_off(second_start);
    Ok((combined, second, third))
}

/// Exact Q8 gate/up projection followed by SwiGLU in one Rayon traversal.
///
/// Each packed dot product keeps the same AVX2 reduction order as
/// `project_batch_q8_avx2`. The fused boundary removes a second scheduler
/// traversal and avoids materializing separate gate and up output buffers.
#[cfg(target_arch = "x86_64")]
pub fn project_batch_q8_swiglu_avx2(
    gate_payload: &[u8],
    up_payload: &[u8],
    input: &[f32],
    batch: usize,
    input_dim: usize,
    output_dim: usize,
) -> Result<Vec<f32>, ClassicQuantError> {
    use rayon::prelude::*;

    if !std::is_x86_feature_detected!("avx2") {
        return Err(ClassicQuantError::Avx2Unavailable);
    }
    validate_projection_shape(
        ClassicQuantType::Q8_0,
        gate_payload,
        input,
        batch,
        input_dim,
        output_dim,
    )?;
    validate_projection_shape(
        ClassicQuantType::Q8_0,
        up_payload,
        input,
        batch,
        input_dim,
        output_dim,
    )?;
    let row_bytes = input_dim / BLOCK_VALUES * Q8_0_BLOCK_BYTES;
    let mut output = vec![0.0f32; product(batch, output_dim, "output length")?];
    output
        .par_iter_mut()
        .enumerate()
        .for_each(|(index, target)| {
            let batch_index = index / output_dim;
            let output_row = index % output_dim;
            let input_row = &input[batch_index * input_dim..(batch_index + 1) * input_dim];
            let row_start = output_row * row_bytes;
            let row_end = row_start + row_bytes;
            let gate = unsafe { q8_row_dot_avx2(&gate_payload[row_start..row_end], input_row) };
            let up = unsafe { q8_row_dot_avx2(&up_payload[row_start..row_end], input_row) };
            *target = gate / (1.0 + (-gate).exp()) * up;
        });
    Ok(output)
}

/// Exact Q8 gate/up projection followed by tanh-approximated GELU gating.
#[cfg(target_arch = "x86_64")]
pub fn project_batch_q8_geglu_avx2(
    gate_payload: &[u8],
    up_payload: &[u8],
    input: &[f32],
    batch: usize,
    input_dim: usize,
    output_dim: usize,
) -> Result<Vec<f32>, ClassicQuantError> {
    use rayon::prelude::*;

    if !std::is_x86_feature_detected!("avx2") {
        return Err(ClassicQuantError::Avx2Unavailable);
    }
    validate_projection_shape(
        ClassicQuantType::Q8_0,
        gate_payload,
        input,
        batch,
        input_dim,
        output_dim,
    )?;
    validate_projection_shape(
        ClassicQuantType::Q8_0,
        up_payload,
        input,
        batch,
        input_dim,
        output_dim,
    )?;
    let row_bytes = input_dim / BLOCK_VALUES * Q8_0_BLOCK_BYTES;
    let mut output = vec![0.0f32; product(batch, output_dim, "output length")?];
    output
        .par_iter_mut()
        .enumerate()
        .for_each(|(index, target)| {
            let batch_index = index / output_dim;
            let output_row = index % output_dim;
            let input_row = &input[batch_index * input_dim..(batch_index + 1) * input_dim];
            let row_start = output_row * row_bytes;
            let row_end = row_start + row_bytes;
            let gate = unsafe { q8_row_dot_avx2(&gate_payload[row_start..row_end], input_row) };
            let up = unsafe { q8_row_dot_avx2(&up_payload[row_start..row_end], input_row) };
            *target = gelu_tanh(gate) * up;
        });
    Ok(output)
}

/// Exact PB1 Q8 gate/up projection with paired accumulator chains.
///
/// Gate and up retain their independent reduction order while sharing each
/// activation load. The resulting SwiGLU expression is identical to the
/// established fused PB1 route.
#[cfg(target_arch = "x86_64")]
pub fn project_pb1_q8_swiglu_interleaved_avx2(
    gate_payload: &[u8],
    up_payload: &[u8],
    input: &[f32],
    input_dim: usize,
    output_dim: usize,
) -> Result<Vec<f32>, ClassicQuantError> {
    use rayon::prelude::*;

    if !std::is_x86_feature_detected!("avx2") {
        return Err(ClassicQuantError::Avx2Unavailable);
    }
    validate_projection_shape(
        ClassicQuantType::Q8_0,
        gate_payload,
        input,
        1,
        input_dim,
        output_dim,
    )?;
    validate_projection_shape(
        ClassicQuantType::Q8_0,
        up_payload,
        input,
        1,
        input_dim,
        output_dim,
    )?;
    let row_bytes = input_dim / BLOCK_VALUES * Q8_0_BLOCK_BYTES;
    let mut output = vec![0.0f32; output_dim];
    output
        .par_iter_mut()
        .enumerate()
        .for_each(|(output_row, target)| {
            let row_start = output_row * row_bytes;
            let row_end = row_start + row_bytes;
            let (gate, up) = unsafe {
                q8_pair_row_dot_avx2(
                    &gate_payload[row_start..row_end],
                    &up_payload[row_start..row_end],
                    input,
                )
            };
            *target = gate / (1.0 + (-gate).exp()) * up;
        });
    Ok(output)
}

/// Exact PB1 Q8 GELU gate/up projection with paired accumulator chains.
#[cfg(target_arch = "x86_64")]
pub fn project_pb1_q8_geglu_interleaved_avx2(
    gate_payload: &[u8],
    up_payload: &[u8],
    input: &[f32],
    input_dim: usize,
    output_dim: usize,
) -> Result<Vec<f32>, ClassicQuantError> {
    use rayon::prelude::*;

    if !std::is_x86_feature_detected!("avx2") {
        return Err(ClassicQuantError::Avx2Unavailable);
    }
    validate_projection_shape(
        ClassicQuantType::Q8_0,
        gate_payload,
        input,
        1,
        input_dim,
        output_dim,
    )?;
    validate_projection_shape(
        ClassicQuantType::Q8_0,
        up_payload,
        input,
        1,
        input_dim,
        output_dim,
    )?;
    let row_bytes = input_dim / BLOCK_VALUES * Q8_0_BLOCK_BYTES;
    let mut output = vec![0.0f32; output_dim];
    output
        .par_iter_mut()
        .enumerate()
        .for_each(|(output_row, target)| {
            let row_start = output_row * row_bytes;
            let row_end = row_start + row_bytes;
            let (gate, up) = unsafe {
                q8_pair_row_dot_avx2(
                    &gate_payload[row_start..row_end],
                    &up_payload[row_start..row_end],
                    input,
                )
            };
            *target = gelu_tanh(gate) * up;
        });
    Ok(output)
}

/// Experimental x86 Q4_0 projection candidate.
///
/// Output rows are independent, so Rayon owns row-level parallelism while
/// AVX2 expands the low/high nibble halves directly into vector lanes. Dense
/// weights are never materialized and the packed source remains caller-owned.
#[cfg(target_arch = "x86_64")]
pub fn project_batch_q4_avx2(
    payload: &[u8],
    input: &[f32],
    batch: usize,
    input_dim: usize,
    output_dim: usize,
) -> Result<Vec<f32>, ClassicQuantError> {
    use rayon::prelude::*;

    if !std::is_x86_feature_detected!("avx2") {
        return Err(ClassicQuantError::Avx2Unavailable);
    }
    validate_projection_shape(
        ClassicQuantType::Q4_0,
        payload,
        input,
        batch,
        input_dim,
        output_dim,
    )?;
    let row_bytes = input_dim / BLOCK_VALUES * Q4_0_BLOCK_BYTES;
    let mut output = vec![0.0f32; product(batch, output_dim, "output length")?];
    output
        .par_iter_mut()
        .enumerate()
        .for_each(|(index, target)| {
            let batch_index = index / output_dim;
            let output_row = index % output_dim;
            let input_row = &input[batch_index * input_dim..(batch_index + 1) * input_dim];
            let weight_row = &payload[output_row * row_bytes..(output_row + 1) * row_bytes];
            *target = unsafe { q4_row_dot_avx2(weight_row, input_row) };
        });
    Ok(output)
}

#[cfg(all(target_arch = "x86_64", feature = "q8-panel-reuse"))]
#[target_feature(enable = "avx2")]
unsafe fn quantize_blocks_avx2(
    input: &[f32], values: &mut [i8], scales: &mut [f32], base: usize,
) -> Result<(), ClassicQuantError> {
    use std::arch::x86_64::*;
    debug_assert_eq!(input.len(), scales.len() * BLOCK_VALUES);
    debug_assert_eq!(input.len(), values.len());
    let abs = _mm256_set1_epi32(i32::MAX);
    for (index, (block, dst)) in input.chunks_exact(32).zip(values.chunks_exact_mut(32)).enumerate() {
        let x: [__m256; 4] = std::array::from_fn(|i| _mm256_loadu_ps(block.as_ptr().add(8 * i)));
        // Magnitude bits are ordered for finite floats; infinities and NaNs
        // sort above f32::MAX instead of disappearing through a vmaxps.
        let m = x.map(|v| _mm256_and_si256(_mm256_castps_si256(v), abs));
        let m = _mm256_max_epi32(_mm256_max_epi32(m[0], m[1]), _mm256_max_epi32(m[2], m[3]));
        let m = _mm_max_epi32(_mm256_castsi256_si128(m), _mm256_extracti128_si256::<1>(m));
        let m = _mm_max_epi32(m, _mm_shuffle_epi32::<0x4e>(m));
        let bits = _mm_cvtsi128_si32(_mm_max_epi32(m, _mm_shuffle_epi32::<0xb1>(m))) as u32;
        if bits > f32::MAX.to_bits() {
            let lane = block.iter().position(|v| !v.is_finite()).unwrap();
            return Err(ClassicQuantError::NonFiniteInput(base + index * 32 + lane));
        }
        if bits == 0 {
            dst.fill(0);
            scales[index] = 0.0;
            continue;
        }
        let scale = f32::from_bits(bits) / 127.0;
        let inverse = scale.recip();
        scales[index] = scale;
        if !inverse.is_finite() {
            for (out, v) in dst.iter_mut().zip(block) {
                *out = (v * inverse).round().clamp(-127.0, 127.0) as i8;
            }
            continue;
        }
        // Match f32::round (ties away from zero), including the float just
        // below each half. Adding 0.5 before truncation would misround it.
        let q = x.map(|v| {
            let f = _mm256_mul_ps(v, _mm256_set1_ps(inverse));
            let sign = _mm256_srai_epi32::<31>(_mm256_castps_si256(f));
            let mag = _mm256_castsi256_ps(_mm256_and_si256(_mm256_castps_si256(f), abs));
            let trunc = _mm256_cvttps_epi32(mag);
            let fraction = _mm256_sub_ps(mag, _mm256_cvtepi32_ps(trunc));
            let up = _mm256_castps_si256(_mm256_cmp_ps::<_CMP_GE_OQ>(fraction, _mm256_set1_ps(0.5)));
            let rounded = _mm256_min_epi32(_mm256_sub_epi32(trunc, up), _mm256_set1_epi32(127));
            _mm256_sub_epi32(_mm256_xor_si256(rounded, sign), sign)
        });
        let bytes = _mm256_packs_epi16(_mm256_packs_epi32(q[0], q[1]), _mm256_packs_epi32(q[2], q[3]));
        let ordered = _mm256_permutevar8x32_epi32(bytes, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
        _mm256_storeu_si256(dst.as_mut_ptr().cast(), ordered);
    }
    Ok(())
}

/// Quantize caller-owned activations in independent groups of 32 values.
/// The prepared form can be reused by several projections that consume the
/// same activation, so model code can amortize this conversion across roles.
pub fn quantize_activations_q8(
    input: &[f32],
    rows: usize,
    width: usize,
) -> Result<BlockQ8Activations, ClassicQuantError> {
    if rows == 0 || width == 0 {
        return Err(ClassicQuantError::EmptyShape);
    }
    if width % BLOCK_VALUES != 0 {
        return Err(ClassicQuantError::InputNotBlockAligned(width));
    }
    let expected = product(rows, width, "activation input length")?;
    if input.len() != expected {
        return Err(ClassicQuantError::LengthMismatch {
            field: "activation input",
            actual: input.len(),
            expected,
        });
    }

    let blocks_per_row = width / BLOCK_VALUES;
    let mut values = vec![0i8; input.len()];
    let mut scales = vec![0.0f32; product(rows, blocks_per_row, "activation scales")?];
    fn quantize_part(input: &[f32], values: &mut [i8], scales: &mut [f32], base: usize)
        -> Result<(), ClassicQuantError> {
        #[cfg(all(target_arch = "x86_64", feature = "q8-panel-reuse"))]
        if std::is_x86_feature_detected!("avx2") {
            // Chunks cover the same whole blocks in the input and both destinations.
            return unsafe { quantize_blocks_avx2(input, values, scales, base) };
        }
        for (block_index, block) in input.chunks_exact(BLOCK_VALUES).enumerate() {
            let mut maximum = 0.0f32;
            for (lane, value) in block.iter().copied().enumerate() {
                if !value.is_finite() {
                    return Err(ClassicQuantError::NonFiniteInput(
                        base + block_index * BLOCK_VALUES + lane,
                    ));
                }
                maximum = maximum.max(value.abs());
            }
            if maximum == 0.0 {
                continue;
            }
            let scale = maximum / 127.0;
            let inverse = scale.recip();
            scales[block_index] = scale;
            let target = &mut values[block_index * BLOCK_VALUES..(block_index + 1) * BLOCK_VALUES];
            for (dst, value) in target.iter_mut().zip(block.iter().copied()) {
                *dst = (value * inverse).round().clamp(-127.0, 127.0) as i8;
            }
        }
        Ok(())
    }
    // Only borrow an existing caller pool. Parallelize independent blocks,
    // not the scale calculation, and keep the earliest invalid lane deterministic.
    const BLOCKS: usize = 128;
    const VALUES: usize = BLOCKS * BLOCK_VALUES;
    if cfg!(feature = "q8-panel-reuse") && rows > 1 && scales.len() >= 2 * BLOCKS
        && rayon::current_thread_index().is_some() && rayon::current_num_threads() > 1
    {
        use rayon::prelude::*;
        let bad = input.par_chunks(VALUES)
            .zip(values.par_chunks_mut(VALUES))
            .zip(scales.par_chunks_mut(BLOCKS))
            .enumerate()
            .map(|(part, ((src, dst), s))| quantize_part(src, dst, s, part * VALUES))
            .find_first(Result::is_err);
        if let Some(err) = bad { err?; }
    } else {
        quantize_part(input, &mut values, &mut scales, 0)?;
    }
    Ok(BlockQ8Activations {
        values,
        scales,
        rows,
        width,
    })
}

/// Integer reference for a Q8-weight by prepared-Q8-activation projection.
/// It defines the exact block accumulation contract used to qualify SIMD
/// candidates without conflating their approximation with activation packing.
pub fn project_batch_q8_activations_reference(
    payload: &[u8],
    activations: &BlockQ8Activations,
    output_dim: usize,
) -> Result<Vec<f32>, ClassicQuantError> {
    validate_prepared_q8_projection(payload, activations, output_dim)?;
    let blocks_per_row = activations.width / BLOCK_VALUES;
    let weight_row_bytes = blocks_per_row * Q8_0_BLOCK_BYTES;
    let mut output = vec![0.0f32; product(activations.rows, output_dim, "output length")?];
    for row in 0..activations.rows {
        let activation_base = row * activations.width;
        let scale_base = row * blocks_per_row;
        for output_row in 0..output_dim {
            let weight_base = output_row * weight_row_bytes;
            let mut sum = 0.0f32;
            for block in 0..blocks_per_row {
                let packed_base = weight_base + block * Q8_0_BLOCK_BYTES;
                let weight_scale = f16_to_f32(u16::from_le_bytes([
                    payload[packed_base],
                    payload[packed_base + 1],
                ]));
                let value_base = activation_base + block * BLOCK_VALUES;
                let mut dot = 0i32;
                for lane in 0..BLOCK_VALUES {
                    dot += i32::from(payload[packed_base + 2 + lane] as i8)
                        * i32::from(activations.values[value_base + lane]);
                }
                sum += dot as f32 * weight_scale * activations.scales[scale_base + block];
            }
            output[row * output_dim + output_row] = sum;
        }
    }
    Ok(output)
}

/// Packed integer projection for AVX2 hosts without VNNI. Activation packing
/// is shared by the caller; no expanded F32 copy of the weights is required.
/// SIMD lane accumulation differs from the scalar integer reference's block
/// reduction order. Model-level quality and timing admission remains explicit.
#[cfg(target_arch = "x86_64")]
pub fn project_batch_q8_activations_avx2(
    payload: &[u8],
    activations: &BlockQ8Activations,
    output_dim: usize,
) -> Result<Vec<f32>, ClassicQuantError> {
    use rayon::prelude::*;

    if !std::is_x86_feature_detected!("avx2") {
        return Err(ClassicQuantError::Avx2Unavailable);
    }
    validate_prepared_q8_projection(payload, activations, output_dim)?;
    let blocks = activations.width / BLOCK_VALUES;
    let row_bytes = blocks * Q8_0_BLOCK_BYTES;
    let mut output = vec![0.0; product(activations.rows, output_dim, "output length")?];
    #[cfg(feature = "q8-offset-decode")]
    if integer_decode::<Q8_0_BLOCK_BYTES>(payload, activations, &mut output) {
        return Ok(output);
    }
    #[cfg(feature = "q8-panel-reuse")]
    if activations.rows == 1 && output_dim % 4 == 0 && std::is_x86_feature_detected!("f16c") {
        output.par_chunks_mut(16).enumerate().for_each(|(i, dst)| {
            let weights = &payload[i * 16 * row_bytes..][..dst.len() * row_bytes];
            unsafe { classic_decode_avx2::<Q8_0_BLOCK_BYTES>(weights, row_bytes, activations, dst) };
        });
        return Ok(output);
    }
    if activations.rows > 1 {
        #[cfg(feature = "q8-panel-reuse")]
        if activations.rows >= 8 || (cfg!(feature = "ordered-block-dot") && std::is_x86_feature_detected!("avxvnni")) {
            project_reused_panels::<Q8_0_BLOCK_BYTES>(payload, activations, output_dim, &mut output);
            return Ok(output);
        }
        #[cfg(all(feature = "q8-packed-tiles", not(feature = "q8-panel-reuse")))]
        let packed = (activations.rows >= 8 && std::is_x86_feature_detected!("avxvnni"))
            .then(|| q8_pack_prompt(activations));
        let mut output_major = vec![0.0; output.len()];
        output_major.par_chunks_mut(activations.rows).enumerate().for_each(|(row, target)| {
            let weights = &payload[row * row_bytes..(row + 1) * row_bytes];
            for (tile, target) in target.chunks_mut(8).enumerate() {
                #[cfg(all(feature = "q8-packed-tiles", not(feature = "q8-panel-reuse")))]
                if let Some(packed) = packed.as_ref().filter(|_| target.len() == 8) {
                    let panel = &packed[tile * blocks..(tile + 1) * blocks];
                    unsafe { packed_prompt_avxvnni::<Q8_0_BLOCK_BYTES>(weights, panel, target) };
                    continue;
                }
                unsafe { q8_q8_prompt_tile_avx2(weights, activations, tile * 8, target) };
            }
        });
        output.par_chunks_mut(output_dim).enumerate().for_each(|(row, target)| {
            for (column, target) in target.iter_mut().enumerate() {
                *target = output_major[column * activations.rows + row];
            }
        });
        return Ok(output);
    }
    output.par_chunks_mut(output_dim).enumerate().for_each(|(row, targets)| {
        targets.par_chunks_mut(16).enumerate().for_each(|(chunk, targets)| {
            let values = &activations.values[row * activations.width..(row + 1) * activations.width];
            let scales = &activations.scales[row * blocks..(row + 1) * blocks];
            for (offset, target) in targets.iter_mut().enumerate() {
                let base = (chunk * 16 + offset) * row_bytes;
                *target = unsafe { q8_q8_row_dot_avx2(&payload[base..base + row_bytes], values, scales) };
            }
        });
    });
    Ok(output)
}

#[cfg(all(target_arch = "x86_64", feature = "q8-panel-reuse"))]
#[target_feature(enable = "avx2,f16c")]
unsafe fn classic_decode_avx2<const BYTES: usize>(
    weights: &[u8], stride: usize, x: &BlockQ8Activations, dst: &mut [f32],
) {
    use std::arch::x86_64::*;
    debug_assert_eq!(weights.len(), stride * dst.len());
    debug_assert_eq!(x.scales.len() * BYTES, stride);
    debug_assert_eq!(x.values.len(), x.scales.len() * BLOCK_VALUES);
    debug_assert_eq!(dst.len() % 4, 0);
    for (quad, result) in weights.chunks_exact(stride * 4).zip(dst.chunks_exact_mut(4)) {
        let mut sums = [_mm256_setzero_ps(); 4];
        for (i, &scale) in x.scales.iter().enumerate() {
            let input = _mm256_loadu_si256(x.values.as_ptr().add(i * BLOCK_VALUES).cast());
            // Each of the four rows has a half-precision scale followed by packed weights.
            let base = quad.as_ptr().add(i * BYTES);
            let half: [i16; 4] = std::array::from_fn(|c| {
                base.add(c * stride).cast::<i16>().read_unaligned()
            });
            let ws = _mm_cvtph_ps(_mm_loadl_epi64(half.as_ptr().cast()));
            let gains: [f32; 4] = std::mem::transmute(_mm_mul_ps(ws, _mm_set1_ps(scale)));
            for c in 0..4 {
                let b = &quad[c * stride + i * BYTES..][..BYTES];
                let w = packed_weight::<BYTES>(b);
                let pairs = _mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(input, w));
                let dots = _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
                let part = _mm256_mul_ps(_mm256_cvtepi32_ps(dots), _mm256_set1_ps(gains[c]));
                sums[c] = _mm256_add_ps(sums[c], part);
            }
        }
        for (out, sum) in result.iter_mut().zip(sums) {
            *out = horizontal_sum_avx2(sum);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn q8_q8_row_dot_avx2(weights: &[u8], values: &[i8], scales: &[f32]) -> f32 {
    use std::arch::x86_64::*;

    let ones = _mm256_set1_epi16(1);
    let mut sums = _mm256_setzero_ps();
    for (index, block) in weights.chunks_exact(Q8_0_BLOCK_BYTES).enumerate() {
        let w = _mm256_loadu_si256(block.as_ptr().add(2).cast());
        let x = _mm256_loadu_si256(values.as_ptr().add(index * BLOCK_VALUES).cast());
        // abs(-128) is 128 as an unsigned byte. Prepared activations exclude
        // -128, so sign transfer is exact and pair sums fit i16 (<=32512).
        let pairs = _mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(x, w));
        let dots = _mm256_madd_epi16(pairs, ones);
        let scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        sums = _mm256_add_ps(sums, _mm256_mul_ps(_mm256_cvtepi32_ps(dots), _mm256_set1_ps(scale * scales[index])));
    }
    horizontal_sum_avx2(sums)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn q8_q8_prompt_tile_avx2(
    weights: &[u8], activations: &BlockQ8Activations, start: usize, output: &mut [f32],
) {
    use std::arch::x86_64::*;

    let mut sums = [_mm256_setzero_ps(); 8];
    let ones = _mm256_set1_epi16(1);
    let blocks = activations.width / BLOCK_VALUES;
    for (index, block) in weights.chunks_exact(Q8_0_BLOCK_BYTES).enumerate() {
        let w = _mm256_loadu_si256(block.as_ptr().add(2).cast());
        let absolute = _mm256_abs_epi8(w);
        let scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        for row in 0..output.len() {
            let x = _mm256_loadu_si256(activations.values.as_ptr().add((start + row) * activations.width + index * BLOCK_VALUES).cast());
            let pairs = _mm256_maddubs_epi16(absolute, _mm256_sign_epi8(x, w));
            let dot = _mm256_madd_epi16(pairs, ones);
            let scale = _mm256_set1_ps(scale * activations.scales[(start + row) * blocks + index]);
            sums[row] = _mm256_add_ps(sums[row], _mm256_mul_ps(_mm256_cvtepi32_ps(dot), scale));
        }
    }
    for (output, sum) in output.iter_mut().zip(sums) {
        *output = horizontal_sum_avx2(sum);
    }
}

#[cfg(all(target_arch = "x86_64", feature = "q8-packed-tiles"))]
#[derive(Clone)]
#[repr(C, align(32))]
struct Q8PromptBlock {
    values: [[i8; BLOCK_VALUES]; 8],
    scales: [f32; 8],
}

#[cfg(all(target_arch = "x86_64", feature = "q8-packed-tiles"))]
fn q8_pack_prompt(activations: &BlockQ8Activations) -> Vec<Q8PromptBlock> {
    use rayon::prelude::*;

    let blocks = activations.width / BLOCK_VALUES;
    let mut packed = vec![Q8PromptBlock {
        values: [[0; BLOCK_VALUES]; 8],
        scales: [0.0; 8],
    }; (activations.rows / 8) * blocks];
    packed.par_chunks_mut(blocks).enumerate().for_each(|(tile, panel)| {
        for (b, block) in panel.iter_mut().enumerate() {
            for row in 0..8 {
                let index = (tile * 8 + row) * blocks + b;
                let start = index * BLOCK_VALUES;
                block.values[row].copy_from_slice(&activations.values[start..start + BLOCK_VALUES]);
                block.scales[row] = activations.scales[index];
            }
        }
    });
    packed
}

#[cfg(all(target_arch = "x86_64", feature = "block-dot-prefill"))]
#[repr(C, align(32))]
#[derive(Clone)]
struct BlockDotPanel {
    // Eight groups of four adjacent K values, each from eight prompt rows.
    groups: [[i8; 32]; 8],
    correction: [i32; 8],
    scales: [f32; 8],
}

#[cfg(all(target_arch = "x86_64", feature = "block-dot-prefill"))]
fn block_dot_pack<const BYTES: usize>(x: &BlockQ8Activations) -> Vec<BlockDotPanel> {
    use rayon::prelude::*;

    let blocks = x.width / BLOCK_VALUES;
    let bias = match BYTES {
        Q4_0_BLOCK_BYTES => 8,
        Q8_0_BLOCK_BYTES => 128,
        _ => unreachable!("unsupported block-dot weights"),
    };
    // Leave inactive lanes zero. A short panel must use the same arithmetic
    // as a full one, including when a retained prefix changes its alignment.
    let panels = if cfg!(feature = "ordered-block-dot") { x.rows.div_ceil(8) } else { x.rows / 8 };
    let mut packed = vec![BlockDotPanel {
        groups: [[0; 32]; 8], correction: [0; 8], scales: [0.0; 8],
    }; panels * blocks];
    packed.par_chunks_mut(blocks).enumerate().for_each(|(tile, panel)| {
        for (i, block) in panel.iter_mut().enumerate() {
            for row in 0..(x.rows - tile * 8).min(8) {
                let index = (tile * 8 + row) * blocks + i;
                let base = index * BLOCK_VALUES;
                let values = &x.values[base..base + BLOCK_VALUES];
                block.scales[row] = x.scales[index];
                block.correction[row] = -bias * values.iter().map(|&v| i32::from(v)).sum::<i32>();
                for (dst, bytes) in block.groups.iter_mut().zip(values.chunks_exact(4)) {
                    dst[row * 4..row * 4 + 4].copy_from_slice(bytes);
                }
            }
        }
    });
    packed
}

#[cfg(all(target_arch = "x86_64", feature = "block-dot-prefill"))]
#[target_feature(enable = "avx2,avxvnni,f16c")]
unsafe fn block_dot_columns<const BYTES: usize, const COLS: usize>(
    weights: &[u8], panel: &[BlockDotPanel], dst: &mut [f32],
) {
    use std::arch::x86_64::*;

    let stride = panel.len() * BYTES;
    debug_assert_eq!(weights.len(), COLS * stride);
    debug_assert_eq!(dst.len(), COLS * 8);
    let mut sums = [_mm256_setzero_ps(); COLS];
    for (i, block) in panel.iter().enumerate() {
        let base = weights.as_ptr().add(i * BYTES);
        // A lane is one row's complete signed 32-element dot. At the
        // maximum Q8 magnitude the corrected accumulator still fits i32.
        let mut dots = [_mm256_load_si256(block.correction.as_ptr().cast()); COLS];
        for group in 0..8 {
            let x = _mm256_load_si256(block.groups[group].as_ptr().cast());
            for col in 0..COLS {
                let w = base.add(col * stride + 2);
                let bytes = if BYTES == Q4_0_BLOCK_BYTES {
                    let packed = w.add(4 * (group % 4)).cast::<u32>().read_unaligned();
                    (if group < 4 { packed } else { packed >> 4 }) & 0x0f0f_0f0f
                } else {
                    w.add(group * 4).cast::<u32>().read_unaligned() ^ 0x8080_8080
                };
                dots[col] = _mm256_dpbusd_avx_epi32(dots[col], _mm256_set1_epi32(bytes as i32), x);
            }
        }
        let xs = _mm256_load_ps(block.scales.as_ptr());
        for col in 0..COLS {
            let half = base.add(col * stride).cast::<u16>().read_unaligned();
            let ws = _mm256_set1_ps(_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(half as i32))));
            // Match the scalar integer reference's multiply and add order.
            let scaled = _mm256_mul_ps(_mm256_cvtepi32_ps(dots[col]), ws);
            sums[col] = _mm256_add_ps(sums[col], _mm256_mul_ps(scaled, xs));
        }
    }
    for (sum, target) in sums.into_iter().zip(dst.chunks_exact_mut(8)) {
        _mm256_storeu_ps(target.as_mut_ptr(), sum);
    }
}

// Transpose and bias only four output columns at a time. The same
// register-sized groups feed every eight-position panel before being reused.
#[cfg(all(target_arch = "x86_64", feature = "block-dot-weight-strips"))]
#[derive(Clone, Copy, Default)]
#[repr(C)]
struct ColumnQuad {
    bytes: [[i32; 4]; 8],
    scales: [f32; 4],
}

#[cfg(all(target_arch = "x86_64", feature = "block-dot-weight-strips"))]
#[target_feature(enable = "avx2,avxvnni,f16c")]
unsafe fn prepare_quad<const BYTES: usize>(w: &[u8], quad: &mut [ColumnQuad]) {
    use std::arch::x86_64::*;

    let stride = quad.len() * BYTES;
    debug_assert_eq!(w.len(), stride * 4);
    for (i, b) in quad.iter_mut().enumerate() {
        for col in 0..4 {
            let weights = w.as_ptr().add(i * BYTES + col * stride);
            let half = weights.cast::<u16>().read_unaligned();
            b.scales[col] = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(half as i32)));
            let words = weights.add(2).cast::<u32>();
            if BYTES == Q4_0_BLOCK_BYTES {
                for j in 0..4 {
                    let v = words.add(j).read_unaligned();
                    b.bytes[j][col] = (v & 0x0f0f_0f0f) as i32;
                    b.bytes[j + 4][col] = ((v >> 4) & 0x0f0f_0f0f) as i32;
                }
            } else {
                for j in 0..8 {
                    b.bytes[j][col] = (words.add(j).read_unaligned() ^ 0x8080_8080) as i32;
                }
            }
        }
    }
}

#[cfg(all(target_arch = "x86_64", feature = "block-dot-weight-strips"))]
#[target_feature(enable = "avx2,avxvnni,f16c")]
unsafe fn apply_quad(w: &[ColumnQuad], panel: &[BlockDotPanel], dst: &mut [f32]) {
    apply_quad_part::<false>(w, panel, dst);
}

#[cfg(all(target_arch = "x86_64", feature = "block-dot-weight-strips"))]
#[target_feature(enable = "avx2,avxvnni,f16c")]
unsafe fn apply_quad_part<const ACCUMULATE: bool>(
    w: &[ColumnQuad], panel: &[BlockDotPanel], dst: &mut [f32],
) {
    use std::arch::x86_64::*;

    debug_assert_eq!(w.len(), panel.len());
    debug_assert_eq!(dst.len(), 32);
    let mut sums = [_mm256_setzero_ps(); 4];
    if ACCUMULATE {
        for (sum, source) in sums.iter_mut().zip(dst.chunks_exact(8)) {
            *sum = _mm256_loadu_ps(source.as_ptr());
        }
    }
    for (b, block) in w.iter().zip(panel) {
        let mut dots = [_mm256_load_si256(block.correction.as_ptr().cast()); 4];
        for j in 0..8 {
            let x = _mm256_load_si256(block.groups[j].as_ptr().cast());
            for c in 0..4 {
                dots[c] = _mm256_dpbusd_avx_epi32(dots[c], _mm256_set1_epi32(b.bytes[j][c]), x);
            }
        }
        let xs = _mm256_load_ps(block.scales.as_ptr());
        for c in 0..4 {
            let scaled = _mm256_mul_ps(_mm256_cvtepi32_ps(dots[c]), _mm256_set1_ps(b.scales[c]));
            sums[c] = _mm256_add_ps(sums[c], _mm256_mul_ps(scaled, xs));
        }
    }
    for (sum, target) in sums.into_iter().zip(dst.chunks_exact_mut(8)) {
        _mm256_storeu_ps(target.as_mut_ptr(), sum);
    }
}

// Experimental schedule: use one 8-row input slice across a full output
// strip before moving on. Carry partial fp32 sums in the original K order.
#[cfg(all(target_arch = "x86_64", feature = "ordered-block-dot", any(test, feature = "blocked-weight-strips")))]
#[target_feature(enable = "avx2,avxvnni,f16c")]
unsafe fn apply_blocked_strip<const BYTES: usize>(
    weights: &[u8], panels: &[BlockDotPanel], tiles: &mut [f32],
    blocks: usize, block_step: usize,
) {
    let quad_bytes = 4 * blocks * BYTES;
    let pitch = weights.len() / (blocks * BYTES) * 8;
    let mut columns = vec![ColumnQuad::default(); (pitch / 32) * blocks];
    for (w, quad) in weights.chunks_exact(quad_bytes).zip(columns.chunks_exact_mut(blocks)) {
        prepare_quad::<BYTES>(w, quad);
    }
    for k in (0..blocks).step_by(block_step) {
        let end = blocks.min(k + block_step);
        for (panel, dst) in panels.chunks_exact(blocks).zip(tiles.chunks_exact_mut(pitch)) {
            for (quad, out) in columns.chunks_exact(blocks).zip(dst.chunks_exact_mut(32)) {
                if k == 0 {
                    apply_quad_part::<false>(&quad[k..end], &panel[k..end], out);
                } else {
                    apply_quad_part::<true>(&quad[k..end], &panel[k..end], out);
                }
            }
        }
    }
}

// Two 8-row panels share each broadcast weight. Process two columns at a
// time so both dot products and ordered sums fit in 16 AVX registers.
#[cfg(all(target_arch = "x86_64", feature = "paired-row-strips"))]
#[target_feature(enable = "avx2,avxvnni,f16c")]
unsafe fn apply_paired_quad(w: &[ColumnQuad], inputs: &[BlockDotPanel], dst: &mut [f32], pitch: usize) {
    use std::arch::x86_64::*;
    debug_assert_eq!(inputs.len(), w.len() * 2);
    debug_assert!(pitch >= 32 && dst.len() >= pitch + 32);
    let (a, b) = inputs.split_at(w.len());
    for col in [0, 2] {
        let mut sums = [_mm256_setzero_ps(); 4];
        for ((weights, left), right) in w.iter().zip(a).zip(b) {
            let lhs = _mm256_load_si256(left.correction.as_ptr().cast());
            let rhs = _mm256_load_si256(right.correction.as_ptr().cast());
            let mut dots = [lhs, lhs, rhs, rhs];
            for j in 0..8 {
                let x = _mm256_load_si256(left.groups[j].as_ptr().cast());
                let y = _mm256_load_si256(right.groups[j].as_ptr().cast());
                for i in 0..2 {
                    let coeff = _mm256_set1_epi32(weights.bytes[j][col + i]);
                    dots[i] = _mm256_dpbusd_avx_epi32(dots[i], coeff, x);
                    dots[2 + i] = _mm256_dpbusd_avx_epi32(dots[2 + i], coeff, y);
                }
            }
            let xs = _mm256_load_ps(left.scales.as_ptr());
            let ys = _mm256_load_ps(right.scales.as_ptr());
            for i in 0..2 {
                let ws = _mm256_set1_ps(weights.scales[col + i]);
                let x = _mm256_mul_ps(_mm256_cvtepi32_ps(dots[i]), ws);
                let y = _mm256_mul_ps(_mm256_cvtepi32_ps(dots[2 + i]), ws);
                sums[i] = _mm256_add_ps(sums[i], _mm256_mul_ps(x, xs));
                sums[2 + i] = _mm256_add_ps(sums[2 + i], _mm256_mul_ps(y, ys));
            }
        }
        for i in 0..2 {
            _mm256_storeu_ps(dst.as_mut_ptr().add(8 * (col + i)), sums[i]);
            _mm256_storeu_ps(dst.as_mut_ptr().add(pitch + 8 * (col + i)), sums[2 + i]);
        }
    }
}

#[cfg(all(target_arch = "x86_64", feature = "q8-panel-reuse"))]
fn project_reused_panels<const BYTES: usize>(
    payload: &[u8], activations: &BlockQ8Activations, output_dim: usize, output: &mut [f32],
) {
    // Only full tiles use the packed path on AVX2. The ordered VNNI
    // kernel can pad its final tile without changing the reduction order.
    let row_bytes = activations.width / BLOCK_VALUES * BYTES;
    let vnni = std::is_x86_feature_detected!("avxvnni");
    #[cfg(feature = "block-dot-prefill")]
    if vnni && std::is_x86_feature_detected!("f16c") {
        let packed = block_dot_pack::<BYTES>(activations);
        return project_strips::<BYTES>(payload, activations, output_dim, output, cfg!(feature = "ordered-block-dot"), |weights, tiles| {
            let blocks = activations.width / BLOCK_VALUES;
            let pitch = (weights.len() / row_bytes) * 8;
            let full = pitch / 32;
            let reuse = cfg!(feature = "block-dot-weight-strips") && tiles.len() > pitch;
            #[cfg(feature = "blocked-weight-strips")]
            if reuse && full > 1 && full * 32 == pitch {
                // One slice per tile for narrow projections. Smaller K slices
                // avoid resweeping the full wide input for each group of four.
                let step = if blocks * std::mem::size_of::<BlockDotPanel>() <= 32 * 1024 { blocks } else { 40 };
                return unsafe { apply_blocked_strip::<BYTES>(weights, &packed, tiles, blocks, step) };
            }
            #[cfg(feature = "block-dot-weight-strips")]
            if reuse {
                let mut quad = vec![ColumnQuad::default(); blocks];
                for (col, w) in weights.chunks_exact(4 * row_bytes).enumerate() {
                    unsafe { prepare_quad::<BYTES>(w, &mut quad) };
                    #[cfg(feature = "paired-row-strips")]
                    for (panel, dst) in packed.chunks(2 * blocks).zip(tiles.chunks_mut(2 * pitch)) {
                        if dst.len() == 2 * pitch {
                            unsafe { apply_paired_quad(&quad, panel, &mut dst[col * 32..], pitch) };
                        } else {
                            unsafe { apply_quad(&quad, panel, &mut dst[col * 32..(col + 1) * 32]) };
                        }
                    }
                    #[cfg(not(feature = "paired-row-strips"))]
                    for (panel, dst) in packed.chunks_exact(blocks).zip(tiles.chunks_exact_mut(pitch)) {
                        unsafe { apply_quad(&quad, panel, &mut dst[col * 32..(col + 1) * 32]) };
                    }
                }
                if full * 32 == pitch { return; }
            }
            for (panel, dst) in packed.chunks_exact(blocks).zip(tiles.chunks_exact_mut(pitch)) {
                let (ww, tail) = weights.split_at(full * 4 * row_bytes);
                let (out, rest) = dst.split_at_mut(full * 32);
                if !reuse {
                    for (w, target) in ww.chunks_exact(4 * row_bytes).zip(out.chunks_exact_mut(32)) {
                        unsafe { block_dot_columns::<BYTES, 4>(w, panel, target) };
                    }
                }
                for (w, target) in tail.chunks_exact(row_bytes).zip(rest.chunks_exact_mut(8)) {
                    unsafe { block_dot_columns::<BYTES, 1>(w, panel, target) };
                }
            }
        });
    }
    let packed = q8_pack_prompt(activations);
    let packed_scales = std::is_x86_feature_detected!("f16c");
    #[cfg(feature = "avx512-canary")]
    if !vnni && packed_scales
        && std::is_x86_feature_detected!("avx512f")
        && std::is_x86_feature_detected!("avx512bw")
    {
        return project_strips::<BYTES>(payload, activations, output_dim, output, false, |weights, tiles| {
            let blocks = activations.width / BLOCK_VALUES;
            let pitch = (weights.len() / row_bytes) * 8;
            for (panel, targets) in packed.chunks_exact(blocks).zip(tiles.chunks_exact_mut(pitch)) {
                for (w, dst) in weights.chunks(row_bytes * 2).zip(targets.chunks_mut(16)) {
                    if dst.len() == 16 {
                        unsafe { prompt_row_pairs::<BYTES>(w, panel, dst) };
                    } else {
                        unsafe { packed_prompt_scaled_avx2::<BYTES>(w, panel, dst) };
                    }
                }
            }
        });
    }
    project_strips::<BYTES>(payload, activations, output_dim, output, false, |weights, tiles| {
        let blocks = activations.width / BLOCK_VALUES;
        let pitch = (weights.len() / row_bytes) * 8;
        for (panel, targets) in packed.chunks_exact(blocks).zip(tiles.chunks_exact_mut(pitch)) {
            for (w, dst) in weights.chunks_exact(row_bytes).zip(targets.chunks_exact_mut(8)) {
                if vnni {
                    unsafe { packed_prompt_avxvnni::<BYTES>(w, panel, dst) };
                } else if packed_scales {
                    unsafe { packed_prompt_scaled_avx2::<BYTES>(w, panel, dst) };
                } else {
                    unsafe { packed_prompt_avx2::<BYTES>(w, panel, dst) };
                }
            }
        }
    });
}

#[cfg(all(target_arch = "x86_64", feature = "q8-panel-reuse"))]
fn project_strips<const BYTES: usize>(
    payload: &[u8], activations: &BlockQ8Activations, output_dim: usize, output: &mut [f32], padded: bool,
    kernel: impl Fn(&[u8], &mut [f32]) + Sync,
) {
    use rayon::prelude::*;

    const STRIP: usize = 16;
    let rows = if padded { activations.rows.next_multiple_of(8) } else { activations.rows };
    let blocks = activations.width / BLOCK_VALUES;
    assert!(matches!(BYTES, Q4_0_BLOCK_BYTES | Q8_0_BLOCK_BYTES));
    let row_bytes = blocks * BYTES;
    let mut strips = vec![0.0; rows * output_dim];
    strips.par_chunks_mut(STRIP * rows).enumerate().for_each(|(group, slab)| {
        let cols = slab.len() / rows;
        let offset = group * STRIP * row_bytes;
        let weights = &payload[offset..offset + cols * row_bytes];
        let (full, tail) = slab.split_at_mut((rows / 8) * 8 * cols);
        kernel(weights, full);
        if !tail.is_empty() {
            for (w, dst) in weights.chunks_exact(row_bytes).zip(tail.chunks_exact_mut(rows % 8)) {
                if BYTES == Q4_0_BLOCK_BYTES {
                    unsafe { q4_q8_prompt_tile_avx2(w, activations, rows / 8 * 8, dst) };
                } else {
                    unsafe { q8_q8_prompt_tile_avx2(w, activations, rows / 8 * 8, dst) };
                }
            }
        }
    });
    output.par_chunks_mut(output_dim).enumerate().for_each(|(row, target)| {
        let start = row / 8 * 8;
        let height = (rows - start).min(8);
        for (dst, strip) in target.chunks_mut(STRIP).zip(strips.chunks(STRIP * rows)) {
            let panel = &strip[start * dst.len()..];
            for (col, value) in dst.iter_mut().enumerate() {
                *value = panel[col * height + row % 8];
            }
        }
    });
}

#[cfg(all(target_arch = "x86_64", feature = "q8-packed-tiles"))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn packed_weight<const BYTES: usize>(block: &[u8]) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    debug_assert_eq!(block.len(), BYTES);
    if BYTES == Q4_0_BLOCK_BYTES {
        // The low 16 and high 16 nibbles are consecutive, not interleaved.
        let packed = _mm_loadu_si128(block.as_ptr().add(2).cast());
        let lanes = _mm256_set_m128i(_mm_srli_epi16(packed, 4), packed);
        _mm256_sub_epi8(_mm256_and_si256(lanes, _mm256_set1_epi8(15)), _mm256_set1_epi8(8))
    } else if BYTES == Q8_0_BLOCK_BYTES {
        _mm256_loadu_si256(block.as_ptr().add(2).cast())
    } else {
        unreachable!("unsupported packed weight block")
    }
}

#[cfg(all(target_arch = "x86_64", feature = "q8-panel-reuse", feature = "avx512-canary"))]
#[target_feature(enable = "avx2,f16c,avx512f,avx512bw")]
unsafe fn prompt_row_pairs<const BYTES: usize>(
    weights: &[u8], panel: &[Q8PromptBlock], dst: &mut [f32],
) {
    use std::arch::x86_64::*;
    // Two columns per pass reuse the four activation pairs without spilling.
    const COLS: usize = 2;
    let stride = panel.len() * BYTES;
    debug_assert!(matches!(BYTES, Q4_0_BLOCK_BYTES | Q8_0_BLOCK_BYTES));
    debug_assert_eq!(weights.len(), COLS * stride);
    debug_assert_eq!(dst.len(), COLS * 8);
    // Both halves keep the eight AVX2 lanes and their original reduction order.
    let mut sums = [[_mm512_setzero_ps(); 4]; COLS];
    for (i, x) in panel.iter().enumerate() {
        let values: [__m512i; 4] = std::array::from_fn(|pair| {
            _mm512_loadu_si512(x.values.as_ptr().add(2 * pair).cast())
        });
        let xs = _mm256_load_ps(x.scales.as_ptr());
        for col in 0..COLS {
            let base = col * stride + i * BYTES;
            let block = &weights[base..base + BYTES];
            let w = _mm512_broadcast_i64x4(packed_weight::<BYTES>(block));
            let magnitude = _mm512_abs_epi8(w);
            let neg = _mm512_movepi8_mask(w);
            let bits = i16::from_le_bytes([block[0], block[1]]);
            let scales = _mm256_mul_ps(_mm256_cvtph_ps(_mm_set1_epi16(bits)), xs);
            for pair in 0..4 {
                // Activations are in [-127,127]; a signed pair cannot saturate.
                let v = values[pair];
                let signed = _mm512_mask_sub_epi8(v, neg, _mm512_setzero_si512(), v);
                let pairs = _mm512_maddubs_epi16(magnitude, signed);
                let dot = _mm512_madd_epi16(pairs, _mm512_set1_epi16(1));
                let lane = (2 * pair) as i32;
                let indices = _mm512_mask_mov_epi32(
                    _mm512_set1_epi32(lane), 0xff00, _mm512_set1_epi32(lane + 1),
                );
                let gain = _mm512_permutexvar_ps(indices, _mm512_castps256_ps512(scales));
                let scaled = _mm512_mul_ps(_mm512_cvtepi32_ps(dot), gain);
                sums[col][pair] = _mm512_add_ps(sums[col][pair], scaled);
            }
        }
    }
    for (s, target) in sums.into_iter().zip(dst.chunks_exact_mut(8)) {
        for (dot, pair) in s.into_iter().zip(target.chunks_exact_mut(2)) {
            pair[0] = horizontal_sum_avx2(_mm512_castps512_ps256(dot));
            let upper = _mm512_extractf64x4_pd::<1>(_mm512_castps_pd(dot));
            pair[1] = horizontal_sum_avx2(_mm256_castpd_ps(upper));
        }
    }
}

#[cfg(all(target_arch = "x86_64", feature = "q8-panel-reuse"))]
#[target_feature(enable = "avx2,f16c")]
unsafe fn packed_prompt_scaled_avx2<const BYTES: usize>(
    weights: &[u8], panel: &[Q8PromptBlock], dst: &mut [f32],
) {
    packed_prompt_lanes::<BYTES, true>(weights, panel, dst)
}

#[cfg(all(target_arch = "x86_64", feature = "q8-panel-reuse"))]
#[target_feature(enable = "avx2")]
unsafe fn packed_prompt_avx2<const BYTES: usize>(
    weights: &[u8], panel: &[Q8PromptBlock], dst: &mut [f32],
) {
    packed_prompt_lanes::<BYTES, false>(weights, panel, dst)
}

// Inline into the feature-checked entry points. Both visit precisely the
// same eight dot lanes in the same order, including the signed Q8 extrema.
#[cfg(all(target_arch = "x86_64", feature = "q8-panel-reuse"))]
#[inline(always)]
unsafe fn packed_prompt_lanes<const BYTES: usize, const F16C: bool>(
    weights: &[u8], panel: &[Q8PromptBlock], dst: &mut [f32],
) {
    use std::arch::x86_64::*;

    debug_assert_eq!(weights.len(), panel.len() * BYTES);
    debug_assert_eq!(dst.len(), 8);
    let mut sums = [_mm256_setzero_ps(); 8];
    for (block, x) in weights.chunks_exact(BYTES).zip(panel) {
        let w = packed_weight::<BYTES>(block);
        let absolute = _mm256_abs_epi8(w);
        let bits = u16::from_le_bytes([block[0], block[1]]);
        let scales = if F16C {
            _mm256_mul_ps(
                _mm256_cvtph_ps(_mm_set1_epi16(bits as i16)),
                _mm256_load_ps(x.scales.as_ptr()),
            )
        } else {
            _mm256_set1_ps(f16_to_f32(bits))
        };
        for row in 0..8 {
            let v = _mm256_load_si256(x.values[row].as_ptr().cast());
            // |-128| * 127 * 2 fits in i16. Keep the original eight AVX2 lanes.
            let pairs = _mm256_maddubs_epi16(absolute, _mm256_sign_epi8(v, w));
            let dot = _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
            let gain = if F16C {
                _mm256_permutevar8x32_ps(scales, _mm256_set1_epi32(row as i32))
            } else {
                _mm256_mul_ps(scales, _mm256_set1_ps(x.scales[row]))
            };
            sums[row] = _mm256_add_ps(sums[row], _mm256_mul_ps(_mm256_cvtepi32_ps(dot), gain));
        }
    }
    for (out, sum) in dst.iter_mut().zip(sums) {
        *out = horizontal_sum_avx2(sum);
    }
}

#[cfg(all(target_arch = "x86_64", feature = "q8-packed-tiles"))]
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn packed_prompt_avxvnni<const BYTES: usize>(
    weights: &[u8], panel: &[Q8PromptBlock], dst: &mut [f32],
) {
    use std::arch::x86_64::*;

    debug_assert_eq!(weights.len(), panel.len() * BYTES);
    debug_assert_eq!(dst.len(), 8);
    let mut sums = [_mm256_setzero_ps(); 8];
    for (block, x) in weights.chunks_exact(BYTES).zip(panel) {
        let w = packed_weight::<BYTES>(block);
        let absolute = _mm256_abs_epi8(w);
        let scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        for row in 0..8 {
            let v = _mm256_load_si256(x.values[row].as_ptr().cast());
            // Prepared activations never contain -128. One VNNI dot replaces
            // both madds, preserving the AVX2 lanes and reduction order.
            let dot = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), absolute, _mm256_sign_epi8(v, w));
            let gain = _mm256_set1_ps(scale * x.scales[row]);
            sums[row] = _mm256_add_ps(sums[row], _mm256_mul_ps(_mm256_cvtepi32_ps(dot), gain));
        }
    }
    for (out, sum) in dst.iter_mut().zip(sums) {
        *out = horizontal_sum_avx2(sum);
    }
}

/// Q4 weights with the same reusable block-Q8 activations as the Q8 path.
/// This scalar contract keeps nibble order and activation approximation
/// separate from SIMD reduction order.
pub fn project_batch_q4_activations_reference(
    payload: &[u8],
    activations: &BlockQ8Activations,
    output_dim: usize,
) -> Result<Vec<f32>, ClassicQuantError> {
    validate_prepared_projection(ClassicQuantType::Q4_0, payload, activations, output_dim)?;
    let blocks = activations.width / BLOCK_VALUES;
    let row_bytes = blocks * Q4_0_BLOCK_BYTES;
    let mut output = vec![0.0; product(activations.rows, output_dim, "output length")?];
    for row in 0..activations.rows {
        for column in 0..output_dim {
            let mut sum = 0.0;
            for block in 0..blocks {
                let base = column * row_bytes + block * Q4_0_BLOCK_BYTES;
                let scale = f16_to_f32(u16::from_le_bytes([payload[base], payload[base + 1]]));
                let values = &activations.values[row * activations.width + block * BLOCK_VALUES..];
                let mut dot = 0i32;
                for lane in 0..16 {
                    let packed = payload[base + 2 + lane];
                    dot += (i32::from(packed & 15) - 8) * i32::from(values[lane]);
                    dot += (i32::from(packed >> 4) - 8) * i32::from(values[lane + 16]);
                }
                sum += dot as f32 * scale * activations.scales[row * blocks + block];
            }
            output[row * output_dim + column] = sum;
        }
    }
    Ok(output)
}

/// Unpack Q4 blocks once per prompt tile, retaining packed weights between
/// calls. Integer dots avoid expanding the model into an F32 weight copy.
#[cfg(target_arch = "x86_64")]
pub fn project_batch_q4_activations_avx2(
    payload: &[u8],
    activations: &BlockQ8Activations,
    output_dim: usize,
) -> Result<Vec<f32>, ClassicQuantError> {
    use rayon::prelude::*;
    if !std::is_x86_feature_detected!("avx2") {
        return Err(ClassicQuantError::Avx2Unavailable);
    }
    validate_prepared_projection(ClassicQuantType::Q4_0, payload, activations, output_dim)?;
    let row_bytes = activations.width / BLOCK_VALUES * Q4_0_BLOCK_BYTES;
    let mut output_major = vec![0.0; product(activations.rows, output_dim, "output length")?];
    #[cfg(feature = "q4-vnni-decode")]
    if integer_decode::<Q4_0_BLOCK_BYTES>(payload, activations, &mut output_major) {
        return Ok(output_major);
    }
    #[cfg(feature = "q4-panel-reuse")]
    if activations.rows == 1 && output_dim % 4 == 0 && std::is_x86_feature_detected!("f16c") {
        output_major.par_chunks_mut(16).enumerate().for_each(|(i, dst)| {
            let weights = &payload[i * 16 * row_bytes..][..dst.len() * row_bytes];
            unsafe { classic_decode_avx2::<Q4_0_BLOCK_BYTES>(weights, row_bytes, activations, dst) };
        });
        return Ok(output_major);
    }
    #[cfg(feature = "q4-panel-reuse")]
    if activations.rows >= 8 || (cfg!(feature = "ordered-block-dot") && std::is_x86_feature_detected!("avxvnni")) {
        project_reused_panels::<Q4_0_BLOCK_BYTES>(payload, activations, output_dim, &mut output_major);
        return Ok(output_major);
    }
    output_major.par_chunks_mut(activations.rows).enumerate().for_each(|(column, target)| {
        let weights = &payload[column * row_bytes..(column + 1) * row_bytes];
        for (tile, target) in target.chunks_mut(8).enumerate() {
            unsafe { q4_q8_prompt_tile_avx2(weights, activations, tile * 8, target) };
        }
    });
    if activations.rows == 1 { return Ok(output_major); }
    let mut output = vec![0.0; output_major.len()];
    output.par_chunks_mut(output_dim).enumerate().for_each(|(row, target)| {
        for (column, target) in target.iter_mut().enumerate() {
            *target = output_major[column * activations.rows + row];
        }
    });
    Ok(output)
}

#[cfg(all(target_arch = "x86_64", any(feature = "q4-vnni-decode", feature = "q8-offset-decode")))]
fn integer_decode<const BYTES: usize>(
    payload: &[u8], x: &BlockQ8Activations, dst: &mut [f32],
) -> bool {
    use rayon::prelude::*;

    if x.rows != 1 || !std::is_x86_feature_detected!("avxvnni")
        || !std::is_x86_feature_detected!("f16c") || !std::is_x86_feature_detected!("avx2")
    {
        return false;
    }
    let row_bytes = x.width / BLOCK_VALUES * BYTES;
    let offsets = unsafe { integer_decode_offsets::<BYTES>(x) };
    dst.par_chunks_mut(16).enumerate().for_each(|(i, dst)| {
        let base = i * 16 * row_bytes;
        let weights = &payload[base..base + dst.len() * row_bytes];
        #[cfg(feature = "integer-decode-quad")]
        let (weights, dst) = {
            let full = dst.len() / 4 * 4;
            let (front, dst) = dst.split_at_mut(full);
            let (blocks, weights) = weights.split_at(full * row_bytes);
            unsafe { integer_decode_quad::<BYTES>(blocks, row_bytes, x, &offsets, front) };
            (weights, dst)
        };
        if dst.is_empty() { return; }
        unsafe { integer_decode_avxvnni::<BYTES>(weights, row_bytes, x, &offsets, dst) };
    });
    true
}

// Project four columns together without reordering any per-output dot or sum.
// The caller validates the packed extents and handles partial column groups.
#[cfg(all(target_arch = "x86_64", feature = "integer-decode-quad",
          any(feature = "q4-vnni-decode", feature = "q8-offset-decode")))]
#[target_feature(enable = "avx2,avxvnni,f16c")]
unsafe fn integer_decode_quad<const BYTES: usize>(
    weights: &[u8], stride: usize, x: &BlockQ8Activations,
    offsets: &[std::arch::x86_64::__m256i], dst: &mut [f32],
) {
    use std::arch::x86_64::*;
    debug_assert_eq!(stride, offsets.len() * BYTES);
    debug_assert_eq!(x.values.len(), offsets.len() * BLOCK_VALUES);
    debug_assert_eq!(weights.len(), dst.len() * stride);
    debug_assert_eq!(dst.len() % 4, 0);
    for (quad, result) in weights.chunks_exact(4 * stride).zip(dst.chunks_exact_mut(4)) {
        let mut sums = [_mm256_setzero_ps(); 4];
        let mut block_sums = _mm_setzero_ps();
        for (i, &correction) in offsets.iter().enumerate() {
            let base = quad.as_ptr().add(i * BYTES);
            let half = std::array::from_fn::<i16, 4, _>(|c| {
                base.add(c * stride).cast::<i16>().read_unaligned()
            });
            let weights = _mm_cvtph_ps(_mm_loadl_epi64(half.as_ptr().cast()));
            let mut dots = [_mm256_setzero_si256(); 4];
            let scales: [f32; 4] = std::mem::transmute(_mm_mul_ps(weights, _mm_set1_ps(x.scales[i])));
            let input = _mm256_loadu_si256(x.values.as_ptr().add(i * BLOCK_VALUES).cast());
            for c in 0..4 {
                let p = base.add(c * stride + 2);
                let w = match BYTES {
                    Q4_0_BLOCK_BYTES => {
                        let v = _mm_loadu_si128(p.cast());
                        let lanes = _mm256_set_m128i(_mm_srli_epi16(v, 4), v);
                        _mm256_and_si256(lanes, _mm256_set1_epi8(15))
                    }
                    Q8_0_BLOCK_BYTES => {
                        _mm256_xor_si256(_mm256_loadu_si256(p.cast()), _mm256_set1_epi8(i8::MIN))
                    }
                    _ => unreachable!("unsupported decode weight block"),
                };
                let dot = _mm256_dpbusd_avx_epi32(correction, w, input);
                if cfg!(feature = "ordered-block-dot") {
                    dots[c] = dot;
                } else {
                    let part = _mm256_mul_ps(_mm256_cvtepi32_ps(dot), _mm256_set1_ps(scales[c]));
                    sums[c] = _mm256_add_ps(sums[c], part);
                }
            }
            if cfg!(feature = "ordered-block-dot") {
                // Transpose four 8-lane dots while reducing. Even Q8 extrema
                // fit i32. Round only after a complete 32-element dot, as in
                // block_dot_columns, and visit blocks in the original order.
                let [a, b, c, d] = dots;
                let ab = _mm256_add_epi32(_mm256_unpacklo_epi32(a, b), _mm256_unpackhi_epi32(a, b));
                let cd = _mm256_add_epi32(_mm256_unpacklo_epi32(c, d), _mm256_unpackhi_epi32(c, d));
                let sum = _mm256_add_epi32(_mm256_unpacklo_epi64(ab, cd), _mm256_unpackhi_epi64(ab, cd));
                let sum = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256::<1>(sum));
                let scaled = _mm_mul_ps(_mm_cvtepi32_ps(sum), weights);
                block_sums = _mm_add_ps(block_sums, _mm_mul_ps(scaled, _mm_set1_ps(x.scales[i])));
            }
        }
        if cfg!(feature = "ordered-block-dot") {
            _mm_storeu_ps(result.as_mut_ptr(), block_sums);
        } else {
            for (out, sum) in result.iter_mut().zip(sums) {
                *out = horizontal_sum_avx2(sum);
            }
        }
    }
}

// Unsigned nibbles represent w+8. Flipping the sign bit of Q8 gives w+128.
// Fold the matching -bias*sum(x) into each four-byte dot once per input.
#[cfg(all(target_arch = "x86_64", any(feature = "q4-vnni-decode", feature = "q8-offset-decode")))]
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn integer_decode_offsets<const BYTES: usize>(x: &BlockQ8Activations) -> Vec<std::arch::x86_64::__m256i> {
    use std::arch::x86_64::*;
    debug_assert_eq!(x.rows, 1);
    let bias = match BYTES {
        Q4_0_BLOCK_BYTES => 8,
        Q8_0_BLOCK_BYTES => i8::MIN, // unsigned 128 for dpbusd
        _ => unreachable!("unsupported decode weight block"),
    };
    let zero = _mm256_setzero_si256();
    x.values.chunks_exact(BLOCK_VALUES).map(|block| {
        let values = _mm256_loadu_si256(block.as_ptr().cast());
        _mm256_sub_epi32(zero, _mm256_dpbusd_avx_epi32(zero, _mm256_set1_epi8(bias), values))
    }).collect()
}

#[cfg(all(target_arch = "x86_64", any(feature = "q4-vnni-decode", feature = "q8-offset-decode")))]
#[target_feature(enable = "avx2,avxvnni,f16c")]
unsafe fn integer_decode_avxvnni<const BYTES: usize>(
    weights: &[u8], row_bytes: usize, x: &BlockQ8Activations,
    offsets: &[std::arch::x86_64::__m256i], dst: &mut [f32],
) {
    use std::arch::x86_64::*;
    debug_assert_eq!(row_bytes, offsets.len() * BYTES);
    debug_assert_eq!(x.values.len(), offsets.len() * BLOCK_VALUES);
    for (row, output) in weights.chunks_exact(row_bytes).zip(dst) {
        let mut sum = _mm256_setzero_ps();
        let mut block_sum = 0.0f32;
        for (i, (block, &offset)) in row.chunks_exact(BYTES).zip(offsets).enumerate() {
            let w = match BYTES {
                Q4_0_BLOCK_BYTES => {
                    let packed = _mm_loadu_si128(block.as_ptr().add(2).cast());
                    let lanes = _mm256_set_m128i(_mm_srli_epi16(packed, 4), packed);
                    _mm256_and_si256(lanes, _mm256_set1_epi8(15))
                }
                Q8_0_BLOCK_BYTES => {
                    let signed = _mm256_loadu_si256(block.as_ptr().add(2).cast());
                    _mm256_xor_si256(signed, _mm256_set1_epi8(i8::MIN))
                }
                _ => unreachable!("unsupported decode weight block"),
            };
            let values = _mm256_loadu_si256(x.values.as_ptr().add(i * BLOCK_VALUES).cast());
            let dot = _mm256_dpbusd_avx_epi32(offset, w, values);
            let half = _mm_cvtsi32_si128(u16::from_le_bytes([block[0], block[1]]) as i32);
            let weight = _mm_cvtss_f32(_mm_cvtph_ps(half));
            if cfg!(feature = "ordered-block-dot") {
                let sum = _mm_add_epi32(_mm256_castsi256_si128(dot), _mm256_extracti128_si256::<1>(dot));
                let sum = _mm_hadd_epi32(sum, sum);
                let dot = _mm_cvtsi128_si32(_mm_hadd_epi32(sum, sum));
                block_sum += dot as f32 * weight * x.scales[i];
            } else {
                let scale = _mm256_set1_ps(weight * x.scales[i]);
                sum = _mm256_add_ps(sum, _mm256_mul_ps(_mm256_cvtepi32_ps(dot), scale));
            }
        }
        *output = if cfg!(feature = "ordered-block-dot") { block_sum } else { horizontal_sum_avx2(sum) };
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn q4_q8_prompt_tile_avx2(
    weights: &[u8], activations: &BlockQ8Activations, start: usize, output: &mut [f32],
) {
    use std::arch::x86_64::*;
    let mut sums = [_mm256_setzero_ps(); 8];
    let ones = _mm256_set1_epi16(1);
    let mask = _mm_set1_epi8(15);
    let zero = _mm_set1_epi8(8);
    let blocks = activations.width / BLOCK_VALUES;
    for (index, block) in weights.chunks_exact(Q4_0_BLOCK_BYTES).enumerate() {
        let packed = _mm_loadu_si128(block.as_ptr().add(2).cast());
        let low = _mm_sub_epi8(_mm_and_si128(packed, mask), zero);
        let high = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(packed, 4), mask), zero);
        let w = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(low), high);
        let absolute = _mm256_abs_epi8(w);
        let weight_scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        for row in 0..output.len() {
            let base = (start + row) * activations.width + index * BLOCK_VALUES;
            let x = _mm256_loadu_si256(activations.values.as_ptr().add(base).cast());
            // |w| <= 8 and |x| <= 127, so maddubs cannot saturate.
            let pairs = _mm256_maddubs_epi16(absolute, _mm256_sign_epi8(x, w));
            let dot = _mm256_madd_epi16(pairs, ones);
            let scale = _mm256_set1_ps(weight_scale * activations.scales[(start + row) * blocks + index]);
            sums[row] = _mm256_add_ps(sums[row], _mm256_mul_ps(_mm256_cvtepi32_ps(dot), scale));
        }
    }
    for (output, sum) in output.iter_mut().zip(sums) { *output = horizontal_sum_avx2(sum); }
}

/// AVX-VNNI candidate for Q8 weights and reusable block-Q8 activations.
/// Activation preparation is intentionally a separate, visible lifecycle so
/// callers must account for it and can share it across gate/up or Q/K/V roles.
#[cfg(all(target_arch = "x86_64", feature = "avxvnni-canary"))]
pub fn project_batch_q8_activations_avxvnni(
    payload: &[u8],
    activations: &BlockQ8Activations,
    output_dim: usize,
) -> Result<Vec<f32>, ClassicQuantError> {
    use rayon::prelude::*;

    if !std::is_x86_feature_detected!("avxvnni") {
        return Err(ClassicQuantError::AvxVnniUnavailable);
    }
    validate_prepared_q8_projection(payload, activations, output_dim)?;
    let blocks_per_row = activations.width / BLOCK_VALUES;
    let weight_row_bytes = blocks_per_row * Q8_0_BLOCK_BYTES;
    let output_values = product(activations.rows, output_dim, "output length")?;
    let mut output = vec![0.0f32; output_values];

    // Use chunked parallelization to reduce Rayon overhead for large output_dim.
    // For rows=1 (decode), this reduces task count from output_dim to output_dim/CHUNK_SIZE.
    const CHUNK_SIZE: usize = 32;
    output
        .par_chunks_mut(CHUNK_SIZE)
        .enumerate()
        .for_each(|(chunk_index, chunk)| {
            let start_index = chunk_index * CHUNK_SIZE;
            for (offset, target) in chunk.iter_mut().enumerate() {
                let index = start_index + offset;
                let row = index / output_dim;
                let output_row = index % output_dim;
                let activation_base = row * activations.width;
                let scale_base = row * blocks_per_row;
                let weight_base = output_row * weight_row_bytes;
                *target = unsafe {
                    q8_q8_row_dot_avxvnni(
                        &payload[weight_base..weight_base + weight_row_bytes],
                        &activations.values[activation_base..activation_base + activations.width],
                        &activations.scales[scale_base..scale_base + blocks_per_row],
                    )
                };
            }
        });
    Ok(output)
}

/// AVX-VNNI prompt-batch candidate that keeps each packed weight row hot while
/// projecting several activation rows. The result is transposed back to the
/// established row-major contract before it crosses the crate boundary.
#[cfg(all(target_arch = "x86_64", feature = "avxvnni-canary"))]
pub fn project_batch_q8_activations_avxvnni_multirow(
    payload: &[u8],
    activations: &BlockQ8Activations,
    output_dim: usize,
) -> Result<Vec<f32>, ClassicQuantError> {
    use rayon::prelude::*;

    if !std::is_x86_feature_detected!("avxvnni") {
        return Err(ClassicQuantError::AvxVnniUnavailable);
    }
    validate_prepared_q8_projection(payload, activations, output_dim)?;
    let rows = activations.rows;
    let blocks_per_row = activations.width / BLOCK_VALUES;
    let weight_row_bytes = blocks_per_row * Q8_0_BLOCK_BYTES;
    let output_values = product(rows, output_dim, "output length")?;

    // Output-major scratch gives each Rayon task exclusive, contiguous output
    // while the kernel reuses a packed weight block across activation rows.
    let mut output_major = vec![0.0f32; output_values];
    output_major
        .par_chunks_mut(rows)
        .enumerate()
        .for_each(|(output_row, target)| {
            let weight_base = output_row * weight_row_bytes;
            unsafe {
                q8_q8_rows_dot_avxvnni(
                    &payload[weight_base..weight_base + weight_row_bytes],
                    activations,
                    target,
                );
            }
        });

    let mut output = vec![0.0f32; output_values];
    output
        .par_chunks_mut(output_dim)
        .enumerate()
        .for_each(|(row, target)| {
            for (output_row, value) in target.iter_mut().enumerate() {
                *value = output_major[output_row * rows + row];
            }
        });
    Ok(output)
}

fn validate_prepared_q8_projection(
    payload: &[u8],
    activations: &BlockQ8Activations,
    output_dim: usize,
) -> Result<(), ClassicQuantError> {
    validate_prepared_projection(ClassicQuantType::Q8_0, payload, activations, output_dim)
}

fn validate_prepared_projection(
    quant_type: ClassicQuantType,
    payload: &[u8],
    activations: &BlockQ8Activations,
    output_dim: usize,
) -> Result<(), ClassicQuantError> {
    if output_dim == 0 || activations.rows == 0 || activations.width == 0 {
        return Err(ClassicQuantError::EmptyShape);
    }
    if activations.width % BLOCK_VALUES != 0 {
        return Err(ClassicQuantError::InputNotBlockAligned(activations.width));
    }
    let expected_values = product(activations.rows, activations.width, "activation values")?;
    if activations.values.len() != expected_values {
        return Err(ClassicQuantError::LengthMismatch {
            field: "activation values",
            actual: activations.values.len(),
            expected: expected_values,
        });
    }
    let blocks_per_row = activations.width / BLOCK_VALUES;
    let expected_scales = product(activations.rows, blocks_per_row, "activation scales")?;
    if activations.scales.len() != expected_scales {
        return Err(ClassicQuantError::LengthMismatch {
            field: "activation scales",
            actual: activations.scales.len(),
            expected: expected_scales,
        });
    }
    let row_bytes = product(blocks_per_row, quant_type.block_bytes(), "row bytes")?;
    let expected_payload = product(output_dim, row_bytes, "matrix bytes")?;
    if payload.len() != expected_payload {
        return Err(ClassicQuantError::LengthMismatch {
            field: "payload",
            actual: payload.len(),
            expected: expected_payload,
        });
    }
    Ok(())
}

#[cfg(target_arch = "x86_64")]
fn validate_projection_shape(
    quant_type: ClassicQuantType,
    payload: &[u8],
    input: &[f32],
    batch: usize,
    input_dim: usize,
    output_dim: usize,
) -> Result<(), ClassicQuantError> {
    if batch == 0 || input_dim == 0 || output_dim == 0 {
        return Err(ClassicQuantError::EmptyShape);
    }
    if input_dim % BLOCK_VALUES != 0 {
        return Err(ClassicQuantError::InputNotBlockAligned(input_dim));
    }
    let expected_input = product(batch, input_dim, "input length")?;
    if input.len() != expected_input {
        return Err(ClassicQuantError::LengthMismatch {
            field: "input",
            actual: input.len(),
            expected: expected_input,
        });
    }
    let row_bytes = product(
        input_dim / BLOCK_VALUES,
        quant_type.block_bytes(),
        "row bytes",
    )?;
    let expected_payload = product(output_dim, row_bytes, "matrix bytes")?;
    if payload.len() != expected_payload {
        return Err(ClassicQuantError::LengthMismatch {
            field: "payload",
            actual: payload.len(),
            expected: expected_payload,
        });
    }
    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn q8_row_dot_avx2(weight_row: &[u8], input_row: &[f32]) -> f32 {
    use std::arch::x86_64::{
        __m128i, _mm256_add_ps, _mm256_cvtepi32_ps, _mm256_cvtepi8_epi32, _mm256_loadu_ps,
        _mm256_mul_ps, _mm256_set1_ps, _mm256_setzero_ps, _mm_loadl_epi64,
    };

    let mut sum = _mm256_setzero_ps();
    for (block_index, block) in weight_row.chunks_exact(Q8_0_BLOCK_BYTES).enumerate() {
        let scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let scale_vector = _mm256_set1_ps(scale);
        let input_start = block_index * BLOCK_VALUES;
        for lane_group in 0..4 {
            let packed = _mm_loadl_epi64(block.as_ptr().add(2 + lane_group * 8).cast::<__m128i>());
            let weights = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(packed));
            let values = _mm256_loadu_ps(input_row.as_ptr().add(input_start + lane_group * 8));
            sum = _mm256_add_ps(
                sum,
                _mm256_mul_ps(values, _mm256_mul_ps(weights, scale_vector)),
            );
        }
    }
    horizontal_sum_avx2(sum)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn q8_rows_dot_avx2(
    weight_rows: &[u8],
    row_bytes: usize,
    input_row: &[f32],
    targets: &mut [f32],
) {
    use std::arch::x86_64::{
        __m128i, __m256, _mm256_add_ps, _mm256_cvtepi32_ps, _mm256_cvtepi8_epi32, _mm256_loadu_ps,
        _mm256_mul_ps, _mm256_set1_ps, _mm256_setzero_ps, _mm_loadl_epi64,
    };

    debug_assert!(!targets.is_empty() && targets.len() <= 4);
    debug_assert_eq!(weight_rows.len(), row_bytes * targets.len());
    let mut sums: [__m256; 4] = [_mm256_setzero_ps(); 4];
    let mut scales: [__m256; 4] = [_mm256_setzero_ps(); 4];
    for block_index in 0..row_bytes / Q8_0_BLOCK_BYTES {
        for row in 0..targets.len() {
            let block_start = row * row_bytes + block_index * Q8_0_BLOCK_BYTES;
            let scale = f16_to_f32(u16::from_le_bytes([
                weight_rows[block_start],
                weight_rows[block_start + 1],
            ]));
            scales[row] = _mm256_set1_ps(scale);
        }
        let input_start = block_index * BLOCK_VALUES;
        for lane_group in 0..4 {
            let values = _mm256_loadu_ps(input_row.as_ptr().add(input_start + lane_group * 8));
            for row in 0..targets.len() {
                let block_start = row * row_bytes + block_index * Q8_0_BLOCK_BYTES;
                let packed = _mm_loadl_epi64(
                    weight_rows
                        .as_ptr()
                        .add(block_start + 2 + lane_group * 8)
                        .cast::<__m128i>(),
                );
                let weights = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(packed));
                sums[row] = _mm256_add_ps(
                    sums[row],
                    _mm256_mul_ps(values, _mm256_mul_ps(weights, scales[row])),
                );
            }
        }
    }
    for (target, sum) in targets.iter_mut().zip(sums) {
        *target = horizontal_sum_avx2(sum);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn q8_pair_row_dot_avx2(
    first_weight_row: &[u8],
    second_weight_row: &[u8],
    input_row: &[f32],
) -> (f32, f32) {
    use std::arch::x86_64::{
        __m128i, _mm256_add_ps, _mm256_cvtepi32_ps, _mm256_cvtepi8_epi32, _mm256_loadu_ps,
        _mm256_mul_ps, _mm256_set1_ps, _mm256_setzero_ps, _mm_loadl_epi64,
    };

    debug_assert_eq!(first_weight_row.len(), second_weight_row.len());
    let mut first_sum = _mm256_setzero_ps();
    let mut second_sum = _mm256_setzero_ps();
    for block_index in 0..first_weight_row.len() / Q8_0_BLOCK_BYTES {
        let block_start = block_index * Q8_0_BLOCK_BYTES;
        let first_scale = _mm256_set1_ps(f16_to_f32(u16::from_le_bytes([
            first_weight_row[block_start],
            first_weight_row[block_start + 1],
        ])));
        let second_scale = _mm256_set1_ps(f16_to_f32(u16::from_le_bytes([
            second_weight_row[block_start],
            second_weight_row[block_start + 1],
        ])));
        let input_start = block_index * BLOCK_VALUES;
        for lane_group in 0..4 {
            let values = _mm256_loadu_ps(input_row.as_ptr().add(input_start + lane_group * 8));
            let first_packed = _mm_loadl_epi64(
                first_weight_row
                    .as_ptr()
                    .add(block_start + 2 + lane_group * 8)
                    .cast::<__m128i>(),
            );
            let second_packed = _mm_loadl_epi64(
                second_weight_row
                    .as_ptr()
                    .add(block_start + 2 + lane_group * 8)
                    .cast::<__m128i>(),
            );
            let first_weights = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(first_packed));
            let second_weights = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(second_packed));
            first_sum = _mm256_add_ps(
                first_sum,
                _mm256_mul_ps(values, _mm256_mul_ps(first_weights, first_scale)),
            );
            second_sum = _mm256_add_ps(
                second_sum,
                _mm256_mul_ps(values, _mm256_mul_ps(second_weights, second_scale)),
            );
        }
    }
    (
        horizontal_sum_avx2(first_sum),
        horizontal_sum_avx2(second_sum),
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn q4_row_dot_avx2(weight_row: &[u8], input_row: &[f32]) -> f32 {
    use std::arch::x86_64::{
        __m128i, _mm256_add_ps, _mm256_cvtepi32_ps, _mm256_cvtepu8_epi32, _mm256_loadu_ps,
        _mm256_mul_ps, _mm256_set1_epi32, _mm256_set1_ps, _mm256_setzero_ps, _mm256_sub_epi32,
        _mm_and_si128, _mm_loadl_epi64, _mm_set1_epi8, _mm_srli_epi16,
    };

    let mut sum = _mm256_setzero_ps();
    let nibble_mask = _mm_set1_epi8(0x0f);
    let zero_point = _mm256_set1_epi32(8);
    for (block_index, block) in weight_row.chunks_exact(Q4_0_BLOCK_BYTES).enumerate() {
        let scale_vector = _mm256_set1_ps(f16_to_f32(u16::from_le_bytes([block[0], block[1]])));
        let input_start = block_index * BLOCK_VALUES;
        for byte_half in 0..2 {
            let packed = _mm_loadl_epi64(block.as_ptr().add(2 + byte_half * 8).cast::<__m128i>());
            let low = _mm_and_si128(packed, nibble_mask);
            let high = _mm_and_si128(_mm_srli_epi16(packed, 4), nibble_mask);
            for (nibbles, value_offset) in [(low, byte_half * 8), (high, 16 + byte_half * 8)] {
                let weights =
                    _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(nibbles), zero_point));
                let values = _mm256_loadu_ps(input_row.as_ptr().add(input_start + value_offset));
                sum = _mm256_add_ps(
                    sum,
                    _mm256_mul_ps(values, _mm256_mul_ps(weights, scale_vector)),
                );
            }
        }
    }
    horizontal_sum_avx2(sum)
}

#[cfg(all(target_arch = "x86_64", feature = "avxvnni-canary"))]
#[target_feature(enable = "avx2")]
unsafe fn q8_block_weight_sum(block: &[u8]) -> i32 {
    use std::arch::x86_64::{
        __m128i, _mm256_add_epi32, _mm256_castsi256_si128, _mm256_cvtepi8_epi16,
        _mm256_extracti128_si256, _mm256_madd_epi16, _mm256_set1_epi16, _mm_add_epi32,
        _mm_cvtsi128_si32, _mm_hadd_epi32, _mm_loadu_si128,
    };

    let base = block.as_ptr().add(2);
    let low = _mm256_cvtepi8_epi16(_mm_loadu_si128(base.cast::<__m128i>()));
    let high = _mm256_cvtepi8_epi16(_mm_loadu_si128(base.add(16).cast::<__m128i>()));
    let ones = _mm256_set1_epi16(1);
    let wide = _mm256_add_epi32(
        _mm256_madd_epi16(low, ones),
        _mm256_madd_epi16(high, ones),
    );
    let halves = _mm_add_epi32(
        _mm256_castsi256_si128(wide),
        _mm256_extracti128_si256(wide, 1),
    );
    let pairs = _mm_hadd_epi32(halves, halves);
    _mm_cvtsi128_si32(_mm_hadd_epi32(pairs, pairs))
}

#[cfg(all(target_arch = "x86_64", feature = "avxvnni-canary"))]
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn q8_q8_row_dot_avxvnni(
    weight_row: &[u8],
    activation_values: &[i8],
    activation_scales: &[f32],
) -> f32 {
    use std::arch::x86_64::{
        _mm256_castsi256_si128, _mm256_dpbusd_avx_epi32, _mm256_extracti128_si256,
        _mm256_loadu_si256, _mm256_set1_epi8, _mm256_setzero_si256, _mm256_xor_si256,
        _mm_add_epi32, _mm_cvtsi128_si32, _mm_hadd_epi32,
    };

    let bias = _mm256_set1_epi8(-128i8);
    let mut sum = 0.0f32;
    for (block_index, block) in weight_row.chunks_exact(Q8_0_BLOCK_BYTES).enumerate() {
        let value_base = block_index * BLOCK_VALUES;
        let values_u8 = _mm256_xor_si256(
            _mm256_loadu_si256(activation_values.as_ptr().add(value_base).cast()),
            bias,
        );
        let weights_i8 = _mm256_loadu_si256(block.as_ptr().add(2).cast());
        let dot = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), values_u8, weights_i8);
        let halves = _mm_add_epi32(
            _mm256_castsi256_si128(dot),
            _mm256_extracti128_si256(dot, 1),
        );
        let pairs = _mm_hadd_epi32(halves, halves);
        let reduced = _mm_hadd_epi32(pairs, pairs);
        let biased_dot = _mm_cvtsi128_si32(reduced);
        let integer_dot = biased_dot - 128 * q8_block_weight_sum(block);
        let weight_scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        sum += integer_dot as f32 * weight_scale * activation_scales[block_index];
    }
    sum
}

#[cfg(all(target_arch = "x86_64", feature = "avxvnni-canary"))]
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn q8_q8_rows_dot_avxvnni(
    weight_row: &[u8],
    activations: &BlockQ8Activations,
    output: &mut [f32],
) {
    use std::arch::x86_64::{
        _mm256_castsi256_si128, _mm256_dpbusd_avx_epi32, _mm256_extracti128_si256,
        _mm256_loadu_si256, _mm256_set1_epi8, _mm256_setzero_si256, _mm256_xor_si256,
        _mm_add_epi32, _mm_cvtsi128_si32, _mm_hadd_epi32,
    };

    let blocks_per_row = activations.width / BLOCK_VALUES;
    debug_assert_eq!(output.len(), activations.rows);
    debug_assert_eq!(weight_row.len(), blocks_per_row * Q8_0_BLOCK_BYTES);

    let bias = _mm256_set1_epi8(-128i8);

    for (block_index, block) in weight_row.chunks_exact(Q8_0_BLOCK_BYTES).enumerate() {
        let weights_i8 = _mm256_loadu_si256(block.as_ptr().add(2).cast());
        let weight_scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let correction = 128 * q8_block_weight_sum(block);

        for (row, sum) in output.iter_mut().enumerate() {
            let value_base = row * activations.width + block_index * BLOCK_VALUES;
            let values_u8 = _mm256_xor_si256(
                _mm256_loadu_si256(activations.values.as_ptr().add(value_base).cast()),
                bias,
            );
            let dot = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), values_u8, weights_i8);
            let halves = _mm_add_epi32(
                _mm256_castsi256_si128(dot),
                _mm256_extracti128_si256(dot, 1),
            );
            let pairs = _mm_hadd_epi32(halves, halves);
            let reduced = _mm_hadd_epi32(pairs, pairs);
            let integer_dot = _mm_cvtsi128_si32(reduced) - correction;
            *sum += integer_dot as f32
                * weight_scale
                * activations.scales[row * blocks_per_row + block_index];
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn horizontal_sum_avx2(value: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::{
        _mm256_castps256_ps128, _mm256_extractf128_ps, _mm_add_ps, _mm_add_ss, _mm_cvtss_f32,
        _mm_movehdup_ps, _mm_movehl_ps,
    };

    let low = _mm256_castps256_ps128(value);
    let high = _mm256_extractf128_ps(value, 1);
    let pair = _mm_add_ps(low, high);
    let shuffled = _mm_movehdup_ps(pair);
    let pair = _mm_add_ps(pair, shuffled);
    let shuffled = _mm_movehl_ps(shuffled, pair);
    _mm_cvtss_f32(_mm_add_ss(pair, shuffled))
}

#[cfg(all(target_arch = "x86_64", feature = "avx512-canary"))]
#[target_feature(enable = "avx512f")]
unsafe fn horizontal_sum_avx512(value: std::arch::x86_64::__m512) -> f32 {
    use std::arch::x86_64::{
        _mm512_extractf32x4_ps, _mm_add_ps, _mm_add_ss, _mm_cvtss_f32, _mm_movehdup_ps,
        _mm_movehl_ps,
    };

    // Extract four 128-bit quarters (AVX512F intrinsic, no DQ required).
    let q0 = _mm512_extractf32x4_ps(value, 0); // lanes  0-3
    let q1 = _mm512_extractf32x4_ps(value, 1); // lanes  4-7
    let q2 = _mm512_extractf32x4_ps(value, 2); // lanes  8-11
    let q3 = _mm512_extractf32x4_ps(value, 3); // lanes 12-15

    // Pairwise add to reduce 16 lanes to 4.
    let s01 = _mm_add_ps(q0, q1);
    let s23 = _mm_add_ps(q2, q3);
    let sum = _mm_add_ps(s01, s23);

    // Horizontal sum of the remaining 4 lanes.
    let shuffled = _mm_movehdup_ps(sum);
    let sum2 = _mm_add_ps(sum, shuffled);
    let shuffled2 = _mm_movehl_ps(shuffled, sum2);
    _mm_cvtss_f32(_mm_add_ss(sum2, shuffled2))
}

#[cfg(all(target_arch = "x86_64", feature = "avx512-canary"))]
#[target_feature(enable = "avx512f")]
unsafe fn q8_row_dot_avx512(weight_row: &[u8], input_row: &[f32]) -> f32 {
    use std::arch::x86_64::{
        __m128i, _mm512_add_ps, _mm512_cvtepi32_ps, _mm512_cvtepi8_epi32, _mm512_loadu_ps,
        _mm512_mul_ps, _mm512_set1_ps, _mm512_setzero_ps, _mm_loadu_si128,
    };

    let mut sum = _mm512_setzero_ps();
    for (block_index, block) in weight_row.chunks_exact(Q8_0_BLOCK_BYTES).enumerate() {
        let scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let scale_vector = _mm512_set1_ps(scale);
        let input_start = block_index * BLOCK_VALUES;
        for lane_group in 0..2 {
            let packed = _mm_loadu_si128(
                block.as_ptr().add(2 + lane_group * 16).cast::<__m128i>(),
            );
            let weights = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(packed));
            let values = _mm512_loadu_ps(input_row.as_ptr().add(input_start + lane_group * 16));
            sum = _mm512_add_ps(
                sum,
                _mm512_mul_ps(values, _mm512_mul_ps(weights, scale_vector)),
            );
        }
    }
    horizontal_sum_avx512(sum)
}

#[cfg(all(target_arch = "x86_64", feature = "avx512-canary"))]
#[target_feature(enable = "avx512f")]
unsafe fn q8_rows_dot_avx512(
    weight_rows: &[u8],
    row_bytes: usize,
    input_row: &[f32],
    targets: &mut [f32],
) {
    use std::arch::x86_64::{
        __m128i, _mm512_add_ps, _mm512_cvtepi32_ps, _mm512_cvtepi8_epi32, _mm512_loadu_ps,
        _mm512_mul_ps, _mm512_set1_ps, _mm512_setzero_ps, _mm_loadu_si128,
    };

    debug_assert!(!targets.is_empty() && targets.len() <= 4);
    debug_assert_eq!(weight_rows.len(), row_bytes * targets.len());
    let mut sums: [std::arch::x86_64::__m512; 4] = [_mm512_setzero_ps(); 4];
    let mut scales: [std::arch::x86_64::__m512; 4] = [_mm512_setzero_ps(); 4];
    for block_index in 0..row_bytes / Q8_0_BLOCK_BYTES {
        for row in 0..targets.len() {
            let block_start = row * row_bytes + block_index * Q8_0_BLOCK_BYTES;
            let scale = f16_to_f32(u16::from_le_bytes([
                weight_rows[block_start],
                weight_rows[block_start + 1],
            ]));
            scales[row] = _mm512_set1_ps(scale);
        }
        let input_start = block_index * BLOCK_VALUES;
        for lane_group in 0..2 {
            let values = _mm512_loadu_ps(input_row.as_ptr().add(input_start + lane_group * 16));
            for row in 0..targets.len() {
                let block_start = row * row_bytes + block_index * Q8_0_BLOCK_BYTES;
                let packed = _mm_loadu_si128(
                    weight_rows
                        .as_ptr()
                        .add(block_start + 2 + lane_group * 16)
                        .cast::<__m128i>(),
                );
                let weights = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(packed));
                sums[row] = _mm512_add_ps(
                    sums[row],
                    _mm512_mul_ps(values, _mm512_mul_ps(weights, scales[row])),
                );
            }
        }
    }
    for (target, sum) in targets.iter_mut().zip(sums) {
        *target = horizontal_sum_avx512(sum);
    }
}

#[cfg(all(target_arch = "x86_64", feature = "avx512-canary"))]
#[target_feature(enable = "avx512f")]
unsafe fn q8_pair_row_dot_avx512(
    first_weight_row: &[u8],
    second_weight_row: &[u8],
    input_row: &[f32],
) -> (f32, f32) {
    use std::arch::x86_64::{
        __m128i, _mm512_add_ps, _mm512_cvtepi32_ps, _mm512_cvtepi8_epi32, _mm512_loadu_ps,
        _mm512_mul_ps, _mm512_set1_ps, _mm512_setzero_ps, _mm_loadu_si128,
    };

    debug_assert_eq!(first_weight_row.len(), second_weight_row.len());
    let mut first_sum = _mm512_setzero_ps();
    let mut second_sum = _mm512_setzero_ps();
    for block_index in 0..first_weight_row.len() / Q8_0_BLOCK_BYTES {
        let block_start = block_index * Q8_0_BLOCK_BYTES;
        let first_scale = _mm512_set1_ps(f16_to_f32(u16::from_le_bytes([
            first_weight_row[block_start],
            first_weight_row[block_start + 1],
        ])));
        let second_scale = _mm512_set1_ps(f16_to_f32(u16::from_le_bytes([
            second_weight_row[block_start],
            second_weight_row[block_start + 1],
        ])));
        let input_start = block_index * BLOCK_VALUES;
        for lane_group in 0..2 {
            let values = _mm512_loadu_ps(input_row.as_ptr().add(input_start + lane_group * 16));
            let first_packed = _mm_loadu_si128(
                first_weight_row
                    .as_ptr()
                    .add(block_start + 2 + lane_group * 16)
                    .cast::<__m128i>(),
            );
            let second_packed = _mm_loadu_si128(
                second_weight_row
                    .as_ptr()
                    .add(block_start + 2 + lane_group * 16)
                    .cast::<__m128i>(),
            );
            let first_weights = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(first_packed));
            let second_weights = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(second_packed));
            first_sum = _mm512_add_ps(
                first_sum,
                _mm512_mul_ps(values, _mm512_mul_ps(first_weights, first_scale)),
            );
            second_sum = _mm512_add_ps(
                second_sum,
                _mm512_mul_ps(values, _mm512_mul_ps(second_weights, second_scale)),
            );
        }
    }
    (
        horizontal_sum_avx512(first_sum),
        horizontal_sum_avx512(second_sum),
    )
}

/// Experimental x86 Q8 projection using AVX512F.
///
/// Each 32-value Q8 block is processed in two 16-lane iterations instead of
/// four 8-lane iterations. Floating-point reduction order differs from AVX2
/// and scalar execution; qualify numerical error and full-model output.
#[cfg(all(target_arch = "x86_64", feature = "avx512-canary"))]
pub fn project_batch_q8_avx512(
    payload: &[u8],
    input: &[f32],
    batch: usize,
    input_dim: usize,
    output_dim: usize,
) -> Result<Vec<f32>, ClassicQuantError> {
    use rayon::prelude::*;

    if !std::is_x86_feature_detected!("avx512f") {
        return Err(ClassicQuantError::Avx512Unavailable);
    }
    validate_projection_shape(
        ClassicQuantType::Q8_0,
        payload,
        input,
        batch,
        input_dim,
        output_dim,
    )?;
    let row_bytes = input_dim / BLOCK_VALUES * Q8_0_BLOCK_BYTES;
    let mut output = vec![0.0f32; product(batch, output_dim, "output length")?];
    output
        .par_iter_mut()
        .enumerate()
        .for_each(|(index, target)| {
            let batch_index = index / output_dim;
            let output_row = index % output_dim;
            let input_row = &input[batch_index * input_dim..(batch_index + 1) * input_dim];
            let weight_row = &payload[output_row * row_bytes..(output_row + 1) * row_bytes];
            *target = unsafe { q8_row_dot_avx512(weight_row, input_row) };
        });
    Ok(output)
}

/// Prompt-row tiled Q8 projection. Each unpacked weight vector serves up to
/// eight independent prompt rows; eight is a register tile, not a batch limit.
#[cfg(all(target_arch = "x86_64", feature = "avx512-canary"))]
pub fn project_batch_q8_wide_avx512(
    payload: &[u8], input: &[f32], batch: usize, input_dim: usize, output_dim: usize,
) -> Result<Vec<f32>, ClassicQuantError> {
    use rayon::prelude::*;
    if !std::is_x86_feature_detected!("avx512f") {
        return Err(ClassicQuantError::Avx512Unavailable);
    }
    validate_projection_shape(ClassicQuantType::Q8_0, payload, input, batch, input_dim, output_dim)?;
    let row_bytes = input_dim / BLOCK_VALUES * Q8_0_BLOCK_BYTES;
    let output_len = product(batch, output_dim, "output length")?;
    let mut columns = vec![0.0f32; output_len];
    columns.par_chunks_mut(batch).enumerate().for_each(|(column, target)| {
        let weights = &payload[column * row_bytes..(column + 1) * row_bytes];
        for (tile, target) in target.chunks_mut(8).enumerate() {
            unsafe {
                match target.len() {
                    8 => q8_row_prompt_tile_avx512::<8>(weights, input, input_dim, tile * 8, target),
                    7 => q8_row_prompt_tile_avx512::<7>(weights, input, input_dim, tile * 8, target),
                    6 => q8_row_prompt_tile_avx512::<6>(weights, input, input_dim, tile * 8, target),
                    5 => q8_row_prompt_tile_avx512::<5>(weights, input, input_dim, tile * 8, target),
                    4 => q8_row_prompt_tile_avx512::<4>(weights, input, input_dim, tile * 8, target),
                    3 => q8_row_prompt_tile_avx512::<3>(weights, input, input_dim, tile * 8, target),
                    2 => q8_row_prompt_tile_avx512::<2>(weights, input, input_dim, tile * 8, target),
                    1 => q8_row_prompt_tile_avx512::<1>(weights, input, input_dim, tile * 8, target),
                    _ => unreachable!("nonempty prompt register tile"),
                }
            };
        }
    });
    let mut output = vec![0.0f32; output_len];
    output.par_chunks_mut(output_dim).enumerate().for_each(|(row, targets)| {
        for (column, target) in targets.iter_mut().enumerate() {
            *target = columns[column * batch + row];
        }
    });
    Ok(output)
}

#[cfg(all(target_arch = "x86_64", feature = "avx512-canary"))]
#[target_feature(enable = "avx512f")]
unsafe fn q8_row_prompt_tile_avx512<const ROWS: usize>(
    weights: &[u8], input: &[f32], input_dim: usize, first_row: usize, target: &mut [f32],
) {
    use std::arch::x86_64::*;
    let mut sums = [_mm512_setzero_ps(); ROWS];
    for (block_index, block) in weights.chunks_exact(Q8_0_BLOCK_BYTES).enumerate() {
        let scale = _mm512_set1_ps(f16_to_f32(u16::from_le_bytes([block[0], block[1]])));
        for offset in [0, 16] {
            let quantized = _mm_loadu_si128(block.as_ptr().add(2 + offset).cast());
            let weight = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(quantized)), scale);
            for row in 0..ROWS {
                let values = _mm512_loadu_ps(input.as_ptr().add((first_row + row) * input_dim + block_index * BLOCK_VALUES + offset));
                sums[row] = _mm512_add_ps(sums[row], _mm512_mul_ps(weight, values));
            }
        }
    }
    for (sum, target) in sums.into_iter().zip(target) { *target = horizontal_sum_avx512(sum); }
}

/// CPU prefill matrix microkernel: vector lanes span output channels rather
/// than reduction lanes. A packed K-by-16 panel is reused across prompt rows.
#[cfg(all(target_arch = "x86_64", feature = "avx512-canary"))]
pub fn project_batch_q8_matrix_avx512(
    payload: &[u8], input: &[f32], batch: usize, input_dim: usize, output_dim: usize,
) -> Result<Vec<f32>, ClassicQuantError> {
    use rayon::prelude::*;
    if !std::is_x86_feature_detected!("avx512f") { return Err(ClassicQuantError::Avx512Unavailable); }
    validate_projection_shape(ClassicQuantType::Q8_0, payload, input, batch, input_dim, output_dim)?;
    let row_bytes = input_dim / BLOCK_VALUES * Q8_0_BLOCK_BYTES;
    let panel_values = product(input_dim, 16, "prefill weight panel")?;
    let tile_values = product(batch, 16, "prefill output tile")?;
    let padded_output = output_dim.checked_add(15).ok_or(ClassicQuantError::Overflow("output padding"))? / 16 * 16;
    let mut tiles = vec![0.0f32; product(batch, padded_output, "prefill output")?];
    tiles.par_chunks_mut(tile_values).enumerate().for_each(|(tile, target)| {
        let columns = (output_dim - tile * 16).min(16);
        let mut panel = vec![0.0f32; panel_values];
        for column in 0..columns {
            let row = tile * 16 + column;
            for (block_index, block) in payload[row * row_bytes..(row + 1) * row_bytes].chunks_exact(Q8_0_BLOCK_BYTES).enumerate() {
                let scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
                for lane in 0..BLOCK_VALUES {
                    panel[(block_index * BLOCK_VALUES + lane) * 16 + column] = (block[lane + 2] as i8 as f32) * scale;
                }
            }
        }
        for (tile, target) in target.chunks_mut(8 * 16).enumerate() {
            unsafe {
                match target.len() / 16 {
                    8 => q8_matrix_prompt_tile_avx512::<8>(&panel, input, input_dim, tile * 8, target),
                    7 => q8_matrix_prompt_tile_avx512::<7>(&panel, input, input_dim, tile * 8, target),
                    6 => q8_matrix_prompt_tile_avx512::<6>(&panel, input, input_dim, tile * 8, target),
                    5 => q8_matrix_prompt_tile_avx512::<5>(&panel, input, input_dim, tile * 8, target),
                    4 => q8_matrix_prompt_tile_avx512::<4>(&panel, input, input_dim, tile * 8, target),
                    3 => q8_matrix_prompt_tile_avx512::<3>(&panel, input, input_dim, tile * 8, target),
                    2 => q8_matrix_prompt_tile_avx512::<2>(&panel, input, input_dim, tile * 8, target),
                    1 => q8_matrix_prompt_tile_avx512::<1>(&panel, input, input_dim, tile * 8, target),
                    _ => unreachable!("nonempty matrix register tile"),
                }
            }
        }
    });
    let mut output = vec![0.0f32; product(batch, output_dim, "output length")?];
    output.par_chunks_mut(output_dim).enumerate().for_each(|(row, target)| {
        for (column, value) in target.iter_mut().enumerate() {
            *value = tiles[(column / 16) * tile_values + row * 16 + column % 16];
        }
    });
    Ok(output)
}

#[cfg(all(target_arch = "x86_64", feature = "avx512-canary"))]
#[target_feature(enable = "avx512f")]
unsafe fn q8_matrix_prompt_tile_avx512<const ROWS: usize>(
    panel: &[f32], input: &[f32], input_dim: usize, first_row: usize, target: &mut [f32],
) {
    use std::arch::x86_64::*;
    let mut sums = [_mm512_setzero_ps(); ROWS];
    for column in 0..input_dim {
        let weight = _mm512_loadu_ps(panel.as_ptr().add(column * 16));
        for row in 0..ROWS {
            let value = _mm512_set1_ps(input[(first_row + row) * input_dim + column]);
            sums[row] = _mm512_add_ps(sums[row], _mm512_mul_ps(weight, value));
        }
    }
    for (row, sum) in sums.into_iter().enumerate() {
        _mm512_storeu_ps(target.as_mut_ptr().add(row * 16), sum);
    }
}

/// Q8 gate/up projection followed by SwiGLU using AVX512F.
#[cfg(all(target_arch = "x86_64", feature = "avx512-canary"))]
pub fn project_batch_q8_swiglu_avx512(
    gate_payload: &[u8],
    up_payload: &[u8],
    input: &[f32],
    batch: usize,
    input_dim: usize,
    output_dim: usize,
) -> Result<Vec<f32>, ClassicQuantError> {
    use rayon::prelude::*;

    if !std::is_x86_feature_detected!("avx512f") {
        return Err(ClassicQuantError::Avx512Unavailable);
    }
    validate_projection_shape(
        ClassicQuantType::Q8_0,
        gate_payload,
        input,
        batch,
        input_dim,
        output_dim,
    )?;
    validate_projection_shape(
        ClassicQuantType::Q8_0,
        up_payload,
        input,
        batch,
        input_dim,
        output_dim,
    )?;
    let row_bytes = input_dim / BLOCK_VALUES * Q8_0_BLOCK_BYTES;
    let mut output = vec![0.0f32; product(batch, output_dim, "output length")?];
    output
        .par_iter_mut()
        .enumerate()
        .for_each(|(index, target)| {
            let batch_index = index / output_dim;
            let output_row = index % output_dim;
            let input_row = &input[batch_index * input_dim..(batch_index + 1) * input_dim];
            let row_start = output_row * row_bytes;
            let row_end = row_start + row_bytes;
            let gate = unsafe { q8_row_dot_avx512(&gate_payload[row_start..row_end], input_row) };
            let up = unsafe { q8_row_dot_avx512(&up_payload[row_start..row_end], input_row) };
            *target = gate / (1.0 + (-gate).exp()) * up;
});
    Ok(output)
}

/// Exact PB1 Q8 projection with four independent output rows interleaved per task (AVX512F).
#[cfg(all(target_arch = "x86_64", feature = "avx512-canary"))]
pub fn project_pb1_q8_interleaved_avx512(
    payload: &[u8],
    input: &[f32],
    input_dim: usize,
    output_dim: usize,
) -> Result<Vec<f32>, ClassicQuantError> {
    use rayon::prelude::*;

    if !std::is_x86_feature_detected!("avx512f") {
        return Err(ClassicQuantError::Avx512Unavailable);
    }
    validate_projection_shape(
        ClassicQuantType::Q8_0,
        payload,
        input,
        1,
        input_dim,
        output_dim,
    )?;
    let row_bytes = input_dim / BLOCK_VALUES * Q8_0_BLOCK_BYTES;
    let mut output = vec![0.0f32; output_dim];
    output
        .par_chunks_mut(4)
        .enumerate()
        .for_each(|(chunk_index, targets)| {
            let first_row = chunk_index * 4;
            let source_start = first_row * row_bytes;
            let source_end = source_start + targets.len() * row_bytes;
            unsafe {
                q8_rows_dot_avx512(
                    &payload[source_start..source_end],
                    row_bytes,
                    input,
                    targets,
                )
            };
        });
    Ok(output)
}

/// Exact PB1 Q8 gate/up projection with paired accumulator chains (AVX512F).
#[cfg(all(target_arch = "x86_64", feature = "avx512-canary"))]
pub fn project_pb1_q8_swiglu_interleaved_avx512(
    gate_payload: &[u8],
    up_payload: &[u8],
    input: &[f32],
    input_dim: usize,
    output_dim: usize,
) -> Result<Vec<f32>, ClassicQuantError> {
    use rayon::prelude::*;

    if !std::is_x86_feature_detected!("avx512f") {
        return Err(ClassicQuantError::Avx512Unavailable);
    }
    validate_projection_shape(
        ClassicQuantType::Q8_0,
        gate_payload,
        input,
        1,
        input_dim,
        output_dim,
    )?;
    validate_projection_shape(
        ClassicQuantType::Q8_0,
        up_payload,
        input,
        1,
        input_dim,
        output_dim,
    )?;
    let row_bytes = input_dim / BLOCK_VALUES * Q8_0_BLOCK_BYTES;
    let mut output = vec![0.0f32; output_dim];
    output
        .par_iter_mut()
        .enumerate()
        .for_each(|(output_row, target)| {
            let row_start = output_row * row_bytes;
            let row_end = row_start + row_bytes;
            let (gate, up) = unsafe {
                q8_pair_row_dot_avx512(
                    &gate_payload[row_start..row_end],
                    &up_payload[row_start..row_end],
                    input,
                )
            };
            *target = gate / (1.0 + (-gate).exp()) * up;
        });
    Ok(output)
}

/// Exact PB1 Q8 projection for three disjoint matrices in one Rayon traversal (AVX512F).
#[cfg(all(target_arch = "x86_64", feature = "avx512-canary"))]
pub fn project_pb1_q8_disjoint_three_avx512(
    first_payload: &[u8],
    first_output_dim: usize,
    second_payload: &[u8],
    second_output_dim: usize,
    third_payload: &[u8],
    third_output_dim: usize,
    input: &[f32],
    input_dim: usize,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), ClassicQuantError> {
    use rayon::prelude::*;

    if !std::is_x86_feature_detected!("avx512f") {
        return Err(ClassicQuantError::Avx512Unavailable);
    }
    validate_projection_shape(
        ClassicQuantType::Q8_0,
        first_payload,
        input,
        1,
        input_dim,
        first_output_dim,
    )?;
    validate_projection_shape(
        ClassicQuantType::Q8_0,
        second_payload,
        input,
        1,
        input_dim,
        second_output_dim,
    )?;
    validate_projection_shape(
        ClassicQuantType::Q8_0,
        third_payload,
        input,
        1,
        input_dim,
        third_output_dim,
    )?;

    let second_start = first_output_dim;
    let third_start = second_start
        .checked_add(second_output_dim)
        .ok_or(ClassicQuantError::Overflow("combined output rows"))?;
    let combined_output_dim = third_start
        .checked_add(third_output_dim)
        .ok_or(ClassicQuantError::Overflow("combined output rows"))?;
    let row_bytes = input_dim / BLOCK_VALUES * Q8_0_BLOCK_BYTES;
    let mut combined = vec![0.0f32; combined_output_dim];
    combined
        .par_iter_mut()
        .enumerate()
        .for_each(|(combined_row, target)| {
            let (payload, output_row) = if combined_row < second_start {
                (first_payload, combined_row)
            } else if combined_row < third_start {
                (second_payload, combined_row - second_start)
            } else {
                (third_payload, combined_row - third_start)
            };
            let row_start = output_row * row_bytes;
            let row_end = row_start + row_bytes;
            *target = unsafe { q8_row_dot_avx512(&payload[row_start..row_end], input) };
        });

    let third = combined.split_off(third_start);
    let second = combined.split_off(second_start);
    Ok((combined, second, third))
}

fn gelu_tanh(value: f32) -> f32 {
    let coefficient = 0.044715f32;
    let scale = (2.0 / std::f32::consts::PI).sqrt();
    0.5 * value * (1.0 + (scale * (value + coefficient * value.powi(3))).tanh())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(all(target_arch = "x86_64", feature = "avx512-canary"))]
    #[test]
    fn avx512_horizontal_sum_ramp_0_to_15() {
        if !std::is_x86_feature_detected!("avx512f") { return; }
        // Vector [0.0, 1.0, 2.0, ..., 15.0] must sum to 120.0.
        let data: [f32; 16] = [
            0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0,
            8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0,
        ];
        let v = unsafe { std::arch::x86_64::_mm512_loadu_ps(data.as_ptr()) };
        let sum = unsafe { horizontal_sum_avx512(v) };
        assert_eq!(sum, 120.0, "ramp 0..15 must sum to 120");
    }

    #[cfg(all(target_arch = "x86_64", feature = "avx512-canary"))]
    #[test]
    fn avx512_horizontal_sum_upper_eight_ones() {
        if !std::is_x86_feature_detected!("avx512f") { return; }
        // Vector with only lanes 8-15 set to 1.0 must sum to 8.0.
        let data: [f32; 16] = [
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
        ];
        let v = unsafe { std::arch::x86_64::_mm512_loadu_ps(data.as_ptr()) };
        let sum = unsafe { horizontal_sum_avx512(v) };
        assert_eq!(sum, 8.0, "upper-8-ones must sum to 8");
    }

    #[cfg(all(target_arch = "x86_64", feature = "avx512-canary"))]
    #[test]
    fn avx512_horizontal_sum_lower_eight_ones() {
        if !std::is_x86_feature_detected!("avx512f") { return; }
        // Vector with only lanes 0-7 set to 1.0 must sum to 8.0.
        let data: [f32; 16] = [
            1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ];
        let v = unsafe { std::arch::x86_64::_mm512_loadu_ps(data.as_ptr()) };
        let sum = unsafe { horizontal_sum_avx512(v) };
        assert_eq!(sum, 8.0, "lower-8-ones must sum to 8");
    }

    #[cfg(all(target_arch = "x86_64", feature = "avx512-canary"))]
    #[test]
    fn avx512_pb1_interleaved_tracks_scalar_reference_within_tolerance() {
        if !std::is_x86_feature_detected!("avx512f") {
            eprintln!("SKIP: AVX512F not available on this host");
            return;
        }
        let input_dim = 96;
        let output_dim = 19;
        let payload_len = output_dim * (input_dim / BLOCK_VALUES) * Q8_0_BLOCK_BYTES;
        let mut payload = vec![0u8; payload_len];
        for (block_index, block) in payload.chunks_exact_mut(Q8_0_BLOCK_BYTES).enumerate() {
            block[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
            for (lane, value) in block[2..].iter_mut().enumerate() {
                *value = ((block_index * 13 + lane * 7) % 255) as u8;
            }
        }
        let input: Vec<f32> = (0..input_dim)
            .map(|index| ((index % 31) as f32 - 15.0) / 17.0)
            .collect();
        let scalar = project_batch(
            ClassicQuantType::Q8_0,
            &payload,
            &input,
            1,
            input_dim,
            output_dim,
        )
        .unwrap();
        let candidate =
            project_pb1_q8_interleaved_avx512(&payload, &input, input_dim, output_dim).unwrap();
        let max_abs_err = scalar
            .iter()
            .zip(&candidate)
            .map(|(expected, actual)| (expected - actual).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_abs_err <= 1.0e-3,
            "AVX512 16-lane vs scalar 8-lane max abs error {max_abs_err} exceeds 1e-3"
        );
    }

    #[cfg(all(target_arch = "x86_64", feature = "avx512-canary"))]
    #[test]
    fn avx512_prompt_tiles_reuse_weights_without_changing_dot_order() {
        if !std::is_x86_feature_detected!("avx512f") { return; }
        for input_dim in [32, 96, 256] {
            let output_dim = 19;
            let mut payload = vec![0u8; output_dim * (input_dim / 32) * Q8_0_BLOCK_BYTES];
            for (i, block) in payload.chunks_exact_mut(Q8_0_BLOCK_BYTES).enumerate() {
                block[..2].copy_from_slice(&[0x00, 0x34]);
                for (j, byte) in block[2..].iter_mut().enumerate() { *byte = ((i * 13 + j * 7) % 255) as u8; }
            }
            for batch in [1, 2, 7, 8, 9, 16, 17, 169] {
                let input = (0..batch * input_dim).map(|i| ((i % 31) as f32 - 15.0) / 17.0).collect::<Vec<_>>();
                let expected = project_batch_q8_avx512(&payload, &input, batch, input_dim, output_dim).unwrap();
                let actual = project_batch_q8_wide_avx512(&payload, &input, batch, input_dim, output_dim).unwrap();
                assert_eq!(actual.iter().map(|v|v.to_bits()).collect::<Vec<_>>(), expected.iter().map(|v|v.to_bits()).collect::<Vec<_>>(), "batch={batch},input_dim={input_dim}");
                let scalar = project_batch(ClassicQuantType::Q8_0, &payload, &input, batch, input_dim, output_dim).unwrap();
                let matrix = project_batch_q8_matrix_avx512(&payload, &input, batch, input_dim, output_dim).unwrap();
                assert_eq!(matrix.iter().map(|v|v.to_bits()).collect::<Vec<_>>(), scalar.iter().map(|v|v.to_bits()).collect::<Vec<_>>(), "matrix batch={batch},input_dim={input_dim}");
            }
        }
    }

    #[cfg(all(target_arch = "x86_64", feature = "q8-panel-reuse"))]
    #[test]
    fn four_column_decode_matches_independent_avx2_lanes_even_on_vnni_hosts() {
        if !std::is_x86_feature_detected!("avx2") || !std::is_x86_feature_detected!("f16c") { return; }
        fn check<const BYTES: usize>(width: usize) {
            let blocks = width / BLOCK_VALUES;
            let stride = blocks * BYTES;
            let mut weights = vec![0u8; 20 * stride];
            for (i, block) in weights.chunks_exact_mut(BYTES).enumerate() {
                let scale = [0x3485u16, 0x8000, 0x8012, 1, 0xb875, 0, 0x3c00][i % 7];
                block[..2].copy_from_slice(&scale.to_le_bytes());
                for (j, byte) in block[2..].iter_mut().enumerate() {
                    *byte = (i * 17 + j * 31 + 128) as u8;
                }
            }
            let input = BlockQ8Activations {
                values: (0..width).map(|i| match i % 4 {
                    0 => -127, 1 => 127, _ => ((i * 73 % 255) as i16 - 127) as i8,
                }).collect(),
                scales: (0..blocks).map(|i| (i % 19 + 1) as f32 / 2047.0).collect(),
                rows: 1, width,
            };
            let mut got = [0.0f32; 20];
            for (w, y) in weights.chunks(16 * stride).zip(got.chunks_mut(16)) {
                unsafe { classic_decode_avx2::<BYTES>(w, stride, &input, y) };
            }
            for (w, actual) in weights.chunks_exact(stride).zip(got) {
                let mut expected = [0f32; 1];
                unsafe {
                    if BYTES == Q4_0_BLOCK_BYTES {
                        q4_q8_prompt_tile_avx2(w, &input, 0, &mut expected);
                    } else {
                        expected[0] = q8_q8_row_dot_avx2(w, &input.values, &input.scales);
                    }
                }
                assert_eq!(actual.to_bits(), expected[0].to_bits());
            }
        }
        for width in [32, 96, 2560, 9728] {
            check::<Q8_0_BLOCK_BYTES>(width);
            check::<Q4_0_BLOCK_BYTES>(width);
        }
    }

    #[cfg(all(target_arch = "x86_64", feature = "q8-panel-reuse"))]
    #[test]
    fn avx2_packed_prompt_matches_unpacked_tiles_even_on_vnni_hosts() {
        if !std::is_x86_feature_detected!("avx2") { return; }
        fn check<const BYTES: usize>() {
            let (width, rows) = (2560, 19);
            let blocks = width / BLOCK_VALUES;
            let data = BlockQ8Activations {
                rows, width,
                values: (0..rows * width).map(|i| ((i * 73 % 255) as i16 - 127) as i8).collect(),
                scales: (0..rows * blocks).map(|i| (i % 19 + 1) as f32 / 2047.0).collect(),
            };
            let mut weights = vec![0u8; blocks * BYTES];
            for (i, block) in weights.chunks_exact_mut(BYTES).enumerate() {
                block[..2].copy_from_slice(&(0x2800 + (i * 13) as u16).to_le_bytes());
                for (j, x) in block[2..].iter_mut().enumerate() {
                    *x = (i * 35 + j * 131 + 128) as u8;
                }
            }
            let packed = q8_pack_prompt(&data);
            assert_eq!(packed.len(), blocks * (rows / 8));
            for (tile, panel) in packed.chunks_exact(blocks).enumerate() {
                let mut expected = [0f32; 8];
                let mut actual = [0f32; 8];
                unsafe {
                    if BYTES == Q4_0_BLOCK_BYTES {
                        q4_q8_prompt_tile_avx2(&weights, &data, tile * 8, &mut expected);
                    } else {
                        q8_q8_prompt_tile_avx2(&weights, &data, tile * 8, &mut expected);
                    }
                    packed_prompt_avx2::<BYTES>(&weights, panel, &mut actual);
                    if std::is_x86_feature_detected!("f16c") {
                        let mut fused = [0f32; 8];
                        packed_prompt_scaled_avx2::<BYTES>(&weights, panel, &mut fused);
                        assert_eq!(fused.map(f32::to_bits), expected.map(f32::to_bits));
                        #[cfg(feature = "avx512-canary")]
                        if std::is_x86_feature_detected!("avx512f")
                            && std::is_x86_feature_detected!("avx512bw")
                        {
                            let other = weights.chunks_exact(BYTES).rev()
                                .flatten().copied().collect::<Vec<_>>();
                            let mut second = [0.0; 8];
                            packed_prompt_scaled_avx2::<BYTES>(&other, panel, &mut second);
                            let both = [weights.as_slice(), other.as_slice()].concat();
                            let mut pair = [0.0; 16];
                            prompt_row_pairs::<BYTES>(&both, panel, &mut pair);
                            for (a, b) in pair.into_iter().zip(expected.into_iter().chain(second)) {
                                assert_eq!(a.to_bits(), b.to_bits());
                            }
                        }
                    }
                }
                assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
            }
        }
        check::<Q8_0_BLOCK_BYTES>();
        check::<Q4_0_BLOCK_BYTES>();
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn prepared_q8_avx2_prompt_tiles_are_bit_exact_to_individual_rows() {
        if !std::is_x86_feature_detected!("avx2") { return; }
        for (rows, width, cols) in [(7, 32, 3), (8, 96, 11), (9, 192, 17), (24, 2560, 29), (37, 9728, 11)] {
            let blocks = width / BLOCK_VALUES;
            let mut weights = vec![0; cols * blocks * Q8_0_BLOCK_BYTES];
            for (index, block) in weights.chunks_exact_mut(Q8_0_BLOCK_BYTES).enumerate() {
                block[..2].copy_from_slice(&(0x1800 + (index % 3333) as u16).to_le_bytes());
                for (i, byte) in block[2..].iter_mut().enumerate() {
                    *byte = ((index * 19 + i * 7) % 256) as u8;
                }
            }
            let data = BlockQ8Activations {
                values: (0..rows * width).map(|i| ((i * 31 % 255) as i16 - 127) as i8).collect(),
                scales: (0..rows * blocks).map(|i| (i % 23 + 1) as f32 / 1023.0).collect(),
                rows, width,
            };
            let out = project_batch_q8_activations_avx2(&weights, &data, cols).unwrap();
            let block_order = cfg!(feature = "block-dot-prefill")
                && std::is_x86_feature_detected!("avxvnni")
                && std::is_x86_feature_detected!("f16c");
            let scalar = project_batch_q8_activations_reference(&weights, &data, cols).unwrap();
            for (row, result) in out.chunks_exact(cols).enumerate() {
                for (col, w) in weights.chunks_exact(blocks * Q8_0_BLOCK_BYTES).enumerate() {
                    let expected = unsafe { q8_q8_row_dot_avx2(w,
                        &data.values[row * width..(row + 1) * width],
                        &data.scales[row * blocks..(row + 1) * blocks]) };
                    if block_order && cfg!(feature = "ordered-block-dot") {
                        assert_eq!(result[col].to_bits(), scalar[row * cols + col].to_bits());
                    } else if block_order && row < rows / 8 * 8 {
                        // The alternate panel uses the scalar block order. Keep checking
                        // the original tile against the individual-row kernel as well.
                        let mut tile = [0.0; 8];
                        unsafe { q8_q8_prompt_tile_avx2(w, &data, row / 8 * 8, &mut tile) };
                        assert_eq!(tile[row % 8].to_bits(), expected.to_bits());
                        assert_eq!(result[col].to_bits(), scalar[row * cols + col].to_bits());
                    } else {
                        assert_eq!(result[col].to_bits(), expected.to_bits(), "row={row} col={col}");
                    }
                }
            }
        }
    }

    #[cfg(all(target_arch = "x86_64", feature = "q8-packed-tiles"))]
    #[test]
    fn packed_q8_prompt_matches_selected_reduction_across_strip_tails() {
        if !std::is_x86_feature_detected!("avx2") || !std::is_x86_feature_detected!("avxvnni") { return; }
        for (rows, width, columns) in [(8,32,1), (9,64,16), (19,256,33), (66,2560,7)] {
            let blocks = width / BLOCK_VALUES;
            let row_bytes = blocks * Q8_0_BLOCK_BYTES;
            let mut weights = vec![0; columns * row_bytes];
            for (b, block) in weights.chunks_exact_mut(Q8_0_BLOCK_BYTES).enumerate() {
                block[..2].copy_from_slice(&(0x2800 + (b % 1023) as u16).to_le_bytes());
                for (i, value) in block[2..].iter_mut().enumerate() {
                    *value = (i * 91 + b * 71) as u8;
                }
            }
            let x = BlockQ8Activations {
                values: (0..rows*width).map(|i| ((i*41 % 255) as i16 - 127) as i8).collect(),
                scales: (0..rows*blocks).map(|i| 0.0031 * (1 + i % 13) as f32).collect(),
                width, rows,
            };
            let actual = project_batch_q8_activations_avx2(&weights, &x, columns).unwrap();
            let block_order = cfg!(feature = "block-dot-prefill")
                && std::is_x86_feature_detected!("f16c");
            let scalar = project_batch_q8_activations_reference(&weights, &x, columns).unwrap();
            for (col, w) in weights.chunks_exact(row_bytes).enumerate() {
                let mut expected = vec![0.0; rows];
                for (tile, dst) in expected.chunks_mut(8).enumerate() {
                    unsafe { q8_q8_prompt_tile_avx2(w, &x, tile * 8, dst) };
                }
                for (row, v) in expected.into_iter().enumerate() {
                    let v = if block_order && (cfg!(feature = "ordered-block-dot") || row < rows / 8 * 8) { scalar[row*columns + col] } else { v };
                    assert_eq!(actual[row*columns + col].to_bits(), v.to_bits());
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn prepared_q8_avx2_tracks_integer_reference_full_signed_range() {
        if !std::is_x86_feature_detected!("avx2") { return; }
        for width in [32, 96, 256] {
            let output_dim = 19;
            let mut payload = vec![0u8; output_dim * width / BLOCK_VALUES * Q8_0_BLOCK_BYTES];
            for (i, block) in payload.chunks_exact_mut(Q8_0_BLOCK_BYTES).enumerate() {
                block[..2].copy_from_slice(&0x3400u16.to_le_bytes());
                for (j, value) in block[2..].iter_mut().enumerate() {
                    *value = ((i * 31 + j * 17) % 256) as u8;
                }
            }
            // Same-sign extrema exercise maddubs saturation, while mixed signs
            // and zero exercise sign transfer, including the -128 weight case.
            for rows in [1, 3, 17] {
                let values = (0..rows * width).map(|i| match i % 5 {
                    0 => -127, 1 => 127, 2 => 0, _ => ((i * 13 % 255) as i16 - 127) as i8,
                }).collect::<Vec<_>>();
                let prepared = BlockQ8Activations { values,
                    scales: (0..rows * width / BLOCK_VALUES).map(|i| (i % 7 + 1) as f32 / 127.0).collect(),
                    rows, width };
                let expected = project_batch_q8_activations_reference(&payload, &prepared, output_dim).unwrap();
                let actual = project_batch_q8_activations_avx2(&payload, &prepared, output_dim).unwrap();
                if cfg!(feature = "ordered-block-dot") && std::is_x86_feature_detected!("avxvnni")
                    && std::is_x86_feature_detected!("f16c") {
                    assert_eq!(actual, expected);
                } else if rows == 1 {
                    let row_bytes = width / BLOCK_VALUES * Q8_0_BLOCK_BYTES;
                    for (w, y) in payload.chunks_exact(row_bytes).zip(&actual) {
                        let baseline = unsafe { q8_q8_row_dot_avx2(w, &prepared.values, &prepared.scales) };
                        assert_eq!(y.to_bits(), baseline.to_bits());
                    }
                }
                for (actual, expected) in actual.iter().zip(&expected) {
                    assert!((actual - expected).abs() <= 0.03, "{actual} != {expected}");
                }
                assert!(project_batch_q8_activations_avx2(&payload[..payload.len()-1], &prepared, output_dim).is_err());
            }
        }
        for weight in [-128i8, 127] {
            for activation in [-127i8, 127] {
                let mut payload = vec![weight as u8; Q8_0_BLOCK_BYTES];
                payload[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
                let prepared = BlockQ8Activations { values: vec![activation; 32], scales: vec![1.0], rows: 1, width: 32 };
                assert_eq!(project_batch_q8_activations_avx2(&payload, &prepared, 1).unwrap(),
                    vec![32.0 * f32::from(weight) * f32::from(activation)]);
            }
        }
    }

    #[cfg(all(target_arch = "x86_64", feature = "ordered-block-dot"))]
    #[test]
    fn all_prompt_tails_and_single_rows_match_whole_block_dots() {
        if !std::is_x86_feature_detected!("avx2") || !std::is_x86_feature_detected!("avxvnni")
            || !std::is_x86_feature_detected!("f16c") { return; }
        let columns = 19;
        for width in [32, 2560, 9728] {
            let blocks = width / BLOCK_VALUES;
            for bytes in [Q4_0_BLOCK_BYTES, Q8_0_BLOCK_BYTES] {
                let mut w = vec![0; columns * blocks * bytes];
                for (i, block) in w.chunks_exact_mut(bytes).enumerate() {
                    let scale = [0x3485u16, 0x8000, 0x8012, 0x0001, 0xb875, 0, 0x3c00][i % 7];
                    block[..2].copy_from_slice(&scale.to_le_bytes());
                    for (j, byte) in block[2..].iter_mut().enumerate() {
                        *byte = (i * 17 + j * 31) as u8;
                    }
                }
                for rows in 1..=17 {
                    let x = BlockQ8Activations {
                        values: (0..rows * width).map(|i| ((i * 37 % 255) as i16 - 127) as i8).collect(),
                        scales: (0..rows * blocks).map(|i| (i % 11 + 1) as f32 / 127.0).collect(),
                        rows, width,
                    };
                    let (actual, reference) = if bytes == Q4_0_BLOCK_BYTES {
                        (project_batch_q4_activations_avx2(&w, &x, columns),
                         project_batch_q4_activations_reference(&w, &x, columns))
                    } else {
                        (project_batch_q8_activations_avx2(&w, &x, columns),
                         project_batch_q8_activations_reference(&w, &x, columns))
                    };
                    let actual = actual.unwrap();
                    assert_eq!(actual.len(), rows * columns);
                    for (i, (a, b)) in actual.iter().zip(reference.unwrap()).enumerate() {
                        assert_eq!(a.to_bits(), b.to_bits(), "{width}x{columns} bytes={bytes} rows={rows} output={i}");
                    }
                }
            }
        }
    }

    #[cfg(all(target_arch = "x86_64", feature = "block-dot-prefill"))]
    #[test]
    fn block_dot_exact_signed_extrema_nibble_order_and_subnormals() {
        if !std::is_x86_feature_detected!("avx2") || !std::is_x86_feature_detected!("avxvnni")
            || !std::is_x86_feature_detected!("f16c") { return; }
        let (rows, columns) = (16, 23);
        for width in [32, 2560, 9728] {
            let x = BlockQ8Activations {
                values: (0..rows * width).map(|i| match i / width {
                    0 => -127, 1 => 127, 2 => 0, _ => ((i * 7 % 255) as i16 - 127) as i8,
                }).collect(),
                scales: (0..rows * width / 32).map(|i| (i % 11 + 1) as f32 / 127.0).collect(),
                rows, width,
            };
            for bytes in [Q4_0_BLOCK_BYTES, Q8_0_BLOCK_BYTES] {
                let mut w = vec![0; columns * width / BLOCK_VALUES * bytes];
                for (i, block) in w.chunks_exact_mut(bytes).enumerate() {
                    let scale = [0x3c00u16, 0xb862, 0, 0x0003, 0x8001, 0x3443][i % 6];
                    block[..2].copy_from_slice(&scale.to_le_bytes());
                    for (j, v) in block[2..].iter_mut().enumerate() {
                        *v = match i % 7 {
                            0 => 0x80, 1 => 0x7f, 2 => 0, 3 => 255,
                            _ => (i * 37 + j * 41) as u8,
                        };
                    }
                }
                let (actual, scalar) = if bytes == Q4_0_BLOCK_BYTES {
                    (project_batch_q4_activations_avx2(&w, &x, columns),
                     project_batch_q4_activations_reference(&w, &x, columns))
                } else {
                    (project_batch_q8_activations_avx2(&w, &x, columns),
                     project_batch_q8_activations_reference(&w, &x, columns))
                };
                let actual = actual.unwrap();
                let scalar = scalar.unwrap();
                assert_eq!(actual.len(), rows * columns);
                for (a, b) in actual.iter().zip(scalar) {
                    assert_eq!(a.to_bits(), b.to_bits(), "width={width} bytes={bytes}");
                }
            }
        }
    }

    #[cfg(all(target_arch = "x86_64", feature = "ordered-block-dot"))]
    fn compare_strips<const BYTES: usize>(rows: usize, blocks: usize, columns: usize, steps: &[usize], runs: usize) {
        if !std::is_x86_feature_detected!("avx2") || !std::is_x86_feature_detected!("avxvnni")
            || !std::is_x86_feature_detected!("f16c") { return; }
        let width = blocks * BLOCK_VALUES;
        let x = BlockQ8Activations {
            values: (0..rows * width).map(|i| ((i * 103 % 255) as i16 - 127) as i8).collect(),
            scales: (0..rows * blocks).map(|i| (i % 17 + 1) as f32 / 149.0).collect(),
            rows, width,
        };
        let mut weights = vec![0u8; columns * blocks * BYTES];
        for (i, block) in weights.chunks_exact_mut(BYTES).enumerate() {
            block[..2].copy_from_slice(&[0x3c00u16, 0x8822, 0, 0x8001, 0xb4a1][i % 5].to_le_bytes());
            for (j, v) in block[2..].iter_mut().enumerate() {
                *v = (i * 29 + j * 37) as u8;
            }
        }
        let panels = block_dot_pack::<BYTES>(&x);
        let mut reference = vec![0.0; rows * columns];
        project_reused_panels::<BYTES>(&weights, &x, columns, &mut reference);
        let mut out = vec![f32::NAN; rows * columns];
        let mut times = vec![Vec::new(); steps.len()];
        for iteration in 0..=runs {
            for offset in 0..steps.len() {
                let i = (offset + iteration) % steps.len();
                let start = std::time::Instant::now();
                project_strips::<BYTES>(&weights, &x, columns, &mut out, true, |w, dst| unsafe {
                    if steps[i] != 0 {
                        apply_blocked_strip::<BYTES>(w, &panels, dst, blocks, steps[i]);
                    } else {
                        let mut quad = vec![ColumnQuad::default(); blocks];
                        let pitch = w.len() / (blocks * BYTES) * 8;
                        for (col, group) in w.chunks_exact(4 * blocks * BYTES).enumerate() {
                            prepare_quad::<BYTES>(group, &mut quad);
                            for (panel, tile) in panels.chunks_exact(blocks).zip(dst.chunks_exact_mut(pitch)) {
                                apply_quad(&quad, panel, &mut tile[col * 32..(col + 1) * 32]);
                            }
                        }
                    }
                });
                times[i].push(start.elapsed().as_micros());
                assert!(out.iter().zip(&reference).all(|(a, b)| a.to_bits() == b.to_bits()));
            }
        }
        if runs > 0 {
            let medians: Vec<_> = times.into_iter().map(|mut t| {
                t.remove(0);
                t.sort_unstable();
                t[t.len()/2]
            }).collect();
            println!("strip qbytes={BYTES} rows={rows} width={width} cols={columns} K={steps:?} median_us={medians:?}");
        }
    }

    #[cfg(all(target_arch = "x86_64", feature = "ordered-block-dot"))]
    #[test]
    fn blocked_strips_exact_through_short_panels_and_k_remainders() {
        for (rows, blocks, columns) in [(17, 7, 4), (69, 80, 20), (21, 304, 32)] {
            compare_strips::<18>(rows, blocks, columns, &[0, 16, 24, 48, 96, 304], 0);
            compare_strips::<34>(rows, blocks, columns, &[0, 16, 24, 48, 96, 304], 0);
        }
    }

    #[cfg(all(target_arch = "x86_64", feature = "ordered-block-dot"))]
    #[test]
    #[ignore = "isolated CPU strip schedule timing; not a model benchmark"]
    fn compare_ordered_strips() {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(3).build().unwrap();
        pool.install(|| {
            for (rows, blocks) in [(593, 80), (593, 304), (2451, 80), (2451, 304)] {
                let steps = [0, 16, 24, 40, 64, blocks];
                compare_strips::<18>(rows, blocks, 192, &steps, 5);
                compare_strips::<34>(rows, blocks, 192, &steps, 5);
            }
        });
    }

    #[cfg(all(target_arch = "x86_64", feature = "block-dot-weight-strips"))]
    #[test]
    fn reused_weight_strips_preserve_full_panels_and_avx2_tails() {
        if !std::is_x86_feature_detected!("avx2")
            || !std::is_x86_feature_detected!("avxvnni")
            || !std::is_x86_feature_detected!("f16c")
        {
            return;
        }
        let width = 96;
        for (rows, columns) in [(8, 3), (15, 16), (16, 1), (17, 5), (21, 19), (33, 36), (169, 7)] {
            let x = BlockQ8Activations {
                values: (0..rows * width).map(|i| ((i * 7 % 255) as i16 - 127) as i8).collect(),
                scales: (0..rows * width / 32).map(|i| (i % 13 + 1) as f32 / 127.0).collect(),
                rows, width,
            };
            for bytes in [Q4_0_BLOCK_BYTES, Q8_0_BLOCK_BYTES] {
                let stride = width / BLOCK_VALUES * bytes;
                let mut w = vec![0u8; columns * stride];
                for (i, block) in w.chunks_exact_mut(bytes).enumerate() {
                    let scale = [0x3c00u16, 0x8822, 0, 0x8001, 0xb4a1][i % 5];
                    block[..2].copy_from_slice(&scale.to_le_bytes());
                    for (j, v) in block[2..].iter_mut().enumerate() {
                        *v = (i * 29 + j * 37) as u8;
                    }
                }
                let q4 = bytes == Q4_0_BLOCK_BYTES;
                let (actual, reference) = if q4 {
                    (project_batch_q4_activations_avx2(&w, &x, columns),
                     project_batch_q4_activations_reference(&w, &x, columns))
                } else {
                    (project_batch_q8_activations_avx2(&w, &x, columns),
                     project_batch_q8_activations_reference(&w, &x, columns))
                };
                let actual = actual.unwrap();
                let mut reference = reference.unwrap();
                let full = rows / 8 * 8;
                // Only the legacy mixed-order path computes the tail with AVX2.
                if !cfg!(feature = "ordered-block-dot") && full < rows {
                    for (col, weights) in w.chunks_exact(stride).enumerate() {
                        let mut tile = [0.0; 8];
                        let dst = &mut tile[..rows - full];
                        unsafe {
                            if q4 {
                                q4_q8_prompt_tile_avx2(weights, &x, full, dst);
                            } else {
                                q8_q8_prompt_tile_avx2(weights, &x, full, dst);
                            }
                        }
                        for (offset, &value) in dst.iter().enumerate() {
                            reference[(full + offset) * columns + col] = value;
                        }
                    }
                }
                assert_eq!(actual.len(), rows * columns);
                for (i, (a, b)) in actual.iter().zip(reference).enumerate() {
                    assert_eq!(a.to_bits(), b.to_bits(), "{rows}x{columns} bytes={bytes} output={i}");
                }
            }
        }
    }

    #[cfg(all(target_arch = "x86_64", feature = "integer-decode-quad",
              feature = "q4-vnni-decode", feature = "q8-offset-decode"))]
    #[test]
    fn quad_decode_matches_independent_sums_with_column_tails() {
        if !std::is_x86_feature_detected!("avx2") || !std::is_x86_feature_detected!("avxvnni")
            || !std::is_x86_feature_detected!("f16c") { return; }
        fn check<const BYTES: usize>(width: usize, columns: usize) {
            let stride = width / BLOCK_VALUES * BYTES;
            let mut w = vec![0; stride * columns];
            for (i, block) in w.chunks_exact_mut(BYTES).enumerate() {
                let half = [0x80a3u16, 0x0001, 0xb5d2, 0x3800, 0, 0x8000, 0x3999][i % 7];
                block[..2].copy_from_slice(&half.to_le_bytes());
                for (j, byte) in block[2..].iter_mut().enumerate() {
                    *byte = (i * 39 + j * 87) as u8;
                }
            }
            let x = BlockQ8Activations {
                values: (0..width).map(|i| (i * 107) as i8).collect(),
                scales: (0..width / BLOCK_VALUES).map(|i| (i % 19 + 1) as f32 / 133.0).collect(),
                rows: 1, width,
            };
            let mut actual = vec![f32::NAN; columns];
            let mut reference = vec![f32::NAN; columns];
            assert!(integer_decode::<BYTES>(&w, &x, &mut actual));
            unsafe {
                let offsets = integer_decode_offsets::<BYTES>(&x);
                integer_decode_avxvnni::<BYTES>(&w, stride, &x, &offsets, &mut reference);
            }
            for (i, (a, b)) in actual.iter().zip(reference).enumerate() {
                assert!(a.is_finite());
                assert_eq!(a.to_bits(), b.to_bits(), "width={width} bytes={BYTES} column={i}");
            }
        }
        for width in [32, 2560, 4096, 9728] {
            for columns in [1, 3, 4, 15, 16, 17, 35] {
                check::<Q4_0_BLOCK_BYTES>(width, columns);
                check::<Q8_0_BLOCK_BYTES>(width, columns);
            }
        }
    }

    #[cfg(all(target_arch = "x86_64", feature = "q4-vnni-decode"))]
    #[test]
    fn q4_decode_keeps_selected_order_at_model_widths() {
        if !std::is_x86_feature_detected!("avx2") { return; }
        for width in [2560, 9728] {
            let columns = 35;
            let row_bytes = width / BLOCK_VALUES * Q4_0_BLOCK_BYTES;
            let mut payload = vec![0; row_bytes * columns];
            for (i, block) in payload.chunks_exact_mut(Q4_0_BLOCK_BYTES).enumerate() {
                let scale = [0x3485u16, 0x8000, 0x8012, 0x0001, 0xb875, 0, 0x3c00][i % 7];
                block[..2].copy_from_slice(&scale.to_le_bytes());
                for (j, byte) in block[2..].iter_mut().enumerate() { *byte = (i * 17 + j * 31) as u8; }
            }
            let x = BlockQ8Activations {
                values: (0..width).map(|i| ((i * 37 % 255) as i16 - 127) as i8).collect(),
                scales: (0..width / BLOCK_VALUES).map(|i| (i % 11 + 1) as f32 / 127.0).collect(),
                rows: 1, width,
            };
            let actual = project_batch_q4_activations_avx2(&payload, &x, columns).unwrap();
            if cfg!(feature = "ordered-block-dot") && std::is_x86_feature_detected!("avxvnni")
                && std::is_x86_feature_detected!("f16c") {
                assert_eq!(actual, project_batch_q4_activations_reference(&payload, &x, columns).unwrap());
                continue;
            }
            for (w, y) in payload.chunks_exact(row_bytes).zip(actual) {
                let mut expected = [0.0];
                unsafe { q4_q8_prompt_tile_avx2(w, &x, 0, &mut expected); }
                assert_eq!(y.to_bits(), expected[0].to_bits());
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn prepared_q4_avx2_tracks_integer_contract_and_prompt_tails() {
        if !std::is_x86_feature_detected!("avx2") { return; }
        for width in [32, 96, 256] {
            let columns = 19;
            let mut payload = vec![0; columns * width / 32 * Q4_0_BLOCK_BYTES];
            for (i, block) in payload.chunks_exact_mut(Q4_0_BLOCK_BYTES).enumerate() {
                let scale = if i % 2 == 0 { 0x3400u16 } else { 0xb800u16 };
                block[..2].copy_from_slice(&scale.to_le_bytes());
                for (j, value) in block[2..].iter_mut().enumerate() { *value = (i * 17 + j * 31) as u8; }
            }
            for rows in [1, 2, 7, 8, 9, 17] {
                let prepared = BlockQ8Activations {
                    values: (0..rows * width).map(|i| match i % 4 {
                        0 => -127, 1 => 127, 2 => 0, _ => ((i % 255) as i16 - 127) as i8,
                    }).collect(),
                    scales: (0..rows * width / 32).map(|i| (i % 7 + 1) as f32 / 127.0).collect(),
                    rows, width,
                };
                let reference = project_batch_q4_activations_reference(&payload, &prepared, columns).unwrap();
                let actual = project_batch_q4_activations_avx2(&payload, &prepared, columns).unwrap();
                for (actual, &reference) in actual.iter().zip(&reference) {
                    assert!((actual - reference).abs() <= 1.0e-4 + reference.abs() * 2.0e-6,
                        "width={width},rows={rows}: {actual} != {reference}");
                }
                let row_bytes = width / 32 * Q4_0_BLOCK_BYTES;
                for row in 0..rows {
                    for column in 0..columns {
                        let mut original = [0.0];
                        unsafe { q4_q8_prompt_tile_avx2(&payload[column * row_bytes..(column + 1) * row_bytes],
                            &prepared, row, &mut original); }
                        let block_order = cfg!(feature = "block-dot-prefill")
                            && std::is_x86_feature_detected!("avxvnni")
                            && std::is_x86_feature_detected!("f16c")
                            && (cfg!(feature = "ordered-block-dot") || row < rows / 8 * 8);
                        let expected = if block_order { reference[row * columns + column] } else { original[0] };
                        assert_eq!(actual[row * columns + column].to_bits(), expected.to_bits());
                    }
                }
                assert!(project_batch_q4_activations_avx2(&payload[..payload.len()-1], &prepared, columns).is_err());
                assert!(project_batch_q4_activations_reference(&payload, &prepared, 0).is_err());
            }
        }
        // Exercise every nibble, including -8, and both activation extrema.
        for nibble in 0..16u8 {
            let mut payload = vec![nibble | (nibble << 4); Q4_0_BLOCK_BYTES];
            payload[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
            for activation in [-127i8, 127] {
                let prepared = BlockQ8Activations { values: vec![activation; 32], scales: vec![1.0], rows: 1, width: 32 };
                assert_eq!(project_batch_q4_activations_avx2(&payload, &prepared, 1).unwrap(),
                    vec![32.0 * f32::from(nibble as i8 - 8) * f32::from(activation)]);
            }
        }
    }

    fn check(quant_type: ClassicQuantType) {
        let block_bytes = quant_type.block_bytes();
        let block: Vec<u8> = (0..block_bytes).map(|index| index as u8).collect();
        let decoded = decode(quant_type, &block, BLOCK_VALUES).unwrap();
        let input: Vec<f32> = (0..BLOCK_VALUES).map(|index| index as f32 / 33.0).collect();
        let expected = decoded
            .iter()
            .zip(&input)
            .fold(0.0f32, |sum, (w, x)| sum + w * x);
        let actual = project_batch(quant_type, &block, &input, 1, BLOCK_VALUES, 1).unwrap();
        assert_eq!(actual[0].to_bits(), expected.to_bits());
    }

    #[test]
    fn each_projection_uses_its_decoder_order() {
        check(ClassicQuantType::Q4_0);
        check(ClassicQuantType::Q5_0);
        check(ClassicQuantType::Q8_0);
    }

    #[test]
    fn q4_nibbles_are_low_half_then_high_half() {
        let mut block = [0u8; Q4_0_BLOCK_BYTES];
        block[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        block[2..].fill(0xf0);
        let decoded = decode(ClassicQuantType::Q4_0, &block, BLOCK_VALUES).unwrap();
        assert_eq!(&decoded[..16], &[-8.0; 16]);
        assert_eq!(&decoded[16..], &[7.0; 16]);
    }

    #[test]
    fn malformed_contracts_fail_closed() {
        assert!(matches!(
            decode(ClassicQuantType::Q4_0, &[], 0),
            Err(ClassicQuantError::EmptyShape)
        ));
        assert!(matches!(
            project_batch(ClassicQuantType::Q8_0, &[0; 33], &[1.0; 32], 1, 32, 1),
            Err(ClassicQuantError::LengthMismatch {
                field: "payload",
                ..
            })
        ));
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn q8_avx2_candidate_tracks_scalar_reference() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let input_dim = 64;
        let output_dim = 17;
        let batch = 3;
        let mut payload = vec![0u8; output_dim * (input_dim / 32) * Q8_0_BLOCK_BYTES];
        for (block_index, block) in payload.chunks_exact_mut(Q8_0_BLOCK_BYTES).enumerate() {
            block[..2].copy_from_slice(&0x3800u16.to_le_bytes());
            for (index, value) in block[2..].iter_mut().enumerate() {
                *value = ((block_index * 13 + index * 7) % 255) as u8;
            }
        }
        let input = (0..batch * input_dim)
            .map(|index| ((index % 31) as f32 - 15.0) / 17.0)
            .collect::<Vec<_>>();
        let scalar = project_batch(
            ClassicQuantType::Q8_0,
            &payload,
            &input,
            batch,
            input_dim,
            output_dim,
        )
        .unwrap();
        let candidate =
            project_batch_q8_avx2(&payload, &input, batch, input_dim, output_dim).unwrap();
        let maximum_absolute_error = scalar
            .iter()
            .zip(&candidate)
            .map(|(expected, actual)| (expected - actual).abs())
            .fold(0.0f32, f32::max);
        assert!(maximum_absolute_error <= 5.0e-4, "{maximum_absolute_error}");
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn q8_avx2_fused_swiglu_matches_separate_projection_bits() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let batch = 3;
        let input_dim = 64;
        let output_dim = 32;
        let payload_len = output_dim * (input_dim / BLOCK_VALUES) * Q8_0_BLOCK_BYTES;
        let mut gate_payload = vec![0u8; payload_len];
        let mut up_payload = vec![0u8; payload_len];
        for (block_index, block) in gate_payload.chunks_exact_mut(Q8_0_BLOCK_BYTES).enumerate() {
            block[..2].copy_from_slice(&0x3000u16.to_le_bytes());
            for (lane, value) in block[2..].iter_mut().enumerate() {
                *value = ((block_index * 19 + lane * 7) % 251) as u8;
            }
        }
        for (block_index, block) in up_payload.chunks_exact_mut(Q8_0_BLOCK_BYTES).enumerate() {
            block[..2].copy_from_slice(&0x3400u16.to_le_bytes());
            for (lane, value) in block[2..].iter_mut().enumerate() {
                *value = ((block_index * 13 + lane * 11 + 5) % 251) as u8;
            }
        }
        let input = (0..batch * input_dim)
            .map(|index| (index as f32 - 71.0) / 37.0)
            .collect::<Vec<_>>();
        let gate =
            project_batch_q8_avx2(&gate_payload, &input, batch, input_dim, output_dim).unwrap();
        let up = project_batch_q8_avx2(&up_payload, &input, batch, input_dim, output_dim).unwrap();
        let expected = gate
            .iter()
            .zip(&up)
            .map(|(gate, up)| gate / (1.0 + (-gate).exp()) * up)
            .collect::<Vec<_>>();
        let fused = project_batch_q8_swiglu_avx2(
            &gate_payload,
            &up_payload,
            &input,
            batch,
            input_dim,
            output_dim,
        )
        .unwrap();

        assert_eq!(
            expected
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            fused
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn q8_avx2_fused_geglu_matches_separate_projection_bits() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let batch = 3;
        let input_dim = 64;
        let output_dim = 32;
        let payload_len = output_dim * (input_dim / BLOCK_VALUES) * Q8_0_BLOCK_BYTES;
        let make_payload = |seed: usize| {
            let mut payload = vec![0u8; payload_len];
            for (block_index, block) in payload.chunks_exact_mut(Q8_0_BLOCK_BYTES).enumerate() {
                block[..2].copy_from_slice(&0x3000u16.to_le_bytes());
                for (lane, value) in block[2..].iter_mut().enumerate() {
                    *value = ((block_index * 19 + lane * 11 + seed) % 251) as u8;
                }
            }
            payload
        };
        let gate_payload = make_payload(3);
        let up_payload = make_payload(17);
        let input = (0..batch * input_dim)
            .map(|index| (index as f32 - 71.0) / 37.0)
            .collect::<Vec<_>>();
        let gate =
            project_batch_q8_avx2(&gate_payload, &input, batch, input_dim, output_dim).unwrap();
        let up = project_batch_q8_avx2(&up_payload, &input, batch, input_dim, output_dim).unwrap();
        let expected = gate
            .iter()
            .zip(&up)
            .map(|(gate, up)| gelu_tanh(*gate) * *up)
            .collect::<Vec<_>>();
        let fused = project_batch_q8_geglu_avx2(
            &gate_payload,
            &up_payload,
            &input,
            batch,
            input_dim,
            output_dim,
        )
        .unwrap();

        assert_eq!(
            expected
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            fused
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn q8_avx2_pb1_interleaved_rows_match_established_avx2_bits() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let input_dim = 96;
        let output_dim = 19;
        let payload_len = output_dim * (input_dim / BLOCK_VALUES) * Q8_0_BLOCK_BYTES;
        let mut payload = vec![0u8; payload_len];
        for (block_index, block) in payload.chunks_exact_mut(Q8_0_BLOCK_BYTES).enumerate() {
            block[..2].copy_from_slice(&0x3400u16.to_le_bytes());
            for (lane, value) in block[2..].iter_mut().enumerate() {
                *value = ((block_index * 23 + lane * 17 + 9) % 251) as u8;
            }
        }
        let input = (0..input_dim)
            .map(|index| (index as f32 - 41.0) / 29.0)
            .collect::<Vec<_>>();
        let expected = project_batch_q8_avx2(&payload, &input, 1, input_dim, output_dim).unwrap();
        let actual =
            project_pb1_q8_interleaved_avx2(&payload, &input, input_dim, output_dim).unwrap();

        assert_eq!(
            expected
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            actual
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn q8_avx2_pb1_interleaved_swiglu_matches_established_fused_bits() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let input_dim = 96;
        let output_dim = 19;
        let payload_len = output_dim * (input_dim / BLOCK_VALUES) * Q8_0_BLOCK_BYTES;
        let make_payload = |seed: usize| {
            let mut payload = vec![0u8; payload_len];
            for (block_index, block) in payload.chunks_exact_mut(Q8_0_BLOCK_BYTES).enumerate() {
                block[..2].copy_from_slice(&0x3000u16.to_le_bytes());
                for (lane, value) in block[2..].iter_mut().enumerate() {
                    *value = ((block_index * 29 + lane * 13 + seed) % 251) as u8;
                }
            }
            payload
        };
        let gate_payload = make_payload(3);
        let up_payload = make_payload(17);
        let input = (0..input_dim)
            .map(|index| (index as f32 - 37.0) / 31.0)
            .collect::<Vec<_>>();
        let expected = project_batch_q8_swiglu_avx2(
            &gate_payload,
            &up_payload,
            &input,
            1,
            input_dim,
            output_dim,
        )
        .unwrap();
        let actual = project_pb1_q8_swiglu_interleaved_avx2(
            &gate_payload,
            &up_payload,
            &input,
            input_dim,
            output_dim,
        )
        .unwrap();

        assert_eq!(
            expected
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            actual
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn q8_avx2_pb1_interleaved_geglu_matches_established_fused_bits() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let input_dim = 96;
        let output_dim = 19;
        let payload_len = output_dim * (input_dim / BLOCK_VALUES) * Q8_0_BLOCK_BYTES;
        let make_payload = |seed: usize| {
            let mut payload = vec![0u8; payload_len];
            for (block_index, block) in payload.chunks_exact_mut(Q8_0_BLOCK_BYTES).enumerate() {
                block[..2].copy_from_slice(&0x3000u16.to_le_bytes());
                for (lane, value) in block[2..].iter_mut().enumerate() {
                    *value = ((block_index * 29 + lane * 13 + seed) % 251) as u8;
                }
            }
            payload
        };
        let gate_payload = make_payload(3);
        let up_payload = make_payload(17);
        let input = (0..input_dim)
            .map(|index| (index as f32 - 37.0) / 31.0)
            .collect::<Vec<_>>();
        let expected = project_batch_q8_geglu_avx2(
            &gate_payload,
            &up_payload,
            &input,
            1,
            input_dim,
            output_dim,
        )
        .unwrap();
        let actual = project_pb1_q8_geglu_interleaved_avx2(
            &gate_payload,
            &up_payload,
            &input,
            input_dim,
            output_dim,
        )
        .unwrap();

        assert_eq!(
            expected
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            actual
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn q8_avx2_disjoint_three_matches_separate_projection_bits() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let input_dim = 64;
        let output_dims = [17usize, 9, 11];
        let make_payload = |output_dim: usize, seed: usize| {
            let payload_len = output_dim * (input_dim / BLOCK_VALUES) * Q8_0_BLOCK_BYTES;
            let mut payload = vec![0u8; payload_len];
            for (block_index, block) in payload.chunks_exact_mut(Q8_0_BLOCK_BYTES).enumerate() {
                block[..2].copy_from_slice(&0x3400u16.to_le_bytes());
                for (lane, value) in block[2..].iter_mut().enumerate() {
                    *value = ((block_index * 17 + lane * 7 + seed) % 251) as u8;
                }
            }
            payload
        };
        let first_payload = make_payload(output_dims[0], 3);
        let second_payload = make_payload(output_dims[1], 5);
        let third_payload = make_payload(output_dims[2], 11);
        let input = (0..input_dim)
            .map(|index| (index as f32 - 23.0) / 19.0)
            .collect::<Vec<_>>();
        let expected = (
            project_batch_q8_avx2(&first_payload, &input, 1, input_dim, output_dims[0]).unwrap(),
            project_batch_q8_avx2(&second_payload, &input, 1, input_dim, output_dims[1]).unwrap(),
            project_batch_q8_avx2(&third_payload, &input, 1, input_dim, output_dims[2]).unwrap(),
        );
        let actual = project_pb1_q8_disjoint_three_avx2(
            &first_payload,
            output_dims[0],
            &second_payload,
            output_dims[1],
            &third_payload,
            output_dims[2],
            &input,
            input_dim,
        )
        .unwrap();

        let bits = |values: &[f32]| {
            values
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        };
        assert_eq!(bits(&expected.0), bits(&actual.0));
        assert_eq!(bits(&expected.1), bits(&actual.1));
        assert_eq!(bits(&expected.2), bits(&actual.2));
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn q4_avx2_candidate_tracks_scalar_reference() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let input_dim = 64;
        let output_dim = 17;
        let batch = 3;
        let mut payload = vec![0u8; output_dim * (input_dim / 32) * Q4_0_BLOCK_BYTES];
        for (block_index, block) in payload.chunks_exact_mut(Q4_0_BLOCK_BYTES).enumerate() {
            block[..2].copy_from_slice(&0x3800u16.to_le_bytes());
            for (index, value) in block[2..].iter_mut().enumerate() {
                let low = ((block_index * 13 + index * 7) % 16) as u8;
                let high = ((block_index * 5 + index * 11 + 3) % 16) as u8;
                *value = low | (high << 4);
            }
        }
        let input = (0..batch * input_dim)
            .map(|index| ((index % 31) as f32 - 15.0) / 17.0)
            .collect::<Vec<_>>();
        let scalar = project_batch(
            ClassicQuantType::Q4_0,
            &payload,
            &input,
            batch,
            input_dim,
            output_dim,
        )
        .unwrap();
        let candidate =
            project_batch_q4_avx2(&payload, &input, batch, input_dim, output_dim).unwrap();
        let maximum_absolute_error = scalar
            .iter()
            .zip(&candidate)
            .map(|(expected, actual)| (expected - actual).abs())
            .fold(0.0f32, f32::max);
        assert!(maximum_absolute_error <= 5.0e-4, "{maximum_absolute_error}");
    }

    #[test]
    fn q8_activation_quantization_is_bounded_and_rejects_nonfinite_values() {
        let mut input = vec![0.0f32; 64];
        input[0] = -1.0;
        input[1] = 1.0;
        input[32] = 0.5;
        let prepared = quantize_activations_q8(&input, 1, 64).unwrap();
        assert_eq!(prepared.rows(), 1);
        assert_eq!(prepared.width(), 64);
        assert_eq!(prepared.values()[0], -127);
        assert_eq!(prepared.values()[1], 127);
        assert_eq!(prepared.values()[32], 127);
        assert_eq!(prepared.scales(), &[1.0 / 127.0, 0.5 / 127.0]);

        input[17] = f32::NAN;
        assert!(matches!(
            quantize_activations_q8(&input, 1, 64),
            Err(ClassicQuantError::NonFiniteInput(17))
        ));
    }

    #[cfg(all(target_arch = "x86_64", feature = "q8-panel-reuse"))]
    #[test]
    fn packed_activations_match_scalar_near_ties_and_extremes() {
        if !std::is_x86_feature_detected!("avx2") { return; }
        let mut input = vec![0.0f32; 32];
        for step in 0..127 {
            let b = (step as f32 + 0.5).to_bits();
            let mut block = [127.0; 32];
            for (i, value) in block[..30].iter_mut().enumerate() {
                let edge = f32::from_bits(b - 1 + (i as u32 % 3));
                *value = if i % 2 == 0 { edge } else { -edge };
            }
            input.extend(block);
        }
        for power in 0..255 {
            let max = f32::from_bits((power << 23) | 0x7fffff);
            for i in -16..16 {
                input.push(max * (i as f32 / 16.0));
            }
        }
        input.extend([f32::from_bits(1); 32]);
        let q = quantize_activations_q8(&input, 1, input.len()).unwrap();
        for (i, block) in input.chunks_exact(32).enumerate() {
            let max = block.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let scale = max / 127.0;
            assert_eq!(q.scales()[i].to_bits(), scale.to_bits());
            for (lane, v) in block.iter().enumerate() {
                let expected = if max == 0.0 { 0 } else { (v * scale.recip()).round().clamp(-127.0, 127.0) as i8 };
                assert_eq!(q.values()[32 * i + lane], expected, "block={i} lane={lane}");
            }
        }
    }

    #[cfg(feature = "q8-panel-reuse")]
    #[test]
    fn prompt_activation_chunks_preserve_scales_and_first_invalid_lane() {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(3).build().unwrap();
        let mut input = (0..(257 * 96)).map(|i| ((i * 65 % 371) as f32 - 185.0) / 13.25)
            .collect::<Vec<_>>();
        input[4096..4128].fill(0.0);
        let serial = quantize_activations_q8(&input, 1, input.len()).unwrap();
        let parallel = pool.install(|| quantize_activations_q8(&input, 257, 96)).unwrap();
        assert_eq!(serial.values(), parallel.values());
        assert!(serial.scales().iter().zip(parallel.scales()).all(|(x,y)| x.to_bits() == y.to_bits()));
        input[8321] = f32::NAN;
        input[4379] = f32::INFINITY;
        assert!(matches!(pool.install(|| quantize_activations_q8(&input, 257, 96)),
            Err(ClassicQuantError::NonFiniteInput(4379))));
    }

    #[cfg(all(target_arch = "x86_64", feature = "avxvnni-canary"))]
    #[test]
    fn q8_activation_avxvnni_matches_integer_reference_exactly() {
        if !std::is_x86_feature_detected!("avxvnni") {
            return;
        }
        let input_dim = 64;
        let output_dim = 17;
        let rows = 3;
        let mut payload = vec![0u8; output_dim * (input_dim / 32) * Q8_0_BLOCK_BYTES];
        for (block_index, block) in payload.chunks_exact_mut(Q8_0_BLOCK_BYTES).enumerate() {
            block[..2].copy_from_slice(&0x2800u16.to_le_bytes());
            for (index, value) in block[2..].iter_mut().enumerate() {
                *value = (((block_index * 13 + index * 7) % 63) as i16 - 31) as i8 as u8;
            }
        }
        let input = (0..rows * input_dim)
            .map(|index| ((index * 17 % 101) as f32 - 50.0) / 29.0)
            .collect::<Vec<_>>();
        let activations = quantize_activations_q8(&input, rows, input_dim).unwrap();
        let reference =
            project_batch_q8_activations_reference(&payload, &activations, output_dim).unwrap();
        let candidate =
            project_batch_q8_activations_avxvnni(&payload, &activations, output_dim).unwrap();
        assert_eq!(
            candidate
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            reference
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
    }

    #[cfg(all(target_arch = "x86_64", feature = "avxvnni-canary"))]
    #[test]
    fn q8_activation_avxvnni_preserves_full_signed_weight_range() {
        if !std::is_x86_feature_detected!("avxvnni") {
            return;
        }
        let input_dim = 256;
        let output_dim = 9;
        let mut payload = vec![0u8; output_dim * (input_dim / BLOCK_VALUES) * Q8_0_BLOCK_BYTES];
        for (block_index, block) in payload.chunks_exact_mut(Q8_0_BLOCK_BYTES).enumerate() {
            block[..2].copy_from_slice(&0x2800u16.to_le_bytes());
            for (index, value) in block[2..].iter_mut().enumerate() {
                *value = (block_index * BLOCK_VALUES + index) as u8;
            }
        }
        for rows in [1, 3, 8] {
            let input = (0..rows * input_dim)
                .map(|index| match index % 5 {
                    0 => -127.0,
                    1 => 127.0,
                    2 => 0.0,
                    _ => ((index * 37 % 255) as f32) - 127.0,
                })
                .collect::<Vec<_>>();
            let activations = quantize_activations_q8(&input, rows, input_dim).unwrap();
            let reference = project_batch_q8_activations_reference(&payload, &activations, output_dim)
                .unwrap().into_iter().map(f32::to_bits).collect::<Vec<_>>();
            let single = project_batch_q8_activations_avxvnni(&payload, &activations, output_dim)
                .unwrap().into_iter().map(f32::to_bits).collect::<Vec<_>>();
            let multi = project_batch_q8_activations_avxvnni_multirow(&payload, &activations, output_dim)
                .unwrap().into_iter().map(f32::to_bits).collect::<Vec<_>>();
            assert_eq!(single, reference, "single rows={rows}");
            assert_eq!(multi, reference, "multi rows={rows}");
        }
    }

    #[cfg(all(target_arch = "x86_64", feature = "avxvnni-canary"))]
    #[test]
    fn q8_activation_multirow_avxvnni_matches_existing_candidate_exactly() {
        if !std::is_x86_feature_detected!("avxvnni") {
            return;
        }
        let input_dim = 96;
        let output_dim = 19;
        for rows in [1, 3, 8, 11, 17] {
            let mut payload = vec![0u8; output_dim * (input_dim / 32) * Q8_0_BLOCK_BYTES];
            for (block_index, block) in payload.chunks_exact_mut(Q8_0_BLOCK_BYTES).enumerate() {
                block[..2].copy_from_slice(&0x2800u16.to_le_bytes());
                for (index, value) in block[2..].iter_mut().enumerate() {
                    *value = (((block_index * 11 + index * 17) % 127) as i16 - 63) as i8 as u8;
                }
            }
            let input = (0..rows * input_dim)
                .map(|index| ((index * 19 % 211) as f32 - 105.0) / 37.0)
                .collect::<Vec<_>>();
            let activations = quantize_activations_q8(&input, rows, input_dim).unwrap();
            let expected =
                project_batch_q8_activations_avxvnni(&payload, &activations, output_dim).unwrap();
            let actual =
                project_batch_q8_activations_avxvnni_multirow(&payload, &activations, output_dim)
                    .unwrap();
            assert_eq!(
                actual
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                expected
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                "rows={rows}"
            );
        }
    }
}
