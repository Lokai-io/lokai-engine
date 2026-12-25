//! Exact packed Q3_K/Q5_K decoding and direct F32 projection primitives.

use std::error::Error;
use std::fmt;

pub const BLOCK_VALUES: usize = 256;
pub const Q3_K_BLOCK_BYTES: usize = 110;
pub const Q5_K_BLOCK_BYTES: usize = 176;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KQuantError {
    EmptyShape,
    InputNotBlockAligned(usize),
    LengthMismatch {
        field: &'static str,
        actual: usize,
        expected: usize,
    },
    Overflow(&'static str),
}

impl fmt::Display for KQuantError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyShape => write!(formatter, "K-quant shape must be nonzero"),
            Self::InputNotBlockAligned(values) => write!(
                formatter,
                "K-quant input {values} is not aligned to {BLOCK_VALUES}"
            ),
            Self::LengthMismatch {
                field,
                actual,
                expected,
            } => write!(
                formatter,
                "K-quant {field} has {actual}; expected {expected}"
            ),
            Self::Overflow(stage) => write!(formatter, "K-quant overflow during {stage}"),
        }
    }
}

impl Error for KQuantError {}

fn product(left: usize, right: usize, stage: &'static str) -> Result<usize, KQuantError> {
    left.checked_mul(right).ok_or(KQuantError::Overflow(stage))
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

fn decode_q3_block(block: &[u8], output: &mut [f32; BLOCK_VALUES]) {
    let hmask = &block[..32];
    let quants = &block[32..96];
    let raw_scales = &block[96..108];
    let d = f16_to_f32(u16::from_le_bytes([block[108], block[109]]));

    let mut packed_scales = [0u8; 16];
    packed_scales[..12].copy_from_slice(raw_scales);
    let mut words = [0u32; 4];
    for (index, word) in words.iter_mut().enumerate() {
        let offset = index * 4;
        *word = u32::from_le_bytes([
            packed_scales[offset],
            packed_scales[offset + 1],
            packed_scales[offset + 2],
            packed_scales[offset + 3],
        ]);
    }
    let mixed = words[2];
    const MASK_2: u32 = 0x0303_0303;
    const MASK_4: u32 = 0x0f0f_0f0f;
    words[2] = ((words[0] >> 4) & MASK_4) | (((mixed >> 4) & MASK_2) << 4);
    words[3] = ((words[1] >> 4) & MASK_4) | (((mixed >> 6) & MASK_2) << 4);
    words[0] = (words[0] & MASK_4) | (((mixed >> 0) & MASK_2) << 4);
    words[1] = (words[1] & MASK_4) | (((mixed >> 2) & MASK_2) << 4);
    let mut scales = [0i8; 16];
    for (word_index, word) in words.iter().enumerate() {
        for (byte_index, value) in word.to_le_bytes().iter().enumerate() {
            scales[word_index * 4 + byte_index] = *value as i8;
        }
    }

    let mut high_mask = 1u8;
    let mut scale_index = 0usize;
    let mut quant_offset = 0usize;
    let mut output_offset = 0usize;
    for _ in 0..2 {
        let mut shift = 0u8;
        for _ in 0..4 {
            let scale = d * (i32::from(scales[scale_index]) - 32) as f32;
            scale_index += 1;
            for lane in 0..16 {
                let low = (quants[quant_offset + lane] >> shift) & 3;
                let high = if hmask[lane] & high_mask != 0 { 0 } else { 4 };
                output[output_offset] = scale * (i32::from(low) - high) as f32;
                output_offset += 1;
            }
            let scale = d * (i32::from(scales[scale_index]) - 32) as f32;
            scale_index += 1;
            for lane in 0..16 {
                let low = (quants[quant_offset + lane + 16] >> shift) & 3;
                let high = if hmask[lane + 16] & high_mask != 0 {
                    0
                } else {
                    4
                };
                output[output_offset] = scale * (i32::from(low) - high) as f32;
                output_offset += 1;
            }
            shift += 2;
            high_mask <<= 1;
        }
        quant_offset += 32;
    }
}

fn decode_q5_block(block: &[u8], output: &mut [f32; BLOCK_VALUES]) {
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let dmin = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
    let scales = &block[4..16];
    let high_bits = &block[16..48];
    let quants = &block[48..];
    let mut scale_values = [0.0f32; 8];
    let mut minimum_values = [0.0f32; 8];
    for index in 0..4 {
        scale_values[index] = d * f32::from(scales[index] & 0x3f);
        minimum_values[index] = dmin * f32::from(scales[4 + index] & 0x3f);
        let scale_high = (scales[index] >> 6) & 3;
        let minimum_high = (scales[4 + index] >> 6) & 3;
        scale_values[4 + index] = d * f32::from((scales[8 + index] & 0x0f) | (scale_high << 4));
        minimum_values[4 + index] =
            dmin * f32::from((scales[8 + index] >> 4) | (minimum_high << 4));
    }
    for group in 0..8 {
        let quant_offset = (group / 2) * 32;
        for lane in 0..32 {
            let packed = quants[quant_offset + lane];
            let low = if group & 1 == 0 {
                packed & 0x0f
            } else {
                packed >> 4
            };
            let high = (high_bits[lane] >> group) & 1;
            let quant = low | (high << 4);
            output[group * 32 + lane] =
                f32::from(quant) * scale_values[group] - minimum_values[group];
        }
    }
}

type Decoder = fn(&[u8], &mut [f32; BLOCK_VALUES]);

fn decode(
    payload: &[u8],
    value_count: usize,
    block_bytes: usize,
    decoder: Decoder,
) -> Result<Vec<f32>, KQuantError> {
    if value_count == 0 {
        return Err(KQuantError::EmptyShape);
    }
    if value_count % BLOCK_VALUES != 0 {
        return Err(KQuantError::InputNotBlockAligned(value_count));
    }
    let expected = product(value_count / BLOCK_VALUES, block_bytes, "payload length")?;
    if payload.len() != expected {
        return Err(KQuantError::LengthMismatch {
            field: "payload",
            actual: payload.len(),
            expected,
        });
    }
    let mut output = vec![0.0f32; value_count];
    let mut block_output = [0.0f32; BLOCK_VALUES];
    for (block_index, block) in payload.chunks_exact(block_bytes).enumerate() {
        decoder(block, &mut block_output);
        output[block_index * BLOCK_VALUES..(block_index + 1) * BLOCK_VALUES]
            .copy_from_slice(&block_output);
    }
    Ok(output)
}

pub fn decode_q3_k(payload: &[u8], value_count: usize) -> Result<Vec<f32>, KQuantError> {
    decode(payload, value_count, Q3_K_BLOCK_BYTES, decode_q3_block)
}

pub fn decode_q5_k(payload: &[u8], value_count: usize) -> Result<Vec<f32>, KQuantError> {
    decode(payload, value_count, Q5_K_BLOCK_BYTES, decode_q5_block)
}

fn project(
    payload: &[u8],
    input: &[f32],
    batch: usize,
    input_dim: usize,
    output_dim: usize,
    block_bytes: usize,
    decoder: Decoder,
) -> Result<Vec<f32>, KQuantError> {
    if batch == 0 || input_dim == 0 || output_dim == 0 {
        return Err(KQuantError::EmptyShape);
    }
    if input_dim % BLOCK_VALUES != 0 {
        return Err(KQuantError::InputNotBlockAligned(input_dim));
    }
    let expected_input = product(batch, input_dim, "input length")?;
    if input.len() != expected_input {
        return Err(KQuantError::LengthMismatch {
            field: "input",
            actual: input.len(),
            expected: expected_input,
        });
    }
    let bytes_per_row = product(input_dim / BLOCK_VALUES, block_bytes, "row bytes")?;
    let expected_payload = product(output_dim, bytes_per_row, "matrix bytes")?;
    if payload.len() != expected_payload {
        return Err(KQuantError::LengthMismatch {
            field: "payload",
            actual: payload.len(),
            expected: expected_payload,
        });
    }
    let mut output = vec![0.0f32; product(batch, output_dim, "output length")?];
    let mut decoded = [0.0f32; BLOCK_VALUES];
    for batch_index in 0..batch {
        let input_row = &input[batch_index * input_dim..(batch_index + 1) * input_dim];
        for row in 0..output_dim {
            let weight_row = &payload[row * bytes_per_row..(row + 1) * bytes_per_row];
            let mut sum = 0.0f32;
            for (block_index, block) in weight_row.chunks_exact(block_bytes).enumerate() {
                decoder(block, &mut decoded);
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

pub fn project_q3_k_batch(
    payload: &[u8],
    input: &[f32],
    batch: usize,
    input_dim: usize,
    output_dim: usize,
) -> Result<Vec<f32>, KQuantError> {
    project(
        payload,
        input,
        batch,
        input_dim,
        output_dim,
        Q3_K_BLOCK_BYTES,
        decode_q3_block,
    )
}

pub fn project_q5_k_batch(
    payload: &[u8],
    input: &[f32],
    batch: usize,
    input_dim: usize,
    output_dim: usize,
) -> Result<Vec<f32>, KQuantError> {
    project(
        payload,
        input,
        batch,
        input_dim,
        output_dim,
        Q5_K_BLOCK_BYTES,
        decode_q5_block,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check_projection(
        block: &[u8],
        decoder: fn(&[u8], usize) -> Result<Vec<f32>, KQuantError>,
        project: fn(&[u8], &[f32], usize, usize, usize) -> Result<Vec<f32>, KQuantError>,
    ) {
        let decoded = decoder(block, BLOCK_VALUES).unwrap();
        let input: Vec<f32> = (0..BLOCK_VALUES)
            .map(|index| index as f32 / 257.0)
            .collect();
        let expected = decoded
            .iter()
            .zip(&input)
            .fold(0.0f32, |sum, (weight, value)| sum + weight * value);
        let actual = project(block, &input, 1, BLOCK_VALUES, 1).unwrap();
        assert_eq!(actual[0].to_bits(), expected.to_bits());
    }

    #[test]
    fn q3_decode_and_projection_share_order() {
        let block: Vec<u8> = (0..Q3_K_BLOCK_BYTES).map(|index| index as u8).collect();
        check_projection(&block, decode_q3_k, project_q3_k_batch);
    }

    #[test]
    fn q5_decode_and_projection_share_order() {
        let block: Vec<u8> = (0..Q5_K_BLOCK_BYTES)
            .map(|index| (index * 3) as u8)
            .collect();
        check_projection(&block, decode_q5_k, project_q5_k_batch);
    }

    #[test]
    fn malformed_contracts_fail_closed() {
        assert!(matches!(decode_q3_k(&[], 0), Err(KQuantError::EmptyShape)));
        assert!(matches!(
            decode_q5_k(&[0; Q5_K_BLOCK_BYTES], 255),
            Err(KQuantError::InputNotBlockAligned(255))
        ));
        assert!(matches!(
            project_q3_k_batch(
                &[0; Q3_K_BLOCK_BYTES],
                &[0.0; BLOCK_VALUES],
                1,
                BLOCK_VALUES,
                2
            ),
            Err(KQuantError::LengthMismatch { .. })
        ));
    }
}
