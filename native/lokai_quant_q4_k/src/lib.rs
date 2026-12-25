//! Exact packed Q4_K decoding and direct F32 projection primitives.

use std::error::Error;
use std::fmt;

pub const BLOCK_VALUES: usize = 256;
pub const BLOCK_BYTES: usize = 144;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Q4KError {
    EmptyShape,
    InputNotBlockAligned(usize),
    LengthMismatch {
        field: &'static str,
        actual: usize,
        expected: usize,
    },
    Overflow(&'static str),
}

impl fmt::Display for Q4KError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyShape => write!(formatter, "Q4_K shape must be nonzero"),
            Self::InputNotBlockAligned(values) => write!(
                formatter,
                "Q4_K input {values} is not aligned to {BLOCK_VALUES}"
            ),
            Self::LengthMismatch {
                field,
                actual,
                expected,
            } => write!(formatter, "Q4_K {field} has {actual}; expected {expected}"),
            Self::Overflow(stage) => write!(formatter, "Q4_K overflow during {stage}"),
        }
    }
}

impl Error for Q4KError {}

fn product(left: usize, right: usize, stage: &'static str) -> Result<usize, Q4KError> {
    left.checked_mul(right).ok_or(Q4KError::Overflow(stage))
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

fn decode_block(block: &[u8], output: &mut [f32; BLOCK_VALUES]) {
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let dmin = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
    let scales = &block[4..16];
    let quants = &block[16..];
    let mut scale_codes = [0u8; 8];
    let mut minimum_codes = [0u8; 8];
    for index in 0..4 {
        let scale = scales[index];
        let minimum = scales[4 + index];
        let mixed = scales[8 + index];
        scale_codes[index] = scale & 0x3f;
        scale_codes[4 + index] = (mixed & 0x0f) | ((scale >> 2) & 0x30);
        minimum_codes[index] = minimum & 0x3f;
        minimum_codes[4 + index] = (mixed >> 4) | ((minimum >> 2) & 0x30);
    }
    for group in 0..8 {
        let scale = d * f32::from(scale_codes[group]);
        let minimum = dmin * f32::from(minimum_codes[group]);
        let quant_base = (group / 2) * 32;
        for lane in 0..32 {
            let packed = quants[quant_base + lane];
            let quant = if group & 1 == 0 {
                packed & 0x0f
            } else {
                packed >> 4
            };
            output[group * 32 + lane] = scale * f32::from(quant) - minimum;
        }
    }
}

pub fn decode_q4_k(payload: &[u8], value_count: usize) -> Result<Vec<f32>, Q4KError> {
    if value_count == 0 {
        return Err(Q4KError::EmptyShape);
    }
    if value_count % BLOCK_VALUES != 0 {
        return Err(Q4KError::InputNotBlockAligned(value_count));
    }
    let expected = product(value_count / BLOCK_VALUES, BLOCK_BYTES, "payload length")?;
    if payload.len() != expected {
        return Err(Q4KError::LengthMismatch {
            field: "payload",
            actual: payload.len(),
            expected,
        });
    }
    let mut output = vec![0.0f32; value_count];
    let mut block_output = [0.0f32; BLOCK_VALUES];
    for (block_index, block) in payload.chunks_exact(BLOCK_BYTES).enumerate() {
        decode_block(block, &mut block_output);
        output[block_index * BLOCK_VALUES..(block_index + 1) * BLOCK_VALUES]
            .copy_from_slice(&block_output);
    }
    Ok(output)
}

pub fn project_q4_k_batch(
    payload: &[u8],
    input: &[f32],
    batch: usize,
    input_dim: usize,
    output_dim: usize,
) -> Result<Vec<f32>, Q4KError> {
    if batch == 0 || input_dim == 0 || output_dim == 0 {
        return Err(Q4KError::EmptyShape);
    }
    if input_dim % BLOCK_VALUES != 0 {
        return Err(Q4KError::InputNotBlockAligned(input_dim));
    }
    let expected_input = product(batch, input_dim, "input length")?;
    if input.len() != expected_input {
        return Err(Q4KError::LengthMismatch {
            field: "input",
            actual: input.len(),
            expected: expected_input,
        });
    }
    let bytes_per_row = product(input_dim / BLOCK_VALUES, BLOCK_BYTES, "row bytes")?;
    let expected_payload = product(output_dim, bytes_per_row, "matrix bytes")?;
    if payload.len() != expected_payload {
        return Err(Q4KError::LengthMismatch {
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
            for (block_index, block) in weight_row.chunks_exact(BLOCK_BYTES).enumerate() {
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

#[cfg(test)]
mod tests {
    use super::*;

    fn block() -> [u8; BLOCK_BYTES] {
        let mut value = [0u8; BLOCK_BYTES];
        value[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        value[2..4].copy_from_slice(&0x3800u16.to_le_bytes());
        for (index, scale) in value[4..16].iter_mut().enumerate() {
            *scale = (index as u8).wrapping_mul(17).wrapping_add(3);
        }
        for (index, quant) in value[16..].iter_mut().enumerate() {
            *quant = ((index % 16) as u8) | (((15 - index % 16) as u8) << 4);
        }
        value
    }

    #[test]
    fn decode_and_projection_share_exact_order() {
        let payload = block();
        let decoded = decode_q4_k(&payload, BLOCK_VALUES).unwrap();
        let input: Vec<f32> = (0..BLOCK_VALUES)
            .map(|index| index as f32 / 257.0)
            .collect();
        let expected = decoded
            .iter()
            .zip(&input)
            .fold(0.0f32, |sum, (weight, value)| sum + weight * value);
        let actual = project_q4_k_batch(&payload, &input, 1, BLOCK_VALUES, 1).unwrap();
        assert_eq!(actual[0].to_bits(), expected.to_bits());
    }

    #[test]
    fn malformed_contracts_fail_closed() {
        assert!(matches!(decode_q4_k(&[], 0), Err(Q4KError::EmptyShape)));
        assert!(matches!(
            decode_q4_k(&[0; BLOCK_BYTES], BLOCK_VALUES - 1),
            Err(Q4KError::InputNotBlockAligned(_))
        ));
        assert!(matches!(
            project_q4_k_batch(&[0; BLOCK_BYTES], &[0.0; BLOCK_VALUES], 1, BLOCK_VALUES, 2),
            Err(Q4KError::LengthMismatch { .. })
        ));
    }
}
