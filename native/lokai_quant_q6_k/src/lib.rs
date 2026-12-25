//! Exact packed Q6_K decoding and direct F32 projection primitives.

use std::error::Error;
use std::fmt;

pub const BLOCK_VALUES: usize = 256;
pub const BLOCK_BYTES: usize = 210;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Q6KError {
    EmptyShape,
    InputNotBlockAligned(usize),
    LengthMismatch {
        field: &'static str,
        actual: usize,
        expected: usize,
    },
    Overflow(&'static str),
}

impl fmt::Display for Q6KError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyShape => write!(formatter, "Q6_K shape must be nonzero"),
            Self::InputNotBlockAligned(values) => {
                write!(
                    formatter,
                    "Q6_K input {values} is not aligned to {BLOCK_VALUES}"
                )
            }
            Self::LengthMismatch {
                field,
                actual,
                expected,
            } => write!(formatter, "Q6_K {field} has {actual}; expected {expected}"),
            Self::Overflow(stage) => write!(formatter, "Q6_K overflow during {stage}"),
        }
    }
}

impl Error for Q6KError {}

fn product(left: usize, right: usize, stage: &'static str) -> Result<usize, Q6KError> {
    left.checked_mul(right).ok_or(Q6KError::Overflow(stage))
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
    let low = &block[..128];
    let high = &block[128..192];
    let scales = &block[192..208];
    let scale = f16_to_f32(u16::from_le_bytes([block[208], block[209]]));
    let mut low_values = [[0u8; 32]; 8];
    for chunk in 0..2 {
        let chunk_base = chunk * 64;
        for shift_index in 0..2 {
            let shift = shift_index * 4;
            for index in 0..64 {
                let group = chunk * 4 + shift_index * 2 + index / 32;
                low_values[group][index % 32] = (low[chunk_base + index] >> shift) & 0x0f;
            }
        }
    }
    let mut high_values = [[0u8; 32]; 8];
    for chunk in 0..2 {
        let chunk_base = chunk * 32;
        for shift_index in 0..4 {
            let shift = shift_index * 2;
            for index in 0..32 {
                high_values[chunk * 4 + shift_index][index] =
                    (high[chunk_base + index] >> shift) & 0x03;
            }
        }
    }
    for group in 0..8 {
        for index in 0..32 {
            let quant = i32::from(low_values[group][index] | (high_values[group][index] << 4)) - 32;
            let local_scale = f32::from(scales[group * 2 + index / 16] as i8) * scale;
            output[group * 32 + index] = quant as f32 * local_scale;
        }
    }
}

pub fn decode_q6_k(payload: &[u8], value_count: usize) -> Result<Vec<f32>, Q6KError> {
    if value_count == 0 {
        return Err(Q6KError::EmptyShape);
    }
    if value_count % BLOCK_VALUES != 0 {
        return Err(Q6KError::InputNotBlockAligned(value_count));
    }
    let expected = product(value_count / BLOCK_VALUES, BLOCK_BYTES, "payload length")?;
    if payload.len() != expected {
        return Err(Q6KError::LengthMismatch {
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

pub fn project_q6_k_batch(
    payload: &[u8],
    input: &[f32],
    batch: usize,
    input_dim: usize,
    output_dim: usize,
) -> Result<Vec<f32>, Q6KError> {
    if batch == 0 || input_dim == 0 || output_dim == 0 {
        return Err(Q6KError::EmptyShape);
    }
    if input_dim % BLOCK_VALUES != 0 {
        return Err(Q6KError::InputNotBlockAligned(input_dim));
    }
    let expected_input = product(batch, input_dim, "input length")?;
    if input.len() != expected_input {
        return Err(Q6KError::LengthMismatch {
            field: "input",
            actual: input.len(),
            expected: expected_input,
        });
    }
    let row_bytes = product(input_dim / BLOCK_VALUES, BLOCK_BYTES, "row bytes")?;
    let expected_payload = product(output_dim, row_bytes, "matrix bytes")?;
    if payload.len() != expected_payload {
        return Err(Q6KError::LengthMismatch {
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
            let weight_row = &payload[row * row_bytes..(row + 1) * row_bytes];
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

    #[test]
    fn projection_uses_decoder_order() {
        let block: Vec<u8> = (0..BLOCK_BYTES).map(|index| index as u8).collect();
        let decoded = decode_q6_k(&block, BLOCK_VALUES).unwrap();
        let input: Vec<f32> = (0..BLOCK_VALUES)
            .map(|index| index as f32 / 257.0)
            .collect();
        let expected = decoded
            .iter()
            .zip(&input)
            .fold(0.0f32, |sum, (w, x)| sum + w * x);
        let actual = project_q6_k_batch(&block, &input, 1, BLOCK_VALUES, 1).unwrap();
        assert_eq!(actual[0].to_bits(), expected.to_bits());
    }

    #[test]
    fn malformed_contracts_fail_closed() {
        assert!(matches!(decode_q6_k(&[], 0), Err(Q6KError::EmptyShape)));
        assert!(matches!(
            decode_q6_k(&[0; BLOCK_BYTES], 255),
            Err(Q6KError::InputNotBlockAligned(255))
        ));
        assert!(matches!(
            project_q6_k_batch(
                &[0; BLOCK_BYTES - 1],
                &[1.0; BLOCK_VALUES],
                1,
                BLOCK_VALUES,
                1
            ),
            Err(Q6KError::LengthMismatch {
                field: "payload",
                ..
            })
        ));
    }
}
