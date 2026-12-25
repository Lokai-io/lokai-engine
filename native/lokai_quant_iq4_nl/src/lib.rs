//! Exact packed IQ4_NL decoding without compatibility-engine ownership.

use std::error::Error;
use std::fmt;

pub const IQ4_NL_BLOCK_VALUES: usize = 32;
pub const IQ4_NL_BLOCK_BYTES: usize = 18;
pub const IQ4_NL_CODEBOOK: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Iq4NlDecodeError {
    EmptyShape,
    ValueCountNotBlockAligned(usize),
    RowWidthNotBlockAligned(usize),
    ArithmeticOverflow(&'static str),
    PayloadLengthMismatch { actual: usize, expected: usize },
    InputLengthMismatch { actual: usize, expected: usize },
    OutputLengthMismatch { actual: usize, expected: usize },
}

impl fmt::Display for Iq4NlDecodeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyShape => write!(formatter, "IQ4_NL decode shape must be nonzero"),
            Self::ValueCountNotBlockAligned(values) => write!(
                formatter,
                "IQ4_NL value count {values} is not aligned to {IQ4_NL_BLOCK_VALUES}"
            ),
            Self::RowWidthNotBlockAligned(values) => write!(
                formatter,
                "IQ4_NL row width {values} is not aligned to {IQ4_NL_BLOCK_VALUES}"
            ),
            Self::ArithmeticOverflow(stage) => {
                write!(formatter, "integer overflow during {stage}")
            }
            Self::PayloadLengthMismatch { actual, expected } => write!(
                formatter,
                "IQ4_NL payload has {actual} bytes; expected {expected}"
            ),
            Self::InputLengthMismatch { actual, expected } => write!(
                formatter,
                "IQ4_NL projection input has {actual} values; expected {expected}"
            ),
            Self::OutputLengthMismatch { actual, expected } => write!(
                formatter,
                "IQ4_NL output has {actual} values; expected {expected}"
            ),
        }
    }
}

impl Error for Iq4NlDecodeError {}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Iq4NlDecodeReceipt {
    pub rows: usize,
    pub values_per_row: usize,
    pub block_count: usize,
    pub source_bytes: usize,
    pub output_values: usize,
    pub output_bytes: usize,
}

pub fn decode_iq4_nl(payload: &[u8], value_count: usize) -> Result<Vec<f32>, Iq4NlDecodeError> {
    let mut output = vec![0.0f32; value_count];
    decode_iq4_nl_into(payload, &mut output)?;
    Ok(output)
}

pub fn decode_iq4_nl_into(
    payload: &[u8],
    output: &mut [f32],
) -> Result<Iq4NlDecodeReceipt, Iq4NlDecodeError> {
    decode_iq4_nl_rows_into(payload, output, 1, output.len())
}

pub fn decode_iq4_nl_rows(
    payload: &[u8],
    row_count: usize,
    values_per_row: usize,
) -> Result<(Vec<f32>, Iq4NlDecodeReceipt), Iq4NlDecodeError> {
    let value_count = row_count
        .checked_mul(values_per_row)
        .ok_or(Iq4NlDecodeError::ArithmeticOverflow("IQ4_NL row shape"))?;
    let mut output = vec![0.0f32; value_count];
    let receipt = decode_iq4_nl_rows_into(payload, &mut output, row_count, values_per_row)?;
    Ok((output, receipt))
}

pub fn decode_iq4_nl_rows_into(
    payload: &[u8],
    output: &mut [f32],
    row_count: usize,
    values_per_row: usize,
) -> Result<Iq4NlDecodeReceipt, Iq4NlDecodeError> {
    if row_count == 0 || values_per_row == 0 {
        return Err(Iq4NlDecodeError::EmptyShape);
    }
    if values_per_row % IQ4_NL_BLOCK_VALUES != 0 {
        return Err(Iq4NlDecodeError::RowWidthNotBlockAligned(values_per_row));
    }
    let value_count = row_count
        .checked_mul(values_per_row)
        .ok_or(Iq4NlDecodeError::ArithmeticOverflow("IQ4_NL value count"))?;
    if value_count % IQ4_NL_BLOCK_VALUES != 0 {
        return Err(Iq4NlDecodeError::ValueCountNotBlockAligned(value_count));
    }
    if output.len() != value_count {
        return Err(Iq4NlDecodeError::OutputLengthMismatch {
            actual: output.len(),
            expected: value_count,
        });
    }
    let block_count = value_count / IQ4_NL_BLOCK_VALUES;
    let expected_payload =
        block_count
            .checked_mul(IQ4_NL_BLOCK_BYTES)
            .ok_or(Iq4NlDecodeError::ArithmeticOverflow(
                "IQ4_NL payload length",
            ))?;
    if payload.len() != expected_payload {
        return Err(Iq4NlDecodeError::PayloadLengthMismatch {
            actual: payload.len(),
            expected: expected_payload,
        });
    }

    for (block_index, block) in payload.chunks_exact(IQ4_NL_BLOCK_BYTES).enumerate() {
        let scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let output_base = block_index * IQ4_NL_BLOCK_VALUES;
        for index in 0..16 {
            let packed = block[2 + index];
            output[output_base + index] =
                scale * f32::from(IQ4_NL_CODEBOOK[(packed & 0x0f) as usize]);
            output[output_base + index + 16] =
                scale * f32::from(IQ4_NL_CODEBOOK[(packed >> 4) as usize]);
        }
    }

    Ok(Iq4NlDecodeReceipt {
        rows: row_count,
        values_per_row,
        block_count,
        source_bytes: payload.len(),
        output_values: value_count,
        output_bytes: value_count.checked_mul(std::mem::size_of::<f32>()).ok_or(
            Iq4NlDecodeError::ArithmeticOverflow("IQ4_NL output byte count"),
        )?,
    })
}

pub fn project_iq4_nl_batch(
    payload: &[u8],
    input: &[f32],
    batch: usize,
    input_dim: usize,
    output_dim: usize,
) -> Result<Vec<f32>, Iq4NlDecodeError> {
    if batch == 0 || input_dim == 0 || output_dim == 0 {
        return Err(Iq4NlDecodeError::EmptyShape);
    }
    if input_dim % IQ4_NL_BLOCK_VALUES != 0 {
        return Err(Iq4NlDecodeError::RowWidthNotBlockAligned(input_dim));
    }
    let expected_input =
        batch
            .checked_mul(input_dim)
            .ok_or(Iq4NlDecodeError::ArithmeticOverflow(
                "IQ4_NL projection input",
            ))?;
    if input.len() != expected_input {
        return Err(Iq4NlDecodeError::InputLengthMismatch {
            actual: input.len(),
            expected: expected_input,
        });
    }
    let blocks_per_row = input_dim / IQ4_NL_BLOCK_VALUES;
    let row_bytes = blocks_per_row.checked_mul(IQ4_NL_BLOCK_BYTES).ok_or(
        Iq4NlDecodeError::ArithmeticOverflow("IQ4_NL projection row bytes"),
    )?;
    let expected_payload =
        output_dim
            .checked_mul(row_bytes)
            .ok_or(Iq4NlDecodeError::ArithmeticOverflow(
                "IQ4_NL projection payload",
            ))?;
    if payload.len() != expected_payload {
        return Err(Iq4NlDecodeError::PayloadLengthMismatch {
            actual: payload.len(),
            expected: expected_payload,
        });
    }
    let output_len = batch
        .checked_mul(output_dim)
        .ok_or(Iq4NlDecodeError::ArithmeticOverflow(
            "IQ4_NL projection output",
        ))?;
    let mut output = vec![0.0f32; output_len];
    let mut decoded = [0.0f32; IQ4_NL_BLOCK_VALUES];
    for batch_index in 0..batch {
        let input_row = &input[batch_index * input_dim..(batch_index + 1) * input_dim];
        for output_row in 0..output_dim {
            let weight_row = &payload[output_row * row_bytes..(output_row + 1) * row_bytes];
            let mut sum = 0.0f32;
            for (block_index, block) in weight_row.chunks_exact(IQ4_NL_BLOCK_BYTES).enumerate() {
                let scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
                for index in 0..16 {
                    let packed = block[2 + index];
                    decoded[index] = scale * f32::from(IQ4_NL_CODEBOOK[(packed & 0x0f) as usize]);
                    decoded[index + 16] =
                        scale * f32::from(IQ4_NL_CODEBOOK[(packed >> 4) as usize]);
                }
                let source = &input_row
                    [block_index * IQ4_NL_BLOCK_VALUES..(block_index + 1) * IQ4_NL_BLOCK_VALUES];
                for index in 0..IQ4_NL_BLOCK_VALUES {
                    sum += decoded[index] * source[index];
                }
            }
            output[batch_index * output_dim + output_row] = sum;
        }
    }
    Ok(output)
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

    #[test]
    fn one_block_decodes_low_then_high_nibbles() {
        let mut block = [0u8; IQ4_NL_BLOCK_BYTES];
        block[0..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        block[2..].fill(0x98);

        let output = decode_iq4_nl(&block, 32).unwrap();
        assert_eq!(&output[..16], &[1.0; 16]);
        assert_eq!(&output[16..], &[13.0; 16]);
    }

    #[test]
    fn negative_scale_preserves_exact_f32_products() {
        let mut block = [0u8; IQ4_NL_BLOCK_BYTES];
        block[0..2].copy_from_slice(&0xb800u16.to_le_bytes());
        for (index, value) in block[2..].iter_mut().enumerate() {
            *value = ((15 - index as u8) << 4) | index as u8;
        }

        let output = decode_iq4_nl(&block, 32).unwrap();
        for index in 0..16 {
            assert_eq!(
                output[index].to_bits(),
                (-0.5f32 * f32::from(IQ4_NL_CODEBOOK[index])).to_bits()
            );
            assert_eq!(
                output[index + 16].to_bits(),
                (-0.5f32 * f32::from(IQ4_NL_CODEBOOK[15 - index])).to_bits()
            );
        }
    }

    #[test]
    fn five_block_row_reports_qwen_ple_geometry() {
        let payload = vec![0u8; 90];
        let (output, receipt) = decode_iq4_nl_rows(&payload, 1, 160).unwrap();
        assert_eq!(output, vec![0.0; 160]);
        assert_eq!(receipt.rows, 1);
        assert_eq!(receipt.values_per_row, 160);
        assert_eq!(receipt.block_count, 5);
        assert_eq!(receipt.source_bytes, 90);
        assert_eq!(receipt.output_bytes, 640);
    }

    #[test]
    fn malformed_shapes_and_payloads_fail_closed() {
        assert!(matches!(
            decode_iq4_nl_rows(&[], 0, 160),
            Err(Iq4NlDecodeError::EmptyShape)
        ));
        assert!(matches!(
            decode_iq4_nl_rows(&[0; 18], 1, 31),
            Err(Iq4NlDecodeError::RowWidthNotBlockAligned(31))
        ));
        assert!(matches!(
            decode_iq4_nl_rows(&[0; 18], 1, 64),
            Err(Iq4NlDecodeError::PayloadLengthMismatch {
                actual: 18,
                expected: 36
            })
        ));
    }

    #[test]
    fn direct_projection_matches_decoded_order() {
        let mut block = [0u8; IQ4_NL_BLOCK_BYTES];
        block[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        for (index, value) in block[2..].iter_mut().enumerate() {
            *value = ((15 - index as u8) << 4) | index as u8;
        }
        let decoded = decode_iq4_nl(&block, IQ4_NL_BLOCK_VALUES).unwrap();
        let input: Vec<f32> = (0..IQ4_NL_BLOCK_VALUES)
            .map(|index| index as f32 / 33.0)
            .collect();
        let expected = decoded
            .iter()
            .zip(&input)
            .fold(0.0f32, |sum, (weight, value)| sum + weight * value);
        let projected = project_iq4_nl_batch(&block, &input, 1, IQ4_NL_BLOCK_VALUES, 1).unwrap();
        assert_eq!(projected[0].to_bits(), expected.to_bits());
    }

    #[test]
    fn f16_conversion_covers_normal_subnormal_and_special_values() {
        assert_eq!(f16_to_f32(0x3c00).to_bits(), 1.0f32.to_bits());
        assert_eq!(f16_to_f32(0xc000).to_bits(), (-2.0f32).to_bits());
        assert_eq!(f16_to_f32(0x0001).to_bits(), 5.960_464_5e-8f32.to_bits());
        assert!(f16_to_f32(0x7c00).is_infinite());
        assert!(f16_to_f32(0x7e00).is_nan());
    }
}
