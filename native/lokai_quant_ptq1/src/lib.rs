//! Group-128 PTQ1 ternary decoding and reference projection primitives.

use std::error::Error;
use std::fmt;

pub const PTQ1_0_BLOCK_VALUES: usize = 128;
pub const PTQ1_0_BLOCK_BYTES: usize = 28;
pub const PTQ1_0_BASE3_BYTES: usize = 24;
pub const PTQ1_0_TAIL_BYTES: usize = 2;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Ptq1Error {
    EmptyShape,
    InputDimensionNotBlockAligned(usize),
    InputLengthMismatch { actual: usize, expected: usize },
    OutputLengthMismatch { actual: usize, expected: usize },
    PayloadLengthMismatch { actual: usize, expected: usize },
    InvalidTransformWidth(usize),
    SignLengthMismatch { actual: usize, expected: usize },
    ArithmeticOverflow(&'static str),
}

impl fmt::Display for Ptq1Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{self:?}")
    }
}

impl Error for Ptq1Error {}

/// Decode one or more PTQ1_0 blocks in their physical base-3 element order.
pub fn decode_ptq1_0(payload: &[u8], value_count: usize) -> Result<Vec<f32>, Ptq1Error> {
    validate_value_count(value_count)?;
    let expected = value_count
        .checked_div(PTQ1_0_BLOCK_VALUES)
        .and_then(|blocks| blocks.checked_mul(PTQ1_0_BLOCK_BYTES))
        .ok_or(Ptq1Error::ArithmeticOverflow("PTQ1_0 payload length"))?;
    if payload.len() != expected {
        return Err(Ptq1Error::PayloadLengthMismatch {
            actual: payload.len(),
            expected,
        });
    }

    let mut values = Vec::with_capacity(value_count);
    for block in payload.chunks_exact(PTQ1_0_BLOCK_BYTES) {
        let scale = block_scale(block);
        for element in 0..PTQ1_0_BLOCK_VALUES {
            values.push(ptq1_trit(block, element) as f32 * scale);
        }
    }
    Ok(values)
}

/// Project row-major F32 activations directly from packed PTQ1_0 weights.
pub fn project_ptq1_0_batch(
    payload: &[u8],
    input: &[f32],
    batch: usize,
    input_dim: usize,
    output_dim: usize,
) -> Result<Vec<f32>, Ptq1Error> {
    let output_len = batch
        .checked_mul(output_dim)
        .ok_or(Ptq1Error::ArithmeticOverflow("PTQ1_0 output length"))?;
    let mut output = vec![0.0f32; output_len];
    project_ptq1_0_batch_into(payload, input, &mut output, batch, input_dim, output_dim)?;
    Ok(output)
}

pub fn project_ptq1_0_batch_into(
    payload: &[u8],
    input: &[f32],
    output: &mut [f32],
    batch: usize,
    input_dim: usize,
    output_dim: usize,
) -> Result<(), Ptq1Error> {
    if batch == 0 || output_dim == 0 {
        return Err(Ptq1Error::EmptyShape);
    }
    validate_value_count(input_dim)?;
    let expected_input = batch
        .checked_mul(input_dim)
        .ok_or(Ptq1Error::ArithmeticOverflow("PTQ1_0 input length"))?;
    if input.len() != expected_input {
        return Err(Ptq1Error::InputLengthMismatch {
            actual: input.len(),
            expected: expected_input,
        });
    }
    let expected_output = batch
        .checked_mul(output_dim)
        .ok_or(Ptq1Error::ArithmeticOverflow("PTQ1_0 output length"))?;
    if output.len() != expected_output {
        return Err(Ptq1Error::OutputLengthMismatch {
            actual: output.len(),
            expected: expected_output,
        });
    }
    let blocks_per_row = input_dim / PTQ1_0_BLOCK_VALUES;
    let expected_payload = output_dim
        .checked_mul(blocks_per_row)
        .and_then(|blocks| blocks.checked_mul(PTQ1_0_BLOCK_BYTES))
        .ok_or(Ptq1Error::ArithmeticOverflow(
            "PTQ1_0 matrix payload length",
        ))?;
    if payload.len() != expected_payload {
        return Err(Ptq1Error::PayloadLengthMismatch {
            actual: payload.len(),
            expected: expected_payload,
        });
    }

    for batch_index in 0..batch {
        let input_row = &input[batch_index * input_dim..(batch_index + 1) * input_dim];
        for output_index in 0..output_dim {
            let row_base = output_index * blocks_per_row * PTQ1_0_BLOCK_BYTES;
            let mut sum = 0.0f32;
            for block_index in 0..blocks_per_row {
                let block_base = row_base + block_index * PTQ1_0_BLOCK_BYTES;
                let block = &payload[block_base..block_base + PTQ1_0_BLOCK_BYTES];
                let scale = block_scale(block);
                let input_base = block_index * PTQ1_0_BLOCK_VALUES;
                for element in 0..PTQ1_0_BLOCK_VALUES {
                    sum +=
                        ptq1_trit(block, element) as f32 * scale * input_row[input_base + element];
                }
            }
            output[batch_index * output_dim + output_index] = sum;
        }
    }
    Ok(())
}

/// Reference normalized FWHT. Backends may fuse this transform with activation
/// quantization, but their output must remain within the qualified numeric
/// contract for this operation.
pub fn normalized_fwht(
    input: &[f32],
    transform_width: usize,
    signs: Option<&[f32]>,
) -> Result<Vec<f32>, Ptq1Error> {
    if input.is_empty() {
        return Err(Ptq1Error::EmptyShape);
    }
    if transform_width < 2
        || !transform_width.is_power_of_two()
        || input.len() % transform_width != 0
    {
        return Err(Ptq1Error::InvalidTransformWidth(transform_width));
    }
    if let Some(signs) = signs {
        if signs.len() != input.len() {
            return Err(Ptq1Error::SignLengthMismatch {
                actual: signs.len(),
                expected: input.len(),
            });
        }
    }

    let mut output = input.to_vec();
    if let Some(signs) = signs {
        for (value, sign) in output.iter_mut().zip(signs) {
            *value *= *sign;
        }
    }
    for chunk in output.chunks_exact_mut(transform_width) {
        let mut stride = 1;
        while stride < transform_width {
            for base in (0..transform_width).step_by(stride * 2) {
                for offset in 0..stride {
                    let a = chunk[base + offset];
                    let b = chunk[base + offset + stride];
                    chunk[base + offset] = a + b;
                    chunk[base + offset + stride] = a - b;
                }
            }
            stride *= 2;
        }
        let scale = 1.0 / (transform_width as f32).sqrt();
        for value in chunk {
            *value *= scale;
        }
    }
    Ok(output)
}

fn validate_value_count(value_count: usize) -> Result<(), Ptq1Error> {
    if value_count == 0 {
        return Err(Ptq1Error::EmptyShape);
    }
    if value_count % PTQ1_0_BLOCK_VALUES != 0 {
        return Err(Ptq1Error::InputDimensionNotBlockAligned(value_count));
    }
    Ok(())
}

fn block_scale(block: &[u8]) -> f32 {
    f16_to_f32(u16::from_le_bytes([block[26], block[27]]))
}

fn ptq1_trit(block: &[u8], element: usize) -> i8 {
    let (byte, power) = if element < 80 {
        (block[element & 15], element >> 4)
    } else if element < 120 {
        let tail = element - 80;
        (block[16 + (tail & 7)], tail >> 3)
    } else {
        let tail = element - 120;
        (block[24 + (tail & 1)], tail >> 1)
    };
    let mut value = u32::from(byte);
    for _ in 0..power {
        value = (value * 3) & 0xff;
    }
    (((value * 3) >> 8) as i16 - 1) as i8
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exponent = ((bits >> 10) & 0x1f) as u32;
    let mantissa = (bits & 0x03ff) as u32;
    let value = match exponent {
        0 => {
            if mantissa == 0 {
                sign
            } else {
                let mut mantissa = mantissa;
                let mut exponent = 113u32;
                while mantissa & 0x0400 == 0 {
                    mantissa <<= 1;
                    exponent -= 1;
                }
                sign | (exponent << 23) | ((mantissa & 0x03ff) << 13)
            }
        }
        0x1f => sign | 0x7f80_0000 | (mantissa << 13),
        _ => sign | ((exponent + 112) << 23) | (mantissa << 13),
    };
    f32::from_bits(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scale_one_block() -> [u8; PTQ1_0_BLOCK_BYTES] {
        let mut block = [0u8; PTQ1_0_BLOCK_BYTES];
        block[26..28].copy_from_slice(&0x3c00u16.to_le_bytes());
        block
    }

    #[test]
    fn physical_layout_is_distinct_from_binary_q1() {
        assert_eq!(PTQ1_0_BLOCK_VALUES, 128);
        assert_eq!(PTQ1_0_BLOCK_BYTES, 28);
        assert!(matches!(
            decode_ptq1_0(&[0; 18], 128),
            Err(Ptq1Error::PayloadLengthMismatch { .. })
        ));
    }

    #[test]
    fn zero_base3_payload_decodes_to_negative_scale() {
        let block = scale_one_block();
        let decoded = decode_ptq1_0(&block, 128).unwrap();
        assert_eq!(decoded, vec![-1.0; 128]);
    }

    #[test]
    fn element_accessor_matches_independent_staged_base3_traversal() {
        let mut seed = 12_345u32;
        for _ in 0..256 {
            let mut block = scale_one_block();
            for byte in &mut block[..26] {
                seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                *byte = (seed >> 16) as u8;
            }

            let mut reference = Vec::with_capacity(128);
            let powers = [1u16, 3, 9, 27, 81];
            let mut offset = 0;
            for width in [32usize, 16, 8] {
                while offset + width <= PTQ1_0_BASE3_BYTES {
                    for power in powers {
                        for packed in &block[offset..offset + width] {
                            let staged = packed.wrapping_mul(power as u8);
                            let value = ((u16::from(staged) * 3) >> 8) as i16 - 1;
                            reference.push(value as i8);
                        }
                    }
                    offset += width;
                }
            }
            for power in [1u16, 3, 9, 27] {
                for packed in &block[24..26] {
                    let staged = packed.wrapping_mul(power as u8);
                    let value = ((u16::from(staged) * 3) >> 8) as i16 - 1;
                    reference.push(value as i8);
                }
            }

            assert_eq!(reference.len(), PTQ1_0_BLOCK_VALUES);
            for (element, expected) in reference.into_iter().enumerate() {
                assert_eq!(ptq1_trit(&block, element), expected, "element {element}");
            }
        }
    }

    #[test]
    fn direct_projection_uses_physical_element_order() {
        let block = scale_one_block();
        let input = (1..=128).map(|value| value as f32).collect::<Vec<_>>();
        let projected = project_ptq1_0_batch(&block, &input, 1, 128, 1).unwrap();
        assert_eq!(projected, vec![-8256.0]);
    }

    #[test]
    fn normalized_fwht_is_self_inverse_without_signs() {
        let input = (0..64).map(|value| value as f32 - 17.0).collect::<Vec<_>>();
        let once = normalized_fwht(&input, 64, None).unwrap();
        let twice = normalized_fwht(&once, 64, None).unwrap();
        for (actual, expected) in twice.iter().zip(input) {
            assert!((actual - expected).abs() < 1e-4, "{actual} != {expected}");
        }
    }

    #[test]
    fn malformed_fwht_contract_fails_closed() {
        assert!(matches!(
            normalized_fwht(&[1.0; 64], 48, None),
            Err(Ptq1Error::InvalidTransformWidth(48))
        ));
        assert!(matches!(
            normalized_fwht(&[1.0; 64], 64, Some(&[1.0; 63])),
            Err(Ptq1Error::SignLengthMismatch { .. })
        ));
    }
}
