//! Exact IQ4_XS packed decoding and direct F32 projection.

use std::error::Error;
use std::fmt;

pub const BLOCK_VALUES: usize = 256;
pub const BLOCK_BYTES: usize = 136;
const KVALUES: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Iq4XsError {
    EmptyShape,
    InputNotBlockAligned(usize),
    LengthMismatch {
        field: &'static str,
        actual: usize,
        expected: usize,
    },
    Overflow(&'static str),
}

impl fmt::Display for Iq4XsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyShape => write!(f, "IQ4_XS shape must be nonzero"),
            Self::InputNotBlockAligned(v) => {
                write!(f, "IQ4_XS input {v} is not aligned to {BLOCK_VALUES}")
            }
            Self::LengthMismatch {
                field,
                actual,
                expected,
            } => write!(f, "IQ4_XS {field} has {actual}; expected {expected}"),
            Self::Overflow(stage) => write!(f, "IQ4_XS overflow during {stage}"),
        }
    }
}
impl Error for Iq4XsError {}

fn product(a: usize, b: usize, stage: &'static str) -> Result<usize, Iq4XsError> {
    a.checked_mul(b).ok_or(Iq4XsError::Overflow(stage))
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1);
    let exp = u32::from((bits >> 10) & 0x1f);
    let mantissa = u32::from(bits & 0x3ff);
    let result = if exp == 0 {
        if mantissa == 0 {
            sign << 31
        } else {
            let mut e = -14i32;
            let mut m = mantissa;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3ff;
            (sign << 31) | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 0x1f {
        (sign << 31) | 0x7f80_0000 | (mantissa << 13)
    } else {
        (sign << 31) | (((exp as i32 - 15 + 127) as u32) << 23) | (mantissa << 13)
    };
    f32::from_bits(result)
}

fn decode_block(block: &[u8], output: &mut [f32; BLOCK_VALUES]) {
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let scales_h = u16::from_le_bytes([block[2], block[3]]);
    for group in 0..8 {
        let lo = (block[4 + group / 2] >> (4 * (group % 2))) & 0x0f;
        let hi = ((scales_h >> (2 * group)) & 3) as u8;
        let scale = d * ((lo | (hi << 4)) as f32 - 32.0);
        for index in 0..16 {
            let packed = block[8 + group * 16 + index];
            output[group * 32 + index] = scale * KVALUES[(packed & 0x0f) as usize] as f32;
            output[group * 32 + index + 16] = scale * KVALUES[(packed >> 4) as usize] as f32;
        }
    }
}

pub fn decode_iq4_xs(payload: &[u8], value_count: usize) -> Result<Vec<f32>, Iq4XsError> {
    if value_count == 0 {
        return Err(Iq4XsError::EmptyShape);
    }
    if value_count % BLOCK_VALUES != 0 {
        return Err(Iq4XsError::InputNotBlockAligned(value_count));
    }
    let expected = product(value_count / BLOCK_VALUES, BLOCK_BYTES, "payload length")?;
    if payload.len() != expected {
        return Err(Iq4XsError::LengthMismatch {
            field: "payload",
            actual: payload.len(),
            expected,
        });
    }
    let mut output = vec![0.0; value_count];
    let mut block_output = [0.0; BLOCK_VALUES];
    for (block_index, block) in payload.chunks_exact(BLOCK_BYTES).enumerate() {
        decode_block(block, &mut block_output);
        output[block_index * BLOCK_VALUES..(block_index + 1) * BLOCK_VALUES]
            .copy_from_slice(&block_output);
    }
    Ok(output)
}

pub fn project_iq4_xs_batch(
    payload: &[u8],
    input: &[f32],
    batch: usize,
    input_dim: usize,
    output_dim: usize,
) -> Result<Vec<f32>, Iq4XsError> {
    if batch == 0 || input_dim == 0 || output_dim == 0 {
        return Err(Iq4XsError::EmptyShape);
    }
    if input_dim % BLOCK_VALUES != 0 {
        return Err(Iq4XsError::InputNotBlockAligned(input_dim));
    }
    let expected_input = product(batch, input_dim, "input length")?;
    if input.len() != expected_input {
        return Err(Iq4XsError::LengthMismatch {
            field: "input",
            actual: input.len(),
            expected: expected_input,
        });
    }
    let bytes_per_row = product(input_dim / BLOCK_VALUES, BLOCK_BYTES, "row bytes")?;
    let expected_payload = product(output_dim, bytes_per_row, "matrix bytes")?;
    if payload.len() != expected_payload {
        return Err(Iq4XsError::LengthMismatch {
            field: "payload",
            actual: payload.len(),
            expected: expected_payload,
        });
    }
    let mut output = vec![0.0; product(batch, output_dim, "output length")?];
    let mut decoded = [0.0; BLOCK_VALUES];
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
        value[4..8].fill(0x22);
        for (i, q) in value[8..].iter_mut().enumerate() {
            *q = ((i % 16) as u8) | (((15 - i % 16) as u8) << 4);
        }
        value
    }

    #[test]
    fn decode_and_projection_share_exact_order() {
        let payload = block();
        let decoded = decode_iq4_xs(&payload, 256).unwrap();
        let input: Vec<f32> = (0..256).map(|i| i as f32 / 257.0).collect();
        let expected = decoded
            .iter()
            .zip(&input)
            .fold(0.0f32, |sum, (a, b)| sum + a * b);
        let actual = project_iq4_xs_batch(&payload, &input, 1, 256, 1).unwrap();
        assert_eq!(actual[0].to_bits(), expected.to_bits());
    }

    #[test]
    fn malformed_contracts_fail_closed() {
        assert!(matches!(decode_iq4_xs(&[], 0), Err(Iq4XsError::EmptyShape)));
        assert!(matches!(
            decode_iq4_xs(&[0; 136], 255),
            Err(Iq4XsError::InputNotBlockAligned(255))
        ));
        assert!(matches!(
            project_iq4_xs_batch(&[0; 136], &[0.0; 256], 1, 256, 2),
            Err(Iq4XsError::LengthMismatch { .. })
        ));
    }
}
