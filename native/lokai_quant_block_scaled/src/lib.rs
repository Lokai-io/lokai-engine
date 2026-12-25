//! Caller-owned FP4/FP8 source decoding; no allocations in the decode loop.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Encoding {
    Fp4E2m1LowFirst,
    Fp8E4m3fn,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum DecodeError {
    InvalidShape = 1,
    ArithmeticOverflow = 2,
    LengthMismatch = 3,
    NonFiniteScale = 4,
    NonFiniteWeight = 5,
    InvalidPointer = 6,
    UnsupportedEncoding = 7,
}

#[derive(Debug, Clone, Copy)]
pub struct Layout {
    pub encoding: Encoding,
    pub rows: usize,
    pub columns: usize,
    pub block_rows: usize,
    pub block_columns: usize,
}

impl Layout {
    fn lengths(self) -> Result<(usize, usize, usize), DecodeError> {
        if self.rows == 0
            || self.columns == 0
            || self.block_rows == 0
            || self.block_columns == 0
            || (self.encoding == Encoding::Fp4E2m1LowFirst
                && (self.columns % 2 != 0 || self.block_rows != 1))
        {
            return Err(DecodeError::InvalidShape);
        }
        let multiply = |a: usize, b: usize| a.checked_mul(b).ok_or(DecodeError::ArithmeticOverflow);
        let ceiling = |a: usize, b: usize| a / b + usize::from(a % b != 0);
        let output = multiply(self.rows, self.columns)?;
        let stored_columns = match self.encoding {
            Encoding::Fp4E2m1LowFirst => self.columns / 2,
            Encoding::Fp8E4m3fn => self.columns,
        };
        let weights = multiply(self.rows, stored_columns)?;
        let scales = multiply(
            ceiling(self.rows, self.block_rows),
            ceiling(self.columns, self.block_columns),
        )?;
        Ok((weights, scales, output))
    }
}

fn scale_value(byte: u8) -> Result<f32, DecodeError> {
    match byte {
        255 => Err(DecodeError::NonFiniteScale),
        0 => Ok(f32::from_bits(1 << 22)),
        _ => Ok(f32::from_bits(u32::from(byte) << 23)),
    }
}

fn fp8_value(byte: u8) -> Result<f32, DecodeError> {
    let exponent = (byte >> 3) & 15;
    let mantissa = byte & 7;
    if exponent == 15 && mantissa == 7 {
        return Err(DecodeError::NonFiniteWeight);
    }
    let magnitude = if exponent == 0 {
        f32::from(mantissa) / 512.0
    } else {
        (1.0 + f32::from(mantissa) / 8.0) * f32::from_bits(u32::from(exponent + 120) << 23)
    };
    Ok(if byte & 128 != 0 {
        -magnitude
    } else {
        magnitude
    })
}

/// Decode a complete row tile. Scale-row grouping starts at this tile's row zero.
/// The caller must discard partially written output if an error is returned.
pub fn decode_into(
    weights: &[u8],
    scales: &[u8],
    output: &mut [f32],
    layout: Layout,
) -> Result<(), DecodeError> {
    let lengths = layout.lengths()?;
    if (weights.len(), scales.len(), output.len()) != lengths {
        return Err(DecodeError::LengthMismatch);
    }
    if scales.contains(&255) {
        return Err(DecodeError::NonFiniteScale);
    }
    const FP4: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    let scale_columns = layout.columns / layout.block_columns
        + usize::from(layout.columns % layout.block_columns != 0);
    for row in 0..layout.rows {
        let scale_base = (row / layout.block_rows) * scale_columns;
        for scale_column in 0..scale_columns {
            let scale = scale_value(scales[scale_base + scale_column])?;
            let start = scale_column * layout.block_columns;
            let width = layout.block_columns.min(layout.columns - start);
            for column in start..start + width {
                let value = match layout.encoding {
                    Encoding::Fp4E2m1LowFirst => {
                        let byte = weights[row * (layout.columns / 2) + column / 2];
                        FP4[usize::from((byte >> (4 * (column % 2))) & 15)]
                    }
                    Encoding::Fp8E4m3fn => fp8_value(weights[row * layout.columns + column])?,
                } * scale;
                if !value.is_finite() {
                    return Err(DecodeError::NonFiniteWeight);
                }
                output[row * layout.columns + column] = value;
            }
        }
    }
    Ok(())
}

#[no_mangle]
pub extern "C" fn lokai_block_scaled_decoder_abi_version_v1() -> u32 {
    1
}

/// Decode into a caller-owned output array. Encoding 0 is FP4, 1 is FP8.
///
/// # Safety
/// Non-null pointers must address valid buffers of the declared lengths.
/// The output buffer must not overlap either input. Buffers must remain valid
/// for the call; the function does not retain pointers after returning.
#[no_mangle]
pub unsafe extern "C" fn lokai_decode_block_scaled_v1(
    encoding: u32,
    weights: *const u8,
    weight_len: usize,
    scales: *const u8,
    scale_len: usize,
    rows: usize,
    columns: usize,
    block_rows: usize,
    block_columns: usize,
    output: *mut f32,
    output_len: usize,
) -> i32 {
    let encoding = match encoding {
        0 => Encoding::Fp4E2m1LowFirst,
        1 => Encoding::Fp8E4m3fn,
        _ => return DecodeError::UnsupportedEncoding as i32,
    };
    let layout = Layout {
        encoding,
        rows,
        columns,
        block_rows,
        block_columns,
    };
    match layout.lengths() {
        Ok(expected) if expected == (weight_len, scale_len, output_len) => {}
        Ok(_) => return DecodeError::LengthMismatch as i32,
        Err(error) => return error as i32,
    }
    if weights.is_null()
        || scales.is_null()
        || output.is_null()
        || (output as usize) % std::mem::align_of::<f32>() != 0
        || weight_len > isize::MAX as usize
        || scale_len > isize::MAX as usize
        || output_len > isize::MAX as usize / std::mem::size_of::<f32>()
    {
        return DecodeError::InvalidPointer as i32;
    }
    let result = unsafe {
        decode_into(
            std::slice::from_raw_parts(weights, weight_len),
            std::slice::from_raw_parts(scales, scale_len),
            std::slice::from_raw_parts_mut(output, output_len),
            layout,
        )
    };
    result.err().map_or(0, |error| error as i32)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fp4(rows: usize, columns: usize) -> Layout {
        Layout {
            encoding: Encoding::Fp4E2m1LowFirst,
            rows,
            columns,
            block_rows: 1,
            block_columns: 32,
        }
    }

    #[test]
    fn all_fp4_codes_are_low_nibble_first() {
        let packed: Vec<u8> = (0..8).map(|i| 2 * i | ((2 * i + 1) << 4)).collect();
        let mut output = [99.0; 16];
        decode_into(&packed, &[127], &mut output, fp4(1, 16)).unwrap();
        assert_eq!(
            output,
            [
                0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0,
                -6.0
            ]
        );
        assert_eq!(output[8].to_bits(), 0);
    }

    #[test]
    fn fp4_partial_column_blocks_and_scale_rows_are_distinct() {
        let mut output = [0.0; 68];
        decode_into(&[0x22; 34], &[127, 128, 126, 129], &mut output, fp4(2, 34)).unwrap();
        assert_eq!(&output[..32], &[1.0; 32]);
        assert_eq!(&output[32..34], &[2.0; 2]);
        assert_eq!(&output[34..66], &[0.5; 32]);
        assert_eq!(&output[66..], &[4.0; 2]);
    }

    #[test]
    fn fp8_grouped_and_partial_scale_blocks() {
        let layout = Layout {
            encoding: Encoding::Fp8E4m3fn,
            rows: 3,
            columns: 3,
            block_rows: 2,
            block_columns: 2,
        };
        let mut output = [0.0; 9];
        decode_into(&[0x38; 9], &[127, 128, 126, 129], &mut output, layout).unwrap();
        assert_eq!(output, [1.0, 1.0, 2.0, 1.0, 1.0, 2.0, 0.5, 0.5, 4.0]);
    }

    #[test]
    fn fp8_all_byte_codes_and_signed_zero() {
        for byte in 0..=255u8 {
            let value = fp8_value(byte);
            if byte & 0x7f == 0x7f {
                assert_eq!(value, Err(DecodeError::NonFiniteWeight));
            } else {
                assert!(value.unwrap().is_finite());
            }
        }
        assert_eq!(fp8_value(0x80).unwrap().to_bits(), (-0.0f32).to_bits());
        assert_eq!(fp8_value(0x7e).unwrap(), 448.0);
        assert_eq!(fp8_value(0xfe).unwrap(), -448.0);
        assert_eq!(fp8_value(1).unwrap(), 1.0 / 512.0);
    }

    #[test]
    fn ue8m0_extremes_and_invalid_scale() {
        assert_eq!(scale_value(0).unwrap().to_bits(), 1 << 22);
        assert_eq!(scale_value(1).unwrap(), f32::MIN_POSITIVE);
        assert_eq!(scale_value(127).unwrap(), 1.0);
        assert!(scale_value(254).unwrap().is_finite());
        assert_eq!(scale_value(255), Err(DecodeError::NonFiniteScale));
    }

    #[test]
    fn nonfinite_scale_and_decoded_overflow_are_rejected() {
        assert_eq!(
            decode_into(&[0x77], &[255], &mut [0.0; 2], fp4(1, 2)),
            Err(DecodeError::NonFiniteScale)
        );
        assert_eq!(
            decode_into(&[0x77], &[254], &mut [0.0; 2], fp4(1, 2)),
            Err(DecodeError::NonFiniteWeight)
        );
    }

    #[test]
    fn invalid_shapes_lengths_and_overflow_are_rejected() {
        for layout in [
            fp4(0, 2),
            fp4(1, 3),
            Layout {
                block_rows: 2,
                ..fp4(2, 2)
            },
            Layout {
                block_columns: 0,
                ..fp4(1, 2)
            },
        ] {
            assert_eq!(layout.lengths(), Err(DecodeError::InvalidShape));
        }
        assert_eq!(
            fp4(usize::MAX, 2).lengths(),
            Err(DecodeError::ArithmeticOverflow)
        );
        assert_eq!(
            decode_into(&[], &[127], &mut [0.0; 2], fp4(1, 2)),
            Err(DecodeError::LengthMismatch)
        );
    }

    #[test]
    fn ffi_checks_layout_and_pointer_contracts_before_dereferencing() {
        let weights = [0x22u8];
        let scales = [127u8];
        let mut output = [0.0f32; 2];
        unsafe {
            assert_eq!(
                lokai_decode_block_scaled_v1(
                    0,
                    weights.as_ptr(),
                    1,
                    scales.as_ptr(),
                    1,
                    1,
                    2,
                    1,
                    32,
                    output.as_mut_ptr(),
                    2
                ),
                0
            );
            assert_eq!(
                lokai_decode_block_scaled_v1(
                    0,
                    std::ptr::null(),
                    1,
                    scales.as_ptr(),
                    1,
                    1,
                    2,
                    1,
                    32,
                    output.as_mut_ptr(),
                    2
                ),
                DecodeError::InvalidPointer as i32
            );
            assert_eq!(
                lokai_decode_block_scaled_v1(
                    0,
                    weights.as_ptr(),
                    1,
                    scales.as_ptr(),
                    1,
                    1,
                    2,
                    1,
                    32,
                    1usize as *mut f32,
                    2
                ),
                DecodeError::InvalidPointer as i32
            );
            assert_eq!(
                lokai_decode_block_scaled_v1(
                    99,
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    0,
                    0,
                    0,
                    0,
                    0,
                    std::ptr::null_mut(),
                    0
                ),
                DecodeError::UnsupportedEncoding as i32
            );
        }
        assert_eq!(output, [1.0, 1.0]);
    }
}
