//! Execution-only headers. Canonical Q4_K codes, tensor identities and math stay unchanged.

pub(crate) const HEADER_BYTES: usize = 24;

pub(crate) fn metadata_bytes(rows: usize, cols: usize) -> Result<usize, String> {
    if rows == 0 || cols == 0 || cols % 256 != 0 {
        return Err("q4_k_metadata_geometry".into());
    }
    rows.checked_mul(cols / 256).and_then(|n| n.checked_mul(HEADER_BYTES))
        .ok_or_else(|| "q4_k_metadata_size_overflow".into())
}

pub(crate) fn prepare(packed: &[u8], rows: usize, cols: usize) -> Result<Vec<u8>, String> {
    let bytes = metadata_bytes(rows, cols)?;
    let expected = (bytes / HEADER_BYTES).checked_mul(144).ok_or("q4_k_metadata_size_overflow")?;
    if packed.len() != expected { return Err("q4_k_metadata_payload_length".into()); }
    let mut out = Vec::with_capacity(bytes);
    for block in packed.chunks_exact(144) {
        for offset in [0, 2] {
            let value = half_to_f32(u16::from_le_bytes([block[offset], block[offset + 1]]));
            if !value.is_finite() { return Err("q4_k_metadata_nonfinite_scale".into()); }
            out.extend_from_slice(&value.to_le_bytes());
        }
        let scales = &block[4..16];
        for group in 0..8 {
            let (scale, minimum) = if group < 4 {
                (scales[group] & 63, scales[4 + group] & 63)
            } else {
                let i = group - 4;
                ((scales[8 + i] & 15) | ((scales[i] >> 6) << 4),
                 (scales[8 + i] >> 4) | ((scales[4 + i] >> 6) << 4))
            };
            out.extend_from_slice(&[scale, minimum]);
        }
    }
    Ok(out)
}

fn half_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exponent = u32::from((bits >> 10) & 31);
    let mut mantissa = u32::from(bits & 1023);
    let value = if exponent == 0 {
        if mantissa == 0 { sign } else {
            let mut e = -14i32;
            while mantissa & 1024 == 0 { mantissa <<= 1; e -= 1; }
            sign | (((e + 127) as u32) << 23) | ((mantissa & 1023) << 13)
        }
    } else if exponent == 31 { sign | 0x7f800000 | (mantissa << 13) }
    else { sign | ((exponent + 112) << 23) | (mantissa << 13) };
    f32::from_bits(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_scale_minimum_bits_and_header_offsets_are_preserved() {
        for byte in 0u16..=255 {
            let mut packed = [byte as u8; 144];
            packed[..4].copy_from_slice(&[0x55, 0x35, 0, 0x80]);
            let result = prepare(&packed, 1, 256).unwrap();
            assert_eq!(result.len(), HEADER_BYTES);
            assert_eq!(f32::from_le_bytes(result[..4].try_into().unwrap()), 0.333251953125);
            assert_eq!(u32::from_le_bytes(result[4..8].try_into().unwrap()), 0x80000000);
            for group in 0..8 {
                let scale = if group < 4 { byte & 63 } else { (byte & 15) | ((byte >> 6) << 4) };
                let min = if group < 4 { byte & 63 } else { (byte >> 4) | ((byte >> 6) << 4) };
                assert_eq!(&result[8 + group * 2..10 + group * 2], &[scale as u8, min as u8]);
            }
        }
    }

    #[test]
    fn invalid_geometry_length_overflow_and_nonfinite_scales_are_rejected() {
        for (rows, cols) in [(0, 256), (1, 0), (1, 255), (usize::MAX, 256)] {
            assert!(metadata_bytes(rows, cols).is_err());
        }
        assert!(prepare(&[0; 143], 1, 256).is_err());
        let mut packed = [0; 144]; packed[..2].copy_from_slice(&0x7c00u16.to_le_bytes());
        assert!(prepare(&packed, 1, 256).is_err());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn half_conversion_matches_existing_quant_contract_for_every_encoding() {
        for bits in 0..=u16::MAX {
            assert_eq!(half_to_f32(bits).to_bits(), lokai_quant_q2::f16_to_f32(bits).to_bits());
        }
    }
}
