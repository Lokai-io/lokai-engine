//! Content-addressed development pack for a complete CUDA projection source body.
//!
//! The pack removes monolithic engine rebuilds from kernel/body iteration. It
//! is deliberately a private canary surface: public and protected partner
//! releases should ship signed precompiled material rather than plaintext CUDA.

use crate::q4_q8_body_source::{projection_source, CudaQ4Q8BodyVariant};
use sha2::{Digest, Sha256};
use std::fmt;

pub const PROJECTION_SOURCE_PACK_MAGIC: [u8; 8] = *b"LOKQ4P1\0";
pub const PROJECTION_SOURCE_PACK_VERSION: u32 = 1;
pub const PROJECTION_SOURCE_PACK_HEADER_BYTES: usize = 8 + 4 + 4 + 8 + 32;
pub const PROJECTION_SOURCE_PACK_MAX_SOURCE_BYTES: usize = 8 * 1024 * 1024;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProjectionSourcePack {
    pub variant: CudaQ4Q8BodyVariant,
    pub source_sha256: [u8; 32],
    pub source: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProjectionSourcePackError {
    TooShort,
    InvalidMagic,
    UnsupportedVersion(u32),
    InvalidVariant(u32),
    EmptySource,
    SourceTooLarge(usize),
    LengthOverflow,
    LengthMismatch { declared: usize, actual: usize },
    InvalidUtf8,
    SourceSha256Mismatch,
}

impl fmt::Display for ProjectionSourcePackError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for ProjectionSourcePackError {}

pub fn build_projection_source_pack(
    variant: CudaQ4Q8BodyVariant,
) -> Result<Vec<u8>, ProjectionSourcePackError> {
    encode_projection_source_pack(variant, projection_source(None, variant))
}

pub fn encode_projection_source_pack(
    variant: CudaQ4Q8BodyVariant,
    source: String,
) -> Result<Vec<u8>, ProjectionSourcePackError> {
    let source_bytes = source.as_bytes();
    if source_bytes.is_empty() {
        return Err(ProjectionSourcePackError::EmptySource);
    }
    if source_bytes.len() > PROJECTION_SOURCE_PACK_MAX_SOURCE_BYTES {
        return Err(ProjectionSourcePackError::SourceTooLarge(
            source_bytes.len(),
        ));
    }
    let source_len =
        u64::try_from(source_bytes.len()).map_err(|_| ProjectionSourcePackError::LengthOverflow)?;
    let source_sha256: [u8; 32] = Sha256::digest(source_bytes).into();
    let mut output = Vec::with_capacity(PROJECTION_SOURCE_PACK_HEADER_BYTES + source_bytes.len());
    output.extend_from_slice(&PROJECTION_SOURCE_PACK_MAGIC);
    output.extend_from_slice(&PROJECTION_SOURCE_PACK_VERSION.to_le_bytes());
    output.extend_from_slice(&variant.code().to_le_bytes());
    output.extend_from_slice(&source_len.to_le_bytes());
    output.extend_from_slice(&source_sha256);
    output.extend_from_slice(source_bytes);
    Ok(output)
}

pub fn decode_projection_source_pack(
    bytes: &[u8],
) -> Result<ProjectionSourcePack, ProjectionSourcePackError> {
    if bytes.len() < PROJECTION_SOURCE_PACK_HEADER_BYTES {
        return Err(ProjectionSourcePackError::TooShort);
    }
    if bytes[..8] != PROJECTION_SOURCE_PACK_MAGIC {
        return Err(ProjectionSourcePackError::InvalidMagic);
    }
    let version = u32::from_le_bytes(bytes[8..12].try_into().expect("fixed version bytes"));
    if version != PROJECTION_SOURCE_PACK_VERSION {
        return Err(ProjectionSourcePackError::UnsupportedVersion(version));
    }
    let variant_code = u32::from_le_bytes(bytes[12..16].try_into().expect("fixed variant bytes"));
    let variant = CudaQ4Q8BodyVariant::from_code(variant_code)
        .ok_or(ProjectionSourcePackError::InvalidVariant(variant_code))?;
    let declared_u64 = u64::from_le_bytes(bytes[16..24].try_into().expect("fixed length bytes"));
    let declared =
        usize::try_from(declared_u64).map_err(|_| ProjectionSourcePackError::LengthOverflow)?;
    if declared == 0 {
        return Err(ProjectionSourcePackError::EmptySource);
    }
    if declared > PROJECTION_SOURCE_PACK_MAX_SOURCE_BYTES {
        return Err(ProjectionSourcePackError::SourceTooLarge(declared));
    }
    let actual = bytes.len() - PROJECTION_SOURCE_PACK_HEADER_BYTES;
    if declared != actual {
        return Err(ProjectionSourcePackError::LengthMismatch { declared, actual });
    }
    let expected_sha256: [u8; 32] = bytes[24..56].try_into().expect("fixed digest bytes");
    let source_bytes = &bytes[PROJECTION_SOURCE_PACK_HEADER_BYTES..];
    let actual_sha256: [u8; 32] = Sha256::digest(source_bytes).into();
    if actual_sha256 != expected_sha256 {
        return Err(ProjectionSourcePackError::SourceSha256Mismatch);
    }
    let source = std::str::from_utf8(source_bytes)
        .map_err(|_| ProjectionSourcePackError::InvalidUtf8)?
        .to_owned();
    Ok(ProjectionSourcePack {
        variant,
        source_sha256: actual_sha256,
        source,
    })
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut output = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write;
        let _ = write!(output, "{byte:02x}");
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn complete_variants_round_trip_with_exact_source() {
        for variant in [
            CudaQ4Q8BodyVariant::Reference,
            CudaQ4Q8BodyVariant::Optimized,
            CudaQ4Q8BodyVariant::Pb1VectorHeaders,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMultiwarpDown,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMultiwarpFfn4x128,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersRowPair,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersRowPairFfn,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersRowPairQ8Sums,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfn4x128,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixer4x128,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttention4x128,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionBroadcast4x128,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionIndex32_4x128,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionBranchlessFactors4x128,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionNarrowHeaders4x128,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionFastMath4x128,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionFusedNormQ8_4x128,
        ] {
            let encoded = build_projection_source_pack(variant).unwrap();
            let decoded = decode_projection_source_pack(&encoded).unwrap();
            assert_eq!(decoded.variant, variant);
            assert_eq!(decoded.source, projection_source(None, variant));
            let expected_sha256: [u8; 32] = Sha256::digest(decoded.source.as_bytes()).into();
            assert_eq!(decoded.source_sha256, expected_sha256);
        }
    }

    #[test]
    fn corruption_and_trailing_bytes_fail_closed() {
        let encoded = build_projection_source_pack(CudaQ4Q8BodyVariant::Pb1VectorHeaders).unwrap();
        let mut corrupt = encoded.clone();
        let last = corrupt.len() - 1;
        corrupt[last] ^= 1;
        assert_eq!(
            decode_projection_source_pack(&corrupt),
            Err(ProjectionSourcePackError::SourceSha256Mismatch)
        );

        let mut trailing = encoded;
        trailing.push(0);
        assert!(matches!(
            decode_projection_source_pack(&trailing),
            Err(ProjectionSourcePackError::LengthMismatch { .. })
        ));
    }

    #[test]
    fn invalid_variant_is_rejected_before_source_use() {
        let mut encoded = build_projection_source_pack(CudaQ4Q8BodyVariant::Reference).unwrap();
        encoded[12..16].copy_from_slice(&99u32.to_le_bytes());
        assert_eq!(
            decode_projection_source_pack(&encoded),
            Err(ProjectionSourcePackError::InvalidVariant(99))
        );
    }
}
