//! Content-addressed private development pack for the Q1/Q8 FFN CUDA body.
//!
//! The pack is an iteration boundary, not a distribution format. Protected
//! releases should ship signed precompiled material rather than plaintext CUDA.

use sha2::{Digest, Sha256};
use std::fmt;

pub const Q1_Q8_FFN_SOURCE_PACK_MAGIC: [u8; 8] = *b"LOKQ1F1\0";
pub const Q1_Q8_FFN_SOURCE_PACK_VERSION: u32 = 1;
pub const Q1_Q8_FFN_SOURCE_PACK_HEADER_BYTES: usize = 8 + 4 + 8 + 32;
pub const Q1_Q8_FFN_SOURCE_PACK_MAX_SOURCE_BYTES: usize = 2 * 1024 * 1024;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Q1Q8FfnSourcePack {
    pub source_sha256: [u8; 32],
    pub source: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Q1Q8FfnSourcePackError {
    TooShort,
    InvalidMagic,
    UnsupportedVersion(u32),
    EmptySource,
    SourceTooLarge(usize),
    LengthOverflow,
    LengthMismatch { declared: usize, actual: usize },
    InvalidUtf8,
    SourceSha256Mismatch,
}

impl fmt::Display for Q1Q8FfnSourcePackError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for Q1Q8FfnSourcePackError {}

pub fn encode_q1_q8_ffn_source_pack(source: String) -> Result<Vec<u8>, Q1Q8FfnSourcePackError> {
    let source_bytes = source.as_bytes();
    if source_bytes.is_empty() {
        return Err(Q1Q8FfnSourcePackError::EmptySource);
    }
    if source_bytes.len() > Q1_Q8_FFN_SOURCE_PACK_MAX_SOURCE_BYTES {
        return Err(Q1Q8FfnSourcePackError::SourceTooLarge(source_bytes.len()));
    }
    let source_len =
        u64::try_from(source_bytes.len()).map_err(|_| Q1Q8FfnSourcePackError::LengthOverflow)?;
    let source_sha256: [u8; 32] = Sha256::digest(source_bytes).into();
    let mut output = Vec::with_capacity(Q1_Q8_FFN_SOURCE_PACK_HEADER_BYTES + source_bytes.len());
    output.extend_from_slice(&Q1_Q8_FFN_SOURCE_PACK_MAGIC);
    output.extend_from_slice(&Q1_Q8_FFN_SOURCE_PACK_VERSION.to_le_bytes());
    output.extend_from_slice(&source_len.to_le_bytes());
    output.extend_from_slice(&source_sha256);
    output.extend_from_slice(source_bytes);
    Ok(output)
}

pub fn decode_q1_q8_ffn_source_pack(
    bytes: &[u8],
) -> Result<Q1Q8FfnSourcePack, Q1Q8FfnSourcePackError> {
    if bytes.len() < Q1_Q8_FFN_SOURCE_PACK_HEADER_BYTES {
        return Err(Q1Q8FfnSourcePackError::TooShort);
    }
    if bytes[..8] != Q1_Q8_FFN_SOURCE_PACK_MAGIC {
        return Err(Q1Q8FfnSourcePackError::InvalidMagic);
    }
    let version = u32::from_le_bytes(bytes[8..12].try_into().expect("fixed version bytes"));
    if version != Q1_Q8_FFN_SOURCE_PACK_VERSION {
        return Err(Q1Q8FfnSourcePackError::UnsupportedVersion(version));
    }
    let declared_u64 = u64::from_le_bytes(bytes[12..20].try_into().expect("fixed length bytes"));
    let declared =
        usize::try_from(declared_u64).map_err(|_| Q1Q8FfnSourcePackError::LengthOverflow)?;
    if declared == 0 {
        return Err(Q1Q8FfnSourcePackError::EmptySource);
    }
    if declared > Q1_Q8_FFN_SOURCE_PACK_MAX_SOURCE_BYTES {
        return Err(Q1Q8FfnSourcePackError::SourceTooLarge(declared));
    }
    let actual = bytes.len() - Q1_Q8_FFN_SOURCE_PACK_HEADER_BYTES;
    if declared != actual {
        return Err(Q1Q8FfnSourcePackError::LengthMismatch { declared, actual });
    }
    let expected_sha256: [u8; 32] = bytes[20..52].try_into().expect("fixed digest bytes");
    let source_bytes = &bytes[Q1_Q8_FFN_SOURCE_PACK_HEADER_BYTES..];
    let actual_sha256: [u8; 32] = Sha256::digest(source_bytes).into();
    if actual_sha256 != expected_sha256 {
        return Err(Q1Q8FfnSourcePackError::SourceSha256Mismatch);
    }
    let source = std::str::from_utf8(source_bytes)
        .map_err(|_| Q1Q8FfnSourcePackError::InvalidUtf8)?
        .to_owned();
    Ok(Q1Q8FfnSourcePack {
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
    fn source_round_trips_with_exact_identity() {
        let source = "extern \"C\" __global__ void q1_q8_pair() {}\n".to_owned();
        let encoded = encode_q1_q8_ffn_source_pack(source.clone()).unwrap();
        let decoded = decode_q1_q8_ffn_source_pack(&encoded).unwrap();
        assert_eq!(decoded.source, source);
        let expected: [u8; 32] = Sha256::digest(source.as_bytes()).into();
        assert_eq!(decoded.source_sha256, expected);
    }

    #[test]
    fn corruption_and_trailing_bytes_fail_closed() {
        let encoded = encode_q1_q8_ffn_source_pack("kernel".to_owned()).unwrap();
        let mut corrupt = encoded.clone();
        *corrupt.last_mut().unwrap() ^= 1;
        assert_eq!(
            decode_q1_q8_ffn_source_pack(&corrupt),
            Err(Q1Q8FfnSourcePackError::SourceSha256Mismatch)
        );

        let mut trailing = encoded;
        trailing.push(0);
        assert!(matches!(
            decode_q1_q8_ffn_source_pack(&trailing),
            Err(Q1Q8FfnSourcePackError::LengthMismatch { .. })
        ));
    }

    #[test]
    fn empty_and_oversized_sources_are_rejected() {
        assert_eq!(
            encode_q1_q8_ffn_source_pack(String::new()),
            Err(Q1Q8FfnSourcePackError::EmptySource)
        );
        assert!(matches!(
            encode_q1_q8_ffn_source_pack("x".repeat(Q1_Q8_FFN_SOURCE_PACK_MAX_SOURCE_BYTES + 1)),
            Err(Q1Q8FfnSourcePackError::SourceTooLarge(_))
        ));
    }
}
