use crate::{DemandAuthority, SourceDemand};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fmt;
use std::fs::File;
use std::io::{self, Read};
use std::path::{Component, Path, PathBuf};

const MLF_FIXED_HEADER_BYTES: usize = 32;
const MAX_TENSOR_NAME_BYTES: usize = 16 * 1024;
const MAX_SHAPE_DIMS: usize = 32;
const SOURCE_ID_DOMAIN: &[u8] = b"lokai.mlf.source.identity.v1\0";
const CATALOG_ID_DOMAIN: &[u8] = b"lokai.mlf.source.catalog.v1\0";

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MlfSourceSpec {
    pub plan_slot: u64,
    /// Path below the admitted pack root. Absolute and parent paths fail closed.
    pub relative_path: String,
    pub expected_tensor_name: String,
    /// Hash asserted by the signed source manifest admitted by Phase A.
    pub source_artifact_sha256: [u8; 32],
    /// Optional exact byte slice within the MLF payload, used for expert and
    /// other granular source demands. None binds the complete tensor payload.
    pub payload_slice: Option<MlfPayloadSlice>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MlfPayloadSlice {
    pub offset_bytes: u64,
    pub length_bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MlfTensorHeader {
    pub version: u16,
    pub dtype: u8,
    pub tensor_name: String,
    pub shard_index: u32,
    pub source_file_offset: u64,
    pub payload_bytes: u64,
    pub shape: Vec<u64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MlfTensorCoordinate {
    pub plan_slot: u64,
    pub path: PathBuf,
    pub relative_path: String,
    pub header: MlfTensorHeader,
    pub tensor_payload_offset: u64,
    pub tensor_payload_end: u64,
    pub source_offset: u64,
    pub source_end: u64,
    pub file_bytes: u64,
    pub source_artifact_sha256: [u8; 32],
    pub identity_sha256: [u8; 32],
}

impl MlfTensorCoordinate {
    pub fn demand(&self) -> SourceDemand {
        SourceDemand {
            identity_sha256: self.identity_sha256,
            plan_slot: self.plan_slot,
            source_bytes: self.source_end - self.source_offset,
            authority: DemandAuthority::Exact,
        }
    }
}

#[derive(Clone, Debug)]
pub struct MlfSourceCatalog {
    pack_root: PathBuf,
    admitted_manifest_sha256: [u8; 32],
    catalog_sha256: [u8; 32],
    entries: BTreeMap<u64, MlfTensorCoordinate>,
}

impl MlfSourceCatalog {
    pub fn open(
        pack_root: impl AsRef<Path>,
        admitted_manifest_sha256: [u8; 32],
        specs: impl IntoIterator<Item = MlfSourceSpec>,
    ) -> Result<Self, MlfSourceError> {
        let pack_root = pack_root
            .as_ref()
            .canonicalize()
            .map_err(|source| MlfSourceError::PackRoot { source })?;
        let mut entries = BTreeMap::new();

        for spec in specs {
            validate_relative_path(&spec.relative_path)?;
            if entries.contains_key(&spec.plan_slot) {
                return Err(MlfSourceError::DuplicatePlanSlot(spec.plan_slot));
            }
            let joined = pack_root.join(Path::new(&spec.relative_path));
            let path = joined
                .canonicalize()
                .map_err(|source| MlfSourceError::SourceOpen {
                    relative_path: spec.relative_path.clone(),
                    source,
                })?;
            if !path.starts_with(&pack_root) {
                return Err(MlfSourceError::PathEscapesPack(spec.relative_path));
            }
            let mut file = File::open(&path).map_err(|source| MlfSourceError::SourceOpen {
                relative_path: spec.relative_path.clone(),
                source,
            })?;
            let file_bytes = file
                .metadata()
                .map_err(|source| MlfSourceError::SourceMetadata {
                    relative_path: spec.relative_path.clone(),
                    source,
                })?
                .len();
            let (header, payload_offset) = read_header(&mut file, &spec.relative_path)?;
            if header.tensor_name != spec.expected_tensor_name {
                return Err(MlfSourceError::TensorNameMismatch {
                    expected: spec.expected_tensor_name,
                    actual: header.tensor_name,
                });
            }
            let tensor_payload_end = payload_offset
                .checked_add(header.payload_bytes)
                .ok_or(MlfSourceError::PayloadRangeOverflow(spec.plan_slot))?;
            if tensor_payload_end > file_bytes {
                return Err(MlfSourceError::PayloadOutOfBounds {
                    plan_slot: spec.plan_slot,
                    payload_end: tensor_payload_end,
                    file_bytes,
                });
            }
            let (source_offset, source_end) = source_range(
                spec.plan_slot,
                payload_offset,
                tensor_payload_end,
                spec.payload_slice,
            )?;
            let identity_sha256 = source_identity(
                admitted_manifest_sha256,
                &spec,
                &header,
                payload_offset,
                tensor_payload_end,
                source_offset,
                source_end,
            );
            entries.insert(
                spec.plan_slot,
                MlfTensorCoordinate {
                    plan_slot: spec.plan_slot,
                    path,
                    relative_path: spec.relative_path,
                    header,
                    tensor_payload_offset: payload_offset,
                    tensor_payload_end,
                    source_offset,
                    source_end,
                    file_bytes,
                    source_artifact_sha256: spec.source_artifact_sha256,
                    identity_sha256,
                },
            );
        }
        if entries.is_empty() {
            return Err(MlfSourceError::EmptyCatalog);
        }
        let catalog_sha256 = catalog_identity(admitted_manifest_sha256, &entries);
        Ok(Self {
            pack_root,
            admitted_manifest_sha256,
            catalog_sha256,
            entries,
        })
    }

    pub fn pack_root(&self) -> &Path {
        &self.pack_root
    }

    pub fn admitted_manifest_sha256(&self) -> [u8; 32] {
        self.admitted_manifest_sha256
    }

    pub fn catalog_sha256(&self) -> [u8; 32] {
        self.catalog_sha256
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn resolve(&self, plan_slot: u64) -> Result<&MlfTensorCoordinate, MlfSourceError> {
        self.entries
            .get(&plan_slot)
            .ok_or(MlfSourceError::UnknownPlanSlot(plan_slot))
    }

    pub fn demand(&self, plan_slot: u64) -> Result<SourceDemand, MlfSourceError> {
        Ok(self.resolve(plan_slot)?.demand())
    }
}

#[derive(Debug)]
pub enum MlfSourceError {
    PackRoot {
        source: io::Error,
    },
    InvalidRelativePath(String),
    PathEscapesPack(String),
    DuplicatePlanSlot(u64),
    EmptyCatalog,
    SourceOpen {
        relative_path: String,
        source: io::Error,
    },
    SourceMetadata {
        relative_path: String,
        source: io::Error,
    },
    SourceRead {
        relative_path: String,
        source: io::Error,
    },
    HeaderTooSmall {
        actual: usize,
        minimum: usize,
    },
    HeaderTruncated {
        actual: usize,
        required: usize,
    },
    InvalidMagic(String),
    TensorNameTooLong(usize),
    ShapeRankTooLarge(usize),
    InvalidTensorName(String),
    TensorNameMismatch {
        expected: String,
        actual: String,
    },
    PayloadRangeOverflow(u64),
    EmptyPayloadSlice(u64),
    PayloadSliceOutOfBounds {
        plan_slot: u64,
        source_end: u64,
        tensor_payload_end: u64,
    },
    PayloadOutOfBounds {
        plan_slot: u64,
        payload_end: u64,
        file_bytes: u64,
    },
    UnknownPlanSlot(u64),
}

impl fmt::Display for MlfSourceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for MlfSourceError {}

fn validate_relative_path(relative_path: &str) -> Result<(), MlfSourceError> {
    let path = Path::new(relative_path);
    if relative_path.is_empty()
        || path.is_absolute()
        || path
            .components()
            .any(|component| !matches!(component, Component::Normal(_)))
    {
        return Err(MlfSourceError::InvalidRelativePath(
            relative_path.to_string(),
        ));
    }
    Ok(())
}

fn read_header(
    file: &mut File,
    relative_path: &str,
) -> Result<(MlfTensorHeader, u64), MlfSourceError> {
    let mut fixed = [0u8; MLF_FIXED_HEADER_BYTES];
    file.read_exact(&mut fixed)
        .map_err(|source| MlfSourceError::SourceRead {
            relative_path: relative_path.to_string(),
            source,
        })?;
    if &fixed[0..4] != b"MLF1" {
        return Err(MlfSourceError::InvalidMagic(relative_path.to_string()));
    }
    let version = u16::from_le_bytes([fixed[4], fixed[5]]);
    let dtype = fixed[6];
    let name_len = u16::from_le_bytes([fixed[8], fixed[9]]) as usize;
    let shard_index = u32::from_le_bytes(fixed[10..14].try_into().expect("fixed slice"));
    let source_file_offset = u64::from_le_bytes(fixed[14..22].try_into().expect("fixed slice"));
    let payload_bytes = u64::from_le_bytes(fixed[22..30].try_into().expect("fixed slice"));
    let shape_dims = u16::from_le_bytes([fixed[30], fixed[31]]) as usize;
    if name_len == 0 || name_len > MAX_TENSOR_NAME_BYTES {
        return Err(MlfSourceError::TensorNameTooLong(name_len));
    }
    if shape_dims == 0 || shape_dims > MAX_SHAPE_DIMS {
        return Err(MlfSourceError::ShapeRankTooLarge(shape_dims));
    }
    let mut shape_bytes = vec![0u8; shape_dims * 8];
    file.read_exact(&mut shape_bytes)
        .map_err(|source| MlfSourceError::SourceRead {
            relative_path: relative_path.to_string(),
            source,
        })?;
    let shape = shape_bytes
        .chunks_exact(8)
        .map(|chunk| u64::from_le_bytes(chunk.try_into().expect("exact chunk")))
        .collect();
    let mut name_bytes = vec![0u8; name_len];
    file.read_exact(&mut name_bytes)
        .map_err(|source| MlfSourceError::SourceRead {
            relative_path: relative_path.to_string(),
            source,
        })?;
    let tensor_name = String::from_utf8(name_bytes)
        .map_err(|_| MlfSourceError::InvalidTensorName(relative_path.to_string()))?;
    let payload_offset = (MLF_FIXED_HEADER_BYTES as u64)
        .checked_add((shape_dims as u64) * 8)
        .and_then(|value| value.checked_add(name_len as u64))
        .ok_or(MlfSourceError::PayloadRangeOverflow(0))?;
    Ok((
        MlfTensorHeader {
            version,
            dtype,
            tensor_name,
            shard_index,
            source_file_offset,
            payload_bytes,
            shape,
        },
        payload_offset,
    ))
}

/// Parse an MLF header from an already mapped or read byte range without
/// touching payload bytes. This is shared by legacy paths during extraction.
pub fn parse_mlf_header_bytes(bytes: &[u8]) -> Result<(MlfTensorHeader, u64), MlfSourceError> {
    parse_header(bytes, false)
}

/// A scalar is rank zero, not a one-element vector. Matrix readers must still reject it.
pub fn parse_mlf_scalar_header_bytes(bytes: &[u8]) -> Result<(MlfTensorHeader, u64), MlfSourceError> {
    parse_header(bytes, true)
}

fn parse_header(bytes: &[u8], scalar: bool) -> Result<(MlfTensorHeader, u64), MlfSourceError> {
    if bytes.len() < MLF_FIXED_HEADER_BYTES {
        return Err(MlfSourceError::HeaderTooSmall {
            actual: bytes.len(),
            minimum: MLF_FIXED_HEADER_BYTES,
        });
    }
    if &bytes[0..4] != b"MLF1" {
        return Err(MlfSourceError::InvalidMagic("memory".into()));
    }
    let version = u16::from_le_bytes([bytes[4], bytes[5]]);
    let dtype = bytes[6];
    let name_len = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
    let shard_index = u32::from_le_bytes(bytes[10..14].try_into().expect("fixed slice"));
    let source_file_offset = u64::from_le_bytes(bytes[14..22].try_into().expect("fixed slice"));
    let payload_bytes = u64::from_le_bytes(bytes[22..30].try_into().expect("fixed slice"));
    let shape_dims = u16::from_le_bytes([bytes[30], bytes[31]]) as usize;
    if name_len == 0 || name_len > MAX_TENSOR_NAME_BYTES {
        return Err(MlfSourceError::TensorNameTooLong(name_len));
    }
    if (shape_dims == 0) != scalar || shape_dims > MAX_SHAPE_DIMS {
        return Err(MlfSourceError::ShapeRankTooLarge(shape_dims));
    }
    let shape_bytes = shape_dims
        .checked_mul(8)
        .ok_or(MlfSourceError::HeaderTruncated {
            actual: bytes.len(),
            required: usize::MAX,
        })?;
    let name_start =
        MLF_FIXED_HEADER_BYTES
            .checked_add(shape_bytes)
            .ok_or(MlfSourceError::HeaderTruncated {
                actual: bytes.len(),
                required: usize::MAX,
            })?;
    let payload_offset =
        name_start
            .checked_add(name_len)
            .ok_or(MlfSourceError::HeaderTruncated {
                actual: bytes.len(),
                required: usize::MAX,
            })?;
    if payload_offset > bytes.len() {
        return Err(MlfSourceError::HeaderTruncated {
            actual: bytes.len(),
            required: payload_offset,
        });
    }
    let shape = bytes[MLF_FIXED_HEADER_BYTES..name_start]
        .chunks_exact(8)
        .map(|chunk| u64::from_le_bytes(chunk.try_into().expect("exact chunk")))
        .collect();
    let tensor_name = String::from_utf8(bytes[name_start..payload_offset].to_vec())
        .map_err(|_| MlfSourceError::InvalidTensorName("memory".into()))?;
    Ok((
        MlfTensorHeader {
            version,
            dtype,
            tensor_name,
            shard_index,
            source_file_offset,
            payload_bytes,
            shape,
        },
        payload_offset as u64,
    ))
}

fn source_identity(
    admitted_manifest_sha256: [u8; 32],
    spec: &MlfSourceSpec,
    header: &MlfTensorHeader,
    payload_offset: u64,
    tensor_payload_end: u64,
    source_offset: u64,
    source_end: u64,
) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(SOURCE_ID_DOMAIN);
    hasher.update(admitted_manifest_sha256);
    hasher.update(spec.plan_slot.to_le_bytes());
    hash_bytes(&mut hasher, spec.relative_path.as_bytes());
    hasher.update(spec.source_artifact_sha256);
    hasher.update(header.version.to_le_bytes());
    hasher.update([header.dtype]);
    hash_bytes(&mut hasher, header.tensor_name.as_bytes());
    hasher.update(header.shard_index.to_le_bytes());
    hasher.update(header.source_file_offset.to_le_bytes());
    hasher.update(header.payload_bytes.to_le_bytes());
    hasher.update((header.shape.len() as u64).to_le_bytes());
    for dim in &header.shape {
        hasher.update(dim.to_le_bytes());
    }
    hasher.update(payload_offset.to_le_bytes());
    hasher.update(tensor_payload_end.to_le_bytes());
    hasher.update(source_offset.to_le_bytes());
    hasher.update(source_end.to_le_bytes());
    hasher.finalize().into()
}

fn source_range(
    plan_slot: u64,
    tensor_payload_offset: u64,
    tensor_payload_end: u64,
    payload_slice: Option<MlfPayloadSlice>,
) -> Result<(u64, u64), MlfSourceError> {
    let Some(payload_slice) = payload_slice else {
        return Ok((tensor_payload_offset, tensor_payload_end));
    };
    if payload_slice.length_bytes == 0 {
        return Err(MlfSourceError::EmptyPayloadSlice(plan_slot));
    }
    let source_offset = tensor_payload_offset
        .checked_add(payload_slice.offset_bytes)
        .ok_or(MlfSourceError::PayloadRangeOverflow(plan_slot))?;
    let source_end = source_offset
        .checked_add(payload_slice.length_bytes)
        .ok_or(MlfSourceError::PayloadRangeOverflow(plan_slot))?;
    if source_end > tensor_payload_end {
        return Err(MlfSourceError::PayloadSliceOutOfBounds {
            plan_slot,
            source_end,
            tensor_payload_end,
        });
    }
    Ok((source_offset, source_end))
}

fn catalog_identity(
    admitted_manifest_sha256: [u8; 32],
    entries: &BTreeMap<u64, MlfTensorCoordinate>,
) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(CATALOG_ID_DOMAIN);
    hasher.update(admitted_manifest_sha256);
    hasher.update((entries.len() as u64).to_le_bytes());
    for (slot, entry) in entries {
        hasher.update(slot.to_le_bytes());
        hasher.update(entry.identity_sha256);
    }
    hasher.finalize().into()
}

fn hash_bytes(hasher: &mut Sha256, bytes: &[u8]) {
    hasher.update((bytes.len() as u64).to_le_bytes());
    hasher.update(bytes);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_pack() -> PathBuf {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "lokai_mlf_catalog_{}_{}",
            std::process::id(),
            nonce
        ));
        fs::create_dir_all(&root).unwrap();
        root
    }

    fn write_mlf(path: &Path, name: &str, payload: &[u8]) {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"MLF1");
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.push(2);
        bytes.push(0);
        bytes.extend_from_slice(&(name.len() as u16).to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&11u64.to_le_bytes());
        bytes.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&2u16.to_le_bytes());
        bytes.extend_from_slice(&2u64.to_le_bytes());
        bytes.extend_from_slice(&3u64.to_le_bytes());
        bytes.extend_from_slice(name.as_bytes());
        bytes.extend_from_slice(payload);
        fs::write(path, bytes).unwrap();
    }

    #[test]
    fn binds_exact_plan_slot_to_validated_mlf_coordinate() {
        let root = temp_pack();
        write_mlf(
            &root.join("weight.mlf"),
            "blk.0.ffn_gate.weight",
            &[1, 2, 3, 4],
        );
        let catalog = MlfSourceCatalog::open(
            &root,
            [7; 32],
            [MlfSourceSpec {
                plan_slot: 41,
                relative_path: "weight.mlf".into(),
                expected_tensor_name: "blk.0.ffn_gate.weight".into(),
                source_artifact_sha256: [9; 32],
                payload_slice: Some(MlfPayloadSlice {
                    offset_bytes: 1,
                    length_bytes: 2,
                }),
            }],
        )
        .unwrap();
        let coordinate = catalog.resolve(41).unwrap();
        assert_eq!(coordinate.header.shape, vec![2, 3]);
        assert_eq!(
            coordinate.tensor_payload_end - coordinate.tensor_payload_offset,
            4
        );
        assert_eq!(coordinate.source_end - coordinate.source_offset, 2);
        assert_eq!(catalog.demand(41).unwrap().source_bytes, 2);
        assert_eq!(
            catalog.demand(41).unwrap().authority,
            DemandAuthority::Exact
        );
        assert_ne!(catalog.catalog_sha256(), [0; 32]);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn rejects_path_escape_and_payload_overrun() {
        let root = temp_pack();
        assert!(matches!(
            MlfSourceCatalog::open(
                &root,
                [1; 32],
                [MlfSourceSpec {
                    plan_slot: 1,
                    relative_path: "../outside.mlf".into(),
                    expected_tensor_name: "x".into(),
                    source_artifact_sha256: [2; 32],
                    payload_slice: None,
                }]
            ),
            Err(MlfSourceError::InvalidRelativePath(_))
        ));
        write_mlf(&root.join("short.mlf"), "x", &[1, 2]);
        let mut bytes = fs::read(root.join("short.mlf")).unwrap();
        bytes[22..30].copy_from_slice(&100u64.to_le_bytes());
        fs::write(root.join("short.mlf"), bytes).unwrap();
        assert!(matches!(
            MlfSourceCatalog::open(
                &root,
                [1; 32],
                [MlfSourceSpec {
                    plan_slot: 1,
                    relative_path: "short.mlf".into(),
                    expected_tensor_name: "x".into(),
                    source_artifact_sha256: [2; 32],
                    payload_slice: None,
                }]
            ),
            Err(MlfSourceError::PayloadOutOfBounds { .. })
        ));
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn scalar_header_is_explicit_and_never_a_vector() {
        let mut bytes = [0u8; MLF_FIXED_HEADER_BYTES + 3];
        bytes[..4].copy_from_slice(b"MLF1");
        bytes[4] = 1;
        bytes[6] = 1;
        bytes[8] = 1;
        bytes[22] = 2;
        bytes[MLF_FIXED_HEADER_BYTES] = b'x';
        assert!(parse_mlf_header_bytes(&bytes).is_err());
        let (header, offset) = parse_mlf_scalar_header_bytes(&bytes).unwrap();
        assert!(header.shape.is_empty());
        assert_eq!(header.tensor_name, "x");
        assert_eq!(offset + 2, bytes.len() as u64);
        assert!(parse_mlf_scalar_header_bytes(&bytes[..MLF_FIXED_HEADER_BYTES]).is_err());
        bytes[30] = 1;
        assert!(parse_mlf_scalar_header_bytes(&bytes).is_err());
    }

    #[test]
    fn mapped_header_parser_fails_closed_on_truncation() {
        assert!(matches!(
            parse_mlf_header_bytes(b"MLF1"),
            Err(MlfSourceError::HeaderTooSmall { .. })
        ));
        let root = temp_pack();
        write_mlf(&root.join("mapped.mlf"), "mapped.tensor", &[1, 2]);
        let bytes = fs::read(root.join("mapped.mlf")).unwrap();
        let (header, payload_offset) = parse_mlf_header_bytes(&bytes).unwrap();
        assert_eq!(header.tensor_name, "mapped.tensor");
        assert_eq!(payload_offset + header.payload_bytes, bytes.len() as u64);
        assert!(matches!(
            parse_mlf_header_bytes(&bytes[..payload_offset as usize - 1]),
            Err(MlfSourceError::HeaderTruncated { .. })
        ));
        fs::remove_dir_all(root).unwrap();
    }
}
