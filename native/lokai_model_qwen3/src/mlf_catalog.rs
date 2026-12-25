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

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct MlfSourceSpec {
    pub plan_slot: u64,
    pub relative_path: String,
    pub expected_tensor_name: String,
    pub source_artifact_sha256: [u8; 32],
    pub payload_slice: Option<MlfPayloadSlice>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MlfPayloadSlice {
    pub offset_bytes: u64,
    pub length_bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct MlfTensorHeader {
    pub version: u16,
    pub dtype: u8,
    pub tensor_name: String,
    pub shard_index: u32,
    pub source_file_offset: u64,
    pub payload_bytes: u64,
    pub shape: Vec<u64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct MlfTensorCoordinate {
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

#[derive(Clone, Debug)]
pub(crate) struct MlfSourceCatalog {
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
            let path = pack_root
                .join(Path::new(&spec.relative_path))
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
            catalog_sha256,
            entries,
        })
    }

    pub fn catalog_sha256(&self) -> [u8; 32] {
        self.catalog_sha256
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn resolve(&self, plan_slot: u64) -> Result<&MlfTensorCoordinate, MlfSourceError> {
        self.entries
            .get(&plan_slot)
            .ok_or(MlfSourceError::UnknownPlanSlot(plan_slot))
    }
}

#[derive(Debug)]
pub(crate) enum MlfSourceError {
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
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PackRoot { source } => write!(formatter, "pack root: {source}"),
            Self::InvalidRelativePath(path) => write!(formatter, "invalid relative path: {path}"),
            Self::PathEscapesPack(path) => write!(formatter, "path escapes pack: {path}"),
            Self::DuplicatePlanSlot(slot) => write!(formatter, "duplicate plan slot: {slot}"),
            Self::EmptyCatalog => write!(formatter, "empty MLF source catalog"),
            Self::SourceOpen {
                relative_path,
                source,
            } => write!(formatter, "open {relative_path}: {source}"),
            Self::SourceMetadata {
                relative_path,
                source,
            } => write!(formatter, "metadata {relative_path}: {source}"),
            Self::SourceRead {
                relative_path,
                source,
            } => write!(formatter, "read {relative_path}: {source}"),
            Self::InvalidMagic(path) => write!(formatter, "invalid MLF magic: {path}"),
            Self::TensorNameTooLong(bytes) => {
                write!(formatter, "invalid tensor-name length: {bytes}")
            }
            Self::ShapeRankTooLarge(rank) => write!(formatter, "invalid shape rank: {rank}"),
            Self::InvalidTensorName(path) => write!(formatter, "invalid tensor name: {path}"),
            Self::TensorNameMismatch { expected, actual } => {
                write!(formatter, "tensor name mismatch: {actual} != {expected}")
            }
            Self::PayloadRangeOverflow(slot) => {
                write!(formatter, "payload range overflow at plan slot {slot}")
            }
            Self::EmptyPayloadSlice(slot) => {
                write!(formatter, "empty payload slice at plan slot {slot}")
            }
            Self::PayloadSliceOutOfBounds {
                plan_slot,
                source_end,
                tensor_payload_end,
            } => write!(
                formatter,
                "payload slice out of bounds at plan slot {plan_slot}: {source_end} > {tensor_payload_end}"
            ),
            Self::PayloadOutOfBounds {
                plan_slot,
                payload_end,
                file_bytes,
            } => write!(
                formatter,
                "payload out of bounds at plan slot {plan_slot}: {payload_end} > {file_bytes}"
            ),
            Self::UnknownPlanSlot(slot) => write!(formatter, "unknown plan slot: {slot}"),
        }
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
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    static TEMP_PACK_SEQUENCE: AtomicU64 = AtomicU64::new(0);

    fn temp_pack() -> PathBuf {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let sequence = TEMP_PACK_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "lokai_qwen3_cpu_mlf_catalog_{}_{}_{}",
            std::process::id(),
            nonce,
            sequence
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

    fn source_spec(relative_path: &str, tensor_name: &str) -> MlfSourceSpec {
        MlfSourceSpec {
            plan_slot: 41,
            relative_path: relative_path.into(),
            expected_tensor_name: tensor_name.into(),
            source_artifact_sha256: [9; 32],
            payload_slice: None,
        }
    }

    #[test]
    fn binds_validated_mlf_coordinate() {
        let root = temp_pack();
        write_mlf(&root.join("weight.mlf"), "blk.0.weight", &[1, 2, 3, 4]);
        let catalog =
            MlfSourceCatalog::open(&root, [7; 32], [source_spec("weight.mlf", "blk.0.weight")])
                .unwrap();
        let coordinate = catalog.resolve(41).unwrap();
        assert_eq!(coordinate.header.shape, vec![2, 3]);
        assert_eq!(coordinate.source_end - coordinate.source_offset, 4);
        assert_ne!(catalog.catalog_sha256(), [0; 32]);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn rejects_path_escape_and_payload_overrun() {
        let root = temp_pack();
        assert!(matches!(
            MlfSourceCatalog::open(&root, [1; 32], [source_spec("../outside.mlf", "x")]),
            Err(MlfSourceError::InvalidRelativePath(_))
        ));
        write_mlf(&root.join("short.mlf"), "x", &[1, 2]);
        let mut bytes = fs::read(root.join("short.mlf")).unwrap();
        bytes[22..30].copy_from_slice(&100u64.to_le_bytes());
        fs::write(root.join("short.mlf"), bytes).unwrap();
        assert!(matches!(
            MlfSourceCatalog::open(&root, [1; 32], [source_spec("short.mlf", "x")]),
            Err(MlfSourceError::PayloadOutOfBounds { .. })
        ));
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn rejects_tensor_name_mismatch() {
        let root = temp_pack();
        write_mlf(&root.join("weight.mlf"), "actual", &[1, 2]);
        assert!(matches!(
            MlfSourceCatalog::open(&root, [1; 32], [source_spec("weight.mlf", "expected")]),
            Err(MlfSourceError::TensorNameMismatch { .. })
        ));
        fs::remove_dir_all(root).unwrap();
    }
}
