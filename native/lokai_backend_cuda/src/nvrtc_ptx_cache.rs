//! Private content-addressed cache for NVRTC PTX artifacts.
//!
//! This cache removes compiler startup from fresh runtime processes without
//! weakening source identity. Entries are bound to the cache ABI, module
//! label, complete CUDA source, NVRTC options, and target architecture carried
//! by those options. The cache is opt-in and its plaintext PTX must not be
//! shipped as a public artifact.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::{File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

const MAGIC: &[u8; 8] = b"LKPTX02\0";
const HEADER_BYTES: usize = 80;
const MAX_PTX_BYTES: usize = 64 * 1024 * 1024;
const DEFAULT_ABI: &str = "lokai_nvrtc_ptx_cache_v2";

static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);
static WRITES: AtomicU64 = AtomicU64::new(0);
static READ_BYTES: AtomicU64 = AtomicU64::new(0);
static INVALID_ENTRIES: AtomicU64 = AtomicU64::new(0);
static IO_ERRORS: AtomicU64 = AtomicU64::new(0);
static TEMP_SEQUENCE: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct NvrtcPtxCacheSnapshot {
    pub requested: bool,
    pub strict: bool,
    pub hits: u64,
    pub misses: u64,
    pub writes: u64,
    pub read_bytes: u64,
    pub invalid_entries: u64,
    pub io_errors: u64,
}

pub fn enabled() -> bool {
    env_bool("LOKAI_ENGINE_NVRTC_PTX_DISK_CACHE")
}

pub fn strict_enabled() -> bool {
    env_bool("LOKAI_ENGINE_NVRTC_PTX_DISK_CACHE_STRICT")
}

pub fn snapshot() -> NvrtcPtxCacheSnapshot {
    NvrtcPtxCacheSnapshot {
        requested: enabled(),
        strict: strict_enabled(),
        hits: HITS.load(Ordering::Relaxed),
        misses: MISSES.load(Ordering::Relaxed),
        writes: WRITES.load(Ordering::Relaxed),
        read_bytes: READ_BYTES.load(Ordering::Relaxed),
        invalid_entries: INVALID_ENTRIES.load(Ordering::Relaxed),
        io_errors: IO_ERRORS.load(Ordering::Relaxed),
    }
}

pub fn read(label: &str, source: &[u8], options: &[&[u8]]) -> Result<Option<Vec<u8>>, String> {
    let Some((path, identity)) = cache_path(label, source, options)? else {
        return Ok(None);
    };
    let data = match std::fs::read(&path) {
        Ok(data) => data,
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            MISSES.fetch_add(1, Ordering::Relaxed);
            return Ok(None);
        }
        Err(error) => {
            IO_ERRORS.fetch_add(1, Ordering::Relaxed);
            if strict_enabled() {
                return Err(format!("nvrtc_ptx_cache_read_failed:{error}"));
            }
            MISSES.fetch_add(1, Ordering::Relaxed);
            return Ok(None);
        }
    };
    let Some(ptx) = decode_entry(&identity, &data) else {
        INVALID_ENTRIES.fetch_add(1, Ordering::Relaxed);
        MISSES.fetch_add(1, Ordering::Relaxed);
        if let Err(error) = std::fs::remove_file(&path) {
            IO_ERRORS.fetch_add(1, Ordering::Relaxed);
            if strict_enabled() {
                return Err(format!("nvrtc_ptx_cache_invalid_remove_failed:{error}"));
            }
        }
        return Ok(None);
    };
    HITS.fetch_add(1, Ordering::Relaxed);
    READ_BYTES.fetch_add(ptx.len() as u64, Ordering::Relaxed);
    Ok(Some(ptx))
}

pub fn write(label: &str, source: &[u8], options: &[&[u8]], ptx: &[u8]) -> Result<(), String> {
    let Some((path, identity)) = cache_path(label, source, options)? else {
        return Ok(());
    };
    if ptx.is_empty() || ptx.len() > MAX_PTX_BYTES {
        return Err("nvrtc_ptx_cache_write_invalid_size".into());
    }
    let payload = encode_entry(&identity, ptx);
    let sequence = TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed);
    let temporary = path.with_extension(format!("tmp.{}.{}", std::process::id(), sequence));
    let result = (|| {
        let mut file = open_private_new(&temporary)?;
        file.write_all(&payload)?;
        file.sync_all()?;
        std::fs::rename(&temporary, &path)?;
        set_private_permissions(&path, 0o600)?;
        sync_parent(&path)?;
        Ok::<(), io::Error>(())
    })();
    if let Err(error) = result {
        let _ = std::fs::remove_file(&temporary);
        IO_ERRORS.fetch_add(1, Ordering::Relaxed);
        if strict_enabled() {
            return Err(format!("nvrtc_ptx_cache_write_failed:{error}"));
        }
        return Ok(());
    }
    WRITES.fetch_add(1, Ordering::Relaxed);
    Ok(())
}

fn cache_path(
    label: &str,
    source: &[u8],
    options: &[&[u8]],
) -> Result<Option<(PathBuf, [u8; 32])>, String> {
    if !enabled() {
        return Ok(None);
    }
    let raw = std::env::var("LOKAI_ENGINE_NVRTC_PTX_DISK_CACHE_DIR").unwrap_or_default();
    let root = PathBuf::from(raw.trim());
    if raw.trim().is_empty() || !root.is_absolute() {
        return cache_configuration_failure("nvrtc_ptx_cache_dir_must_be_absolute");
    }
    if let Err(error) = std::fs::create_dir_all(&root) {
        return cache_io_configuration_failure(format!(
            "nvrtc_ptx_cache_create_dir_failed:{error}"
        ));
    }
    if let Err(error) = set_private_permissions(&root, 0o700) {
        return cache_io_configuration_failure(format!(
            "nvrtc_ptx_cache_directory_permissions_failed:{error}"
        ));
    }
    let abi = std::env::var("LOKAI_ENGINE_NVRTC_PTX_DISK_CACHE_ABI")
        .ok()
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| DEFAULT_ABI.to_owned());
    let identity = cache_identity(abi.as_bytes(), label.as_bytes(), source, options);
    let clean_label = label
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() {
                character
            } else {
                '_'
            }
        })
        .take(80)
        .collect::<String>();
    let label = if clean_label.is_empty() {
        "module"
    } else {
        clean_label.as_str()
    };
    Ok(Some((
        root.join(format!("{label}_{}.lokai.ptxcache2", hex(&identity))),
        identity,
    )))
}

fn cache_configuration_failure<T>(message: &str) -> Result<Option<T>, String> {
    if strict_enabled() {
        Err(message.to_owned())
    } else {
        Ok(None)
    }
}

fn cache_io_configuration_failure<T>(message: String) -> Result<Option<T>, String> {
    IO_ERRORS.fetch_add(1, Ordering::Relaxed);
    if strict_enabled() {
        Err(message)
    } else {
        Ok(None)
    }
}

fn cache_identity(abi: &[u8], label: &[u8], source: &[u8], options: &[&[u8]]) -> [u8; 32] {
    let mut digest = Sha256::new();
    update_chunk(&mut digest, abi);
    update_chunk(&mut digest, label);
    update_chunk(&mut digest, source);
    for option in options {
        update_chunk(&mut digest, option);
    }
    digest.finalize().into()
}

fn update_chunk(digest: &mut Sha256, chunk: &[u8]) {
    digest.update((chunk.len() as u64).to_le_bytes());
    digest.update(chunk);
}

fn encode_entry(identity: &[u8; 32], ptx: &[u8]) -> Vec<u8> {
    let payload_hash: [u8; 32] = Sha256::digest(ptx).into();
    let mut payload = Vec::with_capacity(HEADER_BYTES + ptx.len());
    payload.extend_from_slice(MAGIC);
    payload.extend_from_slice(identity);
    payload.extend_from_slice(&(ptx.len() as u64).to_le_bytes());
    payload.extend_from_slice(&payload_hash);
    payload.extend_from_slice(ptx);
    payload
}

fn decode_entry(expected_identity: &[u8; 32], data: &[u8]) -> Option<Vec<u8>> {
    if data.len() < HEADER_BYTES || &data[..8] != MAGIC {
        return None;
    }
    if &data[8..40] != expected_identity {
        return None;
    }
    let ptx_len = u64::from_le_bytes(data[40..48].try_into().ok()?) as usize;
    if ptx_len == 0 || ptx_len > MAX_PTX_BYTES || data.len() != HEADER_BYTES.checked_add(ptx_len)? {
        return None;
    }
    let ptx = &data[HEADER_BYTES..];
    let payload_hash: [u8; 32] = Sha256::digest(ptx).into();
    if data[48..80] != payload_hash {
        return None;
    }
    Some(ptx.to_vec())
}

fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut output = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        output.push(DIGITS[(byte >> 4) as usize] as char);
        output.push(DIGITS[(byte & 0x0f) as usize] as char);
    }
    output
}

fn env_bool(name: &str) -> bool {
    std::env::var(name)
        .ok()
        .map(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

fn open_private_new(path: &Path) -> io::Result<File> {
    let mut options = OpenOptions::new();
    options.create_new(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.mode(0o600);
    }
    options.open(path)
}

fn set_private_permissions(path: &Path, mode: u32) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode))
    }
    #[cfg(not(unix))]
    {
        let _ = (path, mode);
        Ok(())
    }
}

fn sync_parent(path: &Path) -> io::Result<()> {
    let Some(parent) = path.parent() else {
        return Ok(());
    };
    #[cfg(unix)]
    {
        File::open(parent)?.sync_all()
    }
    #[cfg(not(unix))]
    {
        let _ = parent;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_binds_abi_label_source_and_ordered_options() {
        let base = cache_identity(b"abi", b"module", b"source", &[b"a", b"b"]);
        assert_ne!(
            base,
            cache_identity(b"abi2", b"module", b"source", &[b"a", b"b"])
        );
        assert_ne!(
            base,
            cache_identity(b"abi", b"module2", b"source", &[b"a", b"b"])
        );
        assert_ne!(
            base,
            cache_identity(b"abi", b"module", b"source2", &[b"a", b"b"])
        );
        assert_ne!(
            base,
            cache_identity(b"abi", b"module", b"source", &[b"b", b"a"])
        );
    }

    #[test]
    fn entry_round_trips_and_rejects_identity_payload_and_length_drift() {
        let identity = cache_identity(b"abi", b"module", b"source", &[b"option"]);
        let ptx = b"ptx\0";
        let entry = encode_entry(&identity, ptx);
        assert_eq!(
            decode_entry(&identity, &entry).as_deref(),
            Some(ptx.as_slice())
        );

        let other = cache_identity(b"abi", b"other", b"source", &[b"option"]);
        assert!(decode_entry(&other, &entry).is_none());

        let mut corrupt = entry.clone();
        *corrupt.last_mut().unwrap() ^= 1;
        assert!(decode_entry(&identity, &corrupt).is_none());
        assert!(decode_entry(&identity, &entry[..entry.len() - 1]).is_none());
    }
}
