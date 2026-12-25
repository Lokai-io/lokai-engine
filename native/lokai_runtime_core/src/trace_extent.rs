//! Best-effort reuse of complete immutable trace files. The index is a hint,
//! never an owner of the payload or a source of receipt authority.

use std::io::{self, Write};
use std::path::Path;

#[cfg(target_os = "linux")]
mod linux {
    use std::ffi::{c_int, c_ulong};
    use std::fs::{self, File, OpenOptions};
    use std::io::{self, Read};
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    const FICLONE: c_ulong = 0x4004_9409;
    extern "C" {
        fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;
    }

    pub(super) fn temp_path(dir: &Path) -> PathBuf {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        dir.join(format!(
            ".trace-{}-{nanos}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ))
    }

    pub(super) fn matches(mut file: &File, parts: &[&[u8]]) -> io::Result<bool> {
        let mut bytes = [0u8; 64 * 1024];
        let length: u64 = parts.iter().map(|p| p.len() as u64).sum();
        if length != file.metadata()?.len() || !file.metadata()?.is_file() {
            return Ok(false);
        }
        for part in parts {
            for chunk in part.chunks(bytes.len()) {
                file.read_exact(&mut bytes[..chunk.len()])?;
                if &bytes[..chunk.len()] != chunk {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }

    fn clone_file(source: &File, target: &File) -> io::Result<()> {
        // Both descriptors stay open through the call; the kernel owns
        // copy-on-write sharing, not the lifetime of either pathname.
        if unsafe { ioctl(target.as_raw_fd(), FICLONE, source.as_raw_fd()) } != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    pub(super) fn try_reuse(path: &Path, index: &Path, parts: &[&[u8]]) -> io::Result<bool> {
        let source_path = fs::read_link(index)?;
        let root = index
            .parent()
            .and_then(Path::parent)
            .ok_or_else(|| io::Error::other("trace index missing root"))?;
        if !source_path.is_absolute()
            || !source_path.starts_with(root)
            || source_path.canonicalize()? != source_path
        {
            return Ok(false);
        }
        let metadata = fs::symlink_metadata(&source_path)?;
        if !metadata.is_file() {
            return Ok(false);
        }
        let source = File::open(source_path)?;
        let temporary = temp_path(
            path.parent()
                .ok_or_else(|| io::Error::other("trace path missing parent"))?,
        );
        let target = OpenOptions::new()
            .mode(0o600)
            .write(true)
            .read(true)
            .create_new(true)
            .open(&temporary)?;
        let result = (|| {
            clone_file(&source, &target)?;
            // Validate the actual clone snapshot, not the source pathname.
            if !matches(&target, parts)? {
                return Ok(false);
            }
            fs::rename(&temporary, path)?;
            Ok(true)
        })();
        let _ = fs::remove_file(temporary);
        result
    }

    pub(super) fn index(root: &Path, key: &str) -> io::Result<PathBuf> {
        let directory = root.join(".trace-extent-index-v1");
        let mut builder = fs::DirBuilder::new();
        use std::os::unix::fs::DirBuilderExt;
        match builder.mode(0o700).create(&directory) {
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
            other => other?,
        }
        let info = fs::symlink_metadata(&directory)?;
        if !info.is_dir() || info.permissions().mode() & 0o077 != 0 {
            return Err(io::Error::other("trace extent index must be private"));
        }
        Ok(directory.join(key))
    }

    pub(super) fn remember(path: &Path, index: &Path) -> io::Result<()> {
        let target = path.canonicalize()?;
        let temporary = temp_path(index.parent().unwrap());
        std::os::unix::fs::symlink(target, &temporary)?;
        let result = fs::rename(&temporary, index);
        let _ = fs::remove_file(temporary);
        result
    }

}

/// Materialize a complete file, retaining its path and normal copy-on-write
/// semantics. A stale index, a mismatch or unsupported filesystem never
/// substitutes old evidence for new bytes.
pub(crate) fn write_file(
    path: &Path,
    _root: &Path,
    _key: &str,
    parts: &[&[u8]],
) -> io::Result<bool> {
    #[cfg(target_os = "linux")]
    {
        use std::fs::{self, OpenOptions};
        use std::os::unix::fs::OpenOptionsExt;
        let parent = path
            .parent()
            .ok_or_else(|| io::Error::other("trace path missing parent"))?;
        let index = _root.canonicalize().ok().and_then(|root| {
            if !parent.canonicalize().ok()?.starts_with(&root) {
                return None;
            }
            linux::index(&root, _key).ok()
        });
        if let Some(ref hint) = index {
            if linux::try_reuse(path, hint, parts).unwrap_or(false) {
                let _ = linux::remember(path, hint);
                return Ok(true);
            }
        }
        let temporary = linux::temp_path(parent);
        let mut file = OpenOptions::new()
            .mode(0o600)
            .write(true)
            .create_new(true)
            .open(&temporary)?;
        let written = (|| {
            for part in parts {
                file.write_all(part)?;
            }
            fs::rename(&temporary, path)
        })();
        let _ = fs::remove_file(temporary);
        written?;
        if let Some(hint) = index {
            let _ = linux::remember(path, &hint);
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create(true).truncate(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let mut file = options.open(path)?;
        for part in parts {
            file.write_all(part)?;
        }
    }
    Ok(false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn trace_snapshots_reject_stale_bytes_and_keep_independent_paths() {
        let root = std::env::var_os("LOKAI_TRACE_TEST_ROOT")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(std::env::temp_dir)
            .join(format!(
                "lokai-trace-reuse-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos(),
            ));
        fs::create_dir(&root).unwrap();
        let first = root.join("first.bin");
        let second = root.join("second.bin");
        let third = root.join("third.bin");
        let payload = vec![0x9c; 128 * 1024];
        assert!(!write_file(&first, &root, "fixture", &[b"header", &payload]).unwrap());
        let reused = write_file(&second, &root, "fixture", &[b"header", &payload]).unwrap();
        if std::env::var_os("LOKAI_TRACE_TEST_REQUIRE_REFLINK").is_some() {
            assert!(
                reused,
                "the expected runtime filesystem did not share extents"
            );
        }
        let expected = [b"header".as_slice(), &payload].concat();
        assert_eq!(fs::read(&second).unwrap(), expected);
        fs::write(&second, vec![1u8; expected.len()]).unwrap();
        assert_eq!(fs::read(&first).unwrap(), expected);
        assert!(!write_file(&third, &root, "fixture", &[b"header", &payload]).unwrap());
        assert_eq!(fs::read(&third).unwrap(), expected);
        fs::remove_file(&second).unwrap();
        // The index points only at the last fallback writer, not a retained blob.
        fs::remove_file(&third).unwrap();
        assert_eq!(fs::read(&first).unwrap(), expected);
        fs::remove_dir_all(root).unwrap();
    }
}
