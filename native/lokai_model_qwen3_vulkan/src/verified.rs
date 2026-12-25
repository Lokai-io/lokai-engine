//! Shared integrity checks for the two measured 4B MLF packs.
use super::{Qwen3SourcePack, Qwen3SourcePackOpen, Result};
use lokai_model_qwen3::source_pack::Qwen3BlockSources;
use sha2::{Digest, Sha256};
use std::{
    cell::Cell,
    fs,
    path::Path,
    sync::{
        mpsc::{sync_channel, Receiver},
        Arc,
    },
    time::{Duration, Instant},
};

pub const Q4_ID: &str = "qwen3_4b_instruct_2507_q4_0_all_rank2_candidate";
pub const Q8_ID: &str = "qwen3_4b_instruct_2507_q8";
pub const Q4_MANIFEST: &str = "a99daa5c10edb69a11e08d0d985d63d2b33f1762cf42a7bdc4edbc3318173d7f";
pub const Q8_MANIFEST: &str = "a2daaa72cc8b3c2dead74d06a7e50794f377deb4a016d67b4ffab4c483d195a7";

fn pinned_manifest(bytes: &[u8]) -> Result<serde_json::Value> {
    let hash = format!("{:x}", Sha256::digest(bytes));
    let expected = match hash.as_str() {
        Q4_MANIFEST => Q4_ID,
        Q8_MANIFEST => Q8_ID,
        _ => {
            return Err(
                "expected the exact Qwen3 4B Instruct 2507 Q4_0 or Q8_0 MLF identity".into(),
            )
        }
    };
    let manifest: serde_json::Value = serde_json::from_slice(bytes)?;
    if manifest["model_id"] != expected {
        return Err("unexpected model ID".into());
    }
    Ok(manifest)
}

fn verify_file(root: &Path, row: &serde_json::Value) -> std::io::Result<()> {
    use std::io::{Error, ErrorKind};
    let name = row["path"]
        .as_str()
        .ok_or_else(|| Error::new(ErrorKind::InvalidData, "missing file"))?;
    let path = root.join(name);
    let meta = path.symlink_metadata()?;
    if !meta.is_file() || Some(meta.len()) != row["size_bytes"].as_u64() {
        return Err(Error::new(ErrorKind::InvalidData, "unexpected model file"));
    }
    let mut hash = Sha256::new();
    std::io::copy(&mut fs::File::open(path)?, &mut hash)?;
    if format!("{:x}", hash.finalize()) != row["sha256"] {
        return Err(Error::new(ErrorKind::InvalidData, "model file changed"));
    }
    Ok(())
}

fn verify_files<T: std::borrow::Borrow<serde_json::Value> + Sync>(
    root: &Path,
    rows: &[T],
    workers: usize,
) -> std::io::Result<()> {
    use std::io::{Error, ErrorKind};
    use std::sync::atomic::{AtomicUsize, Ordering};

    if rows.is_empty() || workers == 0 {
        return Err(Error::new(ErrorKind::InvalidInput, "no files or workers"));
    }
    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        let mut jobs = Vec::new();
        for _ in 0..workers.min(rows.len()) {
            jobs.push(scope.spawn(|| -> std::io::Result<()> {
                while let Some(row) = rows.get(next.fetch_add(1, Ordering::Relaxed)) {
                    verify_file(root, row.borrow())?;
                }
                Ok(())
            }));
        }
        for job in jobs {
            job.join()
                .map_err(|_| Error::other("file check stopped"))??;
        }
        Ok(())
    })
}

pub fn open_pack(
    root: &Path,
    identity: Vec<u8>,
    workers: usize,
) -> Result<(Qwen3SourcePack, serde_json::Value)> {
    let manifest = pinned_manifest(&identity)?;
    verify_files(
        root,
        manifest["files"].as_array().ok_or("missing file list")?,
        workers,
    )?;
    let pack = Qwen3SourcePack::open(Qwen3SourcePackOpen {
        pack_root: root.to_path_buf(),
        model_config_json: fs::read(root.join("model_config.json"))?,
        tensor_map_json: fs::read(root.join("tensor_map.json"))?,
        identity_manifest_json: identity,
    })?;
    Ok((pack, manifest["model_id"].clone()))
}

/// Only the session constructor can use an incompletely verified pack. The
/// check graph and the resident uploader both access layers through this gate.
pub(crate) struct LoadSource<'a> {
    pack: &'a Qwen3SourcePack,
    progress: Option<Receiver<std::io::Result<usize>>>,
    ready: Cell<usize>,
    wait: Cell<Duration>,
}

impl std::ops::Deref for LoadSource<'_> {
    type Target = Qwen3SourcePack;

    fn deref(&self) -> &Self::Target {
        self.pack
    }
}

impl<'a> LoadSource<'a> {
    pub(crate) fn verified(pack: &'a Qwen3SourcePack) -> Self {
        Self {
            pack,
            progress: None,
            ready: Cell::new(super::LAYERS),
            wait: Cell::default(),
        }
    }

    pub(crate) fn waited(&self) -> Duration {
        self.wait.get()
    }

    pub(crate) fn block(&self, layer: usize) -> Result<Arc<Qwen3BlockSources>> {
        if let Some(rx) = &self.progress {
            if layer >= self.ready.get() {
                let begin = Instant::now();
                self.ready.set(advance(rx, self.ready.get(), layer)?);
                self.wait.set(self.wait.get() + begin.elapsed());
            }
            return Ok(Arc::new(self.pack.map_upload_block(layer)?));
        }
        Ok(self.pack.block(layer)?)
    }
}

/// Fixed diagnostic for the host. Never include file names, OS errors or hashes.
#[derive(Debug)]
pub struct PackCheckError {
    layer: Option<usize>,
    kind: std::io::ErrorKind,
}

impl std::fmt::Display for PackCheckError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.layer {
            Some(index) => write!(f, "Weight check failed at layer {index}")?,
            None => write!(f, "Model file check failed")?,
        }
        match self.kind {
            std::io::ErrorKind::InvalidData => {
                f.write_str(": files do not match the selected pack.")
            }
            std::io::ErrorKind::NotFound => f.write_str(": a required file is missing."),
            _ => f.write_str(": a required file could not be read."),
        }
    }
}

impl std::error::Error for PackCheckError {}

fn advance(rx: &Receiver<std::io::Result<usize>>, mut ready: usize, layer: usize) -> Result<usize> {
    if layer >= super::LAYERS {
        return Err("layer outside pack".into());
    }
    while ready <= layer {
        let next = rx
            .recv()
            .map_err(|_| "model verification ended early")?
            .map_err(|error| PackCheckError {
                layer: Some(ready),
                kind: error.kind(),
            })?;
        if next != ready {
            return Err("layer verification order mismatch".into());
        }
        ready += 1;
    }
    Ok(ready)
}

fn partition(
    rows: &[serde_json::Value],
) -> Result<(Vec<&serde_json::Value>, Vec<Vec<&serde_json::Value>>)> {
    let mut initial = Vec::new();
    let mut layers = vec![Vec::new(); super::LAYERS];
    for row in rows {
        let name = row["path"].as_str().ok_or("missing file")?;
        if let Some(suffix) = name.strip_prefix("model.layers.") {
            let (number, _) = suffix.split_once('.').ok_or("missing layer number")?;
            let i = number.parse::<usize>()?;
            layers.get_mut(i).ok_or("unexpected model layer")?.push(row);
        } else {
            initial.push(row);
        }
    }
    if initial.is_empty() || layers.iter().any(Vec::is_empty) {
        return Err("incomplete model inventory".into());
    }
    Ok((initial, layers))
}

/// Verify the pinned sidecars and tied terminal tensors first. One reader
/// checks upcoming layers in order while the caller packs the current layer.
/// No partially verified session can escape this function.
pub fn open_session(
    root: &Path,
    identity: Vec<u8>,
    plan: super::Plan,
    first: &str,
    second: Option<(&str, u64, u64)>,
) -> Result<super::Session> {
    let start = Instant::now();
    let manifest = pinned_manifest(&identity)?;
    let files = manifest["files"].as_array().ok_or("missing file list")?;
    let (initial, layers) = partition(files)?;
    for row in &initial {
        verify_file(root, row).map_err(|error| PackCheckError {
            layer: None,
            kind: error.kind(),
        })?;
    }
    let initial_time = start.elapsed();
    let pack = Qwen3SourcePack::open(Qwen3SourcePackOpen {
        pack_root: root.to_path_buf(),
        model_config_json: fs::read(root.join("model_config.json"))?,
        tensor_map_json: fs::read(root.join("tensor_map.json"))?,
        identity_manifest_json: identity,
    })?;
    let role = pack.role_plan();
    let names = |row: &&serde_json::Value| row["path"].as_str().unwrap_or_default().to_owned();
    let initial_files: std::collections::BTreeSet<_> = initial.iter().map(names).collect();
    if !initial_files.contains(&role.embedding.mlf_relative_path)
        || !initial_files.contains(&role.output_head.mlf_relative_path)
        || !initial_files.contains(&role.final_norm.mlf_relative_path)
        || role.blocks.len() != layers.len()
    {
        return Err("unverified terminal binding".into());
    }
    for (layer, rows) in role.blocks.iter().zip(&layers) {
        let group: std::collections::BTreeSet<_> = rows.iter().map(names).collect();
        if layer
            .bindings()
            .iter()
            .any(|b| !group.contains(&b.mlf_relative_path))
        {
            return Err("layer outside verification group".into());
        }
    }
    let catalog_time = start.elapsed() - initial_time;
    let workers = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(4);
    let (tx, rx) = sync_channel(1);
    std::thread::scope(|scope| {
        let reader = scope.spawn(move || {
            let mut total = Duration::ZERO;
            for (i, group) in layers.into_iter().enumerate() {
                let begin = Instant::now();
                let result = verify_files(root, &group, workers);
                total += begin.elapsed();
                let failed = result.is_err();
                if tx.send(result.map(|()| i)).is_err() || failed {
                    break;
                }
            }
            total
        });
        let source = LoadSource {
            pack: &pack,
            progress: Some(rx),
            ready: Cell::default(),
            wait: Cell::default(),
        };
        let result = match second {
            None => super::Session::open_source(&source, plan, Some(first)),
            Some((name, local, system)) => {
                super::Session::open_split_source_fit(&source, plan, first, name, local, system)
            }
        };
        let ready = source.ready.get();
        let waited = source.wait.get();
        // Release the receiver before joining, including early GPU allocation failures.
        drop(source);
        let read_time = reader.join().map_err(|_| "layer verifier stopped")?;
        let mut session = result?;
        if ready != super::LAYERS {
            return Err("not all layers verified".into());
        }
        session.audit["loader"] = serde_json::json!({
            "strategy":"layer_verified_transient_mapping", "reader_workers":workers, "files":files.len(), "layers":ready,
            "initial_verify_us":initial_time.as_micros(), "catalog_us":catalog_time.as_micros(),
            "reader_us":read_time.as_micros(), "reader_wait_us":waited.as_micros(),
            "verified_us":(initial_time+read_time).as_micros(),
        });
        Ok(session)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn layer_wait_rejects_read_errors_misordering_and_short_inventory() {
        for bad in [
            Some(Ok(2)),
            Some(Err(std::io::Error::other("bad shard"))),
            None,
        ] {
            let (tx, rx) = sync_channel(2);
            tx.send(Ok(0)).unwrap();
            if let Some(msg) = bad {
                tx.send(msg).unwrap();
            }
            drop(tx);
            let ready = advance(&rx, 0, 0).unwrap();
            assert_eq!(advance(&rx, ready, 0).unwrap(), 1);
            assert!(advance(&rx, ready, 1).is_err());
        }
    }

    #[test]
    fn error_identifies_the_failed_layer_not_just_the_requested_layer() {
        let (tx, rx) = sync_channel(2);
        tx.send(Ok(4)).unwrap();
        tx.send(Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "private path",
        )))
        .unwrap();
        let error = advance(&rx, 4, 7).unwrap_err();
        assert!(error.is::<PackCheckError>());
        assert_eq!(
            error.to_string(),
            "Weight check failed at layer 5: files do not match the selected pack."
        );
    }

    #[test]
    fn inventory_is_partitioned_once_by_numeric_layer_not_directory_order() {
        let mut inventory = vec![json!({"path":"model_config.json"})];
        assert!(partition(&inventory).is_err());
        for i in (0..super::super::LAYERS).rev() {
            inventory.push(json!({"path":format!("model.layers.{i}.query.mlf")}));
        }
        let (initial, layers) = partition(&inventory).unwrap();
        assert_eq!(initial.len(), 1);
        assert_eq!(layers[2][0]["path"], "model.layers.2.query.mlf");
        assert_eq!(layers[10][0]["path"], "model.layers.10.query.mlf");
        assert_eq!(
            initial.len() + layers.iter().map(Vec::len).sum::<usize>(),
            inventory.len()
        );
        inventory.push(json!({"path":"model.layers.36.query.mlf"}));
        assert!(partition(&inventory).is_err());
    }

    #[test]
    fn workers_verify_every_file_even_if_lengths_match() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let bytes = include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml"));
        let row = json!({
            "path": "Cargo.toml",
            "size_bytes": bytes.len(),
            "sha256": format!("{:x}", Sha256::digest(bytes))
        });
        let mut files = vec![row; 13];
        for workers in [1, 2, 4] {
            verify_files(root, &files, workers).unwrap();
        }
        assert!(verify_files(root, &files, 0).is_err());
        files[12]["sha256"] = json!("0".repeat(64));
        for workers in [1, 2, 4] {
            assert_eq!(
                verify_files(root, &files, workers).unwrap_err().kind(),
                std::io::ErrorKind::InvalidData
            );
        }
    }
    #[test]
    fn a_model_name_is_not_a_pack_identity() {
        assert!(
            pinned_manifest(br#"{"model_id":"qwen3_4b_instruct_2507_q8","files":[]}"#).is_err()
        );
    }
}
