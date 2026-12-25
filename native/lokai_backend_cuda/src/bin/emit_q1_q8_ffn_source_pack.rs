use lokai_backend_cuda::q1_q8_ffn_source_pack::{
    decode_q1_q8_ffn_source_pack, encode_q1_q8_ffn_source_pack, sha256_hex,
};
use serde_json::json;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};

fn usage() -> &'static str {
    "usage: emit_q1_q8_ffn_source_pack --source <absolute-path> --out <absolute-path>"
}

fn arguments() -> Result<(PathBuf, PathBuf), String> {
    let mut args = std::env::args().skip(1);
    let mut source = None;
    let mut output = None;
    while let Some(argument) = args.next() {
        match argument.as_str() {
            "--source" => source = args.next().map(PathBuf::from),
            "--out" => output = args.next().map(PathBuf::from),
            "-h" | "--help" => return Err(usage().to_owned()),
            other => return Err(format!("unknown argument: {other}\n{}", usage())),
        }
    }
    let source = source.ok_or_else(|| usage().to_owned())?;
    let output = output.ok_or_else(|| usage().to_owned())?;
    if !source.is_absolute() || !output.is_absolute() {
        return Err("source and output paths must be absolute".to_owned());
    }
    if !source.is_file() {
        return Err(format!("source is not a file: {}", source.display()));
    }
    Ok((source, output))
}

fn write_atomic(path: &Path, payload: &[u8]) -> Result<(), String> {
    let parent = path
        .parent()
        .ok_or_else(|| "output path has no parent".to_owned())?;
    if !parent.is_dir() {
        return Err(format!(
            "output parent is not a directory: {}",
            parent.display()
        ));
    }
    let temporary = parent.join(format!(
        ".{}.{}.tmp",
        path.file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("pack"),
        std::process::id()
    ));
    let mut handle = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temporary)
        .map_err(|error| error.to_string())?;
    handle
        .write_all(payload)
        .map_err(|error| error.to_string())?;
    handle.sync_all().map_err(|error| error.to_string())?;
    drop(handle);
    std::fs::rename(&temporary, path).map_err(|error| error.to_string())?;
    Ok(())
}

fn main() -> Result<(), String> {
    let (source_path, output) = arguments()?;
    let source = std::fs::read_to_string(&source_path).map_err(|error| error.to_string())?;
    let payload = encode_q1_q8_ffn_source_pack(source).map_err(|error| error.to_string())?;
    let decoded = decode_q1_q8_ffn_source_pack(&payload).map_err(|error| error.to_string())?;
    write_atomic(&output, &payload)?;
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "schema_version": "lokai.cuda_q1_q8_ffn_source_pack_receipt.v1",
            "artifact_bytes": payload.len(),
            "artifact_sha256": sha256_hex(&payload),
            "source_bytes": decoded.source.len(),
            "source_sha256": sha256_hex(decoded.source.as_bytes()),
            "plaintext_private_canary": true,
            "promotion_allowed": false,
        }))
        .map_err(|error| error.to_string())?
    );
    Ok(())
}
