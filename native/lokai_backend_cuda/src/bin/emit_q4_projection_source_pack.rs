use lokai_backend_cuda::projection_source_pack::{
    build_projection_source_pack, decode_projection_source_pack, sha256_hex,
};
use lokai_backend_cuda::q4_q8_body_source::CudaQ4Q8BodyVariant;
use serde_json::json;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};

fn usage() -> &'static str {
    "usage: emit_q4_projection_source_pack --variant <qualified-body-variant-name> --out <absolute-path>"
}

fn arguments() -> Result<(CudaQ4Q8BodyVariant, PathBuf), String> {
    let mut args = std::env::args().skip(1);
    let mut variant = None;
    let mut output = None;
    while let Some(argument) = args.next() {
        match argument.as_str() {
            "--variant" => {
                let value = args.next().ok_or_else(|| usage().to_string())?;
                variant = Some(CudaQ4Q8BodyVariant::from_name(&value)?);
            }
            "--out" => {
                output = Some(PathBuf::from(
                    args.next().ok_or_else(|| usage().to_string())?,
                ))
            }
            "-h" | "--help" => return Err(usage().to_string()),
            _ => return Err(format!("unknown argument {argument:?}; {}", usage())),
        }
    }
    let variant = variant.ok_or_else(|| usage().to_string())?;
    let output = output.ok_or_else(|| usage().to_string())?;
    if !output.is_absolute() {
        return Err("projection source pack output path must be absolute".into());
    }
    Ok((variant, output))
}

fn write_atomic(path: &Path, payload: &[u8]) -> Result<(), String> {
    let parent = path
        .parent()
        .ok_or_else(|| "projection source pack output has no parent".to_string())?;
    std::fs::create_dir_all(parent).map_err(|error| error.to_string())?;
    if path.try_exists().map_err(|error| error.to_string())? {
        return Err("projection source pack output already exists".into());
    }
    let temporary = parent.join(format!(
        ".{}.tmp.{}",
        path.file_name()
            .and_then(|value| value.to_str())
            .unwrap_or("projection-pack"),
        std::process::id()
    ));
    let mut options = OpenOptions::new();
    options.create_new(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut handle = options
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
    let (variant, output) = arguments()?;
    let payload = build_projection_source_pack(variant).map_err(|error| error.to_string())?;
    let decoded = decode_projection_source_pack(&payload).map_err(|error| error.to_string())?;
    write_atomic(&output, &payload)?;
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "schema_version": "lokai.cuda_projection_source_pack_receipt.v1",
            "variant": decoded.variant.name(),
            "artifact_bytes": payload.len(),
            "artifact_sha256": sha256_hex(&payload),
            "source_bytes": decoded.source.len(),
            "source_sha256": decoded.source_sha256.iter().map(|byte| format!("{byte:02x}")).collect::<String>(),
            "output": output,
            "public_release_allowed": false,
        }))
        .map_err(|error| error.to_string())?
    );
    Ok(())
}
