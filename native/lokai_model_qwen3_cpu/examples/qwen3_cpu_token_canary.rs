use lokai_model_qwen3_cpu_module::{
    Qwen3CpuModelSession, Qwen3CpuProjectionMode, Qwen3CpuSourcePack, Qwen3CpuSourcePackOpen,
};
use serde_json::json;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

fn main() {
    if let Err(error) = run() {
        eprintln!("{error}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let pack_root = absolute(args.next(), "pack root")?;
    let identity_path = absolute(args.next(), "identity manifest")?;
    let token_id = parse::<u32>(args.next(), "token id")?;
    let top_k = parse::<usize>(args.next(), "top k")?;
    let context_capacity_rows = parse::<usize>(args.next(), "context capacity")?;
    let projection_mode = match args.next().as_deref().unwrap_or("auto") {
        "auto" => Qwen3CpuProjectionMode::Auto,
        "reference" => Qwen3CpuProjectionMode::Reference,
        "avx2" => Qwen3CpuProjectionMode::Avx2,
        #[cfg(feature = "avxvnni-canary")]
        "avxvnni_ffn" => Qwen3CpuProjectionMode::AvxVnniFfn,
        #[cfg(feature = "avxvnni-canary")]
        "avxvnni_all" => Qwen3CpuProjectionMode::AvxVnniAll,
        #[cfg(feature = "avxvnni-canary")]
        "avxvnni_multirow" => Qwen3CpuProjectionMode::AvxVnniMultirow,
        value => return Err(format!("projection mode invalid:{value}")),
    };
    if args.next().is_some() {
        return Err("unexpected extra argument".into());
    }

    let activation_started = Instant::now();
    let config_path = [
        pack_root.join("config.json"),
        pack_root.join("model_config.json"),
    ]
    .into_iter()
    .find(|path| path.is_file())
    .ok_or_else(|| "model config missing: expected config.json or model_config.json".to_string())?;
    let source_pack = Arc::new(Qwen3CpuSourcePack::open(Qwen3CpuSourcePackOpen {
        model_config_json: read(config_path)?,
        tensor_map_json: read(pack_root.join("tensor_map.json"))?,
        identity_manifest_json: read(identity_path)?,
        pack_root,
    })?);
    let source_pack_receipt = source_pack.receipt();
    let mut session = Qwen3CpuModelSession::open(
        Arc::clone(&source_pack),
        projection_mode,
        context_capacity_rows,
    )?;
    let activation_wall_us = elapsed_us(activation_started);
    let execution = session.execute_token(token_id, top_k)?;
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "schema_version": "lokai.qwen3.packed.cpu.token-canary.v2",
            "ok": true,
            "activation_wall_us": activation_wall_us,
            "source_pack": source_pack_receipt,
            "execution": execution.receipt,
            "selected_token_id": execution.selected_token_id,
            "topk_ids": execution.topk.ids,
            "topk_values": execution.topk.values,
        }))
        .map_err(|error| error.to_string())?
    );
    Ok(())
}

fn absolute(raw: Option<String>, label: &str) -> Result<PathBuf, String> {
    let path = PathBuf::from(raw.ok_or_else(|| format!("{label} required"))?);
    if !path.is_absolute() {
        return Err(format!("{label} must be absolute:{}", path.display()));
    }
    Ok(path)
}

fn parse<T>(raw: Option<String>, label: &str) -> Result<T, String>
where
    T: std::str::FromStr,
    T::Err: std::fmt::Display,
{
    raw.ok_or_else(|| format!("{label} required"))?
        .parse()
        .map_err(|error| format!("{label} invalid:{error}"))
}

fn read(path: PathBuf) -> Result<Vec<u8>, String> {
    fs::read(&path).map_err(|error| format!("read {}:{error}", path.display()))
}

fn elapsed_us(started: Instant) -> u64 {
    started.elapsed().as_micros().min(u64::MAX as u128) as u64
}
