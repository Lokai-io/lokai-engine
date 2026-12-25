use lokai_conditional_memory::{gather_exact_rows, ExactNgramSpec, FileRowSource};
use std::env;
use std::error::Error;
use std::fs;
use std::path::PathBuf;

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = env::args_os().skip(1);
    let source = PathBuf::from(args.next().ok_or(
        "usage: qwen38_flash_next_row_probe SOURCE BASE_OFFSET ROW_WIDTH OUTPUT TOKEN_IDS",
    )?);
    let base_offset = parse_u64(args.next(), "base offset")?;
    let row_width = usize::try_from(parse_u64(args.next(), "row width")?)?;
    let output = PathBuf::from(args.next().ok_or("missing output path")?);
    let token_ids_raw = args.next().ok_or("missing comma-delimited token IDs")?;
    if args.next().is_some() {
        return Err("unexpected extra arguments".into());
    }
    let token_ids = token_ids_raw
        .to_string_lossy()
        .split(',')
        .map(|value| value.trim().parse::<u32>())
        .collect::<Result<Vec<_>, _>>()?;
    if token_ids.is_empty() {
        return Err("at least one token ID is required".into());
    }

    let spec = ExactNgramSpec::qwen38_flash_next()?;
    let addresses = spec.row_ids(&token_ids)?;
    let source = FileRowSource::open(
        &source,
        "qwen38_flash_next_ple",
        base_offset,
        spec.padded_row_count(),
        row_width,
    )?;
    let gathered = gather_exact_rows(&source, &addresses.row_ids)?;
    fs::write(&output, &gathered.bytes)?;

    println!(
        "{{\"schema\":\"lokai.conditional-memory.real-pack-probe.v1\",\"token_count\":{},\"heads_per_token\":{},\"rows_requested\":{},\"unique_rows_read\":{},\"duplicate_rows_reused\":{},\"row_width_bytes\":{},\"source_bytes_read\":{},\"output_bytes\":{},\"source_read_ns\":{},\"scatter_ns\":{},\"total_ns\":{},\"first_row_id\":{},\"last_row_id\":{}}}",
        addresses.token_count,
        addresses.heads_per_token,
        gathered.receipt.rows_requested,
        gathered.receipt.unique_rows_read,
        gathered.receipt.duplicate_rows_reused,
        gathered.receipt.row_width_bytes,
        gathered.receipt.source_bytes_read,
        gathered.receipt.output_bytes,
        gathered.receipt.source_read_ns,
        gathered.receipt.scatter_ns,
        gathered.receipt.total_ns,
        addresses.row_ids.first().copied().unwrap_or_default(),
        addresses.row_ids.last().copied().unwrap_or_default(),
    );
    Ok(())
}

fn parse_u64(value: Option<std::ffi::OsString>, label: &str) -> Result<u64, Box<dyn Error>> {
    Ok(value
        .ok_or_else(|| format!("missing {label}"))?
        .to_string_lossy()
        .parse::<u64>()?)
}
