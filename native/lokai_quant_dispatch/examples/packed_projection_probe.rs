use lokai_quant_dispatch::{project_packed_batch, PackedFormat, PackedMatrix};
use std::env;
use std::error::Error;
use std::fs;
use std::path::PathBuf;
use std::str::FromStr;
use std::time::Instant;

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = env::args_os().skip(1);
    let format_name = args
        .next()
        .ok_or(
            "usage: packed_projection_probe FORMAT WEIGHTS INPUT OUTPUT BATCH INPUT_DIM OUTPUT_DIM",
        )?
        .to_string_lossy()
        .into_owned();
    let weights_path = PathBuf::from(args.next().ok_or("missing weights path")?);
    let input_path = PathBuf::from(args.next().ok_or("missing input path")?);
    let output_path = PathBuf::from(args.next().ok_or("missing output path")?);
    let batch = parse_usize(args.next(), "batch")?;
    let input_dim = parse_usize(args.next(), "input dimension")?;
    let output_dim = parse_usize(args.next(), "output dimension")?;
    if args.next().is_some() {
        return Err("unexpected extra arguments".into());
    }

    let format = PackedFormat::from_str(&format_name)?;
    let payload = fs::read(weights_path)?;
    let input_bytes = fs::read(input_path)?;
    if input_bytes.len() % 4 != 0 {
        return Err("input byte length is not divisible by four".into());
    }
    let input = input_bytes
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().expect("four-byte chunk")))
        .collect::<Vec<_>>();

    let started = Instant::now();
    let output = project_packed_batch(
        PackedMatrix {
            format,
            payload: &payload,
            input_dim,
            output_dim,
        },
        &input,
        batch,
    )?;
    let elapsed_ns = started.elapsed().as_nanos();

    let mut output_bytes = Vec::with_capacity(output.len() * 4);
    for value in output {
        output_bytes.extend_from_slice(&value.to_le_bytes());
    }
    fs::write(output_path, output_bytes)?;
    println!(
        "{{\"schema\":\"lokai.quant-dispatch.projection-probe.v1\",\"format\":\"{}\",\"batch\":{},\"input_dim\":{},\"output_dim\":{},\"elapsed_ns\":{}}}",
        format.name(),
        batch,
        input_dim,
        output_dim,
        elapsed_ns
    );
    Ok(())
}

fn parse_usize(value: Option<std::ffi::OsString>, name: &str) -> Result<usize, Box<dyn Error>> {
    Ok(value
        .ok_or_else(|| format!("missing {name}"))?
        .to_string_lossy()
        .parse::<usize>()?)
}
