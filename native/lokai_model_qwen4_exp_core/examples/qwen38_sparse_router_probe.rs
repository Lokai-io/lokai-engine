use lokai_model_qwen4_exp_core::{run_sparse_router_f32, PleGeometry};
use std::env;
use std::error::Error;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

fn read_f32(path: &PathBuf) -> Result<Vec<f32>, Box<dyn Error>> {
    let bytes = fs::read(path)?;
    if bytes.len() % 4 != 0 {
        return Err(format!("F32 payload is not four-byte aligned: {}", path.display()).into());
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
        .collect())
}

fn write_f32(path: &PathBuf, values: &[f32]) -> Result<(), Box<dyn Error>> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    fs::write(path, bytes)?;
    Ok(())
}

fn write_u32(path: &PathBuf, values: &[usize]) -> Result<(), Box<dyn Error>> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for value in values {
        bytes.extend_from_slice(&u32::try_from(*value)?.to_le_bytes());
    }
    fs::write(path, bytes)?;
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = env::args_os().skip(1);
    let input_path =
        PathBuf::from(args.next().ok_or(
            "usage: qwen38_sparse_router_probe INPUT_F32 ROUTER_BF16 OUTPUT_PREFIX TOKENS",
        )?);
    let router_path = PathBuf::from(args.next().ok_or("missing router path")?);
    let output_prefix = PathBuf::from(args.next().ok_or("missing output prefix")?);
    let token_count = args
        .next()
        .ok_or("missing token count")?
        .to_string_lossy()
        .parse::<usize>()?;
    if args.next().is_some() {
        return Err("unexpected extra arguments".into());
    }
    let input = read_f32(&input_path)?;
    let router = fs::read(router_path)?;
    let started = Instant::now();
    let output = run_sparse_router_f32(
        &input,
        token_count,
        512,
        10,
        true,
        &router,
        PleGeometry::QWEN38_FLASH_NEXT,
    )?;
    let elapsed_us = started.elapsed().as_micros();
    write_f32(
        &output_prefix.with_extension("logits.f32.bin"),
        &output.logits,
    )?;
    write_f32(
        &output_prefix.with_extension("scores.f32.bin"),
        &output.scores,
    )?;
    write_u32(
        &output_prefix.with_extension("indices.u32.bin"),
        &output.expert_indices,
    )?;
    println!(
        "{{\"schema\":\"lokai.qwen38-flash-next.sparse-router-probe.v1\",\"tokens\":{},\"elapsed_us\":{}}}",
        token_count, elapsed_us
    );
    Ok(())
}
