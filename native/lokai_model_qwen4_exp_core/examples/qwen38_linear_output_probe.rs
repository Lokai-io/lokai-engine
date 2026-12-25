use lokai_model_qwen4_exp_core::{run_linear_attention_output_projection_f32, PleGeometry};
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

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = env::args_os().skip(1);
    let gated_norm_path =
        PathBuf::from(args.next().ok_or(
            "usage: qwen38_linear_output_probe GATED_NORM_F32 OUTPUT_Q4_K OUTPUT_F32 TOKENS",
        )?);
    let weight_path = PathBuf::from(args.next().ok_or("missing Q4_K output weight path")?);
    let output_path = PathBuf::from(args.next().ok_or("missing output path")?);
    let token_count = args
        .next()
        .ok_or("missing token count")?
        .to_string_lossy()
        .parse::<usize>()?;
    if args.next().is_some() {
        return Err("unexpected extra arguments".into());
    }
    let gated_norm = read_f32(&gated_norm_path)?;
    let weights = fs::read(&weight_path)?;
    let started = Instant::now();
    let output = run_linear_attention_output_projection_f32(
        &gated_norm,
        token_count,
        6144,
        &weights,
        PleGeometry::QWEN38_FLASH_NEXT,
    )?;
    let elapsed_us = started.elapsed().as_micros();
    let mut bytes = Vec::with_capacity(output.len() * 4);
    for value in output {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    fs::write(output_path, bytes)?;
    println!(
        "{{\"schema\":\"lokai.qwen38-flash-next.linear-output-probe.v1\",\"tokens\":{},\"elapsed_us\":{}}}",
        token_count, elapsed_us
    );
    Ok(())
}
