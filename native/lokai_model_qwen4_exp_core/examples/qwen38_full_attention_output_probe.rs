use lokai_model_qwen4_exp_core::{run_full_attention_output_projection_f32, PleGeometry};
use std::env;
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

fn read_f32(path: &Path) -> Result<Vec<f32>, Box<dyn Error>> {
    let bytes = fs::read(path)?;
    if bytes.len() % 4 != 0 {
        return Err("input is not F32-aligned".into());
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|x| f32::from_le_bytes([x[0], x[1], x[2], x[3]]))
        .collect())
}

fn write_f32(path: &Path, values: &[f32]) -> Result<(), Box<dyn Error>> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    fs::write(path, bytes)?;
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    if args.len() != 4 {
        return Err("usage: qwen38_full_attention_output_probe GATED_F32 OUTPUT_Q4_K OUTPUT_F32 TOKEN_COUNT".into());
    }
    let input = PathBuf::from(&args[0]);
    let weight = PathBuf::from(&args[1]);
    let output_path = PathBuf::from(&args[2]);
    let tokens = args[3].to_string_lossy().parse::<usize>()?;
    let gated = read_f32(&input)?;
    let packed_weight = fs::read(weight)?;
    let started = Instant::now();
    let output = run_full_attention_output_projection_f32(
        &gated,
        tokens,
        6144,
        &packed_weight,
        PleGeometry::QWEN38_FLASH_NEXT,
    )?;
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    write_f32(&output_path, &output)?;
    println!(
        "{{\"schema\":\"lokai.qwen4-exp.full-attention-output-probe.v1\",\"tokens\":{},\"elapsed_ms\":{:.6}}}",
        tokens, elapsed_ms
    );
    Ok(())
}
