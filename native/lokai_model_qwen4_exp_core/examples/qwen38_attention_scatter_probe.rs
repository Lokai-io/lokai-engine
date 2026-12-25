use lokai_model_qwen4_exp_core::{run_hyper_connection_scatter_f32, PleGeometry};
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
    let hyper_input_path = PathBuf::from(args.next().ok_or(
        "usage: qwen38_attention_scatter_probe HYPER_INPUT INJECTION BRANCH OUTPUT TOKENS",
    )?);
    let injection_path = PathBuf::from(args.next().ok_or("missing injection path")?);
    let branch_path = PathBuf::from(args.next().ok_or("missing branch path")?);
    let output_path = PathBuf::from(args.next().ok_or("missing output path")?);
    let token_count = args
        .next()
        .ok_or("missing token count")?
        .to_string_lossy()
        .parse::<usize>()?;
    if args.next().is_some() {
        return Err("unexpected extra arguments".into());
    }
    let hyper_input = read_f32(&hyper_input_path)?;
    let injection = read_f32(&injection_path)?;
    let branch = read_f32(&branch_path)?;
    let started = Instant::now();
    let output = run_hyper_connection_scatter_f32(
        &hyper_input,
        &injection,
        &branch,
        token_count,
        PleGeometry::QWEN38_FLASH_NEXT,
    )?;
    let elapsed_us = started.elapsed().as_micros();
    let mut bytes = Vec::with_capacity(output.len() * 4);
    for value in output {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    fs::write(output_path, bytes)?;
    println!(
        "{{\"schema\":\"lokai.qwen38-flash-next.attention-scatter-probe.v1\",\"tokens\":{},\"elapsed_us\":{}}}",
        token_count, elapsed_us
    );
    Ok(())
}
