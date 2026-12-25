use lokai_model_qwen4_exp_core::{
    run_linear_attention_input_projections_f32, LinearAttentionProjectionWeights, PleGeometry,
};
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
    if args.len() != 7 {
        return Err("usage: qwen38_linear_input_probe MIXED_F32 QKV_IQ4_XS Z_IQ4_XS BETA_BF16 ALPHA_BF16 OUTPUT_DIR TOKEN_COUNT".into());
    }
    let paths: Vec<PathBuf> = args[..6].iter().map(PathBuf::from).collect();
    let tokens = args[6].to_string_lossy().parse::<usize>()?;
    fs::create_dir_all(&paths[5])?;
    let mixed = read_f32(&paths[0])?;
    let qkv = fs::read(&paths[1])?;
    let z = fs::read(&paths[2])?;
    let beta = fs::read(&paths[3])?;
    let alpha = fs::read(&paths[4])?;
    let started = Instant::now();
    let output = run_linear_attention_input_projections_f32(
        &mixed,
        tokens,
        10240,
        6144,
        48,
        LinearAttentionProjectionWeights {
            qkv_iq4_xs: &qkv,
            z_iq4_xs: &z,
            beta_bf16: &beta,
            alpha_bf16: &alpha,
        },
        PleGeometry::QWEN38_FLASH_NEXT,
    )?;
    let elapsed = started.elapsed().as_secs_f64() * 1000.0;
    for (name, values) in [
        ("qkv", output.qkv.as_slice()),
        ("z", output.z.as_slice()),
        ("beta", output.beta.as_slice()),
        ("alpha", output.alpha.as_slice()),
    ] {
        write_f32(&paths[5].join(format!("rust_{name}.f32.bin")), values)?;
    }
    println!("{{\"schema\":\"lokai.qwen4-exp.linear-input-probe.v1\",\"tokens\":{},\"elapsed_ms\":{:.6}}}",tokens,elapsed);
    Ok(())
}
