use lokai_model_qwen4_exp_core::{run_gated_residual_f32, GatedResidualWeights, PleGeometry};
use std::env;
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

fn read_f32(path: &Path) -> Result<Vec<f32>, Box<dyn Error>> {
    let bytes = fs::read(path)?;
    if bytes.len() % 4 != 0 {
        return Err(format!("{} is not F32-aligned", path.display()).into());
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|part| f32::from_le_bytes([part[0], part[1], part[2], part[3]]))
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
    if args.len() != 8 {
        return Err("usage: qwen38_attention_entry_probe HYPER_INPUT_F32 NORM_F32 DOWN_BF16 UP_BF16 INJECT_BF16 OUTPUT_DIR TOKEN_COUNT LOW_RANK".into());
    }
    let paths: Vec<PathBuf> = args[..6].iter().map(PathBuf::from).collect();
    let token_count = args[6].to_string_lossy().parse::<usize>()?;
    let low_rank = args[7].to_string_lossy().parse::<usize>()?;
    fs::create_dir_all(&paths[5])?;
    let hyper_input = read_f32(&paths[0])?;
    let norm = read_f32(&paths[1])?;
    let down = fs::read(&paths[2])?;
    let up = fs::read(&paths[3])?;
    let inject = fs::read(&paths[4])?;
    let started = Instant::now();
    let output = run_gated_residual_f32(
        &hyper_input,
        token_count,
        low_rank,
        GatedResidualWeights {
            norm_f32: &norm,
            down_bf16: &down,
            up_bf16: &up,
            inject_bf16: &inject,
        },
        PleGeometry::QWEN38_FLASH_NEXT,
    )?;
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    for (name, values) in [
        ("hyper_input_normed", output.hyper_input_normed.as_slice()),
        ("input_mix_weight", output.input_mix_weight.as_slice()),
        ("mixed_input", output.mixed_input.as_slice()),
        ("injection_weights", output.injection_weights.as_slice()),
    ] {
        write_f32(&paths[5].join(format!("rust_{name}.f32.bin")), values)?;
    }
    println!(
        "{{\"schema\":\"lokai.qwen4-exp.attention-entry-probe.v1\",\"token_count\":{},\"low_rank\":{},\"elapsed_ms\":{:.6}}}",
        token_count, low_rank, elapsed_ms
    );
    Ok(())
}
