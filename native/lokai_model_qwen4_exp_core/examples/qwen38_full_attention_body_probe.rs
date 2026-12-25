use lokai_model_qwen4_exp_core::{
    run_full_attention_body_f32, FullAttentionBodyWeights, FullAttentionProjectionOutputs,
};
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
    if args.len() != 3 {
        return Err(
            "usage: qwen38_full_attention_body_probe INPUT_DIR OUTPUT_DIR TOKEN_COUNT".into(),
        );
    }
    let input_dir = PathBuf::from(&args[0]);
    let output_dir = PathBuf::from(&args[1]);
    let tokens = args[2].to_string_lossy().parse::<usize>()?;
    fs::create_dir_all(&output_dir)?;
    let projections = FullAttentionProjectionOutputs {
        query: read_f32(&input_dir.join("rust_query.f32.bin"))?,
        gate: read_f32(&input_dir.join("rust_gate.f32.bin"))?,
        key: read_f32(&input_dir.join("rust_key.f32.bin"))?,
        value: read_f32(&input_dir.join("rust_value.f32.bin"))?,
        index_query: read_f32(&input_dir.join("rust_index_query.f32.bin"))?,
        index_key: read_f32(&input_dir.join("rust_index_key.f32.bin"))?,
    };
    let query_norm = read_f32(&input_dir.join("query_norm.f32.bin"))?;
    let key_norm = read_f32(&input_dir.join("key_norm.f32.bin"))?;
    let index_query_norm = read_f32(&input_dir.join("index_query_norm.f32.bin"))?;
    let index_key_norm = read_f32(&input_dir.join("index_key_norm.f32.bin"))?;
    let cos = read_f32(&input_dir.join("cos.f32.bin"))?;
    let sin = read_f32(&input_dir.join("sin.f32.bin"))?;
    let started = Instant::now();
    let output = run_full_attention_body_f32(
        &projections,
        tokens,
        24,
        2,
        256,
        4,
        128,
        4,
        2048,
        64,
        &cos,
        &sin,
        FullAttentionBodyWeights {
            query_norm_f32: &query_norm,
            key_norm_f32: &key_norm,
            index_query_norm_f32: &index_query_norm,
            index_key_norm_f32: &index_key_norm,
        },
        1.0e-6,
    )?;
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    write_f32(
        &output_dir.join("rust_query_rotated.f32.bin"),
        &output.query_rotated,
    )?;
    write_f32(
        &output_dir.join("rust_key_rotated.f32.bin"),
        &output.key_rotated,
    )?;
    write_f32(
        &output_dir.join("rust_index_query_rotated.f32.bin"),
        &output.index_query_rotated,
    )?;
    write_f32(
        &output_dir.join("rust_gated_attention.f32.bin"),
        &output.gated_attention,
    )?;
    fs::write(
        output_dir.join("rust_selected_token_mask.u8.bin"),
        &output.selected_token_mask,
    )?;
    println!(
        "{{\"schema\":\"lokai.qwen4-exp.full-attention-body-probe.v1\",\"tokens\":{},\"elapsed_ms\":{:.6}}}",
        tokens, elapsed_ms
    );
    Ok(())
}
