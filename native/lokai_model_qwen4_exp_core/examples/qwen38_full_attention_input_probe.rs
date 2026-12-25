use lokai_model_qwen4_exp_core::{
    run_full_attention_input_projections_f32, FullAttentionProjectionWeights, PleGeometry,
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
    if args.len() != 8 {
        return Err("usage: qwen38_full_attention_input_probe MIXED_F32 QUERY_Q2 KEY_Q3_K VALUE_Q5_K INDEX_QUERY_BF16 INDEX_KEY_BF16 OUTPUT_DIR TOKEN_COUNT".into());
    }
    let paths: Vec<PathBuf> = args[..7].iter().map(PathBuf::from).collect();
    let tokens = args[7].to_string_lossy().parse::<usize>()?;
    fs::create_dir_all(&paths[6])?;
    let mixed_input = read_f32(&paths[0])?;
    let query = fs::read(&paths[1])?;
    let key = fs::read(&paths[2])?;
    let value = fs::read(&paths[3])?;
    let index_query = fs::read(&paths[4])?;
    let index_key = fs::read(&paths[5])?;
    let started = Instant::now();
    let output = run_full_attention_input_projections_f32(
        &mixed_input,
        tokens,
        24,
        2,
        256,
        4,
        1,
        128,
        FullAttentionProjectionWeights {
            query_q2_0: &query,
            key_q3_k: &key,
            value_q5_k: &value,
            index_query_bf16: &index_query,
            index_key_bf16: &index_key,
        },
        PleGeometry::QWEN38_FLASH_NEXT,
    )?;
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    for (name, values) in [
        ("query", output.query.as_slice()),
        ("gate", output.gate.as_slice()),
        ("key", output.key.as_slice()),
        ("value", output.value.as_slice()),
        ("index_query", output.index_query.as_slice()),
        ("index_key", output.index_key.as_slice()),
    ] {
        write_f32(&paths[6].join(format!("rust_{name}.f32.bin")), values)?;
    }
    println!(
        "{{\"schema\":\"lokai.qwen4-exp.full-attention-input-probe.v1\",\"tokens\":{},\"elapsed_ms\":{:.6}}}",
        tokens, elapsed_ms
    );
    Ok(())
}
