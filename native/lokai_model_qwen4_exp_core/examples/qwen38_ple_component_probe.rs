use lokai_model_qwen4_exp_core::{run_ple_f32_prefill, PleGeometry, PleOutputs, PleWeights};
use lokai_quant_dispatch::{PackedFormat, PackedMatrix};
use std::env;
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

fn read_f32(path: &Path) -> Result<Vec<f32>, Box<dyn Error>> {
    let bytes = fs::read(path)?;
    if bytes.len() % 4 != 0 {
        return Err(format!("{} is not aligned to F32", path.display()).into());
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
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

fn write_outputs(output_dir: &Path, values: &PleOutputs) -> Result<(), Box<dyn Error>> {
    for (name, output) in [
        ("key", values.key.as_slice()),
        ("key_normed", values.key_normed.as_slice()),
        ("value", values.value.as_slice()),
        ("query_normed", values.query_normed.as_slice()),
        ("gate", values.gate.as_slice()),
        ("gated_value", values.gated_value.as_slice()),
        ("gated_value_normed", values.gated_value_normed.as_slice()),
        ("conv", values.conv.as_slice()),
        ("output", values.output.as_slice()),
    ] {
        write_f32(&output_dir.join(format!("rust_{name}.f32.bin")), output)?;
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    if args.len() != 10 {
        return Err("usage: qwen38_ple_component_probe EMBEDDINGS_F32 HIDDEN_F32 KEY_Q2 VALUE_BF16 NORM_KEY_F32 NORM_QUERY_F32 NORM_CONV_F32 CONV_F16 OUTPUT_DIR TOKEN_COUNT".into());
    }
    let paths: Vec<PathBuf> = args[..9].iter().map(PathBuf::from).collect();
    let token_count = args[9].to_string_lossy().parse::<usize>()?;
    let output_dir = &paths[8];
    fs::create_dir_all(output_dir)?;

    let embeddings = read_f32(&paths[0])?;
    let hidden = read_f32(&paths[1])?;
    let key_q2 = fs::read(&paths[2])?;
    let value_bf16 = fs::read(&paths[3])?;
    let norm_key = read_f32(&paths[4])?;
    let norm_query = read_f32(&paths[5])?;
    let norm_conv = read_f32(&paths[6])?;
    let conv_f16 = fs::read(&paths[7])?;

    let started = Instant::now();
    let outputs = run_ple_f32_prefill(
        &embeddings,
        &hidden,
        token_count,
        PleWeights {
            key: PackedMatrix {
                format: PackedFormat::Q2_0, payload: &key_q2,
                input_dim: embeddings.len() / token_count,
                output_dim: PleGeometry::QWEN38_FLASH_NEXT.hc_hidden_size().ok_or("PLE width overflow")?,
            },
            value_bf16: &value_bf16,
            norm_key_f32: &norm_key,
            norm_query_f32: &norm_query,
            norm_conv_f32: &norm_conv,
            conv_f16: &conv_f16,
        },
        PleGeometry::QWEN38_FLASH_NEXT,
    )?;
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    write_outputs(output_dir, &outputs)?;
    println!(
        "{{\"schema\":\"lokai.qwen4-exp.ple-component-probe.v1\",\"token_count\":{},\"embedding_values\":{},\"hidden_values\":{},\"output_values\":{},\"elapsed_ms\":{:.6}}}",
        token_count,
        embeddings.len(),
        hidden.len(),
        outputs.output.len(),
        elapsed_ms,
    );
    Ok(())
}
