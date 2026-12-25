use lokai_model_qwen4_exp_core::{
    run_sparse_moe_f32, PleGeometry, SharedExpertWeights, SparseExpertWeights,
};
use std::collections::BTreeSet;
use std::env;
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

fn read_f32(path: &Path) -> Result<Vec<f32>, Box<dyn Error>> {
    let bytes = fs::read(path)?;
    if bytes.len() % 4 != 0 {
        return Err(format!("F32 payload is not aligned: {}", path.display()).into());
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
        .collect())
}

fn read_u32(path: &Path) -> Result<Vec<usize>, Box<dyn Error>> {
    let bytes = fs::read(path)?;
    if bytes.len() % 4 != 0 {
        return Err(format!("U32 payload is not aligned: {}", path.display()).into());
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|chunk| u32::from_le_bytes(chunk.try_into().unwrap()) as usize)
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
    if args.len() != 11 {
        return Err("usage: qwen38_sparse_moe_probe INPUT_F32 SCORES_F32 INDICES_U32 EXPERT_DIR SHARED_GATE_Q2 SHARED_UP_Q2 SHARED_DOWN_Q2 SHARED_OUTPUT_GATE_BF16 OUTPUT_DIR TOKENS INTERMEDIATE".into());
    }
    let input_path = PathBuf::from(&args[0]);
    let scores_path = PathBuf::from(&args[1]);
    let indices_path = PathBuf::from(&args[2]);
    let expert_dir = PathBuf::from(&args[3]);
    let output_dir = PathBuf::from(&args[8]);
    let token_count = args[9].to_string_lossy().parse::<usize>()?;
    let intermediate_size = args[10].to_string_lossy().parse::<usize>()?;
    fs::create_dir_all(&output_dir)?;
    let input = read_f32(&input_path)?;
    let scores = read_f32(&scores_path)?;
    let indices = read_u32(&indices_path)?;
    let unique: BTreeSet<_> = indices.iter().copied().collect();
    let mut payloads = Vec::with_capacity(unique.len());
    for expert_index in unique {
        payloads.push((
            expert_index,
            fs::read(expert_dir.join(format!("{expert_index}.gate.q2.bin")))?,
            fs::read(expert_dir.join(format!("{expert_index}.up.q2.bin")))?,
            fs::read(expert_dir.join(format!("{expert_index}.down.q2.bin")))?,
        ));
    }
    let sources: Vec<_> = payloads
        .iter()
        .map(|(expert_index, gate, up, down)| SparseExpertWeights {
            expert_index: *expert_index,
            gate_q2_0: gate,
            up_q2_0: up,
            down_q2_0: down,
        })
        .collect();
    let shared_gate = fs::read(PathBuf::from(&args[4]))?;
    let shared_up = fs::read(PathBuf::from(&args[5]))?;
    let shared_down = fs::read(PathBuf::from(&args[6]))?;
    let shared_output_gate = fs::read(PathBuf::from(&args[7]))?;
    let started = Instant::now();
    let output = run_sparse_moe_f32(
        &input,
        token_count,
        &scores,
        &indices,
        &sources,
        SharedExpertWeights {
            gate_q2_0: &shared_gate,
            up_q2_0: &shared_up,
            down_q2_0: &shared_down,
            output_gate_bf16: &shared_output_gate,
        },
        intermediate_size,
        PleGeometry::QWEN38_FLASH_NEXT,
    )?;
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    write_f32(&output_dir.join("rust_routed.f32.bin"), &output.routed)?;
    write_f32(&output_dir.join("rust_shared.f32.bin"), &output.shared)?;
    write_f32(&output_dir.join("rust_output.f32.bin"), &output.output)?;
    println!(
        "{{\"schema\":\"lokai.qwen38-flash-next.sparse-moe-probe.v1\",\"tokens\":{},\"unique_experts\":{},\"elapsed_ms\":{:.6}}}",
        token_count,
        sources.len(),
        elapsed_ms
    );
    Ok(())
}
