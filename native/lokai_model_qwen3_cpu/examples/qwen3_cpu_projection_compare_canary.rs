use lokai_model_qwen3_cpu_module::{
    Qwen3CpuModelSession, Qwen3CpuProjectionMode, Qwen3CpuSourcePack, Qwen3CpuSourcePackOpen,
    Qwen3CpuTokenExecution,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

fn main() {
    if let Err(error) = run() {
        eprintln!("{error}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let pack_root = absolute(args.next(), "pack root")?;
    let identity_path = absolute(args.next(), "identity manifest")?;
    let prompt = parse_token_ids(
        &args
            .next()
            .ok_or_else(|| "prompt token ids required".to_string())?,
    )?;
    let maximum_new_tokens = parse::<usize>(args.next(), "maximum new tokens")?;
    let top_k = parse::<usize>(args.next(), "top k")?;
    let context_capacity_rows = parse::<usize>(args.next(), "context capacity")?;
    let receipt_path = absolute(args.next(), "receipt path")?;
    if args.next().is_some() {
        return Err("unexpected extra argument".into());
    }
    if maximum_new_tokens == 0 || top_k == 0 {
        return Err("maximum new tokens and top k must be nonzero".into());
    }
    let candidate_mode_name = std::env::var("LOKAI_QWEN3_CPU_PROJECTION_COMPARE_CANDIDATE")
        .unwrap_or_else(|_| default_candidate_mode().to_string());
    let control_mode_name = std::env::var("LOKAI_QWEN3_CPU_PROJECTION_COMPARE_CONTROL")
        .unwrap_or_else(|_| "avx2".to_string());
    let candidate_mode = projection_mode(&candidate_mode_name)?;
    let control_mode = projection_mode(&control_mode_name)?;
    let (candidate_scope, activation_projection_path) = match candidate_mode_name.as_str() {
        "avxvnni_all" => (
            "all_packed_q8_projections_with_q8_activations",
            "avxvnni_q8_activation_qkv_attention_output_ffn_and_output_head",
        ),
        "avxvnni_multirow" => (
            "all_packed_q8_projections_with_adaptive_single_or_multirow_q8_activations",
            "avxvnni_q8_activation_weight_reuse_prefill_and_single_row_decode",
        ),
        "avxvnni_ffn" => (
            "ffn_projections_with_q8_activations",
            "avx2_f32_activation_attention_and_output_head",
        ),
        _ => (
            "exact_f32_activation_projection_schedule",
            "avx2_f32_activation_all_projections",
        ),
    };

    let config_path = [
        pack_root.join("config.json"),
        pack_root.join("model_config.json"),
    ]
    .into_iter()
    .find(|path| path.is_file())
    .ok_or_else(|| "model config missing: expected config.json or model_config.json".to_string())?;
    let source_pack = Arc::new(Qwen3CpuSourcePack::open(Qwen3CpuSourcePackOpen {
        model_config_json: read(config_path)?,
        tensor_map_json: read(pack_root.join("tensor_map.json"))?,
        identity_manifest_json: read(identity_path)?,
        pack_root,
    })?);
    let mut control = Qwen3CpuModelSession::open(
        Arc::clone(&source_pack),
        control_mode,
        context_capacity_rows,
    )?;
    let mut candidate = Qwen3CpuModelSession::open(
        Arc::clone(&source_pack),
        candidate_mode,
        context_capacity_rows,
    )?;

    let mut row_receipts = Vec::new();
    let mut generated_control = Vec::new();
    let mut generated_candidate = Vec::new();
    let mut maximum_value_difference = 0.0f32;
    let mut squared_difference = 0.0f64;
    let mut squared_control = 0.0f64;
    let mut compared_values = 0usize;
    let mut minimum_overlap = top_k;
    let mut exact_ordered_rows = 0usize;
    let mut selected_token_rows = 0usize;

    let mut last_control = None;
    let mut last_candidate = None;
    for (row_index, token_id) in prompt.iter().copied().enumerate() {
        let (control_execution, candidate_execution) = execute_pair(
            &mut control,
            &mut candidate,
            token_id,
            token_id,
            top_k,
            row_index % 2 == 0,
        )?;
        accumulate_row(
            row_index,
            "prompt",
            &control_execution,
            &candidate_execution,
            &mut row_receipts,
            &mut maximum_value_difference,
            &mut squared_difference,
            &mut squared_control,
            &mut compared_values,
            &mut minimum_overlap,
            &mut exact_ordered_rows,
            &mut selected_token_rows,
        );
        last_control = Some(control_execution);
        last_candidate = Some(candidate_execution);
    }

    let mut next_control = last_control
        .ok_or_else(|| "control prompt execution missing".to_string())?
        .selected_token_id;
    let mut next_candidate = last_candidate
        .ok_or_else(|| "candidate prompt execution missing".to_string())?
        .selected_token_id;
    generated_control.push(next_control);
    generated_candidate.push(next_candidate);

    while generated_control.len() < maximum_new_tokens
        && generated_candidate.len() < maximum_new_tokens
    {
        let row_index = prompt.len() + generated_control.len() - 1;
        let (control_execution, candidate_execution) = execute_pair(
            &mut control,
            &mut candidate,
            next_control,
            next_candidate,
            top_k,
            row_index % 2 == 0,
        )?;
        accumulate_row(
            row_index,
            "decode",
            &control_execution,
            &candidate_execution,
            &mut row_receipts,
            &mut maximum_value_difference,
            &mut squared_difference,
            &mut squared_control,
            &mut compared_values,
            &mut minimum_overlap,
            &mut exact_ordered_rows,
            &mut selected_token_rows,
        );
        next_control = control_execution.selected_token_id;
        next_candidate = candidate_execution.selected_token_id;
        generated_control.push(next_control);
        generated_candidate.push(next_candidate);
        let control_stopped = source_pack
            .role_plan()
            .geometry
            .eos_token_ids
            .contains(&next_control);
        let candidate_stopped = source_pack
            .role_plan()
            .geometry
            .eos_token_ids
            .contains(&next_candidate);
        if control_stopped || candidate_stopped {
            break;
        }
    }

    let row_count = row_receipts.len();
    let receipt = json!({
        "schema_version": "lokai.qwen3.q8.cpu.projection-compare-canary.v2",
        "model_id": "qwen3_4b_instruct_2507_q8",
        "control_mode": control_mode_name,
        "candidate_mode": candidate_mode_name,
        "candidate_scope": candidate_scope,
        "activation_projection_path": activation_projection_path,
        "prompt_token_count": prompt.len(),
        "top_k": top_k,
        "row_count": row_count,
        "generated_control": generated_control,
        "generated_candidate": generated_candidate,
        "generated_control_sha256": token_sha256(&generated_control),
        "generated_candidate_sha256": token_sha256(&generated_candidate),
        "selected_token_rows_equal": selected_token_rows,
        "selected_token_rows_total": row_count,
        "ordered_topk_exact_rows": exact_ordered_rows,
        "ordered_topk_total_rows": row_count,
        "minimum_topk_overlap": minimum_overlap,
        "maximum_topk_value_difference": maximum_value_difference,
        "topk_value_normalized_rms": (squared_difference / squared_control.max(f64::MIN_POSITIVE)).sqrt(),
        "compared_topk_values": compared_values,
        "row_receipts": row_receipts,
    });
    let encoded = serde_json::to_vec_pretty(&receipt).map_err(|error| error.to_string())?;
    if let Some(parent) = receipt_path.parent() {
        fs::create_dir_all(parent)
            .map_err(|error| format!("create {}:{error}", parent.display()))?;
    }
    fs::write(&receipt_path, &encoded)
        .map_err(|error| format!("write {}:{error}", receipt_path.display()))?;
    println!(
        "{}",
        String::from_utf8(encoded).map_err(|error| error.to_string())?
    );
    Ok(())
}

fn projection_mode(value: &str) -> Result<Qwen3CpuProjectionMode, String> {
    match value {
        "auto" => Ok(Qwen3CpuProjectionMode::Auto),
        "avx2" => Ok(Qwen3CpuProjectionMode::Avx2),
        "avx2_fused_ffn" => Ok(Qwen3CpuProjectionMode::Avx2FusedFfn),
        "avx2_adaptive_ffn_qkv" => Ok(Qwen3CpuProjectionMode::Avx2AdaptiveFfnQkv),
        "avx2_adaptive_row_interleaved" => Ok(Qwen3CpuProjectionMode::Avx2AdaptiveRowInterleaved),
        #[cfg(feature = "avxvnni-canary")]
        "avxvnni_ffn" => Ok(Qwen3CpuProjectionMode::AvxVnniFfn),
        #[cfg(feature = "avxvnni-canary")]
        "avxvnni_all" => Ok(Qwen3CpuProjectionMode::AvxVnniAll),
        #[cfg(feature = "avxvnni-canary")]
        "avxvnni_multirow" => Ok(Qwen3CpuProjectionMode::AvxVnniMultirow),
        value => Err(format!("projection comparison candidate invalid:{value}")),
    }
}

fn default_candidate_mode() -> &'static str {
    #[cfg(feature = "avxvnni-canary")]
    {
        "avxvnni_ffn"
    }
    #[cfg(not(feature = "avxvnni-canary"))]
    {
        "avx2_fused_ffn"
    }
}

fn execute_pair(
    control: &mut Qwen3CpuModelSession,
    candidate: &mut Qwen3CpuModelSession,
    control_token: u32,
    candidate_token: u32,
    top_k: usize,
    control_first: bool,
) -> Result<(Qwen3CpuTokenExecution, Qwen3CpuTokenExecution), String> {
    if control_first {
        Ok((
            control.execute_token(control_token, top_k)?,
            candidate.execute_token(candidate_token, top_k)?,
        ))
    } else {
        let candidate_execution = candidate.execute_token(candidate_token, top_k)?;
        let control_execution = control.execute_token(control_token, top_k)?;
        Ok((control_execution, candidate_execution))
    }
}

#[allow(clippy::too_many_arguments)]
fn accumulate_row(
    row_index: usize,
    phase: &str,
    control: &Qwen3CpuTokenExecution,
    candidate: &Qwen3CpuTokenExecution,
    receipts: &mut Vec<Value>,
    maximum_value_difference: &mut f32,
    squared_difference: &mut f64,
    squared_control: &mut f64,
    compared_values: &mut usize,
    minimum_overlap: &mut usize,
    exact_ordered_rows: &mut usize,
    selected_token_rows: &mut usize,
) {
    let candidate_values = candidate
        .topk
        .ids
        .iter()
        .copied()
        .zip(candidate.topk.values.iter().copied())
        .collect::<HashMap<_, _>>();
    let mut overlap = 0usize;
    let mut row_maximum_difference = 0.0f32;
    let mut row_squared_difference = 0.0f64;
    let mut row_squared_control = 0.0f64;
    for (token_id, control_value) in control
        .topk
        .ids
        .iter()
        .copied()
        .zip(control.topk.values.iter().copied())
    {
        if let Some(candidate_value) = candidate_values.get(&token_id).copied() {
            overlap += 1;
            let difference = (control_value - candidate_value).abs();
            row_maximum_difference = row_maximum_difference.max(difference);
            row_squared_difference += f64::from(difference) * f64::from(difference);
            row_squared_control += f64::from(control_value) * f64::from(control_value);
        }
    }
    let ordered_equal = control.topk.ids == candidate.topk.ids;
    let selected_equal = control.selected_token_id == candidate.selected_token_id;
    if ordered_equal {
        *exact_ordered_rows += 1;
    }
    if selected_equal {
        *selected_token_rows += 1;
    }
    *minimum_overlap = (*minimum_overlap).min(overlap);
    *maximum_value_difference = (*maximum_value_difference).max(row_maximum_difference);
    *squared_difference += row_squared_difference;
    *squared_control += row_squared_control;
    *compared_values += overlap;
    let control_body_us = control.block_wall_us.iter().copied().sum::<u64>();
    let candidate_body_us = candidate.block_wall_us.iter().copied().sum::<u64>();
    let control_qkv_us = control
        .block_stage_wall_us
        .iter()
        .map(|stages| stages[1])
        .sum::<u64>();
    let candidate_qkv_us = candidate
        .block_stage_wall_us
        .iter()
        .map(|stages| stages[1])
        .sum::<u64>();
    let control_attention_output_us = control
        .block_stage_wall_us
        .iter()
        .map(|stages| stages[4])
        .sum::<u64>();
    let candidate_attention_output_us = candidate
        .block_stage_wall_us
        .iter()
        .map(|stages| stages[4])
        .sum::<u64>();
    let control_ffn_us = control
        .block_stage_wall_us
        .iter()
        .map(|stages| stages[6])
        .sum::<u64>();
    let candidate_ffn_us = candidate
        .block_stage_wall_us
        .iter()
        .map(|stages| stages[6])
        .sum::<u64>();
    receipts.push(json!({
        "row_index": row_index,
        "phase": phase,
        "control_selected_token_id": control.selected_token_id,
        "candidate_selected_token_id": candidate.selected_token_id,
        "selected_token_equal": selected_equal,
        "ordered_topk_equal": ordered_equal,
        "topk_overlap": overlap,
        "maximum_common_topk_value_difference": row_maximum_difference,
        "common_topk_value_normalized_rms": (row_squared_difference / row_squared_control.max(f64::MIN_POSITIVE)).sqrt(),
        "control_elapsed_us": control.elapsed_us,
        "candidate_elapsed_us": candidate.elapsed_us,
        "control_body_us": control_body_us,
        "candidate_body_us": candidate_body_us,
        "control_qkv_us": control_qkv_us,
        "candidate_qkv_us": candidate_qkv_us,
        "control_attention_output_us": control_attention_output_us,
        "candidate_attention_output_us": candidate_attention_output_us,
        "control_ffn_us": control_ffn_us,
        "candidate_ffn_us": candidate_ffn_us,
        "control_nonfinite_count": control.topk.nonfinite_count,
        "candidate_nonfinite_count": candidate.topk.nonfinite_count,
    }));
}

fn token_sha256(tokens: &[u32]) -> String {
    let mut hasher = Sha256::new();
    for token in tokens {
        hasher.update(token.to_le_bytes());
    }
    hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

fn parse_token_ids(value: &str) -> Result<Vec<u32>, String> {
    let values = value
        .split(',')
        .map(|part| {
            part.trim()
                .parse::<u32>()
                .map_err(|error| format!("prompt token id invalid:{part}:{error}"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    if values.is_empty() {
        return Err("prompt token ids empty".into());
    }
    Ok(values)
}

fn absolute(raw: Option<String>, label: &str) -> Result<PathBuf, String> {
    let path = PathBuf::from(raw.ok_or_else(|| format!("{label} required"))?);
    if !path.is_absolute() {
        return Err(format!("{label} must be absolute:{}", path.display()));
    }
    Ok(path)
}

fn parse<T>(raw: Option<String>, label: &str) -> Result<T, String>
where
    T: std::str::FromStr,
    T::Err: std::fmt::Display,
{
    raw.ok_or_else(|| format!("{label} required"))?
        .parse()
        .map_err(|error| format!("{label} invalid:{error}"))
}

fn read(path: PathBuf) -> Result<Vec<u8>, String> {
    fs::read(&path).map_err(|error| format!("read {}:{error}", path.display()))
}
