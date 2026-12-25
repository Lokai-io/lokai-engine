use lokai_model_qwen3_cpu_module::{
    Qwen3CpuModelSession, Qwen3CpuProjectionMode, Qwen3CpuPromptExecution, Qwen3CpuSourcePack,
    Qwen3CpuSourcePackOpen, Qwen3CpuTokenExecution, Qwen3CpuTopKRow,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

struct PathRun {
    prompt: Qwen3CpuPromptExecution,
    next: Qwen3CpuTokenExecution,
}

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
    let prompt_token_ids = parse_token_ids(
        &args
            .next()
            .ok_or_else(|| "prompt token ids required".to_string())?,
    )?;
    let top_k = parse::<usize>(args.next(), "top k")?;
    let context_capacity_rows = parse::<usize>(args.next(), "context capacity")?;
    let repetitions = parse::<usize>(args.next(), "repetitions")?;
    if repetitions == 0 {
        return Err("repetitions must be positive".into());
    }
    let projection_mode = match args.next().as_deref().unwrap_or("auto") {
        "auto" => Qwen3CpuProjectionMode::Auto,
        "reference" => Qwen3CpuProjectionMode::Reference,
        "avx2" => Qwen3CpuProjectionMode::Avx2,
        "avx2_fused_ffn" => Qwen3CpuProjectionMode::Avx2FusedFfn,
        #[cfg(feature = "avxvnni-canary")]
        "avxvnni_ffn" => Qwen3CpuProjectionMode::AvxVnniFfn,
        #[cfg(feature = "avxvnni-canary")]
        "avxvnni_all" => Qwen3CpuProjectionMode::AvxVnniAll,
        #[cfg(feature = "avxvnni-canary")]
        "avxvnni_multirow" => Qwen3CpuProjectionMode::AvxVnniMultirow,
        value => return Err(format!("projection mode invalid:{value}")),
    };
    let receipt_path = args.next().map(PathBuf::from);
    if args.next().is_some() {
        return Err("unexpected extra argument".into());
    }

    let config_path = [
        pack_root.join("config.json"),
        pack_root.join("model_config.json"),
    ]
    .into_iter()
    .find(|path| path.is_file())
    .ok_or_else(|| "model config missing: expected config.json or model_config.json".to_string())?;
    let activation_started = Instant::now();
    let source_pack = Arc::new(Qwen3CpuSourcePack::open(Qwen3CpuSourcePackOpen {
        model_config_json: read(config_path)?,
        tensor_map_json: read(pack_root.join("tensor_map.json"))?,
        identity_manifest_json: read(identity_path)?,
        pack_root,
    })?);
    let activation_wall_us = elapsed_us(activation_started);

    let mut measured = Vec::with_capacity(repetitions);
    for iteration in 0..=repetitions {
        let candidate_first = iteration % 2 == 1;
        let (baseline, candidate) = if candidate_first {
            let candidate = execute_path(
                Arc::clone(&source_pack),
                projection_mode,
                context_capacity_rows,
                &prompt_token_ids,
                top_k,
                true,
            )?;
            let baseline = execute_path(
                Arc::clone(&source_pack),
                projection_mode,
                context_capacity_rows,
                &prompt_token_ids,
                top_k,
                false,
            )?;
            (baseline, candidate)
        } else {
            let baseline = execute_path(
                Arc::clone(&source_pack),
                projection_mode,
                context_capacity_rows,
                &prompt_token_ids,
                top_k,
                false,
            )?;
            let candidate = execute_path(
                Arc::clone(&source_pack),
                projection_mode,
                context_capacity_rows,
                &prompt_token_ids,
                top_k,
                true,
            )?;
            (baseline, candidate)
        };
        require_exact(&baseline, &candidate)?;
        if iteration != 0 {
            measured.push(json!({
                "iteration": iteration,
                "order": if candidate_first { "candidate_baseline" } else { "baseline_candidate" },
                "baseline_prompt_wall_us": baseline.prompt.elapsed_us,
                "candidate_prompt_wall_us": candidate.prompt.elapsed_us,
                "baseline_next_row_wall_us": baseline.next.elapsed_us,
                "candidate_next_row_wall_us": candidate.next.elapsed_us,
                "prompt_topk_sha256": topk_sha256(&baseline.prompt.topk),
                "next_topk_sha256": topk_sha256(&baseline.next.topk),
                "selected_token_id": baseline.prompt.selected_token_id,
                "next_selected_token_id": baseline.next.selected_token_id,
                "baseline_receipt": baseline.prompt.receipt,
                "candidate_receipt": candidate.prompt.receipt,
                "baseline_next_receipt": baseline.next.receipt,
                "candidate_next_receipt": candidate.next.receipt,
            }));
        }
    }

    let baseline_mean = mean_field(&measured, "baseline_prompt_wall_us")?;
    let candidate_mean = mean_field(&measured, "candidate_prompt_wall_us")?;
    let receipt = json!({
        "schema_version": "lokai.qwen3.packed.cpu.blockwise-prefill-abba.v1",
        "ok": true,
        "activation_wall_us": activation_wall_us,
        "source_pack": source_pack.receipt(),
        "prompt_token_ids": prompt_token_ids,
        "prompt_rows": prompt_token_ids.len(),
        "top_k": top_k,
        "repetitions": repetitions,
        "projection_mode": projection_mode.id(),
        "exact_terminal_topk": true,
        "exact_next_decode_topk": true,
        "baseline_mean_prompt_wall_us": baseline_mean,
        "candidate_mean_prompt_wall_us": candidate_mean,
        "candidate_speedup": baseline_mean / candidate_mean,
        "measurements": measured,
        "qualified_for_product_auto": false,
    });
    let encoded = serde_json::to_vec_pretty(&receipt).map_err(|error| error.to_string())?;
    if let Some(path) = receipt_path {
        if !path.is_absolute() {
            return Err(format!("receipt path must be absolute:{}", path.display()));
        }
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)
                .map_err(|error| format!("create {}:{error}", parent.display()))?;
        }
        fs::write(&path, &encoded).map_err(|error| format!("write {}:{error}", path.display()))?;
    }
    println!(
        "{}",
        String::from_utf8(encoded).map_err(|error| error.to_string())?
    );
    Ok(())
}

fn execute_path(
    source_pack: Arc<Qwen3CpuSourcePack>,
    projection_mode: Qwen3CpuProjectionMode,
    context_capacity_rows: usize,
    prompt_token_ids: &[u32],
    top_k: usize,
    blockwise: bool,
) -> Result<PathRun, String> {
    let mut session =
        Qwen3CpuModelSession::open(source_pack, projection_mode, context_capacity_rows)?;
    let prompt = if blockwise {
        session.execute_prompt_blockwise(prompt_token_ids, top_k)?
    } else {
        session.execute_prompt_tokenwise_canary(prompt_token_ids, top_k)?
    };
    let next = session.execute_token(prompt.selected_token_id, top_k)?;
    Ok(PathRun { prompt, next })
}

fn require_exact(baseline: &PathRun, candidate: &PathRun) -> Result<(), String> {
    if baseline.prompt.selected_token_id != candidate.prompt.selected_token_id {
        return Err(format!(
            "terminal token mismatch:{}!={}",
            baseline.prompt.selected_token_id, candidate.prompt.selected_token_id
        ));
    }
    require_topk_exact("terminal", &baseline.prompt.topk, &candidate.prompt.topk)?;
    if baseline.next.selected_token_id != candidate.next.selected_token_id {
        return Err(format!(
            "next token mismatch:{}!={}",
            baseline.next.selected_token_id, candidate.next.selected_token_id
        ));
    }
    require_topk_exact("next", &baseline.next.topk, &candidate.next.topk)
}

fn require_topk_exact(
    label: &str,
    baseline: &Qwen3CpuTopKRow,
    candidate: &Qwen3CpuTopKRow,
) -> Result<(), String> {
    if baseline.ids != candidate.ids
        || baseline.values.len() != candidate.values.len()
        || baseline
            .values
            .iter()
            .zip(&candidate.values)
            .any(|(left, right)| left.to_bits() != right.to_bits())
        || baseline.nonfinite_count != candidate.nonfinite_count
    {
        return Err(format!("{label} topk mismatch"));
    }
    Ok(())
}

fn topk_sha256(topk: &Qwen3CpuTopKRow) -> String {
    let mut hasher = Sha256::new();
    for (token_id, value) in topk.ids.iter().zip(&topk.values) {
        hasher.update((*token_id as u64).to_le_bytes());
        hasher.update(value.to_bits().to_le_bytes());
    }
    hasher.update((topk.nonfinite_count as u64).to_le_bytes());
    let digest: [u8; 32] = hasher.finalize().into();
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn mean_field(rows: &[Value], field: &str) -> Result<f64, String> {
    let total = rows.iter().try_fold(0.0f64, |sum, row| {
        row.get(field)
            .and_then(Value::as_u64)
            .map(|value| sum + value as f64)
            .ok_or_else(|| format!("measurement field missing:{field}"))
    })?;
    Ok(total / rows.len() as f64)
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

fn elapsed_us(started: Instant) -> u64 {
    started.elapsed().as_micros().min(u64::MAX as u128) as u64
}
