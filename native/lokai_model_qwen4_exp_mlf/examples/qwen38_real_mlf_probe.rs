use lokai_model_qwen4_exp_core::executor::{
    Qwen4ExpExecutor, Qwen4ExpSequenceState, Qwen4ExpTopology,
};
use lokai_model_qwen4_exp_mlf::Qwen4ExpMlfSource;
use serde_json::json;
use std::env;
use std::error::Error;
use std::path::PathBuf;
use std::time::Instant;

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = env::args_os().skip(1);
    let pack_root = PathBuf::from(
        args.next()
            .ok_or("usage: qwen38_real_mlf_probe PACK_ROOT AUTHORING_RECEIPT TOKEN_IDS")?,
    );
    let receipt = PathBuf::from(args.next().ok_or("missing authoring receipt")?);
    let token_ids = args
        .next()
        .ok_or("missing comma-delimited token IDs")?
        .to_string_lossy()
        .split(',')
        .map(|value| value.trim().parse::<u32>())
        .collect::<Result<Vec<_>, _>>()?;
    if token_ids.is_empty() || args.next().is_some() {
        return Err("provide at least one token ID and no extra arguments".into());
    }

    let open_started = Instant::now();
    let source = Qwen4ExpMlfSource::open(&pack_root, &receipt)?;
    let open_ms = open_started.elapsed().as_secs_f64() * 1000.0;
    let topology = Qwen4ExpTopology::qwen38_flash_next();
    let executor = Qwen4ExpExecutor::new(topology.clone())?;
    let mut state = Qwen4ExpSequenceState::new(topology.clone())?;
    let execute_started = Instant::now();
    let output = executor.execute_chunk(&source, &token_ids, 1, &mut state)?;
    let execute_ms = execute_started.elapsed().as_secs_f64() * 1000.0;
    let logits = output
        .logits
        .chunks_exact(topology.vocab_size)
        .last()
        .ok_or("missing final logits row")?;
    let mut ranked = (0..logits.len()).collect::<Vec<_>>();
    ranked.sort_unstable_by(|left, right| {
        logits[*right]
            .total_cmp(&logits[*left])
            .then_with(|| left.cmp(right))
    });
    let top = ranked
        .into_iter()
        .take(10)
        .map(|id| json!({"id": id, "value": logits[id]}))
        .collect::<Vec<_>>();
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "schema": "lokai.qwen4exp.real-mlf-full-depth-probe.v1",
            "status": "complete",
            "token_ids": token_ids,
            "tokens_seen": output.tokens_seen,
            "logits_to_keep": output.logits_token_count,
            "state_valid": state.valid,
            "source_open_ms": open_ms,
            "execute_ms": execute_ms,
            "top_k": top,
            "source_admission": source.admission_receipt(),
            "source_telemetry": source.telemetry(),
        }))?
    );
    Ok(())
}
