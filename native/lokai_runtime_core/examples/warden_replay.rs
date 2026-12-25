//! Replay private text against Warden without logging the text or running a model.
use lokai_runtime_core::{AdaptiveCompletionContract, AdaptiveCompletionState};
use serde_json::{json, Value};
use std::{env, fs, time::Instant};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    if args.len() != 4 {
        return Err("usage: warden_replay TOKENIZER_JSON TEXT_UTF8 CONTRACT_JSON | warden_replay --ids TOKEN_IDS_JSON CONTRACT_JSON".into());
    }
    let original_ids = args[1] == "--ids";
    let ids: Vec<usize> = if original_ids {
        serde_json::from_str(&fs::read_to_string(&args[2])?)?
    } else {
        let text = fs::read_to_string(&args[2])?;
        let encoded: Value = serde_json::from_str(
            &lokai_tokenizer::encode_prompt_json(&args[1], &text)?,
        )?;
        serde_json::from_value(encoded["prompt_ids"].clone())?
    };
    let contract = AdaptiveCompletionContract::from_json(
        &fs::read_to_string(&args[3])?, ids.len().max(1), usize::MAX,
    )?;
    let started = Instant::now();
    let mut state = AdaptiveCompletionState::new(&contract);
    let mut stopped = false;
    for &token in &ids {
        if state.observe_next(&contract, token) {
            stopped = true;
            break;
        }
    }
    let observed = state.observed_token_history.len();
    println!("{}", json!({
        "schema": "lokai.warden-text-replay.v1",
        "basis": if original_ids { "original_generated_token_ids" } else { "retokenized_text_not_original_generated_ids" },
        "reconstructed_tokens": ids.len(), "observed_tokens": observed,
        "interrupted": stopped, "wall_seconds": started.elapsed().as_secs_f64(),
        "warden": state.as_json(&contract, observed),
        "raw_text_logged": false,
    }));
    Ok(())
}
