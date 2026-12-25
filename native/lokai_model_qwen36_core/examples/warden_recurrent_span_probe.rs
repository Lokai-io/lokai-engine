use lokai_model_qwen36_core::qwen35_detect_recurrent_span;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::PathBuf;

const MIN_STEPS: usize = 512;
const WINDOW_TOKENS: usize = 1024;
const NGRAM_TOKENS: usize = 16;
const MIN_MATCHED_NGRAMS: usize = 48;
const MIN_REPEAT_OCCURRENCES: usize = 3;

fn token_window_hash(tokens: &[usize]) -> u64 {
    let mut hash = 0xcbf29ce484222325u64;
    for token in tokens {
        for byte in (*token as u64).to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x100000001b3);
        }
    }
    hash
}

fn legacy_matched_ngram_count(token_ids: &[usize]) -> usize {
    if token_ids.len() < MIN_STEPS {
        return 0;
    }
    let start = token_ids.len().saturating_sub(WINDOW_TOKENS);
    let window = &token_ids[start..];
    let compared_ngrams = window.len().saturating_sub(NGRAM_TOKENS - 1);
    let mut occurrences_by_hash = HashMap::<u64, (usize, usize, usize)>::new();
    let mut matched_ngrams = 0usize;
    for offset in 0..compared_ngrams {
        let candidate = &window[offset..offset + NGRAM_TOKENS];
        let hash = token_window_hash(candidate);
        if let Some((first_offset, last_offset, occurrences)) = occurrences_by_hash.get_mut(&hash) {
            if last_offset.saturating_add(NGRAM_TOKENS) <= offset
                && &window[*first_offset..*first_offset + NGRAM_TOKENS] == candidate
            {
                *last_offset = offset;
                *occurrences = occurrences.saturating_add(1);
                if *occurrences >= MIN_REPEAT_OCCURRENCES {
                    matched_ngrams = matched_ngrams.saturating_add(1);
                }
            }
        } else {
            occurrences_by_hash.insert(hash, (offset, offset, 1));
        }
    }
    matched_ngrams
}

fn parse_tokens(value: &Value) -> Result<Vec<usize>, String> {
    let values = value
        .as_array()
        .ok_or_else(|| "token_fixture_must_be_array".to_string())?;
    values
        .iter()
        .enumerate()
        .map(|(index, value)| {
            value
                .as_u64()
                .map(|token| token as usize)
                .ok_or_else(|| format!("token_fixture_value_invalid:{index}"))
        })
        .collect()
}

fn main() -> Result<(), String> {
    let input = env::args_os()
        .nth(1)
        .map(PathBuf::from)
        .ok_or_else(|| "usage: warden_recurrent_span_probe <token_ids.json>".to_string())?;
    let raw =
        fs::read_to_string(&input).map_err(|error| format!("token_fixture_read_failed:{error}"))?;
    let value: Value = serde_json::from_str(&raw)
        .map_err(|error| format!("token_fixture_parse_failed:{error}"))?;
    let tokens = parse_tokens(&value)?;
    let legacy_matched_ngrams = legacy_matched_ngram_count(&tokens);
    let repaired_detected = qwen35_detect_recurrent_span(
        &tokens,
        MIN_STEPS,
        WINDOW_TOKENS,
        NGRAM_TOKENS,
        MIN_MATCHED_NGRAMS,
        MIN_REPEAT_OCCURRENCES,
    )
    .is_some();
    let receipt = json!({
        "schema": "lokai.qwen35.warden_recurrent_span_probe.v1",
        "input": input,
        "token_count": tokens.len(),
        "contract": {
            "minimum_steps": MIN_STEPS,
            "window_tokens": WINDOW_TOKENS,
            "ngram_tokens": NGRAM_TOKENS,
            "minimum_matched_ngrams": MIN_MATCHED_NGRAMS,
            "minimum_repeat_occurrences": MIN_REPEAT_OCCURRENCES,
        },
        "legacy_matched_ngrams": legacy_matched_ngrams,
        "legacy_recurrent_span_detected": legacy_matched_ngrams >= MIN_MATCHED_NGRAMS,
        "repaired_recurrent_span_detected": repaired_detected,
        "passed": legacy_matched_ngrams >= MIN_MATCHED_NGRAMS && !repaired_detected,
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&receipt)
            .map_err(|error| format!("receipt_encode_failed:{error}"))?
    );
    if receipt["passed"] == Value::Bool(true) {
        Ok(())
    } else {
        Err("warden_recurrent_span_probe_failed".to_string())
    }
}
