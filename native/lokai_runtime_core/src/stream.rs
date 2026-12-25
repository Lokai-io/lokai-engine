//! Model-independent live token streaming and cancellation state.

use serde_json::Value;
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{Mutex, OnceLock};

#[derive(Default)]
struct LiveTokenStreamState {
    queues: HashMap<String, VecDeque<Value>>,
    cancelled: HashSet<String>,
}

static LIVE_TOKEN_STREAM_STATE: OnceLock<Mutex<LiveTokenStreamState>> = OnceLock::new();

fn state() -> &'static Mutex<LiveTokenStreamState> {
    LIVE_TOKEN_STREAM_STATE.get_or_init(|| Mutex::new(LiveTokenStreamState::default()))
}

fn queue_cap() -> usize {
    std::env::var("LOKAI_ENGINE_TOKEN_STREAM_QUEUE_CAP")
        .ok()
        .and_then(|value| value.trim().parse::<usize>().ok())
        .map(|value| value.clamp(128, 65_536))
        .unwrap_or(8_192)
}

pub fn live_token_stream_id() -> Option<String> {
    std::env::var("LOKAI_ENGINE_TOKEN_STREAM_ID")
        .ok()
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
}

fn emit_for_stream(
    stream_id: String,
    prompt_idx: usize,
    decode_step: usize,
    token_id: usize,
    token_count: usize,
) {
    let Ok(mut guard) = state().lock() else {
        return;
    };
    let cap = queue_cap();
    let queue = guard.queues.entry(stream_id.clone()).or_default();
    if queue.len() >= cap {
        queue.clear();
        queue.push_back(serde_json::json!({
            "type": "overflow",
            "stream_id": stream_id,
            "queue_cap": cap,
        }));
        guard.cancelled.insert(stream_id);
        return;
    }
    queue.push_back(serde_json::json!({
        "type": "token",
        "stream_id": stream_id,
        "prompt_idx": prompt_idx,
        "decode_step": decode_step,
        "token_id": token_id,
        "token_count": token_count,
    }));
}

pub fn live_token_stream_emit(
    prompt_idx: usize,
    decode_step: usize,
    token_id: usize,
    token_count: usize,
) {
    let Some(stream_id) = live_token_stream_id() else {
        return;
    };
    emit_for_stream(stream_id, prompt_idx, decode_step, token_id, token_count);
}

pub fn live_token_stream_cancel_requested() -> bool {
    let Some(stream_id) = live_token_stream_id() else {
        return false;
    };
    state()
        .lock()
        .ok()
        .map(|guard| guard.cancelled.contains(&stream_id))
        .unwrap_or(false)
}

fn checked_stream_id(stream_id: &str) -> Result<&str, String> {
    let clean_id = stream_id.trim();
    if clean_id.is_empty() {
        return Err("token stream id is required".to_string());
    }
    Ok(clean_id)
}

pub fn token_stream_drain(stream_id: &str, max_events: usize) -> Result<String, String> {
    let clean_id = checked_stream_id(stream_id)?;
    let limit = max_events.clamp(1, 65_536);
    let mut guard = state()
        .lock()
        .map_err(|_| "token stream state lock poisoned".to_string())?;
    let mut events = Vec::new();
    if let Some(queue) = guard.queues.get_mut(clean_id) {
        for _ in 0..limit {
            let Some(event) = queue.pop_front() else {
                break;
            };
            events.push(event);
        }
    }
    serde_json::to_string(&events).map_err(|error| error.to_string())
}

pub fn token_stream_cancel(stream_id: &str) -> Result<bool, String> {
    let clean_id = checked_stream_id(stream_id)?;
    let mut guard = state()
        .lock()
        .map_err(|_| "token stream state lock poisoned".to_string())?;
    Ok(guard.cancelled.insert(clean_id.to_string()))
}

pub fn token_stream_clear(stream_id: &str) -> Result<bool, String> {
    let clean_id = checked_stream_id(stream_id)?;
    let mut guard = state()
        .lock()
        .map_err(|_| "token stream state lock poisoned".to_string())?;
    let removed_queue = guard.queues.remove(clean_id).is_some();
    let removed_cancel = guard.cancelled.remove(clean_id);
    Ok(removed_queue || removed_cancel)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_ID: AtomicU64 = AtomicU64::new(1);

    fn stream_id(label: &str) -> String {
        format!(
            "runtime-core-{label}-{}-{}",
            std::process::id(),
            TEST_ID.fetch_add(1, Ordering::Relaxed)
        )
    }

    #[test]
    fn streams_tokens_in_order_and_honors_bounded_drain() {
        let id = stream_id("ordered");
        emit_for_stream(id.clone(), 3, 7, 41, 8);
        emit_for_stream(id.clone(), 3, 8, 42, 9);

        let first: Value = serde_json::from_str(&token_stream_drain(&id, 1).unwrap()).unwrap();
        assert_eq!(first.as_array().unwrap().len(), 1);
        assert_eq!(first[0]["token_id"], 41);
        assert_eq!(first[0]["decode_step"], 7);

        let second: Value = serde_json::from_str(&token_stream_drain(&id, 4).unwrap()).unwrap();
        assert_eq!(second.as_array().unwrap().len(), 1);
        assert_eq!(second[0]["token_id"], 42);
        assert!(token_stream_clear(&id).unwrap());
    }

    #[test]
    fn cancellation_and_clear_preserve_existing_contract() {
        let id = stream_id("cancel");
        assert!(token_stream_cancel(&id).unwrap());
        assert!(!token_stream_cancel(&id).unwrap());
        assert!(token_stream_clear(&id).unwrap());
        assert!(!token_stream_clear(&id).unwrap());
        assert_eq!(
            token_stream_drain(" ", 1).unwrap_err(),
            "token stream id is required"
        );
    }
}
