//! Asynchronous product observation. Queue pressure never blocks inference.

use crate::{PrefillEvent, PrefillEventKind, PrefillEventSink};
use lokai_tokenizer::StreamingTokenDecoder;
use serde_json::{json, Value};
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{sync_channel, Receiver, SyncSender};
use std::sync::{Mutex, OnceLock};
use std::thread;
use std::time::Instant;

const ACTION_PROGRESS_QUEUE_CAPACITY: usize = 1024;

struct ActionProgressSink {
    path: String,
    tx: SyncSender<ProgressItem>,
    closed: Receiver<()>,
}

impl ActionProgressSink {
    fn finish(self) -> bool {
        drop(self.tx);
        self.closed
            .recv_timeout(std::time::Duration::from_secs(2))
            .is_ok()
    }
}

enum ProgressItem {
    Event(String),
    Tokens {
        stream_id: String,
        tokenizer: String,
        start: usize,
        ids: Vec<u32>,
        reasoning_seeded: bool,
    },
}

static TEXT_SEQUENCE: AtomicU64 = AtomicU64::new(1);

/// Cursor for one response. Failed enqueue retries the suffix at the next batch.
pub struct ActionTextProgress {
    stream_id: String,
    offset: usize,
}

impl Default for ActionTextProgress {
    fn default() -> Self {
        Self {
            stream_id: format!(
                "{}-{}",
                std::process::id(),
                TEXT_SEQUENCE.fetch_add(1, Ordering::Relaxed)
            ),
            offset: 0,
        }
    }
}

impl ActionTextProgress {
    pub fn publish(&mut self, ids: &[u32]) {
        let Ok(tokenizer) = std::env::var("LOKAI_ACTION_MODEL_TOKENIZER") else {
            return;
        };
        if self.offset >= ids.len() {
            return;
        }
        let item = ProgressItem::Tokens {
            stream_id: self.stream_id.clone(),
            tokenizer,
            start: self.offset,
            ids: ids[self.offset..].to_vec(),
            reasoning_seeded: std::env::var("LOKAI_ACTION_MODEL_REASONING_SEEDED")
                .is_ok_and(|v| v == "1"),
        };
        if enqueue(item) {
            self.offset = ids.len();
        }
    }
}

static ACTION_PROGRESS_SINK: OnceLock<Mutex<Option<ActionProgressSink>>> = OnceLock::new();

/// Reports complete layers, never a fabricated fraction of finished tokens.
pub struct ModelPrefillProgress {
    layers: u32,
    rows: usize,
    started: Option<Instant>,
}

impl ModelPrefillProgress {
    pub fn from_environment(layers: u32, rows: usize) -> Self {
        Self {
            layers,
            rows,
            started: progress_enabled().then(Instant::now),
        }
    }

    fn payload(&self, event: &PrefillEvent) -> Option<Value> {
        let started = self.started?;
        if event.kind != PrefillEventKind::BlockCompleted {
            return None;
        }
        let completed = event.block_ordinal?.checked_add(1)?;
        if completed > self.layers
            || self.rows == 0
            || u64::from(completed).checked_mul(self.rows as u64)? != event.completed_block_rows
        {
            return None;
        }
        Some(json!({
            "schema_version": "lokai.native.model_progress.v1",
            "stage": "prefill_progress",
            "contains_model_text": false,
            "contains_token_payloads": false,
            "completed_layers": completed,
            "total_layers": self.layers,
            "prompt_rows": self.rows,
            "elapsed_ms": started.elapsed().as_secs_f64() * 1000.0,
        }))
    }
}

impl PrefillEventSink for ModelPrefillProgress {
    fn emit(&mut self, event: PrefillEvent) {
        if let Some(payload) = self.payload(&event) {
            emit_action_progress_payload(&payload);
        }
    }
}

fn progress_enabled() -> bool {
    std::env::var("LOKAI_ACTION_MODEL_PROGRESS_FILE")
        .ok()
        .is_some_and(|path| !path.trim().is_empty())
}

pub struct ModelActionProgress {
    sampling: Option<(usize, Instant)>,
    text: ActionTextProgress,
}

impl ModelActionProgress {
    pub fn from_environment() -> Self {
        let enabled = progress_enabled();
        let every = std::env::var("LOKAI_ACTION_MODEL_PROGRESS_EVERY")
            .ok()
            .and_then(|value| value.trim().parse::<usize>().ok())
            .filter(|value| *value > 0)
            .unwrap_or(8);
        Self {
            sampling: enabled.then(|| (every, Instant::now())),
            text: ActionTextProgress::default(),
        }
    }

    fn payload(&self, generated_tokens: usize, completed: bool) -> Option<Value> {
        let (every, started) = self.sampling?;
        if generated_tokens == 0 || (!completed && generated_tokens % every != 0) {
            return None;
        }
        Some(json!({
            "schema_version": "lokai.native.model_progress.v1",
            "stage": "decode_progress",
            "contains_model_text": false,
            "contains_token_payloads": false,
            "decode_tokens": generated_tokens,
            "elapsed_ms": started.elapsed().as_secs_f64() * 1000.0,
            "active_rows": usize::from(!completed),
            "completed_rows": usize::from(completed),
            "total_rows": 1,
        }))
    }

    pub fn observe(&mut self, generated: &[u32], completed: bool) {
        self.observe_visible(generated, generated.len(), completed);
    }

    fn prompt_payload(&mut self, completed: usize, total: usize) -> Option<Value> {
        let (every, started) = self.sampling.as_mut()?;
        if completed == 0 || completed > total || (completed != total && completed % *every != 0) {
            return None;
        }
        // The final prompt row also seeds the first answer token.
        let now = Instant::now();
        let elapsed_ms = now.duration_since(*started).as_secs_f64() * 1000.0;
        if completed == total {
            *started = now;
        }
        Some(json!({
            "schema_version": "lokai.native.model_progress.v1",
            "stage": "prefill_progress",
            "contains_model_text": false,
            "contains_token_payloads": false,
            "completed_rows": completed,
            "total_rows": total,
            "elapsed_ms": elapsed_ms,
        }))
    }

    pub fn observe_prompt_row(&mut self, completed: usize, total: usize) {
        if let Some(payload) = self.prompt_payload(completed, total) {
            emit_action_progress_payload(&payload);
        }
    }

    /// Report actual generated steps while keeping a terminal control token
    /// out of the display stream.
    pub fn observe_visible(&mut self, generated: &[u32], steps: usize, completed: bool) {
        if let Some(payload) = self.payload(steps, completed) {
            self.text.publish(generated);
            emit_action_progress_payload(&payload);
        }
    }

    pub fn flush_text(&mut self, generated: &[u32]) {
        if self.sampling.is_some() {
            self.text.publish(generated);
        }
    }
}

#[cfg(test)]
mod counter_tests {
    use super::*;

    #[test]
    fn blockwise_events_require_an_entire_layer_without_claiming_finished_tokens() {
        let observer = ModelPrefillProgress {
            layers: 36,
            rows: 571,
            started: Some(Instant::now() - std::time::Duration::from_secs(2)),
        };
        let mut event = PrefillEvent {
            kind: PrefillEventKind::BlockCompleted,
            block_ordinal: Some(2),
            sequence_id: None,
            completed_block_rows: 1713,
            completed_tile_dispatches: 3,
        };
        let payload = observer.payload(&event).unwrap();
        assert_eq!(payload["completed_layers"], 3);
        assert!(payload["elapsed_ms"].as_f64().unwrap() >= 2000.0);
        assert_eq!(payload["total_layers"], 36);
        assert_eq!(payload["prompt_rows"], 571);
        assert!(payload.get("completed_rows").is_none());
        event.completed_block_rows -= 1;
        assert!(observer.payload(&event).is_none());
        event.completed_block_rows += 1;
        event.kind = PrefillEventKind::TileCompleted;
        assert!(observer.payload(&event).is_none());
    }

    #[test]
    fn disabled_observer_never_builds_a_payload() {
        let observer = ModelActionProgress {
            sampling: None,
            text: ActionTextProgress::default(),
        };
        assert!(observer.payload(8, false).is_none());
        assert!(observer.payload(9, true).is_none());
    }

    #[test]
    fn prompt_and_decode_have_independent_clocks() {
        let start = Instant::now() - std::time::Duration::from_secs(2);
        let mut observer = ModelActionProgress {
            sampling: Some((8, start)),
            text: ActionTextProgress::default(),
        };
        assert!(observer.prompt_payload(7, 9).is_none());
        let partial = observer.prompt_payload(8, 9).unwrap();
        assert!(partial["elapsed_ms"].as_f64().unwrap() >= 2000.0);
        assert_eq!(observer.sampling.unwrap().1, start);
        let handoff = Instant::now();
        let final_row = observer.prompt_payload(9, 9).unwrap();
        assert!(final_row["elapsed_ms"].as_f64().unwrap() >= partial["elapsed_ms"].as_f64().unwrap());
        assert!(observer.sampling.unwrap().1 >= handoff);
        let decoded = observer.payload(1, true).unwrap();
        assert!(decoded["elapsed_ms"].is_number());
    }

    #[test]
    fn only_completed_token_counts_emit_progress() {
        let observer = ModelActionProgress {
            sampling: Some((8, Instant::now())),
            text: ActionTextProgress::default(),
        };
        assert!(observer.payload(0, false).is_none());
        assert!(observer.payload(7, false).is_none());
        let progress = observer.payload(8, false).unwrap();
        assert_eq!(progress["decode_tokens"], 8);
        assert_eq!(progress["active_rows"], 1);
        assert_eq!(progress["completed_rows"], 0);
        let terminal = observer.payload(9, true).unwrap();
        assert_eq!(terminal["decode_tokens"], 9);
        assert_eq!(terminal["active_rows"], 0);
        assert_eq!(terminal["completed_rows"], 1);
        assert_eq!(terminal["contains_model_text"], false);
        assert_eq!(terminal["contains_token_payloads"], false);
        assert!(terminal.get("token_ids").is_none());
        assert!(terminal.get("text").is_none());
    }
}

fn open_writer(path: &str) -> Option<BufWriter<File>> {
    OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .ok()
        .map(BufWriter::new)
}

fn spawn_sink(path: String) -> Option<ActionProgressSink> {
    let mut writer = open_writer(&path)?;
    let (tx, rx) = sync_channel::<ProgressItem>(ACTION_PROGRESS_QUEUE_CAPACITY);
    let (notify, closed) = sync_channel(1);
    thread::Builder::new()
        .name("lokai-action-progress-writer".to_string())
        .spawn(move || {
            let mut text_state: Option<(String, usize, usize, StreamingTokenDecoder)> = None;
            while let Ok(item) = rx.recv() {
                let line = match item {
                    ProgressItem::Event(line) => line,
                    ProgressItem::Tokens {
                        stream_id,
                        tokenizer,
                        start,
                        ids,
                        reasoning_seeded,
                    } => {
                        if start == 0 {
                            text_state = StreamingTokenDecoder::new(&tokenizer)
                                .ok()
                                .map(|decoder| (stream_id.clone(), 0, 0, decoder));
                        }
                        let Some((id, next, text_offset, decoder)) = text_state.as_mut() else {
                            continue;
                        };
                        if *id != stream_id || *next != start {
                            continue;
                        }
                        let Ok(text) = decoder.push(&ids) else {
                            text_state = None;
                            continue;
                        };
                        *next += ids.len();
                        let offset = *text_offset;
                        *text_offset += text.chars().count();
                        json!({
                            "schema_version": "lokai.native.model_text.v1", "stage": "model_text",
                            "stream_id": stream_id, "revision": *next, "text_offset": offset,
                            "text_delta": text, "reasoning_seeded": reasoning_seeded,
                            "contains_model_text": true, "contains_token_payloads": false,
                        })
                        .to_string()
                    }
                };
                if writer.write_all(line.as_bytes()).is_err()
                    || writer.write_all(b"\n").is_err()
                    || writer.flush().is_err()
                {
                    return;
                }
            }
            drop(writer);
            let _ = notify.try_send(());
        })
        .ok()?;
    Some(ActionProgressSink { path, tx, closed })
}

/// Drain once at the work boundary, never while issuing model operations.
pub fn finish_action_progress() -> Option<bool> {
    let path = std::env::var("LOKAI_ACTION_MODEL_PROGRESS_FILE").ok()?;
    let sink = {
        let mut guard = ACTION_PROGRESS_SINK.get()?.lock().ok()?;
        if guard.as_ref()?.path != path.trim() {
            return None;
        }
        guard.take()?
    };
    Some(sink.finish())
}

pub fn emit_action_progress_payload(payload: &Value) {
    if let Ok(line) = serde_json::to_string(payload) {
        enqueue(ProgressItem::Event(line));
    }
}

fn enqueue(item: ProgressItem) -> bool {
    let Some(path) = std::env::var("LOKAI_ACTION_MODEL_PROGRESS_FILE")
        .ok()
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
    else {
        return false;
    };
    let state = ACTION_PROGRESS_SINK.get_or_init(|| Mutex::new(None));
    let Ok(mut guard) = state.lock() else {
        return false;
    };
    if guard.as_ref().map_or(true, |sink| sink.path != path) {
        *guard = spawn_sink(path);
    }
    let Some(sink) = guard.as_ref() else {
        return false;
    };
    sink.tx.try_send(item).is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writer_decodes_batches_without_exposing_token_ids_or_tokenizer_paths() {
        let root = std::env::temp_dir().join(format!(
            "lokai-text-{}-{}",
            std::process::id(),
            TEXT_SEQUENCE.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&root).unwrap();
        let tokenizer = root.join("tokenizer.json");
        std::fs::write(
            &tokenizer,
            json!({"model":"llama", "tokens":["hello", "<0xD9>", "<0x85>"],"unknown_token_id":0})
                .to_string(),
        )
        .unwrap();
        let path = root.join("events.ndjson");
        let sink = spawn_sink(path.to_str().unwrap().to_string()).unwrap();
        for (start, ids) in [(0, vec![0, 1]), (2, vec![2])] {
            sink.tx
                .send(ProgressItem::Tokens {
                    stream_id: "one".into(),
                    tokenizer: tokenizer.to_str().unwrap().into(),
                    start,
                    ids,
                    reasoning_seeded: false,
                })
                .unwrap();
        }
        assert!(sink.finish());
        let rows = std::fs::read_to_string(&path).unwrap();
        assert_eq!(rows.lines().count(), 2);
        let values: Vec<Value> = rows
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(values[0]["text_delta"], "hello");
        assert_eq!(values[1]["text_delta"], "\u{0645}");
        assert_eq!(values[1]["text_offset"], 5);
        assert!(!rows.contains("tokenizer.json"));
        assert!(!rows.contains("token_ids"));
        std::fs::remove_dir_all(root).unwrap();
    }
}
