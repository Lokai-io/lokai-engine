//! Native prefill cancellation and asynchronous layer-boundary observation.
use lokai_model_qwen4_exp_core::executor::{ExecutorError, PromptExecutionControl};
use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

pub(crate) struct PromptControl<'a> {
    cancellation: &'a AtomicU64,
    started: Option<Instant>,
    last_layer: Cell<usize>,
    prompt_rows: usize,
    chunk_index: usize,
    chunk_count: usize,
}

impl<'a> PromptControl<'a> {
    pub(crate) fn new(cancellation: &'a AtomicU64, progress: bool, prompt_rows: usize,
                      chunk_index: usize, chunk_count: usize) -> Self {
        Self { cancellation, started: progress.then(Instant::now), last_layer: Cell::new(0),
               prompt_rows, chunk_index, chunk_count }
    }

    fn payload(&self, completed: usize, total: usize) -> Option<serde_json::Value> {
        let started = self.started?;
        if completed == 0 || completed > total || completed <= self.last_layer.get() {
            return None;
        }
        Some(serde_json::json!({
            "schema_version": "lokai.native.model_progress.v1", "stage": "prefill_progress",
            "contains_model_text": false, "contains_token_payloads": false,
            "completed_layers": completed, "total_layers": total, "prompt_rows": self.prompt_rows,
            "prompt_chunk_index": self.chunk_index, "prompt_chunk_count": self.chunk_count,
            "elapsed_ms": started.elapsed().as_secs_f64() * 1000.0,
        }))
    }
}

impl PromptExecutionControl for PromptControl<'_> {
    fn checkpoint(&self, completed: usize, total: usize) -> Result<(), ExecutorError> {
        if self.cancellation.load(Ordering::Acquire) > 0 {
            return Err(ExecutorError::Cancelled);
        }
        if let Some(payload) = self.payload(completed, total) {
            self.last_layer.set(completed);
            lokai_runtime_core::emit_action_progress_payload(&payload);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn actual_layer_progress_is_not_fabricated_prompt_row_completion() {
        let cancellation = AtomicU64::new(0);
        let control = PromptControl::new(&cancellation, true, 8192, 1, 3);
        assert!(control.payload(0, 40).is_none());
        let progress = control.payload(7, 40).unwrap();
        assert_eq!(progress["completed_layers"], 7);
        assert_eq!(progress["total_layers"], 40);
        assert_eq!(progress["prompt_rows"], 8192);
        assert_eq!(progress["prompt_chunk_index"], 1);
        assert_eq!(progress["prompt_chunk_count"], 3);
        assert!(progress.get("completed_rows").is_none());
        control.last_layer.set(7);
        assert!(control.payload(7, 40).is_none());
        assert!(control.payload(6, 40).is_none());
        assert!(control.payload(41, 40).is_none());
    }

    #[test]
    fn cancellation_is_sticky_even_when_progress_is_disabled() {
        let cancellation = AtomicU64::new(0);
        let control = PromptControl::new(&cancellation, false, 1, 0, 1);
        control.checkpoint(0, 40).unwrap();
        assert!(control.payload(1, 40).is_none());
        cancellation.store(1, Ordering::Release);
        for completed in [0, 1, 40] {
            assert!(matches!(control.checkpoint(completed, 40), Err(ExecutorError::Cancelled)));
        }
    }
}
