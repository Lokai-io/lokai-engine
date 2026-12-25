//! Model-independent adaptive completion policy for native token loops.

use serde_json::Value;
use std::collections::HashMap;

pub const ADAPTIVE_COMPLETION_SCHEMA_V1: &str = "lokai.adaptive_completion.v1";
pub const QWEN35_ADAPTIVE_COMPLETION_SCHEMA_V1: &str = "lokai.qwen35_adaptive_completion.v1";

pub use crate::context_bounded_generation_steps;

#[derive(Clone, Debug)]
pub struct ApproximatePeriodEvidence {
    period_tokens: usize,
    cycles: usize,
    compared_tokens: usize,
    mismatched_tokens: usize,
    match_per_mille: usize,
}

impl ApproximatePeriodEvidence {
    pub fn as_json(&self, owner: &str) -> Value {
        serde_json::json!({
            "module": owner,
            "period_tokens": self.period_tokens,
            "cycles": self.cycles,
            "compared_tokens": self.compared_tokens,
            "mismatched_tokens": self.mismatched_tokens,
            "match_per_mille": self.match_per_mille,
        })
    }
}

#[derive(Clone, Debug)]
pub struct RecurrentSpanEvidence {
    window_tokens: usize,
    ngram_tokens: usize,
    repeat_occurrences: usize,
    matched_ngrams: usize,
    compared_ngrams: usize,
    first_prior_offset: usize,
    first_repeat_offset: usize,
    saturated_coverage_per_mille: Option<usize>,
}

impl RecurrentSpanEvidence {
    pub fn as_json(&self, owner: &str) -> Value {
        serde_json::json!({
            "module": owner,
            "window_tokens": self.window_tokens,
            "ngram_tokens": self.ngram_tokens,
            "repeat_occurrences": self.repeat_occurrences,
            "matched_ngrams": self.matched_ngrams,
            "compared_ngrams": self.compared_ngrams,
            "first_prior_offset": self.first_prior_offset,
            "first_repeat_offset": self.first_repeat_offset,
            "saturated_coverage_per_mille": self.saturated_coverage_per_mille,
        })
    }
}

pub fn detect_approximate_periodic_tail(
    token_ids: &[usize],
    min_steps: usize,
    min_period: usize,
    max_period: usize,
    cycles: usize,
    max_mismatches_per_cycle: usize,
    min_match_per_mille: usize,
) -> Option<ApproximatePeriodEvidence> {
    if cycles < 3 || min_period == 0 || max_period < min_period || token_ids.len() < min_steps {
        return None;
    }
    let effective_max_period = max_period.min(token_ids.len() / cycles);
    let mut best: Option<ApproximatePeriodEvidence> = None;
    for period in min_period..=effective_max_period {
        let span = period.checked_mul(cycles)?;
        let start = token_ids.len().checked_sub(span)?;
        let mut mismatched_tokens = 0usize;
        let mut valid = true;
        for cycle in 1..cycles {
            let prior = start + (cycle - 1) * period;
            let current = prior + period;
            let mismatches = token_ids[prior..prior + period]
                .iter()
                .zip(&token_ids[current..current + period])
                .filter(|(left, right)| left != right)
                .count();
            if mismatches > max_mismatches_per_cycle {
                valid = false;
                break;
            }
            mismatched_tokens = mismatched_tokens.saturating_add(mismatches);
        }
        if !valid {
            continue;
        }
        let compared_tokens = period.saturating_mul(cycles.saturating_sub(1));
        let matched_tokens = compared_tokens.saturating_sub(mismatched_tokens);
        let match_per_mille = matched_tokens.saturating_mul(1000) / compared_tokens.max(1);
        if match_per_mille < min_match_per_mille {
            continue;
        }
        let candidate = ApproximatePeriodEvidence {
            period_tokens: period,
            cycles,
            compared_tokens,
            mismatched_tokens,
            match_per_mille,
        };
        let replace = best.as_ref().map_or(true, |current| {
            candidate.match_per_mille > current.match_per_mille
                || (candidate.match_per_mille == current.match_per_mille
                    && candidate.period_tokens < current.period_tokens)
        });
        if replace {
            best = Some(candidate);
        }
    }
    best
}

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

pub fn detect_recurrent_span(
    token_ids: &[usize],
    min_steps: usize,
    window_tokens: usize,
    ngram_tokens: usize,
    min_matched_ngrams: usize,
    min_repeat_occurrences: usize,
) -> Option<RecurrentSpanEvidence> {
    if ngram_tokens < 4
        || min_matched_ngrams == 0
        || min_repeat_occurrences < 2
        || token_ids.len() < min_steps
        || window_tokens < ngram_tokens.saturating_mul(2)
    {
        return None;
    }
    let start = token_ids.len().saturating_sub(window_tokens);
    let window = &token_ids[start..];
    if window.len() < ngram_tokens.saturating_mul(2) {
        return None;
    }
    let compared_ngrams = window.len() - ngram_tokens + 1;
    let mut occurrences_by_hash = HashMap::<u64, (usize, usize, usize, bool)>::new();
    let mut matched_ngrams = 0usize;
    let mut first_match = None;
    for offset in 0..compared_ngrams {
        let candidate = &window[offset..offset + ngram_tokens];
        let hash = token_window_hash(candidate);
        if let Some((first_offset, last_offset, occurrences, counted)) =
            occurrences_by_hash.get_mut(&hash)
        {
            if last_offset.saturating_add(ngram_tokens) <= offset
                && &window[*first_offset..*first_offset + ngram_tokens] == candidate
            {
                *last_offset = offset;
                *occurrences = occurrences.saturating_add(1);
                // Count each distinct n-gram once. Repeated citations and JSON keys can
                // occur many times without representing a recurrent reasoning span.
                if *occurrences >= min_repeat_occurrences && !*counted {
                    *counted = true;
                    matched_ngrams = matched_ngrams.saturating_add(1);
                    first_match.get_or_insert((*first_offset, offset));
                    if matched_ngrams >= min_matched_ngrams {
                        let (first_prior_offset, first_repeat_offset) = first_match?;
                        return Some(RecurrentSpanEvidence {
                            window_tokens: window.len(),
                            ngram_tokens,
                            repeat_occurrences: min_repeat_occurrences,
                            matched_ngrams,
                            compared_ngrams,
                            first_prior_offset: start + first_prior_offset,
                            first_repeat_offset: start + first_repeat_offset,
                            saturated_coverage_per_mille: None,
                        });
                    }
                }
            }
        } else {
            occurrences_by_hash.insert(hash, (offset, offset, 1, false));
        }
    }
    None
}

/// Require pervasive repeated content, not merely recurring record keys. Numeric
/// literals do not count as evidence, but cannot erase surrounding prose either.
fn detect_saturated_span(
    token_ids: &[usize],
    contract: &AdaptiveCompletionContract,
) -> Option<RecurrentSpanEvidence> {
    let n = contract.recurrent_span_ngram_tokens;
    if token_ids.len() < contract.recurrent_span_min_steps || n < 4 {
        return None;
    }
    let start = token_ids.len().saturating_sub(contract.recurrent_span_window_tokens);
    let window = &token_ids[start..];
    let occurrences_required = contract.recurrent_span_min_repeat_occurrences.max(3);
    if window.len() < n.saturating_mul(occurrences_required) {
        return None;
    }
    let mut groups = HashMap::<u64, Vec<usize>>::new();
    for (offset, gram) in window.windows(n).enumerate() {
        if gram.iter().any(|id| contract.numeric_literal_token_ids.binary_search(id).is_ok()) {
            continue;
        }
        groups.entry(token_window_hash(gram)).or_default().push(offset);
    }
    let mut covered = vec![false; window.len()];
    let mut matched_ngrams = 0usize;
    let mut first_match: Option<(usize, usize)> = None;
    for offsets in groups.values() {
        let first = offsets[0];
        let mut verified = Vec::new();
        for &offset in offsets {
            if verified.last().is_some_and(|prior: &usize| prior.saturating_add(n) > offset) {
                continue;
            }
            if window[first..first + n] == window[offset..offset + n] {
                verified.push(offset);
            }
        }
        if verified.len() < occurrences_required {
            continue;
        }
        matched_ngrams += 1;
        let candidate = (verified[0], verified[1]);
        if first_match.map_or(true, |current| candidate < current) {
            first_match = Some(candidate);
        }
        for offset in verified {
            covered[offset..offset + n].fill(true);
        }
        // A nonnumeric anchor may repeat across an identical path/date. Extend
        // only exact matches; numeric literals alone never create evidence.
        for &offset in offsets.iter().skip(1) {
            if offset < first + n || window[first..first + n] != window[offset..offset + n] {
                continue;
            }
            let mut left = 0;
            while first > left && offset > left
                && window[first - left - 1] == window[offset - left - 1]
            {
                left += 1;
            }
            let mut right = n;
            while offset + right < window.len()
                && window[first + right] == window[offset + right]
            {
                right += 1;
            }
            covered[first - left..first + right].fill(true);
            covered[offset - left..offset + right].fill(true);
        }
    }
    // Changing numeric values can be the useful content of structured output.
    // Repeated scaffolding cannot override those still-unmatched values.
    if window.iter().zip(&covered).any(|(id, matched)| {
        !matched && contract.numeric_literal_token_ids.binary_search(id).is_ok()
    }) {
        return None;
    }
    let coverage = covered.iter().filter(|&&value| value).count() * 1000 / window.len().max(1);
    if coverage < 900 {
        return None;
    }
    let (first_prior, first_repeat) = first_match?;
    Some(RecurrentSpanEvidence {
        window_tokens: window.len(), ngram_tokens: n,
        repeat_occurrences: occurrences_required, matched_ngrams,
        compared_ngrams: window.len() - n + 1,
        first_prior_offset: start + first_prior,
        first_repeat_offset: start + first_repeat,
        saturated_coverage_per_mille: Some(coverage),
    })
}

#[derive(Clone, Debug)]
pub struct AdaptiveCompletionContract {
    pub schema_version: String,
    pub enabled: bool,
    pub min_decode_steps: usize,
    pub initial_decode_steps: usize,
    pub continuation_enabled: bool,
    pub stop_token_ids: Vec<usize>,
    pub forbidden_completion_token_ids: Vec<usize>,
    pub numeric_literal_token_ids: Vec<usize>,
    pub think_open_token_id: Option<usize>,
    pub think_close_token_id: Option<usize>,
    pub prompt_starts_in_think: bool,
    pub require_think_close_before_stop: bool,
    pub repeat_token_run_limit: usize,
    pub repeat_bigram_run_limit: usize,
    pub structural_repeat_min_steps: usize,
    pub structural_repeat_min_period: usize,
    pub structural_repeat_max_period: usize,
    pub structural_repeat_cycles: usize,
    pub structural_repeat_max_mismatches_per_cycle: usize,
    pub structural_repeat_min_match_per_mille: usize,
    pub recurrent_span_min_steps: usize,
    pub recurrent_span_window_tokens: usize,
    pub recurrent_span_ngram_tokens: usize,
    pub recurrent_span_min_matched_ngrams: usize,
    pub recurrent_span_min_repeat_occurrences: usize,
    pub recurrent_span_interrupt_enabled: bool,
    pub saturated_span_interrupt_enabled: bool,
}

impl AdaptiveCompletionContract {
    pub fn from_json(raw: &str, decode_steps: usize, vocab: usize) -> Result<Self, String> {
        let value: Value = serde_json::from_str(raw)
            .map_err(|error| format!("adaptive_completion_contract_parse_failed:{error}"))?;
        let object = value
            .as_object()
            .ok_or_else(|| "adaptive_completion_contract_not_object".to_string())?;
        let enabled = object
            .get("enabled")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let schema_version = object
            .get("schema_version")
            .and_then(Value::as_str)
            .unwrap_or(ADAPTIVE_COMPLETION_SCHEMA_V1)
            .to_string();
        if enabled
            && schema_version != ADAPTIVE_COMPLETION_SCHEMA_V1
            && schema_version != QWEN35_ADAPTIVE_COMPLETION_SCHEMA_V1
        {
            return Err(format!(
                "adaptive_completion_contract_schema_mismatch:{schema_version}"
            ));
        }
        let min_decode_steps = usize_field(object, "min_decode_steps", 1);
        if min_decode_steps == 0 || min_decode_steps > decode_steps {
            return Err(format!(
                "adaptive_completion_contract_min_steps_invalid:{min_decode_steps}:max={decode_steps}"
            ));
        }
        let initial_decode_steps = usize_field(object, "initial_decode_steps", decode_steps);
        if initial_decode_steps == 0 || initial_decode_steps > decode_steps {
            return Err(format!(
                "adaptive_completion_contract_initial_steps_invalid:{initial_decode_steps}:max={decode_steps}"
            ));
        }
        let continuation_enabled = enabled
            && object
                .get("continuation_enabled")
                .and_then(Value::as_bool)
                .unwrap_or(false)
            && initial_decode_steps < decode_steps;
        let parse_token_ids = |name: &str| -> Result<Vec<usize>, String> {
            let Some(values) = object.get(name).and_then(Value::as_array) else {
                return Ok(Vec::new());
            };
            let mut ids = Vec::with_capacity(values.len());
            for (index, value) in values.iter().enumerate() {
                let id = value.as_u64().ok_or_else(|| {
                    format!("adaptive_completion_contract_token_invalid:{name}:{index}")
                })? as usize;
                if id >= vocab {
                    return Err(format!(
                        "adaptive_completion_contract_token_oob:{name}:{id}>={vocab}"
                    ));
                }
                ids.push(id);
            }
            ids.sort_unstable();
            ids.dedup();
            Ok(ids)
        };
        let parse_optional_token = |name: &str| -> Result<Option<usize>, String> {
            let Some(value) = object.get(name) else {
                return Ok(None);
            };
            if value.is_null() {
                return Ok(None);
            }
            let id = value
                .as_u64()
                .ok_or_else(|| format!("adaptive_completion_contract_token_invalid:{name}"))?
                as usize;
            if id >= vocab {
                return Err(format!(
                    "adaptive_completion_contract_token_oob:{name}:{id}>={vocab}"
                ));
            }
            Ok(Some(id))
        };
        let stop_token_ids = parse_token_ids("stop_token_ids")?;
        let forbidden_completion_token_ids = parse_token_ids("forbidden_completion_token_ids")?;
        if object.get("numeric_literal_token_ids").is_some_and(|value| !value.is_array()) {
            return Err("adaptive_completion_numeric_literal_ids_not_array".into());
        }
        let numeric_literal_token_ids = parse_token_ids("numeric_literal_token_ids")?;
        let think_open_token_id = parse_optional_token("think_open_token_id")?;
        let think_close_token_id = parse_optional_token("think_close_token_id")?;
        let prompt_starts_in_think = object
            .get("prompt_starts_in_think")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let require_think_close_before_stop = object
            .get("require_think_close_before_stop")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        if enabled && stop_token_ids.is_empty() {
            return Err("adaptive_completion_contract_stop_tokens_empty".to_string());
        }
        if enabled
            && prompt_starts_in_think
            && require_think_close_before_stop
            && think_close_token_id.is_none()
        {
            return Err("adaptive_completion_contract_think_close_missing".to_string());
        }
        let contract = Self {
            schema_version,
            enabled,
            min_decode_steps,
            initial_decode_steps,
            continuation_enabled,
            stop_token_ids,
            forbidden_completion_token_ids,
            numeric_literal_token_ids,
            think_open_token_id,
            think_close_token_id,
            prompt_starts_in_think,
            require_think_close_before_stop,
            repeat_token_run_limit: usize_field(object, "repeat_token_run_limit", 8),
            repeat_bigram_run_limit: usize_field(object, "repeat_bigram_run_limit", 8),
            structural_repeat_min_steps: usize_field(object, "structural_repeat_min_steps", 64),
            structural_repeat_min_period: usize_field(object, "structural_repeat_min_period", 8)
                .clamp(1, 512),
            structural_repeat_max_period: usize_field(object, "structural_repeat_max_period", 64)
                .clamp(1, 512),
            structural_repeat_cycles: usize_field(object, "structural_repeat_cycles", 6).min(16),
            structural_repeat_max_mismatches_per_cycle: usize_field(
                object,
                "structural_repeat_max_mismatches_per_cycle",
                1,
            )
            .min(32),
            structural_repeat_min_match_per_mille: usize_field(
                object,
                "structural_repeat_min_match_per_mille",
                875,
            )
            .min(1000),
            recurrent_span_min_steps: usize_field(object, "recurrent_span_min_steps", 512),
            recurrent_span_window_tokens: usize_field(object, "recurrent_span_window_tokens", 1024)
                .clamp(32, 4096),
            recurrent_span_ngram_tokens: usize_field(object, "recurrent_span_ngram_tokens", 16)
                .clamp(4, 64),
            recurrent_span_min_matched_ngrams: usize_field(
                object,
                "recurrent_span_min_matched_ngrams",
                48,
            )
            .min(1024),
            recurrent_span_min_repeat_occurrences: usize_field(
                object,
                "recurrent_span_min_repeat_occurrences",
                3,
            )
            .clamp(2, 8),
            recurrent_span_interrupt_enabled: object
                .get("recurrent_span_interrupt_enabled")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            saturated_span_interrupt_enabled: object
                .get("saturated_span_interrupt_enabled")
                .and_then(Value::as_bool)
                .unwrap_or(true),
        };
        if contract.structural_repeat_cycles > 0
            && contract.structural_repeat_min_period > contract.structural_repeat_max_period
        {
            return Err("adaptive_completion_contract_structural_period_invalid".to_string());
        }
        if contract.recurrent_span_min_matched_ngrams > 0
            && contract.recurrent_span_ngram_tokens.saturating_mul(2)
                > contract.recurrent_span_window_tokens
        {
            return Err("adaptive_completion_contract_recurrent_span_invalid".to_string());
        }
        Ok(contract)
    }

    pub fn as_json(&self, max_decode_steps: usize) -> Value {
        serde_json::json!({
            "schema_version": self.schema_version,
            "enabled": self.enabled,
            "min_decode_steps": self.min_decode_steps,
            "initial_decode_steps": self.initial_decode_steps,
            "max_decode_steps": max_decode_steps,
            "continuation_enabled": self.continuation_enabled,
            "continuation_is_same_native_loop": true,
            "stop_token_ids": self.stop_token_ids,
            "forbidden_completion_token_ids": self.forbidden_completion_token_ids,
            "think_open_token_id": self.think_open_token_id,
            "think_close_token_id": self.think_close_token_id,
            "prompt_starts_in_think": self.prompt_starts_in_think,
            "require_think_close_before_stop": self.require_think_close_before_stop,
            "repeat_token_run_limit": self.repeat_token_run_limit,
            "numeric_literal_token_ids": self.numeric_literal_token_ids,
            "repeat_bigram_run_limit": self.repeat_bigram_run_limit,
            "structural_repeat_min_steps": self.structural_repeat_min_steps,
            "structural_repeat_min_period": self.structural_repeat_min_period,
            "structural_repeat_max_period": self.structural_repeat_max_period,
            "structural_repeat_cycles": self.structural_repeat_cycles,
            "structural_repeat_max_mismatches_per_cycle": self.structural_repeat_max_mismatches_per_cycle,
            "structural_repeat_min_match_per_mille": self.structural_repeat_min_match_per_mille,
            "recurrent_span_min_steps": self.recurrent_span_min_steps,
            "recurrent_span_window_tokens": self.recurrent_span_window_tokens,
            "recurrent_span_ngram_tokens": self.recurrent_span_ngram_tokens,
            "recurrent_span_min_matched_ngrams": self.recurrent_span_min_matched_ngrams,
            "recurrent_span_min_repeat_occurrences": self.recurrent_span_min_repeat_occurrences,
            "recurrent_span_interrupt_enabled": self.recurrent_span_interrupt_enabled,
            "saturated_span_interrupt_enabled": self.saturated_span_interrupt_enabled,
        })
    }

    fn owner(&self) -> &'static str {
        if self.schema_version == QWEN35_ADAPTIVE_COMPLETION_SCHEMA_V1 {
            "lokai_model_qwen36::warden"
        } else {
            "lokai_runtime_core::adaptive_completion"
        }
    }

    fn receipt_schema(&self) -> &'static str {
        if self.schema_version == QWEN35_ADAPTIVE_COMPLETION_SCHEMA_V1 {
            "lokai.qwen35_native_warden.v1"
        } else {
            "lokai.native_warden.v1"
        }
    }
}

/// Only the protocol cursor crosses a same-response work-unit boundary.
/// Budgets, stop policy, repetition windows and text belong to the new unit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompletionChannel {
    open_id: Option<usize>,
    close_id: Option<usize>,
    in_think: bool,
    saw_open: bool,
    saw_close: bool,
    pending_ignored_stop: Option<usize>,
}

#[derive(Clone, Debug)]
pub struct AdaptiveCompletionState {
    pub observed_token_history: Vec<usize>,
    observed_segment_tokens: usize,
    in_think: bool,
    saw_think_open: bool,
    saw_think_close: bool,
    ignored_stop_tokens: usize,
    pending_ignored_stop: Option<usize>,
    repeated_stop_in_think: bool,
    forbidden_completion_token_hits: usize,
    first_forbidden_completion_token_id: Option<usize>,
    first_forbidden_completion_token_offset: Option<usize>,
    repeat_token_run: usize,
    repeat_bigram_run: usize,
    literal_window: crate::LiteralRepetitionWindow,
    approximate_periodic_repeat: Option<ApproximatePeriodEvidence>,
    recurrent_span_repeat: Option<RecurrentSpanEvidence>,
    pub terminated_by: String,
}

impl AdaptiveCompletionState {
    pub fn new(contract: &AdaptiveCompletionContract) -> Self {
        Self {
            observed_token_history: Vec::new(),
            observed_segment_tokens: 0,
            in_think: contract.prompt_starts_in_think,
            saw_think_open: contract.prompt_starts_in_think,
            saw_think_close: false,
            ignored_stop_tokens: 0,
            pending_ignored_stop: None,
            repeated_stop_in_think: false,
            forbidden_completion_token_hits: 0,
            first_forbidden_completion_token_id: None,
            first_forbidden_completion_token_offset: None,
            repeat_token_run: 0,
            repeat_bigram_run: 0,
            literal_window: crate::LiteralRepetitionWindow::default(),
            approximate_periodic_repeat: None,
            recurrent_span_repeat: None,
            terminated_by: "running".to_string(),
        }
    }

    pub fn channel(&self, contract: &AdaptiveCompletionContract) -> Option<CompletionChannel> {
        (contract.enabled && contract.think_close_token_id.is_some()).then_some(CompletionChannel {
            open_id: contract.think_open_token_id,
            close_id: contract.think_close_token_id,
            in_think: self.in_think,
            saw_open: self.saw_think_open,
            saw_close: self.saw_think_close,
            pending_ignored_stop: self.pending_ignored_stop,
        })
    }

    pub fn resume_channel(
        &mut self,
        contract: &AdaptiveCompletionContract,
        cursor: CompletionChannel,
    ) -> Result<(), &'static str> {
        if !contract.enabled || contract.think_open_token_id != cursor.open_id
            || contract.think_close_token_id != cursor.close_id
            || self.observed_segment_tokens != 0 || self.terminated_by != "running"
        {
            return Err("invalid_completion_channel_transition");
        }
        self.in_think = cursor.in_think;
        self.saw_think_open = cursor.saw_open;
        self.saw_think_close = cursor.saw_close;
        self.pending_ignored_stop = cursor.pending_ignored_stop;
        Ok(())
    }

    pub fn observe(&mut self, contract: &AdaptiveCompletionContract, generated: &[usize]) -> bool {
        if !contract.enabled || generated.is_empty() {
            return false;
        }
        if self.terminated_by != "running" {
            return true;
        }
        if generated.len() < self.observed_segment_tokens {
            self.terminated_by = "invalid_history_regression".to_string();
            return true;
        }
        if generated[..self.observed_segment_tokens] != self.observed_token_history {
            self.terminated_by = "invalid_history_divergence".to_string();
            return true;
        }
        for current in generated[self.observed_segment_tokens..].iter().copied() {
            self.observed_token_history.push(current);
            self.observed_segment_tokens = self.observed_segment_tokens.saturating_add(1);
            if self.observe_token(contract, current) {
                return true;
            }
        }
        false
    }

    pub fn observe_next(
        &mut self,
        contract: &AdaptiveCompletionContract,
        current: usize,
    ) -> bool {
        if !contract.enabled {
            return false;
        }
        if self.terminated_by != "running" {
            return true;
        }
        self.observed_token_history.push(current);
        self.observed_segment_tokens = self.observed_segment_tokens.saturating_add(1);
        self.observe_token(contract, current)
    }

    fn observe_token(&mut self, contract: &AdaptiveCompletionContract, current: usize) -> bool {
        if contract.think_open_token_id == Some(current) {
            self.in_think = true;
            self.saw_think_open = true;
        }
        if contract.think_close_token_id == Some(current) {
            self.in_think = false;
            self.saw_think_close = true;
        }
        let generated = self.observed_token_history.as_slice();
        self.repeat_token_run = if generated.len() >= 2 && generated[generated.len() - 2] == current
        {
            self.repeat_token_run.saturating_add(1).max(2)
        } else {
            1
        };
        self.repeat_bigram_run = if generated.len() >= 4
            && generated[generated.len() - 4..generated.len() - 2]
                == generated[generated.len() - 2..]
        {
            self.repeat_bigram_run.saturating_add(1).max(2)
        } else {
            1
        };
        if contract
            .forbidden_completion_token_ids
            .binary_search(&current)
            .is_ok()
        {
            self.forbidden_completion_token_hits =
                self.forbidden_completion_token_hits.saturating_add(1);
            self.first_forbidden_completion_token_id
                .get_or_insert(current);
            self.first_forbidden_completion_token_offset
                .get_or_insert(generated.len().saturating_sub(1));
            self.terminated_by = "invalid_completion_control_token".to_string();
            return true;
        }
        let prior_ignored_stop = self.pending_ignored_stop.take();
        if contract.stop_token_ids.binary_search(&current).is_ok() {
            let minimum_met = generated.len() >= contract.min_decode_steps;
            let think_guard_met = !contract.require_think_close_before_stop
                || !self.saw_think_open
                || (self.saw_think_close && !self.in_think);
            if minimum_met && think_guard_met {
                self.terminated_by = "accepted_stop_token".to_string();
                return true;
            }
            self.ignored_stop_tokens = self.ignored_stop_tokens.saturating_add(1);
            // A lone premature stop may be followed by a valid channel close. Two
            // adjacent identical protocol stops are a broken turn, not more work.
            if self.in_think && !think_guard_met {
                if prior_ignored_stop == Some(current) {
                    self.repeat_token_run = self.repeat_token_run.max(2);
                    self.repeated_stop_in_think = true;
                    self.terminated_by = "repeat_token_run".to_string();
                    return true;
                }
                self.pending_ignored_stop = Some(current);
            }
        }
        // This infrequent native check spans numeric boundaries. It changes no
        // execution authority and never accepts an interrupted draft as complete.
        if contract.saturated_span_interrupt_enabled && generated.len() % 32 == 0 {
            if let Some(evidence) = detect_saturated_span(generated, contract) {
                self.recurrent_span_repeat = Some(evidence);
                self.terminated_by = "recurrent_span_repeat".to_string();
                return true;
            }
        }
        // EOS/forbidden controls above still inspect every actual token. Numeric
        // spans split only heuristic linguistic windows, not sequence history.
        if self.literal_window.observe_numeric(current, generated.len(), &contract.numeric_literal_token_ids) {
            self.repeat_token_run = 0;
            self.repeat_bigram_run = 0;
            self.approximate_periodic_repeat = None;
            self.recurrent_span_repeat = None;
            return false;
        }
        let generated = &generated[self.literal_window.start()..];
        if generated.len() <= 1 {
            self.repeat_token_run = 1;
            self.repeat_bigram_run = 1;
        }
        if contract.repeat_token_run_limit > 0
            && self.repeat_token_run >= contract.repeat_token_run_limit
        {
            self.terminated_by = "repeat_token_run".to_string();
            return true;
        }
        if contract.repeat_bigram_run_limit > 0
            && self.repeat_bigram_run >= contract.repeat_bigram_run_limit
        {
            self.terminated_by = "repeat_bigram_run".to_string();
            return true;
        }
        if contract.structural_repeat_cycles > 0 {
            self.approximate_periodic_repeat = detect_approximate_periodic_tail(
                generated,
                contract.structural_repeat_min_steps,
                contract.structural_repeat_min_period,
                contract.structural_repeat_max_period,
                contract.structural_repeat_cycles,
                contract.structural_repeat_max_mismatches_per_cycle,
                contract.structural_repeat_min_match_per_mille,
            );
            if self.approximate_periodic_repeat.is_some() {
                self.terminated_by = "approximate_periodic_repeat".to_string();
                return true;
            }
        }
        if contract.recurrent_span_min_matched_ngrams > 0 {
            let recurrent = detect_recurrent_span(
                generated,
                contract.recurrent_span_min_steps,
                contract.recurrent_span_window_tokens,
                contract.recurrent_span_ngram_tokens,
                contract.recurrent_span_min_matched_ngrams,
                contract.recurrent_span_min_repeat_occurrences,
            );
            if let Some(evidence) = recurrent {
                // Shared keys in compared records are not proof of a loop.
                // Preserve the signal without terminating useful generation.
                self.recurrent_span_repeat = Some(evidence);
                if contract.recurrent_span_interrupt_enabled {
                    self.terminated_by = "recurrent_span_repeat".to_string();
                    return true;
                }
            }
        }
        false
    }

    pub fn has_invalid_completion_control_token(&self) -> bool {
        self.terminated_by == "invalid_completion_control_token"
            || self.forbidden_completion_token_hits > 0
    }

    pub fn finalize_budget(&mut self, contract: &AdaptiveCompletionContract) {
        if self.terminated_by == "running" {
            self.terminated_by = if contract.enabled {
                "max_decode_steps".to_string()
            } else {
                "fixed_decode_steps".to_string()
            };
        }
    }

    pub fn as_json(
        &self,
        contract: &AdaptiveCompletionContract,
        actual_decode_steps: usize,
    ) -> Value {
        let completion_accepted = self.terminated_by == "accepted_stop_token";
        let repetition_stopped = matches!(
            self.terminated_by.as_str(),
            "repeat_token_run"
                | "repeat_bigram_run"
                | "approximate_periodic_repeat"
                | "recurrent_span_repeat"
        );
        let invalid_control_token = self.has_invalid_completion_control_token();
        let decision = if !contract.enabled {
            "fixed_budget_observation"
        } else if completion_accepted {
            "accepted_stop_observed"
        } else if invalid_control_token {
            "invalid_completion_control_token_repair"
        } else if repetition_stopped {
            "early_stop_needs_semantic_review"
        } else {
            "budget_exhausted_review"
        };
        serde_json::json!({
            "schema_version": contract.receipt_schema(),
            "owner": contract.owner(),
            "enabled": contract.enabled,
            "decision": decision,
            "terminated_by": self.terminated_by,
            "completion_accepted": completion_accepted,
            "invalid_completion_control_token": invalid_control_token,
            "escalation_recommended": contract.enabled && !completion_accepted,
            "bounded_continuation_eligible": contract.enabled
                && !completion_accepted
                && !invalid_control_token
                && !repetition_stopped,
            "native_continuation_enabled": contract.continuation_enabled,
            "native_continued": contract.continuation_enabled
                && actual_decode_steps > contract.initial_decode_steps,
            "initial_decode_steps": contract.initial_decode_steps,
            "continuation_decode_steps": actual_decode_steps
                .saturating_sub(contract.initial_decode_steps),
            "continuation_reused_live_state": contract.continuation_enabled
                && actual_decode_steps > contract.initial_decode_steps,
            "actual_decode_steps": actual_decode_steps,
            "in_think_at_end": self.in_think,
            "saw_think_open": self.saw_think_open,
            "saw_think_close": self.saw_think_close,
            "ignored_stop_tokens": self.ignored_stop_tokens,
            "repeated_stop_in_think": self.repeated_stop_in_think,
            "forbidden_completion_token_hits": self.forbidden_completion_token_hits,
            "first_forbidden_completion_token_id": self.first_forbidden_completion_token_id,
            "first_forbidden_completion_token_offset": self.first_forbidden_completion_token_offset,
            "repeat_token_run": self.repeat_token_run,
            "repeat_bigram_run": self.repeat_bigram_run,
            "literal_repetition": self.literal_window.as_json(),
            "approximate_periodic_repeat": self.approximate_periodic_repeat.as_ref().map(|evidence| evidence.as_json(contract.owner())),
            "recurrent_span_repeat": self.recurrent_span_repeat.as_ref().map(|evidence| evidence.as_json(contract.owner())),
        })
    }
}

fn usize_field(object: &serde_json::Map<String, Value>, name: &str, default: usize) -> usize {
    object
        .get(name)
        .and_then(Value::as_u64)
        .map(|value| value as usize)
        .unwrap_or(default)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeated_eos_inside_open_thinking_interrupts_without_accepting_a_draft() {
        let req = r#"{"schema_version":"lokai.adaptive_completion.v1","enabled":true,
            "min_decode_steps":1,"stop_token_ids":[9,10],"think_open_token_id":7,
            "think_close_token_id":8,"prompt_starts_in_think":true,"require_think_close_before_stop":true}"#;
        let contract = AdaptiveCompletionContract::from_json(req, 32, 64).unwrap();
        for split in [false, true] {
            let mut state = AdaptiveCompletionState::new(&contract);
            assert!(!state.observe(&contract, &[3, 5, 9]));
            if split {
                state.finalize_budget(&contract);
                let cursor = state.channel(&contract).unwrap();
                state = AdaptiveCompletionState::new(&contract);
                state.resume_channel(&contract, cursor).unwrap();
            }
            assert!(state.observe_next(&contract, 9));
            let proof = state.as_json(&contract, state.observed_token_history.len());
            assert_eq!(proof["terminated_by"], "repeat_token_run");
            assert_eq!(proof["decision"], "early_stop_needs_semantic_review");
            assert_eq!(proof["completion_accepted"], false);
            assert_eq!(proof["bounded_continuation_eligible"], false);
            assert_eq!(proof["repeated_stop_in_think"], true);
            assert_eq!(proof["repeat_token_run"], 2);
        }
        // An isolated stop followed by new work or a proper close remains recoverable.
        let mut recovered = AdaptiveCompletionState::new(&contract);
        assert!(!recovered.observe(&contract, &[9, 6, 9, 8]));
        assert!(recovered.observe_next(&contract, 9));
        assert_eq!(recovered.terminated_by, "accepted_stop_token");
        let mut ordinary = contract.clone();
        ordinary.prompt_starts_in_think = false;
        ordinary.min_decode_steps = 4;
        let mut state = AdaptiveCompletionState::new(&ordinary);
        assert!(!state.observe(&ordinary, &[9, 9, 3]));
        assert!(state.observe_next(&ordinary, 10));
        assert_eq!(state.terminated_by, "accepted_stop_token");
    }

    #[test]
    fn renewals_keep_the_channel_but_not_the_old_budget_or_text() {
        let req = r#"{"schema_version":"lokai.adaptive_completion.v1","enabled":true,
            "min_decode_steps":1,"stop_token_ids":[9,10],"think_open_token_id":7,
            "think_close_token_id":8,"prompt_starts_in_think":true,"require_think_close_before_stop":true}"#;
        let contract = AdaptiveCompletionContract::from_json(req, 4, 64).unwrap();
        let mut thinking = AdaptiveCompletionState::new(&contract);
        assert!(!thinking.observe_next(&contract, 9));
        thinking.finalize_budget(&contract);
        let mut boundary = AdaptiveCompletionState::new(&contract);
        boundary.resume_channel(&contract, thinking.channel(&contract).unwrap()).unwrap();
        assert!(!boundary.observe_next(&contract, 10));
        assert!(!boundary.observe_next(&contract, 8));
        boundary.finalize_budget(&contract);
        let closed = boundary.channel(&contract).unwrap();
        let mut answer = AdaptiveCompletionState::new(&contract);
        answer.resume_channel(&contract, closed).unwrap();
        assert!(answer.observe_next(&contract, 9));
        assert_eq!(answer.terminated_by, "accepted_stop_token");
        assert_eq!(answer.observed_token_history, [9]);
        assert_eq!(answer.as_json(&contract, 1)["ignored_stop_tokens"], 0);
        assert!(answer.resume_channel(&contract, closed).is_err());
        let mut fresh = AdaptiveCompletionState::new(&contract);
        assert!(!fresh.observe_next(&contract, 9));
        let mut reopened = AdaptiveCompletionState::new(&contract);
        reopened.resume_channel(&contract, closed).unwrap();
        assert!(!reopened.observe_next(&contract, 7));
        assert!(!reopened.observe_next(&contract, 9));
        assert!(!reopened.observe_next(&contract, 8));
        assert!(reopened.observe_next(&contract, 10));
        let mut different = contract.clone();
        different.think_close_token_id = Some(11);
        assert!(AdaptiveCompletionState::new(&different).resume_channel(&different, closed).is_err());
    }

    #[test]
    fn optional_generation_allowance_does_not_block_retained_context() {
        assert_eq!(context_bounded_generation_steps(260056, 40, 262144, 4096, true), Ok(2049));
        assert_eq!(context_bounded_generation_steps(0, 258048, 262144, 4096, true), Ok(4096));
        assert_eq!(context_bounded_generation_steps(260056, 40, 262144, 1024, true), Ok(1024));
        assert!(context_bounded_generation_steps(260056, 40, 262144, 4096, false).is_err());
    }

    #[test]
    fn context_boundary_preserves_final_logits_without_overflow() {
        assert_eq!(context_bounded_generation_steps(100, 28, 128, 4096, true), Ok(1));
        assert_eq!(context_bounded_generation_steps(100, 28, 128, 1, false), Ok(1));
        assert!(context_bounded_generation_steps(100, 29, 128, 4096, true).is_err());
        assert!(context_bounded_generation_steps(usize::MAX, 1, usize::MAX, 1, true).is_err());
        assert!(context_bounded_generation_steps(0, 1, 128, 0, true).is_err());
        assert_eq!(context_bounded_generation_steps(0, 1, usize::MAX, 4096, true), Ok(4096));
    }

    #[test]
    fn repeated_record_structure_is_evidence_not_an_automatic_interrupt() {
        let raw = r#"{"schema_version":"lokai.adaptive_completion.v1","enabled":true,"stop_token_ids":[9],"structural_repeat_cycles":0}"#;
        let mut contract = AdaptiveCompletionContract::from_json(raw, 4096, 100000).unwrap();
        let mut tokens: Vec<usize> = (30000..30600).collect();
        let keys: Vec<usize> = (70000..70096).collect();
        for record in 0..3 {
            tokens.extend(80000 + record * 100..80040 + record * 100);
            tokens.extend(&keys);
        }
        let mut state = AdaptiveCompletionState::new(&contract);
        for end in 1..=tokens.len() {
            assert!(!state.observe(&contract, &tokens[..end]));
        }
        assert!(state.recurrent_span_repeat.is_some());
        assert_eq!(state.terminated_by, "running");
        tokens.extend(90000..91200);
        assert!(!state.observe(&contract, &tokens));
        assert!(state.recurrent_span_repeat.is_some());
        tokens.push(9);
        assert!(state.observe(&contract, &tokens));
        assert_eq!(state.terminated_by, "accepted_stop_token");
        assert!(state.as_json(&contract, tokens.len())["recurrent_span_repeat"].is_object());

        contract.recurrent_span_interrupt_enabled = true;
        let mut explicit = AdaptiveCompletionState::new(&contract);
        assert!(explicit.observe(&contract, &tokens[..1008]));
        assert_eq!(explicit.terminated_by, "recurrent_span_repeat");
    }

    #[test]
    fn adaptive_completion_stops_on_admitted_eos_after_minimum_work() {
        let raw = r#"{"schema_version":"lokai.adaptive_completion.v1","enabled":true,"min_decode_steps":2,"initial_decode_steps":4,"continuation_enabled":true,"stop_token_ids":[9]}"#;
        let contract = AdaptiveCompletionContract::from_json(raw, 8, 32).unwrap();
        let mut state = AdaptiveCompletionState::new(&contract);
        assert!(!state.observe(&contract, &[3]));
        assert!(state.observe(&contract, &[3, 9]));
        assert_eq!(state.terminated_by, "accepted_stop_token");
    }

    #[test]
    fn adaptive_completion_detects_repetition_without_forcing_a_short_cap() {
        let raw = r#"{"schema_version":"lokai.adaptive_completion.v1","enabled":true,"min_decode_steps":1,"initial_decode_steps":2,"continuation_enabled":true,"stop_token_ids":[9],"repeat_token_run_limit":4}"#;
        let contract = AdaptiveCompletionContract::from_json(raw, 4096, 32).unwrap();
        let mut state = AdaptiveCompletionState::new(&contract);
        assert!(!state.observe(&contract, &[7, 7, 7]));
        assert!(state.observe(&contract, &[7, 7, 7, 7]));
        assert_eq!(state.terminated_by, "repeat_token_run");
        assert_eq!(contract.initial_decode_steps, 2);
    }

    #[test]
    fn adaptive_completion_incremental_observation_matches_segment_observation() {
        let raw = r#"{"schema_version":"lokai.adaptive_completion.v1","enabled":true,"min_decode_steps":1,"initial_decode_steps":2,"continuation_enabled":true,"stop_token_ids":[9],"repeat_bigram_run_limit":4}"#;
        let contract = AdaptiveCompletionContract::from_json(raw, 4096, 32).unwrap();
        let mut state = AdaptiveCompletionState::new(&contract);
        for token in [4, 5, 4, 5, 4] {
            assert!(!state.observe_next(&contract, token));
        }
        assert!(state.observe_next(&contract, 5));
        assert_eq!(state.terminated_by, "repeat_bigram_run");
    }

    #[test]
    fn qwen_schema_retains_legacy_receipt_identity() {
        let raw = r#"{"schema_version":"lokai.qwen35_adaptive_completion.v1","enabled":true,"min_decode_steps":1,"stop_token_ids":[9]}"#;
        let contract = AdaptiveCompletionContract::from_json(raw, 8, 32).unwrap();
        let state = AdaptiveCompletionState::new(&contract);
        let receipt = state.as_json(&contract, 0);
        assert_eq!(receipt["schema_version"], "lokai.qwen35_native_warden.v1");
        assert_eq!(receipt["owner"], "lokai_model_qwen36::warden");
    }

    #[test]
    fn recurrent_span_ignores_repeated_structured_citations() {
        let mut tokens = (0usize..600)
            .map(|value| 30_000 + value)
            .collect::<Vec<_>>();
        let citation = (0usize..32).map(|value| 70_000 + value).collect::<Vec<_>>();
        for occurrence in 0usize..5 {
            tokens.extend((0usize..24).map(|value| 80_000 + occurrence * 100 + value));
            tokens.extend(&citation);
        }
        assert!(detect_recurrent_span(&tokens, 512, 1024, 16, 48, 3).is_none());
    }

    #[test]
    fn recurrent_span_still_detects_a_repeated_reasoning_block() {
        let mut tokens = (0usize..600)
            .map(|value| 30_000 + value)
            .collect::<Vec<_>>();
        let repeated = (0usize..96).map(|value| 70_000 + value).collect::<Vec<_>>();
        tokens.extend(&repeated);
        tokens.extend((0usize..40).map(|value| 80_000 + value));
        tokens.extend(&repeated);
        tokens.extend((0usize..40).map(|value| 90_000 + value));
        tokens.extend(&repeated);
        let evidence = detect_recurrent_span(&tokens, 512, 1024, 16, 48, 3)
            .expect("recurrent span should be detected");
        assert!(evidence.matched_ngrams >= 48);
    }

    #[test]
    fn saturated_span_interrupts_numbered_prose_without_a_length_ceiling() {
        let raw = r#"{"schema_version":"lokai.adaptive_completion.v1","enabled":true,"stop_token_ids":[9],"numeric_literal_token_ids":[15],"structural_repeat_cycles":0}"#;
        let contract = AdaptiveCompletionContract::from_json(raw, 100000, 100000).unwrap();
        let mut state = AdaptiveCompletionState::new(&contract);
        let mut stopped_at = None;
        for _ in 0..80 {
            for token in (70000..70048).chain(std::iter::once(15)) {
                if state.observe_next(&contract, token) {
                    stopped_at = Some(state.observed_token_history.len());
                    break;
                }
            }
            if stopped_at.is_some() { break; }
        }
        assert!(stopped_at.is_some_and(|length| length < 2048));
        assert_eq!(state.terminated_by, "recurrent_span_repeat");
        let receipt = state.as_json(&contract, state.observed_token_history.len());
        assert_eq!(receipt["completion_accepted"], false);
        assert_eq!(receipt["bounded_continuation_eligible"], false);
        assert!(receipt["recurrent_span_repeat"]["saturated_coverage_per_mille"].as_u64().unwrap() >= 900);
    }

    #[test]
    fn saturated_span_preserves_numeric_arrays_and_diverse_record_values() {
        let raw = r#"{"schema_version":"lokai.adaptive_completion.v1","enabled":true,"stop_token_ids":[9],"numeric_literal_token_ids":[15],"structural_repeat_cycles":0}"#;
        let contract = AdaptiveCompletionContract::from_json(raw, 100000, 100000).unwrap();
        let mut numbers = AdaptiveCompletionState::new(&contract);
        for token in [15, 16, 17, 15, 18].into_iter().cycle().take(4096) {
            assert!(!numbers.observe_next(&contract, token));
        }
        let mut records = AdaptiveCompletionState::new(&contract);
        for row in 0..32 {
            for token in (70000..70096).chain(80000 + row * 100..80040 + row * 100) {
                assert!(!records.observe_next(&contract, token));
            }
        }
        let diverse: Vec<usize> = (10000..75000).collect();
        assert!(detect_saturated_span(&diverse, &contract).is_none());
    }

    #[test]
    fn saturated_span_has_explicit_rollback_and_preserves_eos_precedence() {
        let raw = r#"{"schema_version":"lokai.adaptive_completion.v1","enabled":true,"stop_token_ids":[9],"structural_repeat_cycles":0,"saturated_span_interrupt_enabled":false}"#;
        let contract = AdaptiveCompletionContract::from_json(raw, 100000, 100000).unwrap();
        let tokens: Vec<usize> = (70000..70096).cycle().take(4096).collect();
        let mut state = AdaptiveCompletionState::new(&contract);
        assert!(!state.observe(&contract, &tokens));
        assert!(state.observe_next(&contract, 9));
        assert_eq!(state.terminated_by, "accepted_stop_token");
    }

    #[test]
    fn saturated_span_detects_long_exact_cycles_with_numeric_paths() {
        let raw = r#"{"schema_version":"lokai.adaptive_completion.v1","enabled":true,"stop_token_ids":[9],"numeric_literal_token_ids":[15,16,17],"structural_repeat_cycles":0}"#;
        let contract = AdaptiveCompletionContract::from_json(raw, 100000, 100000).unwrap();
        let mut block = (70000..70024).collect::<Vec<_>>();
        for path in 0..5 {
            block.extend(71000 + path * 100..71012 + path * 100);
            block.extend([15, 16, 17]);
            block.extend(72000 + path * 100..72020 + path * 100);
        }
        block.extend(75000..75096);
        assert!(block.len() * 8 > contract.recurrent_span_window_tokens);
        let mut state = AdaptiveCompletionState::new(&contract);
        let stopped = block.iter().copied().cycle().take(4096)
            .position(|token| state.observe_next(&contract, token));
        assert!(stopped.is_some_and(|index| index < 2048));
        assert_eq!(state.terminated_by, "recurrent_span_repeat");
        assert_eq!(state.as_json(&contract, state.observed_token_history.len())["completion_accepted"], false);
    }

    #[test]
    fn saturated_span_preserves_repeated_scaffolding_with_changing_numeric_values() {
        let numeric = (80000..80064).collect::<Vec<_>>();
        let raw = serde_json::json!({
            "schema_version": "lokai.adaptive_completion.v1", "enabled": true,
            "stop_token_ids": [9], "numeric_literal_token_ids": numeric,
            "structural_repeat_cycles": 0,
        }).to_string();
        let contract = AdaptiveCompletionContract::from_json(&raw, 100000, 100000).unwrap();
        let mut state = AdaptiveCompletionState::new(&contract);
        for row in 0..64 {
            for token in (70000..70096).chain(std::iter::once(80000 + row)) {
                assert!(!state.observe_next(&contract, token));
            }
        }
    }
}
