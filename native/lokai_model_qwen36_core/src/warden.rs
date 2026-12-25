//! Adaptive completion truth shared by every physical Qwen3.5 backend owner.

use serde_json::Value;

const QWEN3_5_WARDEN_MODULE_ID: &str = "lokai_model_qwen36::warden";

#[derive(Clone, Debug)]
pub struct Qwen35ApproximatePeriodEvidence {
    period_tokens: usize,
    cycles: usize,
    compared_tokens: usize,
    mismatched_tokens: usize,
    match_per_mille: usize,
}

impl Qwen35ApproximatePeriodEvidence {
    pub fn as_json(&self) -> Value {
        serde_json::json!({
            "module": QWEN3_5_WARDEN_MODULE_ID,
            "period_tokens": self.period_tokens,
            "cycles": self.cycles,
            "compared_tokens": self.compared_tokens,
            "mismatched_tokens": self.mismatched_tokens,
            "match_per_mille": self.match_per_mille,
        })
    }
}

#[derive(Clone, Debug)]
pub struct Qwen35RecurrentSpanEvidence {
    window_tokens: usize,
    ngram_tokens: usize,
    repeat_occurrences: usize,
    matched_ngrams: usize,
    compared_ngrams: usize,
    first_prior_offset: usize,
    first_repeat_offset: usize,
}

impl Qwen35RecurrentSpanEvidence {
    pub fn as_json(&self) -> Value {
        serde_json::json!({
            "module": QWEN3_5_WARDEN_MODULE_ID,
            "window_tokens": self.window_tokens,
            "ngram_tokens": self.ngram_tokens,
            "repeat_occurrences": self.repeat_occurrences,
            "matched_ngrams": self.matched_ngrams,
            "compared_ngrams": self.compared_ngrams,
            "first_prior_offset": self.first_prior_offset,
            "first_repeat_offset": self.first_repeat_offset,
        })
    }
}

pub fn qwen35_detect_approximate_periodic_tail(
    token_ids: &[usize],
    min_steps: usize,
    min_period: usize,
    max_period: usize,
    cycles: usize,
    max_mismatches_per_cycle: usize,
    min_match_per_mille: usize,
) -> Option<Qwen35ApproximatePeriodEvidence> {
    if cycles < 3 || min_period == 0 || max_period < min_period || token_ids.len() < min_steps {
        return None;
    }
    let effective_max_period = max_period.min(token_ids.len() / cycles);
    let mut best: Option<Qwen35ApproximatePeriodEvidence> = None;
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
        let candidate = Qwen35ApproximatePeriodEvidence {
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

fn qwen35_token_window_hash(tokens: &[usize]) -> u64 {
    let mut hash = 0xcbf29ce484222325u64;
    for token in tokens {
        for byte in (*token as u64).to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x100000001b3);
        }
    }
    hash
}

pub fn qwen35_detect_recurrent_span(
    token_ids: &[usize],
    min_steps: usize,
    window_tokens: usize,
    ngram_tokens: usize,
    min_matched_ngrams: usize,
    min_repeat_occurrences: usize,
) -> Option<Qwen35RecurrentSpanEvidence> {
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
    let mut occurrences_by_hash =
        std::collections::HashMap::<u64, (usize, usize, usize, bool)>::new();
    let mut matched_ngrams = 0usize;
    let mut first_match = None;
    for offset in 0..compared_ngrams {
        let candidate = &window[offset..offset + ngram_tokens];
        let hash = qwen35_token_window_hash(candidate);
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
                        let (first_prior_offset, first_repeat_offset) = first_match.unwrap();
                        return Some(Qwen35RecurrentSpanEvidence {
                            window_tokens: window.len(),
                            ngram_tokens,
                            repeat_occurrences: min_repeat_occurrences,
                            matched_ngrams,
                            compared_ngrams,
                            first_prior_offset: start + first_prior_offset,
                            first_repeat_offset: start + first_repeat_offset,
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

#[derive(Clone, Debug)]
pub struct Qwen35AdaptiveCompletionContract {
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
}

impl Qwen35AdaptiveCompletionContract {
    pub fn from_json(raw: &str, decode_steps: usize, vocab: usize) -> Result<Self, String> {
        let value: Value = serde_json::from_str(raw)
            .map_err(|error| format!("qwen3_5_completion_contract_parse_failed:{error}"))?;
        let object = value
            .as_object()
            .ok_or_else(|| "qwen3_5_completion_contract_not_object".to_string())?;
        let enabled = object
            .get("enabled")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let schema = object
            .get("schema_version")
            .and_then(Value::as_str)
            .unwrap_or("");
        if enabled && schema != "lokai.qwen35_adaptive_completion.v1" {
            return Err(format!(
                "qwen3_5_completion_contract_schema_mismatch:{schema}"
            ));
        }
        let min_decode_steps = object
            .get("min_decode_steps")
            .and_then(Value::as_u64)
            .map(|value| value as usize)
            .unwrap_or(1);
        if min_decode_steps == 0 || min_decode_steps > decode_steps {
            return Err(format!(
                "qwen3_5_completion_contract_min_steps_invalid:{min_decode_steps}:max={decode_steps}"
            ));
        }
        let initial_decode_steps = object
            .get("initial_decode_steps")
            .and_then(Value::as_u64)
            .map(|value| value as usize)
            .unwrap_or(decode_steps);
        if initial_decode_steps == 0 || initial_decode_steps > decode_steps {
            return Err(format!(
                "qwen3_5_completion_contract_initial_steps_invalid:{initial_decode_steps}:max={decode_steps}"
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
                    format!("qwen3_5_completion_contract_token_invalid:{name}:{index}")
                })? as usize;
                if id >= vocab {
                    return Err(format!(
                        "qwen3_5_completion_contract_token_oob:{name}:{id}>={vocab}"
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
                .ok_or_else(|| format!("qwen3_5_completion_contract_token_invalid:{name}"))?
                as usize;
            if id >= vocab {
                return Err(format!(
                    "qwen3_5_completion_contract_token_oob:{name}:{id}>={vocab}"
                ));
            }
            Ok(Some(id))
        };
        let stop_token_ids = parse_token_ids("stop_token_ids")?;
        let forbidden_completion_token_ids = parse_token_ids("forbidden_completion_token_ids")?;
        if object.get("numeric_literal_token_ids").is_some_and(|value| !value.is_array()) {
            return Err("qwen35_completion_numeric_literal_ids_not_array".into());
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
            return Err("qwen3_5_completion_contract_stop_tokens_empty".to_string());
        }
        if enabled
            && prompt_starts_in_think
            && require_think_close_before_stop
            && think_close_token_id.is_none()
        {
            return Err("qwen3_5_completion_contract_think_close_missing".to_string());
        }
        let contract = Self {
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
        };
        if contract.structural_repeat_cycles > 0
            && contract.structural_repeat_min_period > contract.structural_repeat_max_period
        {
            return Err("qwen3_5_completion_contract_structural_period_invalid".to_string());
        }
        if contract.recurrent_span_min_matched_ngrams > 0
            && contract.recurrent_span_ngram_tokens.saturating_mul(2)
                > contract.recurrent_span_window_tokens
        {
            return Err("qwen3_5_completion_contract_recurrent_span_invalid".to_string());
        }
        Ok(contract)
    }

    pub fn as_json(&self, max_decode_steps: usize) -> Value {
        serde_json::json!({
            "schema_version": "lokai.qwen35_adaptive_completion.v1",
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
        })
    }
}

#[derive(Clone, Debug)]
pub struct Qwen35AdaptiveCompletionState {
    pub observed_token_history: Vec<usize>,
    observed_segment_tokens: usize,
    in_think: bool,
    saw_think_open: bool,
    saw_think_close: bool,
    ignored_stop_tokens: usize,
    forbidden_completion_token_hits: usize,
    first_forbidden_completion_token_id: Option<usize>,
    first_forbidden_completion_token_offset: Option<usize>,
    repeat_token_run: usize,
    repeat_bigram_run: usize,
    literal_window: lokai_runtime_core::LiteralRepetitionWindow,
    approximate_periodic_repeat: Option<Qwen35ApproximatePeriodEvidence>,
    recurrent_span_repeat: Option<Qwen35RecurrentSpanEvidence>,
    pub terminated_by: String,
}

impl Qwen35AdaptiveCompletionState {
    pub fn new(contract: &Qwen35AdaptiveCompletionContract) -> Self {
        Self {
            observed_token_history: Vec::new(),
            observed_segment_tokens: 0,
            in_think: contract.prompt_starts_in_think,
            saw_think_open: contract.prompt_starts_in_think,
            saw_think_close: false,
            ignored_stop_tokens: 0,
            forbidden_completion_token_hits: 0,
            first_forbidden_completion_token_id: None,
            first_forbidden_completion_token_offset: None,
            repeat_token_run: 0,
            repeat_bigram_run: 0,
            literal_window: lokai_runtime_core::LiteralRepetitionWindow::default(),
            approximate_periodic_repeat: None,
            recurrent_span_repeat: None,
            terminated_by: "running".to_string(),
        }
    }

    pub fn resume_healthy_lease(&mut self) -> Result<(), String> {
        if self.terminated_by != "max_decode_steps" {
            return Err("qwen35_provisional_resume_not_healthy".to_string());
        }
        self.terminated_by = "running".to_string();
        self.observed_segment_tokens = 0;
        Ok(())
    }

    pub fn for_response_transition(
        &self,
        contract: &Qwen35AdaptiveCompletionContract,
        same_response_continuation: bool,
    ) -> Result<Self, String> {
        if same_response_continuation {
            // The transport lease changed, not the response or its think/stop history.
            let mut resumed = self.clone();
            resumed.resume_healthy_lease()?;
            Ok(resumed)
        } else {
            Ok(Self::new(contract))
        }
    }

    pub fn observe(
        &mut self,
        contract: &Qwen35AdaptiveCompletionContract,
        generated: &[usize],
    ) -> bool {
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
        self.observed_token_history
            .extend_from_slice(&generated[self.observed_segment_tokens..]);
        self.observed_segment_tokens = generated.len();
        let generated = self.observed_token_history.as_slice();
        let current = *generated.last().unwrap_or(&0);
        if contract.think_open_token_id == Some(current) {
            self.in_think = true;
            self.saw_think_open = true;
        }
        if contract.think_close_token_id == Some(current) {
            self.in_think = false;
            self.saw_think_close = true;
        }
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
        }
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
            self.approximate_periodic_repeat = qwen35_detect_approximate_periodic_tail(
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
            let recurrent = qwen35_detect_recurrent_span(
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

    pub fn finalize_budget(&mut self, contract: &Qwen35AdaptiveCompletionContract) {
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
        contract: &Qwen35AdaptiveCompletionContract,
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
            "schema_version": "lokai.qwen35_native_warden.v1",
            "owner": QWEN3_5_WARDEN_MODULE_ID,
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
            "forbidden_completion_token_hits": self.forbidden_completion_token_hits,
            "first_forbidden_completion_token_id": self.first_forbidden_completion_token_id,
            "first_forbidden_completion_token_offset": self.first_forbidden_completion_token_offset,
            "repeat_token_run": self.repeat_token_run,
            "repeat_bigram_run": self.repeat_bigram_run,
            "literal_repetition": self.literal_window.as_json(),
            "approximate_periodic_repeat": self.approximate_periodic_repeat.as_ref().map(Qwen35ApproximatePeriodEvidence::as_json),
            "recurrent_span_repeat": self.recurrent_span_repeat.as_ref().map(Qwen35RecurrentSpanEvidence::as_json),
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
mod qwen35_warden_tests {
    use super::*;

    #[test]
    fn repeated_record_structure_is_evidence_not_an_automatic_interrupt() {
        let raw = r#"{"schema_version":"lokai.qwen35_adaptive_completion.v1","enabled":true,"stop_token_ids":[9],"structural_repeat_cycles":0}"#;
        let mut contract = Qwen35AdaptiveCompletionContract::from_json(raw, 4096, 100000).unwrap();
        let mut tokens: Vec<usize> = (30000..30600).collect();
        let keys: Vec<usize> = (70000..70096).collect();
        for record in 0..3 {
            tokens.extend(80000 + record * 100..80040 + record * 100);
            tokens.extend(&keys);
        }
        let mut state = Qwen35AdaptiveCompletionState::new(&contract);
        for end in 1..=tokens.len() {
            assert!(!state.observe(&contract, &tokens[..end]));
        }
        assert!(state.recurrent_span_repeat.is_some());
        tokens.extend(90000..91200);
        assert!(!state.observe(&contract, &tokens));
        assert!(state.recurrent_span_repeat.is_some());
        tokens.push(9);
        assert!(state.observe(&contract, &tokens));
        assert_eq!(state.terminated_by, "accepted_stop_token");
        assert!(state.as_json(&contract, tokens.len())["recurrent_span_repeat"].is_object());
        contract.recurrent_span_interrupt_enabled = true;
        let mut explicit = Qwen35AdaptiveCompletionState::new(&contract);
        assert!(explicit.observe(&contract, &tokens[..1008]));
        assert_eq!(explicit.terminated_by, "recurrent_span_repeat");
    }

    #[test]
    fn catches_numbered_structural_collapse_without_exact_token_repetition() {
        let mut tokens = (0usize..80).map(|value| 10_000 + value).collect::<Vec<_>>();
        for suffix in 282usize..290 {
            tokens.extend([83, 1385, 1877, 20529, 11740, 367, 1255, suffix, 363, 198]);
        }
        let evidence = qwen35_detect_approximate_periodic_tail(&tokens, 64, 8, 64, 6, 1, 875)
            .expect("numbered structure should be detected");
        assert_eq!(10, evidence.period_tokens);
        assert_eq!(6, evidence.cycles);
        assert_eq!(5, evidence.mismatched_tokens);
        assert_eq!(900, evidence.match_per_mille);
    }

    #[test]
    fn leaves_nonrepeating_work_alone() {
        let tokens = (0usize..2048)
            .map(|value| value * 17 + 3)
            .collect::<Vec<_>>();
        assert!(qwen35_detect_approximate_periodic_tail(&tokens, 64, 8, 64, 6, 1, 875,).is_none());
        assert!(qwen35_detect_recurrent_span(&tokens, 512, 1024, 16, 48, 3).is_none());
    }

    #[test]
    fn leaves_one_repeated_source_quotation_alone() {
        let mut tokens = (0usize..600)
            .map(|value| 30_000 + value)
            .collect::<Vec<_>>();
        let repeated = (0usize..96).map(|value| 70_000 + value).collect::<Vec<_>>();
        tokens.extend(&repeated);
        tokens.extend((0usize..40).map(|value| 80_000 + value));
        tokens.extend(&repeated);
        assert!(qwen35_detect_recurrent_span(&tokens, 512, 1024, 16, 48, 3).is_none());
    }

    #[test]
    fn catches_a_substantial_recurrent_reasoning_span_on_third_occurrence() {
        let mut tokens = (0usize..600)
            .map(|value| 30_000 + value)
            .collect::<Vec<_>>();
        let repeated = (0usize..96).map(|value| 70_000 + value).collect::<Vec<_>>();
        tokens.extend(&repeated);
        tokens.extend((0usize..40).map(|value| 80_000 + value));
        tokens.extend(&repeated);
        tokens.extend((0usize..40).map(|value| 90_000 + value));
        tokens.extend(&repeated);
        let evidence = qwen35_detect_recurrent_span(&tokens, 512, 1024, 16, 48, 3)
            .expect("recurrent span should be detected");
        assert_eq!(16, evidence.ngram_tokens);
        assert_eq!(3, evidence.repeat_occurrences);
        assert!(evidence.matched_ngrams >= 48);
        assert!(evidence.first_repeat_offset > evidence.first_prior_offset);
    }

    #[test]
    fn leaves_repeated_structured_citations_alone() {
        let mut tokens = (0usize..600)
            .map(|value| 30_000 + value)
            .collect::<Vec<_>>();
        let citation = (0usize..32).map(|value| 70_000 + value).collect::<Vec<_>>();
        for occurrence in 0usize..5 {
            tokens.extend((0usize..24).map(|value| 80_000 + occurrence * 100 + value));
            tokens.extend(&citation);
        }
        assert!(qwen35_detect_recurrent_span(&tokens, 512, 1024, 16, 48, 3).is_none());
    }

    #[test]
    fn adaptive_completion_stops_on_the_admitted_eos_after_minimum_work() {
        let raw = r#"{"schema_version":"lokai.qwen35_adaptive_completion.v1","enabled":true,"min_decode_steps":2,"initial_decode_steps":4,"continuation_enabled":true,"stop_token_ids":[9]}"#;
        let contract = Qwen35AdaptiveCompletionContract::from_json(raw, 8, 32).unwrap();
        let mut state = Qwen35AdaptiveCompletionState::new(&contract);
        assert!(!state.observe(&contract, &[3]));
        assert!(state.observe(&contract, &[3, 9]));
        assert_eq!(state.terminated_by, "accepted_stop_token");
        assert_eq!(state.observed_token_history, vec![3, 9]);
    }

    #[test]
    fn adaptive_completion_rejects_history_regression() {
        let raw = r#"{"schema_version":"lokai.qwen35_adaptive_completion.v1","enabled":true,"min_decode_steps":1,"stop_token_ids":[9]}"#;
        let contract = Qwen35AdaptiveCompletionContract::from_json(raw, 8, 32).unwrap();
        let mut state = Qwen35AdaptiveCompletionState::new(&contract);
        assert!(!state.observe(&contract, &[3, 4]));
        assert!(state.observe(&contract, &[3]));
        assert_eq!(state.terminated_by, "invalid_history_regression");
    }

    #[test]
    fn same_response_transition_preserves_closed_reasoning_and_accepts_eos() {
        let raw = r#"{"schema_version":"lokai.qwen35_adaptive_completion.v1","enabled":true,"min_decode_steps":2,"initial_decode_steps":4,"continuation_enabled":true,"stop_token_ids":[9],"think_open_token_id":7,"think_close_token_id":8,"prompt_starts_in_think":true,"require_think_close_before_stop":true}"#;
        let contract = Qwen35AdaptiveCompletionContract::from_json(raw, 16, 32).unwrap();
        let mut state = Qwen35AdaptiveCompletionState::new(&contract);
        assert!(!state.observe(&contract, &[3, 8]));
        state.finalize_budget(&contract);
        let mut resumed = state.for_response_transition(&contract, true).unwrap();
        assert!(resumed.observe(&contract, &[9]));
        assert_eq!(resumed.terminated_by, "accepted_stop_token");
        assert_eq!(resumed.observed_token_history, vec![3, 8, 9]);
        assert_eq!(resumed.ignored_stop_tokens, 0);
        assert!(resumed.saw_think_close);
        assert!(!resumed.in_think);

        let fresh = state.for_response_transition(&contract, false).unwrap();
        assert!(fresh.observed_token_history.is_empty());
        assert!(fresh.in_think);
        assert!(!fresh.saw_think_close);
        assert!(resumed.for_response_transition(&contract, true).is_err());
    }

    #[test]
    fn same_response_transition_keeps_open_reasoning_and_repetition_history() {
        let raw = r#"{"schema_version":"lokai.qwen35_adaptive_completion.v1","enabled":true,"min_decode_steps":1,"initial_decode_steps":4,"continuation_enabled":true,"stop_token_ids":[9],"think_open_token_id":7,"think_close_token_id":8,"prompt_starts_in_think":true,"require_think_close_before_stop":true,"repeat_token_run_limit":4}"#;
        let contract = Qwen35AdaptiveCompletionContract::from_json(raw, 16, 32).unwrap();
        let mut state = Qwen35AdaptiveCompletionState::new(&contract);
        assert!(!state.observe(&contract, &[3]));
        assert!(!state.observe(&contract, &[3, 3]));
        state.finalize_budget(&contract);
        let mut resumed = state.for_response_transition(&contract, true).unwrap();
        assert!(!resumed.observe(&contract, &[3]));
        assert!(resumed.observe(&contract, &[3, 3]));
        assert_eq!(resumed.terminated_by, "repeat_token_run");
        assert!(resumed.for_response_transition(&contract, true).is_err());

        let mut resumed = state.for_response_transition(&contract, true).unwrap();
        assert!(!resumed.observe(&contract, &[9]));
        assert_eq!(resumed.ignored_stop_tokens, 1);
        assert!(!resumed.observe(&contract, &[9, 8]));
        assert!(resumed.observe(&contract, &[9, 8, 9]));
        assert_eq!(resumed.terminated_by, "accepted_stop_token");
    }
}
