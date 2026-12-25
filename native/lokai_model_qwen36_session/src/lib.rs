//! Backend-neutral Qwen3.5-compatible session lifecycle.
//!
//! This crate owns continuation identity, replay protection, pending-token
//! carry, and transactional session commits. It deliberately has no CUDA,
//! Vulkan, engine-monolith, filesystem, or Python dependency so every physical
//! backend consumes the same governed session contract.

use serde_json::Value;
use std::time::Instant;

pub const QWEN35_HYBRID_SESSION_SCHEMA_V1: &str = "lokai.qwen35_hybrid_session.v1";
pub const QWEN35_INDEPENDENT_OWNER_REARM_SCHEMA_V1: &str =
    "lokai.qwen35_independent_owner_rearm.v1";

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WorkSessionContract {
    Independent,
    IndependentOwnerRearm {
        prior_session_id: String,
        prior_iteration: u64,
    },
    Start {
        session_id: String,
        iteration: u64,
    },
    Append {
        session_id: String,
        iteration: u64,
    },
    Rotate {
        session_id: String,
        prior_iteration: u64,
    },
}

impl WorkSessionContract {
    /// Rotation is authorized against the retained lifecycle, then executed as
    /// a fresh first iteration after the physical owner has retired its cache.
    pub fn after_owner_rearm(&self) -> Self {
        match self {
            Self::IndependentOwnerRearm { .. } => Self::Independent,
            Self::Rotate { session_id, .. } => Self::Start {
                session_id: session_id.clone(),
                iteration: 1,
            },
            contract => contract.clone(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen35ConversationState {
    pub session_id: String,
    pub iteration: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreparedSessionTransition {
    pub continuation_append: bool,
    pub conversation_after: Option<Qwen35ConversationState>,
    pub execution_ordinal: u64,
    pub cache_rows_before: u64,
    pub pending_token: Option<u32>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Qwen35SessionLifecycle {
    execution_count: u64,
    cache_rows: u64,
    pending_token: Option<u32>,
    conversation: Option<Qwen35ConversationState>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Qwen35TokenSelection {
    pub selected_token: u32,
    pub topk_indices: Vec<u32>,
    pub topk_values: Vec<f32>,
    pub nonfinite_count: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Qwen35DecodeLoopResult {
    pub generated_tokens: Vec<u32>,
    pub selections: Vec<Qwen35TokenSelection>,
    pub cache_rows_after: u64,
    pub decode_step_elapsed_us: Vec<u64>,
    pub stopped_by_completion_control: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Qwen35DecodeLoopError<E> {
    InvalidTargetSteps,
    Cancelled,
    Backend(E),
}

/// Drive one adaptive decode sequence without knowing which backend owns the
/// physical model body. The caller supplies the already-selected prefill token,
/// one backend step closure, cancellation truth, and the governed completion
/// observer. No backend-specific allocation or synchronization crosses here.
pub fn run_qwen35_decode_loop<E, N, C, O>(
    first_selection: Qwen35TokenSelection,
    target_steps: usize,
    cache_rows_after_prefill: u64,
    mut next_token: N,
    mut cancelled: C,
    mut observe_completion: O,
) -> Result<Qwen35DecodeLoopResult, Qwen35DecodeLoopError<E>>
where
    N: FnMut(usize, u64) -> Result<Qwen35TokenSelection, E>,
    C: FnMut() -> bool,
    O: FnMut(&[u32]) -> bool,
{
    if target_steps == 0 {
        return Err(Qwen35DecodeLoopError::InvalidTargetSteps);
    }
    let mut generated_tokens = vec![first_selection.selected_token];
    let mut selections = vec![first_selection];
    let mut cache_rows = cache_rows_after_prefill;
    let mut decode_step_elapsed_us = Vec::with_capacity(target_steps.saturating_sub(1));
    let mut stopped = observe_completion(&generated_tokens);
    while generated_tokens.len() < target_steps && !stopped {
        if cancelled() {
            return Err(Qwen35DecodeLoopError::Cancelled);
        }
        let step_started = Instant::now();
        let selection = next_token(generated_tokens.len(), cache_rows)
            .map_err(Qwen35DecodeLoopError::Backend)?;
        generated_tokens.push(selection.selected_token);
        selections.push(selection);
        cache_rows = cache_rows.saturating_add(1);
        stopped = observe_completion(&generated_tokens);
        decode_step_elapsed_us
            .push(step_started.elapsed().as_micros().min(u64::MAX as u128) as u64);
    }
    Ok(Qwen35DecodeLoopResult {
        generated_tokens,
        selections,
        cache_rows_after: cache_rows,
        decode_step_elapsed_us,
        stopped_by_completion_control: stopped,
    })
}

impl Qwen35SessionLifecycle {
    pub const fn new() -> Self {
        Self {
            execution_count: 0,
            cache_rows: 0,
            pending_token: None,
            conversation: None,
        }
    }

    pub const fn execution_count(&self) -> u64 {
        self.execution_count
    }

    pub const fn cache_rows(&self) -> u64 {
        self.cache_rows
    }

    pub const fn pending_token(&self) -> Option<u32> {
        self.pending_token
    }

    pub fn conversation(&self) -> Option<&Qwen35ConversationState> {
        self.conversation.as_ref()
    }

    pub fn owner_rearm_required(&self, requested: &WorkSessionContract) -> Result<bool, String> {
        if let WorkSessionContract::IndependentOwnerRearm {
            prior_session_id,
            prior_iteration,
        } = requested
        {
            self.validate_in_place_owner_rotation(prior_session_id, *prior_iteration)?;
            return Ok(true);
        }
        if let WorkSessionContract::Rotate {
            session_id,
            prior_iteration,
        } = requested
        {
            self.validate_in_place_owner_rotation(session_id, *prior_iteration)?;
            return Ok(true);
        }
        if self.execution_count == 0 {
            return Ok(false);
        }
        Ok(match requested {
            // A completed owner always carries mutable recurrent/KV state. The
            // physical modules require a fresh, strictly increasing Phase A
            // work-authority seal after the first execution, so unrelated
            // independent work may retire either independent or conversation
            // state without relying on a process-local Python wrapper index.
            WorkSessionContract::Independent => true,
            WorkSessionContract::IndependentOwnerRearm { .. } => unreachable!(),
            WorkSessionContract::Start { session_id, .. } => self
                .conversation
                .as_ref()
                .is_none_or(|active| active.session_id != *session_id),
            WorkSessionContract::Append { .. } => false,
            WorkSessionContract::Rotate { .. } => unreachable!(),
        })
    }

    pub fn validate_in_place_owner_rotation(
        &self,
        session_id: &str,
        prior_iteration: u64,
    ) -> Result<(), String> {
        let active = self
            .conversation
            .as_ref()
            .ok_or_else(|| "qwen35_module_session_rotation_state_missing".to_string())?;
        if self.cache_rows == 0 || self.pending_token.is_none() {
            return Err("qwen35_module_session_rotation_cache_missing".into());
        }
        if prior_iteration == 0
            || active.session_id != session_id
            || active.iteration != prior_iteration
            || self.execution_count != prior_iteration
        {
            return Err("qwen35_module_session_rotation_identity_mismatch".into());
        }
        Ok(())
    }

    pub fn prepare(
        &self,
        requested: &WorkSessionContract,
    ) -> Result<PreparedSessionTransition, String> {
        let (continuation_append, conversation_after) = validate_session_transition(
            self.execution_count,
            self.cache_rows,
            self.pending_token.is_some(),
            self.conversation.as_ref(),
            requested,
        )?;
        let pending_token = match (continuation_append, self.pending_token) {
            (false, None) => None,
            (true, Some(token)) => Some(token),
            _ => return Err("qwen35_module_session_pending_token_mismatch".into()),
        };
        Ok(PreparedSessionTransition {
            continuation_append,
            conversation_after,
            execution_ordinal: self.execution_count.saturating_add(1),
            cache_rows_before: self.cache_rows,
            pending_token,
        })
    }

    pub fn commit(
        &mut self,
        prepared: &PreparedSessionTransition,
        cache_rows_after: u64,
        pending_token: u32,
    ) -> Result<(), String> {
        if prepared.execution_ordinal != self.execution_count.saturating_add(1)
            || prepared.cache_rows_before != self.cache_rows
            || (prepared.continuation_append != self.pending_token.is_some())
            || cache_rows_after < self.cache_rows
        {
            return Err("qwen35_module_session_commit_state_changed".into());
        }
        if prepared.continuation_append && cache_rows_after == self.cache_rows {
            return Err("qwen35_module_session_commit_no_progress".into());
        }
        self.execution_count = prepared.execution_ordinal;
        self.cache_rows = cache_rows_after;
        self.pending_token = Some(pending_token);
        self.conversation = prepared.conversation_after.clone();
        Ok(())
    }
}

/// Consume the previous selection exactly once. In a resumed response the
/// harness supplies a placeholder, not another user prompt.
pub fn retained_work_input(
    work_contract: &[u8],
    transition: &PreparedSessionTransition,
    input: &[u32],
) -> Result<(Vec<u32>, bool), String> {
    let root: Value = serde_json::from_slice(work_contract).map_err(|e| e.to_string())?;
    let scope = root.get("harness_session").and_then(|v| v.get("continuation_scope"));
    let scope = match scope {
        None | Some(Value::Null) => "",
        Some(Value::String(value)) => value.as_str(),
        _ => return Err("qwen35_module_continuation_scope_invalid".into()),
    };
    let same_response = scope == "same_response_parent";
    if (!scope.is_empty() && !same_response)
        || (same_response && (!transition.continuation_append || transition.pending_token.is_none()))
    {
        return Err("qwen35_module_continuation_scope_state_mismatch".into());
    }
    let mut effective = Vec::with_capacity(input.len() + 1);
    effective.extend(transition.pending_token);
    if !same_response {
        effective.extend_from_slice(input);
    }
    if effective.is_empty() {
        return Err("qwen35_module_empty_effective_input".into());
    }
    Ok((effective, same_response))
}

pub fn work_session_contract(work_contract: &[u8]) -> Result<WorkSessionContract, String> {
    let root: Value = serde_json::from_slice(work_contract)
        .map_err(|error| format!("qwen35_module_work_session_parse:{error}"))?;
    if let Some(raw) = root.get("independent_owner_rearm") {
        let rearm = raw
            .as_object()
            .ok_or_else(|| "qwen35_module_independent_owner_rearm_not_object".to_string())?;
        if rearm.get("schema_version").and_then(Value::as_str)
            != Some(QWEN35_INDEPENDENT_OWNER_REARM_SCHEMA_V1)
            || rearm.get("transition").and_then(Value::as_str) != Some("in_place_owner_reset")
        {
            return Err("qwen35_module_independent_owner_rearm_identity_invalid".into());
        }
        let prior_session_id = rearm
            .get("prior_session_id")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .trim()
            .to_owned();
        if !(8..=128).contains(&prior_session_id.len())
            || !prior_session_id
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
        {
            return Err("qwen35_module_independent_owner_rearm_session_id_invalid".into());
        }
        let prior_iteration = rearm
            .get("prior_iteration")
            .and_then(Value::as_u64)
            .filter(|value| *value > 0)
            .ok_or_else(|| "qwen35_module_independent_owner_rearm_iteration_invalid".to_string())?;
        let harness_disabled = root
            .get("harness_session")
            .and_then(Value::as_object)
            .is_none_or(|session| {
                session.get("enabled").and_then(Value::as_bool) != Some(true)
                    && session
                        .get("mode")
                        .and_then(Value::as_str)
                        .is_none_or(|mode| mode == "disabled")
            });
        if !harness_disabled {
            return Err("qwen35_module_independent_owner_rearm_scope_invalid".into());
        }
        return Ok(WorkSessionContract::IndependentOwnerRearm {
            prior_session_id,
            prior_iteration,
        });
    }
    let Some(raw) = root.get("harness_session") else {
        return Ok(WorkSessionContract::Independent);
    };
    let session = raw
        .as_object()
        .ok_or_else(|| "qwen35_module_work_session_not_object".to_string())?;
    if session.get("enabled").and_then(Value::as_bool) != Some(true) {
        if session.get("mode").and_then(Value::as_str) == Some("disabled") {
            return Ok(WorkSessionContract::Independent);
        }
        return Err("qwen35_module_work_session_disabled_shape_invalid".into());
    }
    if session.get("schema_version").and_then(Value::as_str)
        != Some(QWEN35_HYBRID_SESSION_SCHEMA_V1)
    {
        return Err("qwen35_module_work_session_schema_invalid".into());
    }
    let session_id = session
        .get("session_id")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .trim()
        .to_owned();
    if !(8..=128).contains(&session_id.len())
        || !session_id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
    {
        return Err("qwen35_module_work_session_id_invalid".into());
    }
    let iteration = session
        .get("iteration")
        .and_then(Value::as_u64)
        .filter(|value| *value > 0)
        .ok_or_else(|| "qwen35_module_work_session_iteration_invalid".to_string())?;
    let mode = session
        .get("mode")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let reset = session.get("reset").and_then(Value::as_bool);
    let context_rotation = match session.get("context_rotation") {
        Some(value) => value
            .as_str()
            .ok_or_else(|| "qwen35_module_work_session_rotation_invalid".to_string())?,
        None => "",
    };
    let prior_iteration = match session.get("prior_iteration") {
        Some(value) => value
            .as_u64()
            .ok_or_else(|| "qwen35_module_work_session_prior_iteration_invalid".to_string())?,
        None => 0,
    };
    if !context_rotation.is_empty() || prior_iteration != 0 {
        if mode != "start"
            || iteration != 1
            || reset != Some(true)
            || context_rotation != "in_place_owner_reset"
            || prior_iteration == 0
        {
            return Err("qwen35_module_work_session_rotation_invalid".into());
        }
        return Ok(WorkSessionContract::Rotate {
            session_id,
            prior_iteration,
        });
    }
    match (mode, iteration, reset) {
        ("start", 1, Some(true)) => Ok(WorkSessionContract::Start {
            session_id,
            iteration,
        }),
        ("append", 2.., Some(false)) => Ok(WorkSessionContract::Append {
            session_id,
            iteration,
        }),
        _ => Err("qwen35_module_work_session_transition_invalid".into()),
    }
}

pub fn validate_session_transition(
    execution_count: u64,
    cache_rows: u64,
    pending_token_present: bool,
    current: Option<&Qwen35ConversationState>,
    requested: &WorkSessionContract,
) -> Result<(bool, Option<Qwen35ConversationState>), String> {
    match requested {
        WorkSessionContract::Independent => {
            if execution_count != 0 || cache_rows != 0 || pending_token_present || current.is_some()
            {
                return Err("qwen35_module_independent_state_not_fresh".into());
            }
            Ok((false, None))
        }
        WorkSessionContract::IndependentOwnerRearm { .. } => {
            Err("qwen35_module_independent_owner_rearm_required".into())
        }
        WorkSessionContract::Start {
            session_id,
            iteration,
        } => {
            if execution_count != 0 || cache_rows != 0 || pending_token_present || current.is_some()
            {
                return Err("qwen35_module_session_start_state_not_fresh".into());
            }
            Ok((
                false,
                Some(Qwen35ConversationState {
                    session_id: session_id.clone(),
                    iteration: *iteration,
                }),
            ))
        }
        WorkSessionContract::Append {
            session_id,
            iteration,
        } => {
            let active =
                current.ok_or_else(|| "qwen35_module_session_append_state_missing".to_string())?;
            if !pending_token_present || cache_rows == 0 {
                return Err("qwen35_module_session_append_cache_missing".into());
            }
            if active.session_id != *session_id
                || active.iteration.saturating_add(1) != *iteration
                || execution_count.saturating_add(1) != *iteration
            {
                return Err("qwen35_module_session_append_identity_mismatch".into());
            }
            Ok((
                true,
                Some(Qwen35ConversationState {
                    session_id: session_id.clone(),
                    iteration: *iteration,
                }),
            ))
        }
        WorkSessionContract::Rotate { .. } => {
            Err("qwen35_module_session_rotation_requires_owner_rearm".into())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn contract_requires_exact_ordered_shape() {
        let independent = serde_json::to_vec(&json!({
            "harness_session": {"enabled": false, "mode": "disabled"}
        }))
        .unwrap();
        assert_eq!(
            work_session_contract(&independent).unwrap(),
            WorkSessionContract::Independent
        );

        let start = serde_json::to_vec(&json!({
            "harness_session": {
                "schema_version": QWEN35_HYBRID_SESSION_SCHEMA_V1,
                "enabled": true,
                "session_id": "session_1234",
                "iteration": 1,
                "mode": "start",
                "reset": true,
            }
        }))
        .unwrap();
        assert_eq!(
            work_session_contract(&start).unwrap(),
            WorkSessionContract::Start {
                session_id: "session_1234".into(),
                iteration: 1,
            }
        );

        let rotation = serde_json::to_vec(&json!({
            "harness_session": {
                "schema_version": QWEN35_HYBRID_SESSION_SCHEMA_V1,
                "enabled": true,
                "session_id": "session_1234",
                "iteration": 1,
                "mode": "start",
                "reset": true,
                "context_rotation": "in_place_owner_reset",
                "prior_iteration": 2,
            }
        }))
        .unwrap();
        assert_eq!(
            work_session_contract(&rotation).unwrap(),
            WorkSessionContract::Rotate {
                session_id: "session_1234".into(),
                prior_iteration: 2,
            }
        );

        let invalid = serde_json::to_vec(&json!({
            "harness_session": {
                "schema_version": QWEN35_HYBRID_SESSION_SCHEMA_V1,
                "enabled": true,
                "session_id": "session_1234",
                "iteration": 3,
                "mode": "start",
                "reset": true,
            }
        }))
        .unwrap();
        assert!(work_session_contract(&invalid).is_err());
    }

    #[test]
    fn rotation_requires_exact_retained_owner_and_becomes_fresh_start() {
        let mut lifecycle = Qwen35SessionLifecycle::new();
        let first = lifecycle
            .prepare(&WorkSessionContract::Start {
                session_id: "session_1234".into(),
                iteration: 1,
            })
            .unwrap();
        lifecycle.commit(&first, 12, 7).unwrap();
        let second = lifecycle
            .prepare(&WorkSessionContract::Append {
                session_id: "session_1234".into(),
                iteration: 2,
            })
            .unwrap();
        lifecycle.commit(&second, 13, 8).unwrap();

        let rotation = WorkSessionContract::Rotate {
            session_id: "session_1234".into(),
            prior_iteration: 2,
        };
        assert!(lifecycle.owner_rearm_required(&rotation).unwrap());
        assert_eq!(
            rotation.after_owner_rearm(),
            WorkSessionContract::Start {
                session_id: "session_1234".into(),
                iteration: 1,
            }
        );
        assert!(lifecycle.prepare(&rotation).is_err());

        let wrong_iteration = WorkSessionContract::Rotate {
            session_id: "session_1234".into(),
            prior_iteration: 1,
        };
        assert!(lifecycle
            .owner_rearm_required(&wrong_iteration)
            .unwrap_err()
            .contains("identity_mismatch"));
        let wrong_session = WorkSessionContract::Rotate {
            session_id: "other_session".into(),
            prior_iteration: 2,
        };
        assert!(lifecycle
            .owner_rearm_required(&wrong_session)
            .unwrap_err()
            .contains("identity_mismatch"));
        assert!(Qwen35SessionLifecycle::new()
            .owner_rearm_required(&rotation)
            .unwrap_err()
            .contains("state_missing"));
    }

    #[test]
    fn independent_owner_rearm_requires_exact_retained_conversation() {
        let encoded = serde_json::to_vec(&json!({
            "harness_session": {"enabled": false, "mode": "disabled"},
            "independent_owner_rearm": {
                "schema_version": QWEN35_INDEPENDENT_OWNER_REARM_SCHEMA_V1,
                "transition": "in_place_owner_reset",
                "prior_session_id": "session_1234",
                "prior_iteration": 1,
            }
        }))
        .unwrap();
        let requested = work_session_contract(&encoded).unwrap();
        assert_eq!(
            requested,
            WorkSessionContract::IndependentOwnerRearm {
                prior_session_id: "session_1234".into(),
                prior_iteration: 1,
            }
        );

        let mut lifecycle = Qwen35SessionLifecycle::new();
        let start = lifecycle
            .prepare(&WorkSessionContract::Start {
                session_id: "session_1234".into(),
                iteration: 1,
            })
            .unwrap();
        lifecycle.commit(&start, 12, 7).unwrap();
        assert!(lifecycle
            .owner_rearm_required(&WorkSessionContract::Independent)
            .unwrap());
        assert!(lifecycle.owner_rearm_required(&requested).unwrap());
        assert_eq!(
            requested.after_owner_rearm(),
            WorkSessionContract::Independent
        );
        assert!(lifecycle.prepare(&requested).is_err());
        assert!(Qwen35SessionLifecycle::new()
            .prepare(&requested.after_owner_rearm())
            .is_ok());

        let wrong = WorkSessionContract::IndependentOwnerRearm {
            prior_session_id: "other_session".into(),
            prior_iteration: 1,
        };
        assert!(lifecycle
            .owner_rearm_required(&wrong)
            .unwrap_err()
            .contains("identity_mismatch"));
    }

    #[test]
    fn lifecycle_rejects_replay_and_commits_exact_continuation() {
        let mut lifecycle = Qwen35SessionLifecycle::new();
        let start = lifecycle
            .prepare(&WorkSessionContract::Start {
                session_id: "session_1234".into(),
                iteration: 1,
            })
            .unwrap();
        assert!(!start.continuation_append);
        lifecycle.commit(&start, 300, 42).unwrap();

        let second = lifecycle
            .prepare(&WorkSessionContract::Append {
                session_id: "session_1234".into(),
                iteration: 2,
            })
            .unwrap();
        assert!(second.continuation_append);
        assert_eq!(second.pending_token, Some(42));
        assert_eq!(second.cache_rows_before, 300);
        lifecycle.commit(&second, 305, 43).unwrap();
        assert_eq!(lifecycle.execution_count(), 2);
        assert_eq!(lifecycle.cache_rows(), 305);
        assert_eq!(lifecycle.pending_token(), Some(43));
        assert_eq!(lifecycle.conversation().unwrap().iteration, 2);

        assert!(lifecycle
            .prepare(&WorkSessionContract::Append {
                session_id: "other_session".into(),
                iteration: 3,
            })
            .is_err());
        assert!(lifecycle
            .prepare(&WorkSessionContract::Independent)
            .is_err());
    }

    #[test]
    fn commit_rejects_stale_or_nonprogressing_append() {
        let mut lifecycle = Qwen35SessionLifecycle::new();
        let first = lifecycle
            .prepare(&WorkSessionContract::Start {
                session_id: "session_1234".into(),
                iteration: 1,
            })
            .unwrap();
        lifecycle.commit(&first, 12, 7).unwrap();

        let append = lifecycle
            .prepare(&WorkSessionContract::Append {
                session_id: "session_1234".into(),
                iteration: 2,
            })
            .unwrap();
        assert!(lifecycle.commit(&append, 12, 8).is_err());
        lifecycle.commit(&append, 13, 8).unwrap();
        assert!(lifecycle.commit(&append, 14, 9).is_err());
    }

    #[test]
    fn decode_loop_is_backend_neutral_and_stops_adaptively() {
        let mut backend_calls = 0usize;
        let result = run_qwen35_decode_loop(
            Qwen35TokenSelection {
                selected_token: 10,
                topk_indices: vec![10, 9],
                topk_values: vec![2.0, 1.0],
                nonfinite_count: 0,
            },
            8,
            20,
            |step, cache_rows| {
                backend_calls += 1;
                assert_eq!(cache_rows, 19 + step as u64);
                Ok::<_, ()>(Qwen35TokenSelection {
                    selected_token: 10 + step as u32,
                    topk_indices: vec![10 + step as u32],
                    topk_values: vec![1.0],
                    nonfinite_count: 0,
                })
            },
            || false,
            |tokens| tokens.last() == Some(&12),
        )
        .unwrap();
        assert_eq!(result.generated_tokens, [10, 11, 12]);
        assert_eq!(result.selections.len(), 3);
        assert_eq!(result.cache_rows_after, 22);
        assert_eq!(result.decode_step_elapsed_us.len(), 2);
        assert!(result.stopped_by_completion_control);
        assert_eq!(backend_calls, 2);
    }

    #[test]
    fn decode_loop_fails_closed_on_cancel_or_backend_error() {
        let first = Qwen35TokenSelection {
            selected_token: 1,
            topk_indices: Vec::new(),
            topk_values: Vec::new(),
            nonfinite_count: 0,
        };
        let cancelled = run_qwen35_decode_loop(
            first.clone(),
            2,
            0,
            |_, _| Ok::<_, &'static str>(first.clone()),
            || true,
            |_| false,
        );
        assert_eq!(cancelled, Err(Qwen35DecodeLoopError::Cancelled));

        let failed = run_qwen35_decode_loop(
            first,
            2,
            0,
            |_, _| Err::<Qwen35TokenSelection, _>("body_failed"),
            || false,
            |_| false,
        );
        assert_eq!(failed, Err(Qwen35DecodeLoopError::Backend("body_failed")));
    }
}
