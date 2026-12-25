use serde_json::Value;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::{Mutex, OnceLock};

use lokai_model_qwen36_core::Qwen3NextLayerCache;

#[derive(Clone)]
pub struct Qwen3NextPrefillWaveState {
    pub row_index: usize,
    pub prompt_token_ids: Vec<usize>,
    pub expected_token_any: Vec<Vec<usize>>,
    pub moe_top_k_experts: usize,
    pub prompt_rows: usize,
    pub current: Vec<f32>,
    pub caches: Vec<Qwen3NextLayerCache>,
    pub prefill_reports: Vec<Value>,
    pub prefill_elapsed_ms: u128,
}

impl Qwen3NextPrefillWaveState {
    pub fn tracked_bytes(&self) -> u64 {
        let usize_bytes = std::mem::size_of::<usize>() as u64;
        let f32_bytes = std::mem::size_of::<f32>() as u64;
        let mut bytes = (self.prompt_token_ids.len() as u64).saturating_mul(usize_bytes);
        bytes = bytes.saturating_add((self.current.len() as u64).saturating_mul(f32_bytes));
        for expected in &self.expected_token_any {
            bytes = bytes.saturating_add((expected.len() as u64).saturating_mul(usize_bytes));
        }
        for cache in &self.caches {
            let cache_values = match cache {
                Qwen3NextLayerCache::Linear(value) => {
                    value.conv_tail.len().saturating_add(value.state.len())
                }
                Qwen3NextLayerCache::Full(value) => value.k.len().saturating_add(value.v.len()),
            };
            bytes = bytes.saturating_add((cache_values as u64).saturating_mul(f32_bytes));
        }
        bytes
    }
}

pub type Qwen36PhysicalSessionState = HybridSessionEntry<Qwen3NextPrefillWaveState>;

static QWEN36_PHYSICAL_SESSION_STORE: OnceLock<
    Mutex<HybridSessionStore<Qwen3NextPrefillWaveState>>,
> = OnceLock::new();

fn physical_session_store() -> &'static Mutex<HybridSessionStore<Qwen3NextPrefillWaveState>> {
    QWEN36_PHYSICAL_SESSION_STORE.get_or_init(|| Mutex::new(HybridSessionStore::default()))
}

pub fn reset_physical_session(contract: &HybridSessionContract) -> Result<bool, String> {
    let mut store = physical_session_store()
        .lock()
        .map_err(|_| "qwen3_6_hybrid_session_store_poisoned".to_string())?;
    Ok(store.reset(contract))
}

pub fn clone_physical_session(
    contract: &HybridSessionContract,
    ffn_family: &str,
    block_count: usize,
) -> Result<Qwen36PhysicalSessionState, String> {
    let store = physical_session_store()
        .lock()
        .map_err(|_| "qwen3_6_hybrid_session_store_poisoned".to_string())?;
    store.clone_checked(contract, ffn_family, block_count)
}

pub fn insert_physical_session(
    contract: &HybridSessionContract,
    state: Qwen36PhysicalSessionState,
    max_sessions: usize,
) -> Result<Option<String>, String> {
    let mut store = physical_session_store()
        .lock()
        .map_err(|_| "qwen3_6_hybrid_session_store_poisoned".to_string())?;
    Ok(store.insert(contract, state, max_sessions))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HybridSessionContract {
    pub enabled: bool,
    pub session_id: String,
    pub iteration: usize,
    pub mode: String,
    pub reset: bool,
    pub model_binding_sha256: String,
    pub reusable_prompt_sha256: String,
    pub reusable_prompt_token_count: usize,
    pub generation_suffix_token_ids: Vec<usize>,
    pub start_full_prompt_prefill_requested: bool,
    pub start_full_prompt_prefill: bool,
    pub session_prefix_sha256: String,
    pub session_prefix_token_count: usize,
}

impl HybridSessionContract {
    pub fn disabled() -> Self {
        Self {
            enabled: false,
            session_id: String::new(),
            iteration: 0,
            mode: "disabled".to_string(),
            reset: false,
            model_binding_sha256: String::new(),
            reusable_prompt_sha256: String::new(),
            reusable_prompt_token_count: 0,
            generation_suffix_token_ids: Vec::new(),
            start_full_prompt_prefill_requested: false,
            start_full_prompt_prefill: false,
            session_prefix_sha256: String::new(),
            session_prefix_token_count: 0,
        }
    }

    pub fn from_json(raw: &str) -> Result<Self, String> {
        let root: Value = serde_json::from_str(raw)
            .map_err(|error| format!("qwen3_6_hybrid_session_contract_parse_failed:{error}"))?;
        if root.get("enabled").and_then(Value::as_bool) != Some(true) {
            return Err("qwen3_6_hybrid_session_contract_not_enabled".to_string());
        }
        let schema = root
            .get("schema_version")
            .and_then(Value::as_str)
            .unwrap_or("");
        if schema != "lokai.qwen3_6_hybrid_session.v1" {
            return Err(format!("qwen3_6_hybrid_session_schema_mismatch:{schema}"));
        }
        let session_id = root
            .get("session_id")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        if session_id.len() != 64 || !session_id.bytes().all(|value| value.is_ascii_hexdigit()) {
            return Err("qwen3_6_hybrid_session_id_invalid".to_string());
        }

        let model_binding_sha256 = normalized_digest(&root, "model_binding_sha256");
        let reusable_prompt_sha256 = normalized_digest(&root, "reusable_prompt_sha256");
        let session_prefix_sha256 = normalized_digest(&root, "session_prefix_sha256");
        for (label, digest) in [
            ("model_binding", model_binding_sha256.as_str()),
            ("reusable_prompt", reusable_prompt_sha256.as_str()),
            ("session_prefix", session_prefix_sha256.as_str()),
        ] {
            require_sha256(label, digest)?;
        }

        let iteration = usize_field(&root, "iteration");
        let mode = root
            .get("mode")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let reset = root.get("reset").and_then(Value::as_bool).unwrap_or(false);
        match mode.as_str() {
            "start" if iteration == 1 && reset => {}
            "append" if iteration > 1 && !reset => {}
            _ => {
                return Err(format!(
                    "qwen3_6_hybrid_session_mode_invalid:{mode}:iteration={iteration}:reset={reset}"
                ));
            }
        }

        let reusable_prompt_token_count = usize_field(&root, "reusable_prompt_token_count");
        if reusable_prompt_token_count == 0 {
            return Err("qwen3_6_hybrid_session_reusable_prompt_empty".to_string());
        }
        let generation_suffix_token_ids = root
            .get("generation_suffix_token_ids")
            .and_then(Value::as_array)
            .ok_or_else(|| "qwen3_6_hybrid_session_generation_suffix_not_array".to_string())?
            .iter()
            .enumerate()
            .map(|(index, value)| {
                value
                    .as_u64()
                    .map(|token_id| token_id as usize)
                    .ok_or_else(|| {
                        format!("qwen3_6_hybrid_session_generation_suffix_id_invalid:{index}")
                    })
            })
            .collect::<Result<Vec<usize>, String>>()?;
        if generation_suffix_token_ids.len() > 64 {
            return Err("qwen3_6_hybrid_session_generation_suffix_too_large".to_string());
        }

        let start_full_prompt_prefill_requested = root
            .get("start_full_prompt_prefill_requested")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let start_full_prompt_prefill = root
            .get("start_full_prompt_prefill")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        if start_full_prompt_prefill && !start_full_prompt_prefill_requested {
            return Err(
                "qwen3_6_hybrid_session_start_full_prompt_prefill_not_requested".to_string(),
            );
        }
        if start_full_prompt_prefill && mode != "start" {
            return Err(format!(
                "qwen3_6_hybrid_session_start_full_prompt_prefill_mode_invalid:{mode}"
            ));
        }
        if start_full_prompt_prefill && generation_suffix_token_ids.is_empty() {
            return Err(
                "qwen3_6_hybrid_session_start_full_prompt_prefill_suffix_empty".to_string(),
            );
        }

        let session_prefix_token_count = usize_field(&root, "session_prefix_token_count");
        let expected_session_prefix_count = if start_full_prompt_prefill {
            reusable_prompt_token_count.saturating_add(generation_suffix_token_ids.len())
        } else {
            reusable_prompt_token_count
        };
        if session_prefix_token_count != expected_session_prefix_count {
            return Err(format!(
                "qwen3_6_hybrid_session_prefix_count_invalid:{session_prefix_token_count}!={expected_session_prefix_count}"
            ));
        }

        Ok(Self {
            enabled: true,
            session_id,
            iteration,
            mode,
            reset,
            model_binding_sha256,
            reusable_prompt_sha256,
            reusable_prompt_token_count,
            generation_suffix_token_ids,
            start_full_prompt_prefill_requested,
            start_full_prompt_prefill,
            session_prefix_sha256,
            session_prefix_token_count,
        })
    }

    pub fn fingerprint(&self) -> String {
        fingerprint(&self.session_id)
    }
}

#[derive(Clone)]
pub struct HybridSessionEntry<T> {
    pub model_binding_sha256: String,
    pub reusable_prompt_sha256: String,
    pub ffn_family: String,
    pub block_count: usize,
    pub iteration: usize,
    pub reusable_prompt_token_ids: Vec<usize>,
    pub state: T,
    pub last_used: u64,
}

pub struct HybridSessionStore<T> {
    sessions: HashMap<String, HybridSessionEntry<T>>,
    tick: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HybridSessionStoreError {
    Missing,
    IterationMismatch { stored: usize, requested: usize },
    Collision,
}

impl<T> Default for HybridSessionStore<T> {
    fn default() -> Self {
        Self {
            sessions: HashMap::new(),
            tick: 1,
        }
    }
}

impl<T> HybridSessionStore<T> {
    pub fn reset(&mut self, contract: &HybridSessionContract) -> bool {
        self.reset_session_id(&contract.session_id)
    }

    pub fn reset_session_id(&mut self, session_id: &str) -> bool {
        self.sessions.remove(session_id).is_some()
    }

    pub fn contains_session_id(&self, session_id: &str) -> bool {
        self.sessions.contains_key(session_id)
    }

    /// Move a persistent session into one exclusive execution transaction.
    /// Validation occurs before removal so a stale request cannot consume the
    /// valid state owned by the next iteration.
    pub fn take_next(
        &mut self,
        session_id: &str,
        requested_iteration: usize,
    ) -> Result<HybridSessionEntry<T>, HybridSessionStoreError> {
        let state = self
            .sessions
            .get(session_id)
            .ok_or(HybridSessionStoreError::Missing)?;
        if state.iteration.saturating_add(1) != requested_iteration {
            return Err(HybridSessionStoreError::IterationMismatch {
                stored: state.iteration,
                requested: requested_iteration,
            });
        }
        self.sessions
            .remove(session_id)
            .ok_or(HybridSessionStoreError::Missing)
    }

    /// Restore a transaction without applying admission or eviction policy.
    /// This is reserved for rollback and host-suspension paths that previously
    /// removed this exact session from the same store.
    pub fn restore_exact(
        &mut self,
        session_id: String,
        mut state: HybridSessionEntry<T>,
    ) -> Result<(), (HybridSessionStoreError, HybridSessionEntry<T>)> {
        if self.sessions.contains_key(&session_id) {
            return Err((HybridSessionStoreError::Collision, state));
        }
        state.last_used = self.next_tick();
        self.sessions.insert(session_id, state);
        Ok(())
    }

    pub fn insert_session_id(
        &mut self,
        session_id: String,
        mut state: HybridSessionEntry<T>,
        max_sessions: usize,
    ) -> Option<String> {
        let max_sessions = max_sessions.clamp(1, 8);
        state.last_used = self.next_tick();
        let mut evicted = None;
        if !self.sessions.contains_key(&session_id) && self.sessions.len() >= max_sessions {
            if let Some(key) = self
                .sessions
                .iter()
                .min_by_key(|(_, value)| value.last_used)
                .map(|(key, _)| key.clone())
            {
                evicted = Some(fingerprint(&key));
                self.sessions.remove(&key);
            }
        }
        self.sessions.insert(session_id, state);
        evicted
    }

    fn next_tick(&mut self) -> u64 {
        let tick = self.tick;
        self.tick = self.tick.saturating_add(1);
        tick
    }

    pub fn insert(
        &mut self,
        contract: &HybridSessionContract,
        state: HybridSessionEntry<T>,
        max_sessions: usize,
    ) -> Option<String> {
        self.insert_session_id(contract.session_id.clone(), state, max_sessions)
    }
}

impl<T: Clone> HybridSessionStore<T> {
    pub fn clone_checked(
        &self,
        contract: &HybridSessionContract,
        ffn_family: &str,
        block_count: usize,
    ) -> Result<HybridSessionEntry<T>, String> {
        let state = self
            .sessions
            .get(&contract.session_id)
            .cloned()
            .ok_or_else(|| "qwen3_6_hybrid_session_missing_fail_closed".to_string())?;
        if state.iteration.saturating_add(1) != contract.iteration {
            return Err(format!(
                "qwen3_6_hybrid_session_iteration_mismatch:{}+1!={}",
                state.iteration, contract.iteration
            ));
        }
        if state.model_binding_sha256 != contract.model_binding_sha256
            || state.ffn_family != ffn_family
            || state.block_count != block_count
        {
            return Err("qwen3_6_hybrid_session_model_binding_mismatch_fail_closed".to_string());
        }
        Ok(state)
    }
}

fn normalized_digest(root: &Value, field: &str) -> String {
    root.get(field)
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase()
}

fn usize_field(root: &Value, field: &str) -> usize {
    root.get(field)
        .and_then(Value::as_u64)
        .map(|value| value as usize)
        .unwrap_or(0)
}

fn require_sha256(label: &str, digest: &str) -> Result<(), String> {
    if digest.len() != 64 || !digest.bytes().all(|value| value.is_ascii_hexdigit()) {
        return Err(format!("qwen3_6_hybrid_session_{label}_sha256_invalid"));
    }
    Ok(())
}

fn fingerprint(value: &str) -> String {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    value.hash(&mut hasher);
    format!("{:016x}", hasher.finish())
}

#[cfg(test)]
mod tests {
    use super::*;
    use lokai_model_qwen36_core::{Qwen3NextFullAttentionCache, Qwen3NextLinearStepCache};

    fn contract_json(mode: &str, iteration: usize, reset: bool) -> String {
        format!(
            r#"{{
                "enabled": true,
                "schema_version": "lokai.qwen3_6_hybrid_session.v1",
                "session_id": "{session}",
                "iteration": {iteration},
                "mode": "{mode}",
                "reset": {reset},
                "model_binding_sha256": "{model}",
                "reusable_prompt_sha256": "{prompt}",
                "reusable_prompt_token_count": 3,
                "generation_suffix_token_ids": [4],
                "start_full_prompt_prefill_requested": false,
                "start_full_prompt_prefill": false,
                "session_prefix_sha256": "{prefix}",
                "session_prefix_token_count": 3
            }}"#,
            session = "1".repeat(64),
            model = "2".repeat(64),
            prompt = "3".repeat(64),
            prefix = "4".repeat(64),
        )
    }

    #[test]
    fn parses_start_and_preserves_fail_closed_append_store() {
        let start = HybridSessionContract::from_json(&contract_json("start", 1, true)).unwrap();
        let mut store = HybridSessionStore::default();
        assert_eq!(
            store.insert(
                &start,
                HybridSessionEntry {
                    model_binding_sha256: start.model_binding_sha256.clone(),
                    reusable_prompt_sha256: start.reusable_prompt_sha256.clone(),
                    ffn_family: "dense".into(),
                    block_count: 64,
                    iteration: 1,
                    reusable_prompt_token_ids: vec![1, 2, 3],
                    state: 7u32,
                    last_used: 0,
                },
                2,
            ),
            None
        );
        let append = HybridSessionContract::from_json(&contract_json("append", 2, false)).unwrap();
        let restored = store.clone_checked(&append, "dense", 64).unwrap();
        assert_eq!(restored.state, 7);
    }

    #[test]
    fn physical_hybrid_state_survives_warm_clone_and_reset() {
        let start = HybridSessionContract::from_json(&contract_json("start", 1, true)).unwrap();
        let append = HybridSessionContract::from_json(&contract_json("append", 2, false)).unwrap();
        reset_physical_session(&start).unwrap();
        let state = Qwen3NextPrefillWaveState {
            row_index: 0,
            prompt_token_ids: vec![1, 2, 3],
            expected_token_any: vec![vec![4, 5]],
            moe_top_k_experts: 0,
            prompt_rows: 1,
            current: vec![0.25, 0.5],
            caches: vec![
                Qwen3NextLayerCache::Linear(Qwen3NextLinearStepCache {
                    conv_tail: vec![1.0, 2.0],
                    state: vec![3.0, 4.0],
                    rows: 1,
                    static_inputs: None,
                }),
                Qwen3NextLayerCache::Full(Qwen3NextFullAttentionCache {
                    k: vec![5.0],
                    v: vec![6.0],
                    rows: 1,
                }),
            ],
            prefill_reports: Vec::new(),
            prefill_elapsed_ms: 7,
        };
        let expected_bytes =
            (5 * std::mem::size_of::<usize>() + 8 * std::mem::size_of::<f32>()) as u64;
        assert_eq!(state.tracked_bytes(), expected_bytes);
        assert_eq!(
            insert_physical_session(
                &start,
                HybridSessionEntry {
                    model_binding_sha256: start.model_binding_sha256.clone(),
                    reusable_prompt_sha256: start.reusable_prompt_sha256.clone(),
                    ffn_family: "dense".into(),
                    block_count: 2,
                    iteration: 1,
                    reusable_prompt_token_ids: vec![1, 2, 3],
                    state,
                    last_used: 0,
                },
                2,
            )
            .unwrap(),
            None
        );
        let restored = clone_physical_session(&append, "dense", 2).unwrap();
        assert_eq!(restored.state.prompt_rows, 1);
        assert_eq!(restored.state.prefill_elapsed_ms, 7);
        assert_eq!(restored.state.tracked_bytes(), expected_bytes);
        assert!(reset_physical_session(&start).unwrap());
        assert!(clone_physical_session(&append, "dense", 2).is_err());
    }

    #[test]
    fn rejects_invalid_transition_contract() {
        let error =
            HybridSessionContract::from_json(&contract_json("append", 1, false)).unwrap_err();
        assert!(error.contains("mode_invalid"));
    }

    #[test]
    fn move_only_session_take_is_iteration_checked_and_exactly_restorable() {
        #[derive(Debug)]
        struct MoveOnlyState(u32);

        let session_id = "a".repeat(64);
        let mut store = HybridSessionStore::default();
        let entry = HybridSessionEntry {
            model_binding_sha256: "b".repeat(64),
            reusable_prompt_sha256: "c".repeat(64),
            ffn_family: "q1_0".into(),
            block_count: 64,
            iteration: 3,
            reusable_prompt_token_ids: Vec::new(),
            state: MoveOnlyState(17),
            last_used: 0,
        };
        assert_eq!(store.insert_session_id(session_id.clone(), entry, 2), None);

        assert!(matches!(
            store.take_next(&session_id, 3),
            Err(HybridSessionStoreError::IterationMismatch {
                stored: 3,
                requested: 3,
            })
        ));
        assert!(store.contains_session_id(&session_id));

        let entry = store.take_next(&session_id, 4).unwrap();
        assert_eq!(entry.state.0, 17);
        assert!(!store.contains_session_id(&session_id));
        assert!(store.restore_exact(session_id.clone(), entry).is_ok());
        assert!(store.contains_session_id(&session_id));
        assert!(store.reset_session_id(&session_id));
    }
}
