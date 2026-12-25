use lokai_model_qwen4_exp_core::CrossLayerExpertPrefetchPrediction;
use serde::Deserialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

const SCHEMA: &str = "lokai.qwen4exp.cross-layer-route-transition-predictor.v1";
const STATUS: &str = "sealed_shadow_predictor_not_admitted";
const PREDICTOR: &str = "trained_cross_layer_exact_transition";
const EVALUATION_SCHEMA: &str = "lokai.qwen4exp.cross-layer-prefetch-loso-evaluation.v1";
const FEATURE_INPUT: &str = "same_position_previous_layer_exact_route";
const FEATURE_TARGET: &str = "next_layer_exact_expert_sources";
const FEATURE_ISSUE_BOUNDARY: &str = "after_prior_layer_router_before_prior_layer_moe_completion";

#[derive(Debug, Deserialize)]
struct PredictorAuthority {
    model_specific: bool,
    source_router_authoritative: bool,
    exact_miss_fallback_required: bool,
    prediction_changes_model_math: bool,
    prediction_issues_source_reads: bool,
    runtime_prefetch_admission: bool,
    sparsity_authority: bool,
}

#[derive(Debug, Deserialize)]
struct PredictorModel {
    source_identity_sha256: String,
    expert_count: usize,
    experts_per_token: usize,
    layer_count: usize,
}

#[derive(Debug, Deserialize)]
struct FeatureBoundary {
    input: String,
    target: String,
    earliest_issue_boundary: String,
}

#[derive(Debug, Deserialize)]
struct PredictorPrefetchPlacement {
    required: String,
    minimum_dedicated_prefetch_bytes: usize,
    evaluation_metrics: String,
}

#[derive(Debug, Deserialize)]
struct TrainingTrace {
    sha256: String,
    record_count: usize,
    dropped_records: u64,
}

#[derive(Debug, Deserialize)]
struct PredictorTraining {
    sequence_count: usize,
    trace_set_sha256: String,
    traces: Vec<TrainingTrace>,
}

#[derive(Debug, Deserialize)]
struct PredictorEvaluation {
    sha256: String,
    schema: String,
    split: Option<String>,
    selected_candidate: Value,
}

#[derive(Debug, Deserialize)]
struct PredictorTransition {
    target_layer: usize,
    prior_experts: Vec<usize>,
    observations: u64,
    predicted_experts: Vec<usize>,
    normalized_training_mass: Vec<f64>,
}

#[derive(Debug, Deserialize)]
struct PredictorArtifact {
    schema: String,
    status: String,
    authority: PredictorAuthority,
    model: PredictorModel,
    feature_boundary: FeatureBoundary,
    prefetch_placement: Option<PredictorPrefetchPlacement>,
    predictor: String,
    candidate_budget: usize,
    minimum_transition_observations: u64,
    training: PredictorTraining,
    evaluation: PredictorEvaluation,
    transitions: Vec<PredictorTransition>,
    transition_keys_sealed: usize,
    predictor_identity_sha256: String,
}

#[derive(Clone, Debug)]
struct PendingLayerPrediction {
    rows: Vec<Vec<usize>>,
}

#[derive(Debug, Default)]
struct PredictorState {
    pending: HashMap<usize, PendingLayerPrediction>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct CrossLayerRoutePredictorStats {
    pub prediction_calls: u64,
    pub prediction_opportunities: u64,
    pub contributing_rows: u64,
    pub predicted_expert_slots: u64,
    pub predicted_union_experts: u64,
    pub observed_rows: u64,
    pub observed_predicted_slots: u64,
    pub observed_exact_hits: u64,
    pub observed_full_route_hits: u64,
}

#[derive(Debug)]
pub(crate) struct CrossLayerRoutePredictor {
    path: PathBuf,
    artifact_sha256: String,
    predictor_identity_sha256: String,
    evaluation_sha256: String,
    trace_set_sha256: String,
    expert_count: usize,
    experts_per_token: usize,
    layer_count: usize,
    minimum_dedicated_prefetch_bytes: Option<usize>,
    transitions: BTreeMap<(usize, Vec<usize>), Vec<usize>>,
    state: Mutex<PredictorState>,
    prediction_calls: AtomicU64,
    prediction_opportunities: AtomicU64,
    contributing_rows: AtomicU64,
    predicted_expert_slots: AtomicU64,
    predicted_union_experts: AtomicU64,
    observed_rows: AtomicU64,
    observed_predicted_slots: AtomicU64,
    observed_exact_hits: AtomicU64,
    observed_full_route_hits: AtomicU64,
}

fn valid_sha256(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|byte| byte.is_ascii_hexdigit())
}

fn file_sha256(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

fn selected_usize(value: &Value, field: &str) -> Option<usize> {
    value
        .get(field)
        .and_then(Value::as_u64)
        .and_then(|value| usize::try_from(value).ok())
}

impl CrossLayerRoutePredictor {
    pub(crate) fn load(
        path: impl AsRef<Path>,
        expected_artifact_sha256: &str,
        expected_source_identity_sha256: &str,
        expert_count: usize,
        experts_per_token: usize,
        layer_count: usize,
    ) -> Result<Self, String> {
        if !valid_sha256(expected_artifact_sha256) || !valid_sha256(expected_source_identity_sha256)
        {
            return Err("qwen4exp_cross_layer_predictor_expected_identity_invalid".into());
        }
        let path = path.as_ref().to_path_buf();
        let bytes = fs::read(&path)
            .map_err(|error| format!("qwen4exp_cross_layer_predictor_read:{error}"))?;
        let artifact_sha256 = file_sha256(&bytes);
        if artifact_sha256 != expected_artifact_sha256.to_ascii_lowercase() {
            return Err("qwen4exp_cross_layer_predictor_artifact_sha256_mismatch".into());
        }
        let artifact: PredictorArtifact = serde_json::from_slice(&bytes)
            .map_err(|error| format!("qwen4exp_cross_layer_predictor_parse:{error}"))?;
        if artifact.schema != SCHEMA || artifact.status != STATUS || artifact.predictor != PREDICTOR
        {
            return Err("qwen4exp_cross_layer_predictor_contract_mismatch".into());
        }
        if !artifact.authority.model_specific
            || !artifact.authority.source_router_authoritative
            || !artifact.authority.exact_miss_fallback_required
            || artifact.authority.prediction_changes_model_math
            || artifact.authority.prediction_issues_source_reads
            || artifact.authority.runtime_prefetch_admission
            || artifact.authority.sparsity_authority
        {
            return Err("qwen4exp_cross_layer_predictor_authority_mismatch".into());
        }
        if artifact.feature_boundary.input != FEATURE_INPUT
            || artifact.feature_boundary.target != FEATURE_TARGET
            || artifact.feature_boundary.earliest_issue_boundary != FEATURE_ISSUE_BOUNDARY
        {
            return Err("qwen4exp_cross_layer_predictor_feature_boundary_mismatch".into());
        }
        if artifact.model.source_identity_sha256
            != expected_source_identity_sha256.to_ascii_lowercase()
            || artifact.model.expert_count != expert_count
            || artifact.model.experts_per_token != experts_per_token
            || artifact.model.layer_count != layer_count
            || artifact.candidate_budget == 0
            || artifact.candidate_budget > expert_count
            || artifact.minimum_transition_observations == 0
        {
            return Err("qwen4exp_cross_layer_predictor_model_mismatch".into());
        }
        if artifact.training.sequence_count < 3
            || artifact.training.sequence_count != artifact.training.traces.len()
            || !valid_sha256(&artifact.training.trace_set_sha256)
            || artifact.training.traces.iter().any(|trace| {
                !valid_sha256(&trace.sha256)
                    || trace.record_count == 0
                    || trace.dropped_records != 0
            })
            || artifact
                .training
                .traces
                .iter()
                .map(|trace| trace.sha256.as_str())
                .collect::<BTreeSet<_>>()
                .len()
                != artifact.training.traces.len()
        {
            return Err("qwen4exp_cross_layer_predictor_training_evidence_invalid".into());
        }
        let (evaluation_metrics, minimum_dedicated_prefetch_bytes) =
            match artifact.prefetch_placement.as_ref() {
                None => ("residency_aware_shadow", None),
                Some(placement)
                    if placement.required == "general_weight_cache"
                        && placement.minimum_dedicated_prefetch_bytes == 0
                        && placement.evaluation_metrics == "residency_aware_shadow" =>
                {
                    ("residency_aware_shadow", None)
                }
                Some(placement)
                    if placement.required == "dedicated_packed"
                        && placement.minimum_dedicated_prefetch_bytes > 0
                        && placement.evaluation_metrics == "dedicated_prefetch_shadow" =>
                {
                    (
                        "dedicated_prefetch_shadow",
                        Some(placement.minimum_dedicated_prefetch_bytes),
                    )
                }
                Some(_) => {
                    return Err("qwen4exp_cross_layer_predictor_prefetch_placement_invalid".into())
                }
            };
        let efficiency_pointer = format!("/{evaluation_metrics}/net_avoided_per_prefetch_load");
        let placement_evidence_valid = if let Some(minimum_bytes) = minimum_dedicated_prefetch_bytes
        {
            artifact
                .evaluation
                .selected_candidate
                .pointer("/dedicated_prefetch_shadow/authoritative_cache_evictions_from_prefetch")
                .and_then(Value::as_u64)
                == Some(0)
                && artifact
                    .evaluation
                    .selected_candidate
                    .pointer("/dedicated_prefetch_shadow/dedicated_cache_capacity_bytes")
                    .and_then(Value::as_u64)
                    .and_then(|value| usize::try_from(value).ok())
                    .is_some_and(|value| value >= minimum_bytes)
        } else {
            artifact
                .evaluation
                .selected_candidate
                .pointer("/residency_aware_shadow/harmful_eviction_misses")
                .and_then(Value::as_u64)
                == Some(0)
        };
        if artifact.evaluation.schema != EVALUATION_SCHEMA
            || artifact.evaluation.split.as_deref() != Some("leave_one_sequence_out")
            || !valid_sha256(&artifact.evaluation.sha256)
            || !valid_sha256(&artifact.predictor_identity_sha256)
            || artifact
                .evaluation
                .selected_candidate
                .get("predictor")
                .and_then(Value::as_str)
                != Some(PREDICTOR)
            || selected_usize(&artifact.evaluation.selected_candidate, "candidate_budget")
                != Some(artifact.candidate_budget)
            || selected_usize(
                &artifact.evaluation.selected_candidate,
                "minimum_transition_observations",
            ) != usize::try_from(artifact.minimum_transition_observations).ok()
            || artifact
                .evaluation
                .selected_candidate
                .get("precision")
                .and_then(Value::as_f64)
                .map_or(true, |value| !value.is_finite() || value < 0.95)
            || artifact
                .evaluation
                .selected_candidate
                .pointer(&efficiency_pointer)
                .and_then(Value::as_f64)
                .map_or(true, |value| !value.is_finite() || value < 0.95)
            || !placement_evidence_valid
        {
            return Err("qwen4exp_cross_layer_predictor_evaluation_invalid".into());
        }

        let mut transitions = BTreeMap::new();
        for transition in artifact.transitions {
            let mut prior_experts = transition.prior_experts;
            prior_experts.sort_unstable();
            let mut predicted_experts = transition.predicted_experts;
            let prior_unique = prior_experts.iter().copied().collect::<BTreeSet<_>>();
            let predicted_unique = predicted_experts.iter().copied().collect::<BTreeSet<_>>();
            if transition.target_layer == 0
                || transition.target_layer >= layer_count
                || prior_experts.len() != experts_per_token
                || prior_unique.len() != prior_experts.len()
                || prior_experts.iter().any(|expert| *expert >= expert_count)
                || predicted_experts.is_empty()
                || predicted_experts.len() > artifact.candidate_budget
                || predicted_unique.len() != predicted_experts.len()
                || predicted_experts
                    .iter()
                    .any(|expert| *expert >= expert_count)
                || transition.observations < artifact.minimum_transition_observations
                || transition.normalized_training_mass.len() != predicted_experts.len()
                || transition
                    .normalized_training_mass
                    .iter()
                    .any(|mass| !mass.is_finite() || *mass < 0.0)
            {
                return Err("qwen4exp_cross_layer_predictor_transition_invalid".into());
            }
            predicted_experts.shrink_to_fit();
            if transitions
                .insert((transition.target_layer, prior_experts), predicted_experts)
                .is_some()
            {
                return Err("qwen4exp_cross_layer_predictor_transition_duplicate".into());
            }
        }
        if transitions.is_empty() || transitions.len() != artifact.transition_keys_sealed {
            return Err("qwen4exp_cross_layer_predictor_transition_count_mismatch".into());
        }

        Ok(Self {
            path,
            artifact_sha256,
            predictor_identity_sha256: artifact.predictor_identity_sha256,
            evaluation_sha256: artifact.evaluation.sha256,
            trace_set_sha256: artifact.training.trace_set_sha256,
            expert_count,
            experts_per_token,
            layer_count,
            minimum_dedicated_prefetch_bytes,
            transitions,
            state: Mutex::new(PredictorState::default()),
            prediction_calls: AtomicU64::new(0),
            prediction_opportunities: AtomicU64::new(0),
            contributing_rows: AtomicU64::new(0),
            predicted_expert_slots: AtomicU64::new(0),
            predicted_union_experts: AtomicU64::new(0),
            observed_rows: AtomicU64::new(0),
            observed_predicted_slots: AtomicU64::new(0),
            observed_exact_hits: AtomicU64::new(0),
            observed_full_route_hits: AtomicU64::new(0),
        })
    }

    pub(crate) fn minimum_dedicated_prefetch_bytes(&self) -> Option<usize> {
        self.minimum_dedicated_prefetch_bytes
    }

    pub(crate) fn observe_and_predict(
        &self,
        current_layer_index: usize,
        token_count: usize,
        experts_per_token: usize,
        expert_indices: &[usize],
    ) -> Result<Option<CrossLayerExpertPrefetchPrediction>, String> {
        if current_layer_index >= self.layer_count
            || experts_per_token != self.experts_per_token
            || expert_indices.len()
                != token_count
                    .checked_mul(experts_per_token)
                    .ok_or_else(|| "qwen4exp_cross_layer_route_size_overflow".to_string())?
            || expert_indices
                .iter()
                .any(|expert| *expert >= self.expert_count)
        {
            return Err("qwen4exp_cross_layer_route_shape_mismatch".into());
        }
        self.prediction_calls.fetch_add(1, Ordering::Relaxed);
        let mut state = self
            .state
            .lock()
            .map_err(|_| "qwen4exp_cross_layer_predictor_state_poisoned".to_string())?;
        if current_layer_index == 0 {
            state.pending.clear();
        }
        if let Some(pending) = state.pending.remove(&current_layer_index) {
            if pending.rows.len() != token_count {
                return Err("qwen4exp_cross_layer_pending_row_count_mismatch".into());
            }
            for (predicted, exact) in pending
                .rows
                .iter()
                .zip(expert_indices.chunks_exact(experts_per_token))
            {
                if predicted.is_empty() {
                    continue;
                }
                self.observed_rows.fetch_add(1, Ordering::Relaxed);
                self.observed_predicted_slots
                    .fetch_add(predicted.len() as u64, Ordering::Relaxed);
                let hits = exact
                    .iter()
                    .filter(|expert| predicted.contains(expert))
                    .count();
                self.observed_exact_hits
                    .fetch_add(hits as u64, Ordering::Relaxed);
                if exact.iter().all(|expert| predicted.contains(expert)) {
                    self.observed_full_route_hits
                        .fetch_add(1, Ordering::Relaxed);
                }
            }
        }

        let target_layer_index = current_layer_index.saturating_add(1);
        if target_layer_index >= self.layer_count {
            return Ok(None);
        }
        let mut rows = Vec::with_capacity(token_count);
        let mut union = BTreeSet::new();
        let mut contributing_rows = 0usize;
        let mut predicted_expert_slots = 0usize;
        for exact in expert_indices.chunks_exact(experts_per_token) {
            let mut signature = exact.to_vec();
            signature.sort_unstable();
            let predicted = self
                .transitions
                .get(&(target_layer_index, signature))
                .cloned()
                .unwrap_or_default();
            if !predicted.is_empty() {
                contributing_rows = contributing_rows.saturating_add(1);
                predicted_expert_slots = predicted_expert_slots.saturating_add(predicted.len());
                union.extend(predicted.iter().copied());
            }
            rows.push(predicted);
        }
        if union.is_empty() {
            return Ok(None);
        }
        let predicted_experts = union.into_iter().collect::<Vec<_>>();
        state
            .pending
            .insert(target_layer_index, PendingLayerPrediction { rows });
        self.prediction_opportunities
            .fetch_add(1, Ordering::Relaxed);
        self.contributing_rows
            .fetch_add(contributing_rows as u64, Ordering::Relaxed);
        self.predicted_expert_slots
            .fetch_add(predicted_expert_slots as u64, Ordering::Relaxed);
        self.predicted_union_experts
            .fetch_add(predicted_experts.len() as u64, Ordering::Relaxed);
        Ok(Some(CrossLayerExpertPrefetchPrediction {
            target_layer_index,
            predicted_experts,
            contributing_rows,
            predicted_expert_slots,
        }))
    }

    pub(crate) fn stats(&self) -> CrossLayerRoutePredictorStats {
        CrossLayerRoutePredictorStats {
            prediction_calls: self.prediction_calls.load(Ordering::Relaxed),
            prediction_opportunities: self.prediction_opportunities.load(Ordering::Relaxed),
            contributing_rows: self.contributing_rows.load(Ordering::Relaxed),
            predicted_expert_slots: self.predicted_expert_slots.load(Ordering::Relaxed),
            predicted_union_experts: self.predicted_union_experts.load(Ordering::Relaxed),
            observed_rows: self.observed_rows.load(Ordering::Relaxed),
            observed_predicted_slots: self.observed_predicted_slots.load(Ordering::Relaxed),
            observed_exact_hits: self.observed_exact_hits.load(Ordering::Relaxed),
            observed_full_route_hits: self.observed_full_route_hits.load(Ordering::Relaxed),
        }
    }

    pub(crate) fn artifact_sha256(&self) -> &str {
        &self.artifact_sha256
    }

    pub(crate) fn predictor_identity_sha256(&self) -> &str {
        &self.predictor_identity_sha256
    }

    pub(crate) fn evaluation_sha256(&self) -> &str {
        &self.evaluation_sha256
    }

    pub(crate) fn trace_set_sha256(&self) -> &str {
        &self.trace_set_sha256
    }

    pub(crate) fn path(&self) -> &Path {
        &self.path
    }
}
