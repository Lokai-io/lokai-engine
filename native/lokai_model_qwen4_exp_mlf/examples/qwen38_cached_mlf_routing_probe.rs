#![recursion_limit = "256"]

#[cfg(target_os = "linux")]
use lokai_model_qwen4_exp_core::executor::{
    Qwen4ExpChunkOutput, Qwen4ExpExecutor, Qwen4ExpRoutingTraceRecord, Qwen4ExpRuntimeSource,
    Qwen4ExpSequenceState, Qwen4ExpTopology,
};
#[cfg(target_os = "linux")]
use lokai_model_qwen4_exp_core::PackedLinearProvider;
#[cfg(target_os = "linux")]
use lokai_model_qwen4_exp_mlf::{
    row_exact_prefill_provider::{Qwen4ExpRowExactPrefillConfig, Qwen4ExpRowExactPrefillProvider},
    Qwen4ExpMlfSource,
};
#[cfg(target_os = "linux")]
use serde::Deserialize;
#[cfg(target_os = "linux")]
use serde_json::{json, Value};
#[cfg(target_os = "linux")]
use sha2::{Digest, Sha256};
#[cfg(target_os = "linux")]
use std::collections::{BTreeMap, BTreeSet, VecDeque};
#[cfg(target_os = "linux")]
use std::env;
#[cfg(target_os = "linux")]
use std::error::Error;
#[cfg(target_os = "linux")]
use std::fs;
#[cfg(target_os = "linux")]
use std::path::{Path, PathBuf};
#[cfg(target_os = "linux")]
use std::sync::Arc;
#[cfg(target_os = "linux")]
use std::time::Instant;

#[cfg(target_os = "linux")]
#[derive(Default)]
struct PredictionMetrics {
    opportunities: u64,
    predicted_experts: u64,
    exact_experts: u64,
    hits: u64,
    full_route_hits: u64,
}

#[cfg(target_os = "linux")]
#[derive(Deserialize)]
struct PredictorAuthority {
    model_specific: bool,
    source_router_authoritative: bool,
    exact_miss_fallback_required: bool,
    prediction_changes_model_math: bool,
    prediction_issues_source_reads: bool,
    runtime_prefetch_admission: bool,
}

#[cfg(target_os = "linux")]
#[derive(Deserialize)]
struct PredictorModel {
    source_identity_sha256: String,
    expert_count: usize,
    experts_per_token: usize,
    layer_count: usize,
}

#[cfg(target_os = "linux")]
#[derive(Deserialize)]
struct PredictorTransition {
    layer: usize,
    prior_experts: Vec<usize>,
    observations: u64,
    predicted_experts: Vec<usize>,
    normalized_training_mass: Vec<f64>,
}

#[cfg(target_os = "linux")]
#[derive(Deserialize)]
struct PredictorArtifact {
    schema: String,
    status: String,
    authority: PredictorAuthority,
    model: PredictorModel,
    predictor: String,
    candidate_budget: usize,
    minimum_transition_observations: u64,
    transitions: Vec<PredictorTransition>,
    predictor_identity_sha256: String,
}

#[cfg(target_os = "linux")]
struct LiveRoutePredictor {
    path: PathBuf,
    artifact_sha256: String,
    predictor_identity_sha256: String,
    candidate_budget: usize,
    minimum_transition_observations: u64,
    transitions: BTreeMap<(usize, Vec<usize>), Vec<usize>>,
}

#[cfg(target_os = "linux")]
struct RoutingTraceSidecarCapture {
    payload: Vec<u8>,
    record_count: u64,
    dropped_records: u64,
    maximum_records: u64,
    expert_count: usize,
    experts_per_token: usize,
    layer_count: usize,
}

#[cfg(target_os = "linux")]
impl RoutingTraceSidecarCapture {
    const MAGIC: &'static [u8; 8] = b"LKQ4RT01";
    const HEADER_BYTES: u32 = 96;

    fn new(topology: &Qwen4ExpTopology, maximum_records: u64) -> Result<Self, Box<dyn Error>> {
        if maximum_records == 0 {
            return Err("qwen4exp_routing_trace_max_records_must_be_positive".into());
        }
        if topology.experts_per_token == 0 || topology.experts_per_token > u16::MAX as usize {
            return Err("qwen4exp_routing_trace_experts_per_token_invalid".into());
        }
        Ok(Self {
            payload: Vec::new(),
            record_count: 0,
            dropped_records: 0,
            maximum_records,
            expert_count: topology.expert_count,
            experts_per_token: topology.experts_per_token,
            layer_count: topology.layer_kinds.len(),
        })
    }

    fn record_bytes(&self) -> Result<u32, Box<dyn Error>> {
        let bytes = 16usize
            .checked_add(
                self.experts_per_token
                    .checked_mul(6)
                    .ok_or("qwen4exp_routing_trace_record_size_overflow")?,
            )
            .ok_or("qwen4exp_routing_trace_record_size_overflow")?;
        Ok(u32::try_from(bytes)?)
    }

    fn observe(
        &mut self,
        step_index: usize,
        fed_token_id: u32,
        routes: &[Qwen4ExpRoutingTraceRecord],
    ) -> Result<(), Box<dyn Error>> {
        for route in routes {
            self.observe_record(step_index, fed_token_id, route)?;
        }
        Ok(())
    }

    fn observe_chunk(
        &mut self,
        first_step_index: usize,
        fed_token_ids: &[u32],
        routes: &[Qwen4ExpRoutingTraceRecord],
    ) -> Result<(), Box<dyn Error>> {
        for route in routes {
            let fed_token_id = fed_token_ids
                .get(route.token_offset)
                .copied()
                .ok_or("qwen4exp_routing_trace_chunk_token_offset_oob")?;
            let step_index = first_step_index
                .checked_add(route.token_offset)
                .ok_or("qwen4exp_routing_trace_chunk_step_overflow")?;
            self.observe_record(step_index, fed_token_id, route)?;
        }
        Ok(())
    }

    fn observe_record(
        &mut self,
        step_index: usize,
        fed_token_id: u32,
        route: &Qwen4ExpRoutingTraceRecord,
    ) -> Result<(), Box<dyn Error>> {
        if self.record_count >= self.maximum_records {
            self.dropped_records = self.dropped_records.saturating_add(1);
            return Ok(());
        }
        if route.expert_indices.len() != self.experts_per_token
            || route.scores.len() != self.experts_per_token
        {
            return Err("qwen4exp_routing_trace_route_width_mismatch".into());
        }
        self.payload
            .extend_from_slice(&u32::try_from(step_index)?.to_le_bytes());
        self.payload.extend_from_slice(&fed_token_id.to_le_bytes());
        self.payload
            .extend_from_slice(&u16::try_from(route.token_offset)?.to_le_bytes());
        self.payload
            .extend_from_slice(&u16::try_from(route.layer_index)?.to_le_bytes());
        self.payload
            .extend_from_slice(&u16::try_from(self.experts_per_token)?.to_le_bytes());
        self.payload.extend_from_slice(&0u16.to_le_bytes());
        for expert in &route.expert_indices {
            self.payload
                .extend_from_slice(&u16::try_from(*expert)?.to_le_bytes());
        }
        for score in &route.scores {
            self.payload.extend_from_slice(&score.to_le_bytes());
        }
        self.record_count = self.record_count.saturating_add(1);
        Ok(())
    }

    fn seal(self, path: &Path, source_identity_sha256: &str) -> Result<Value, Box<dyn Error>> {
        let source_identity = decode_sha256(source_identity_sha256)?;
        let record_bytes = self.record_bytes()?;
        let payload_bytes = u64::try_from(self.payload.len())?;
        let expected_payload_bytes = self
            .record_count
            .checked_mul(u64::from(record_bytes))
            .ok_or("qwen4exp_routing_trace_payload_size_overflow")?;
        if payload_bytes != expected_payload_bytes {
            return Err("qwen4exp_routing_trace_payload_size_mismatch".into());
        }

        let mut sidecar = Vec::with_capacity(Self::HEADER_BYTES as usize + self.payload.len());
        sidecar.extend_from_slice(Self::MAGIC);
        sidecar.extend_from_slice(&1u32.to_le_bytes());
        sidecar.extend_from_slice(&Self::HEADER_BYTES.to_le_bytes());
        sidecar.extend_from_slice(&record_bytes.to_le_bytes());
        sidecar.extend_from_slice(&0u32.to_le_bytes());
        sidecar.extend_from_slice(&u32::try_from(self.expert_count)?.to_le_bytes());
        sidecar.extend_from_slice(&u32::try_from(self.experts_per_token)?.to_le_bytes());
        sidecar.extend_from_slice(&u32::try_from(self.layer_count)?.to_le_bytes());
        sidecar.extend_from_slice(&0u32.to_le_bytes());
        sidecar.extend_from_slice(&self.record_count.to_le_bytes());
        sidecar.extend_from_slice(&self.dropped_records.to_le_bytes());
        sidecar.extend_from_slice(&source_identity);
        sidecar.extend_from_slice(&payload_bytes.to_le_bytes());
        if sidecar.len() != Self::HEADER_BYTES as usize {
            return Err("qwen4exp_routing_trace_header_size_mismatch".into());
        }
        sidecar.extend_from_slice(&self.payload);

        if let Some(parent) = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
        {
            fs::create_dir_all(parent)?;
        }
        fs::write(path, &sidecar)?;
        let sha256 = Sha256::digest(&sidecar)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>();
        Ok(json!({
            "schema": "lokai.qwen4exp.routing-trace-sidecar.v1",
            "captured": true,
            "scope": "primary_execution_only",
            "authority": "exact_source_router_observation_only",
            "prediction_changes_model_math": false,
            "write_outside_measured_execution": true,
            "path": path,
            "magic": "LKQ4RT01",
            "version": 1,
            "header_bytes": Self::HEADER_BYTES,
            "record_bytes": record_bytes,
            "record_count": self.record_count,
            "dropped_records": self.dropped_records,
            "maximum_records": self.maximum_records,
            "payload_bytes": payload_bytes,
            "byte_count": sidecar.len(),
            "sha256": sha256,
            "source_identity_sha256": source_identity_sha256,
        }))
    }
}

#[cfg(target_os = "linux")]
fn decode_sha256(value: &str) -> Result<[u8; 32], Box<dyn Error>> {
    if value.len() != 64 {
        return Err("qwen4exp_routing_trace_source_identity_length_invalid".into());
    }
    let mut decoded = [0u8; 32];
    for (index, output) in decoded.iter_mut().enumerate() {
        let start = index * 2;
        *output = u8::from_str_radix(&value[start..start + 2], 16)?;
    }
    Ok(decoded)
}

#[cfg(target_os = "linux")]
fn load_live_route_predictor(
    path: PathBuf,
    source_identity_sha256: &str,
    topology: &Qwen4ExpTopology,
) -> Result<LiveRoutePredictor, Box<dyn Error>> {
    let bytes = fs::read(&path)?;
    let artifact_sha256 = Sha256::digest(&bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();
    let artifact: PredictorArtifact = serde_json::from_slice(&bytes)?;
    if artifact.schema != "lokai.qwen4exp.route-transition-predictor.v1"
        || artifact.status != "sealed_shadow_predictor_not_admitted"
        || artifact.predictor != "trained_route_transition"
    {
        return Err("qwen4exp_live_predictor_contract_mismatch".into());
    }
    if !artifact.authority.model_specific
        || !artifact.authority.source_router_authoritative
        || !artifact.authority.exact_miss_fallback_required
        || artifact.authority.prediction_changes_model_math
        || artifact.authority.prediction_issues_source_reads
        || artifact.authority.runtime_prefetch_admission
    {
        return Err("qwen4exp_live_predictor_authority_mismatch".into());
    }
    if artifact.model.source_identity_sha256 != source_identity_sha256
        || artifact.model.expert_count != topology.expert_count
        || artifact.model.experts_per_token != topology.experts_per_token
        || artifact.model.layer_count != topology.layer_kinds.len()
        || artifact.candidate_budget == 0
        || artifact.candidate_budget > topology.expert_count
        || artifact.minimum_transition_observations == 0
    {
        return Err("qwen4exp_live_predictor_model_mismatch".into());
    }
    let mut transitions = BTreeMap::new();
    for transition in artifact.transitions {
        let mut prior_experts = transition.prior_experts;
        prior_experts.sort_unstable();
        prior_experts.dedup();
        let mut predicted_experts = transition.predicted_experts;
        let unique_predictions = predicted_experts.iter().copied().collect::<BTreeSet<_>>();
        if transition.layer >= topology.layer_kinds.len()
            || prior_experts.len() != topology.experts_per_token
            || predicted_experts.is_empty()
            || predicted_experts.len() > artifact.candidate_budget
            || unique_predictions.len() != predicted_experts.len()
            || prior_experts
                .iter()
                .any(|expert| *expert >= topology.expert_count)
            || predicted_experts
                .iter()
                .any(|expert| *expert >= topology.expert_count)
            || transition.observations < artifact.minimum_transition_observations
            || transition.normalized_training_mass.len() != predicted_experts.len()
            || transition
                .normalized_training_mass
                .iter()
                .any(|mass| !mass.is_finite() || *mass < 0.0)
        {
            return Err("qwen4exp_live_predictor_transition_invalid".into());
        }
        if transitions
            .insert((transition.layer, prior_experts), {
                predicted_experts.shrink_to_fit();
                predicted_experts
            })
            .is_some()
        {
            return Err("qwen4exp_live_predictor_transition_duplicate".into());
        }
    }
    if transitions.is_empty() {
        return Err("qwen4exp_live_predictor_empty".into());
    }
    Ok(LiveRoutePredictor {
        path,
        artifact_sha256,
        predictor_identity_sha256: artifact.predictor_identity_sha256,
        candidate_budget: artifact.candidate_budget,
        minimum_transition_observations: artifact.minimum_transition_observations,
        transitions,
    })
}

#[cfg(target_os = "linux")]
fn selected_top_token(
    output: &Qwen4ExpChunkOutput,
    vocab_size: usize,
    stage: &'static str,
) -> Result<u32, Box<dyn Error>> {
    if let Some(topk) = output.terminal_topk.as_ref() {
        return topk
            .token_ids
            .chunks_exact(topk.top_k)
            .last()
            .and_then(|row| row.first())
            .copied()
            .ok_or_else(|| format!("missing {stage} terminal top-k").into());
    }
    let logits = output
        .logits
        .chunks_exact(vocab_size)
        .last()
        .ok_or_else(|| format!("missing {stage} logits"))?;
    let token_id = logits
        .iter()
        .enumerate()
        .max_by(|left, right| left.1.total_cmp(right.1).then_with(|| right.0.cmp(&left.0)))
        .map(|(position, _)| position)
        .ok_or_else(|| format!("empty {stage} logits"))?;
    Ok(u32::try_from(token_id).map_err(|_| format!("{stage} token id exceeds u32"))?)
}

#[cfg(target_os = "linux")]
fn step_fingerprint(
    output: &Qwen4ExpChunkOutput,
    routes: &[Qwen4ExpRoutingTraceRecord],
    vocab_size: usize,
) -> Result<String, Box<dyn Error>> {
    let token = selected_top_token(output, vocab_size, "fingerprint")?;
    let logit = if let Some(topk) = &output.terminal_topk {
        *topk
            .logit_values
            .chunks_exact(topk.top_k)
            .last()
            .and_then(|row| row.first())
            .ok_or("missing fingerprint logit")?
    } else {
        *output
            .logits
            .chunks_exact(vocab_size)
            .last()
            .and_then(|row| row.get(token as usize))
            .ok_or("missing fingerprint logit")?
    };
    let mut hasher = Sha256::new();
    hasher.update(b"lokai.qwen4exp.step-fingerprint.v1\0");
    hasher.update((output.tokens_seen as u64).to_le_bytes());
    hasher.update((output.hidden_states.len() as u64).to_le_bytes());
    for value in &output.hidden_states {
        hasher.update(value.to_bits().to_le_bytes());
    }
    hasher.update(token.to_le_bytes());
    hasher.update(logit.to_bits().to_le_bytes());
    for route in routes {
        hasher.update((route.layer_index as u64).to_le_bytes());
        hasher.update((route.expert_indices.len() as u64).to_le_bytes());
        for expert in &route.expert_indices {
            hasher.update((*expert as u64).to_le_bytes());
        }
        for score in &route.scores {
            hasher.update(score.to_bits().to_le_bytes());
        }
    }
    Ok(format!("{:x}", hasher.finalize()))
}

#[cfg(target_os = "linux")]
impl PredictionMetrics {
    fn observe(&mut self, predicted: Option<&BTreeSet<usize>>, exact: &BTreeSet<usize>) {
        let Some(predicted) = predicted else {
            return;
        };
        self.opportunities = self.opportunities.saturating_add(1);
        self.predicted_experts = self
            .predicted_experts
            .saturating_add(predicted.len() as u64);
        self.exact_experts = self.exact_experts.saturating_add(exact.len() as u64);
        let hits = predicted.intersection(exact).count() as u64;
        self.hits = self.hits.saturating_add(hits);
        if hits == exact.len() as u64 {
            self.full_route_hits = self.full_route_hits.saturating_add(1);
        }
    }

    fn receipt(&self, predictor: &str, maximum_candidates: usize) -> Value {
        json!({
            "predictor": predictor,
            "maximum_candidates": maximum_candidates,
            "prediction_opportunities": self.opportunities,
            "predicted_experts": self.predicted_experts,
            "exact_experts": self.exact_experts,
            "hits": self.hits,
            "precision": if self.predicted_experts == 0 {
                0.0
            } else {
                self.hits as f64 / self.predicted_experts as f64
            },
            "recall": if self.exact_experts == 0 {
                0.0
            } else {
                self.hits as f64 / self.exact_experts as f64
            },
            "full_route_hits": self.full_route_hits,
            "full_route_recall": if self.opportunities == 0 {
                0.0
            } else {
                self.full_route_hits as f64 / self.opportunities as f64
            },
        })
    }
}

#[cfg(target_os = "linux")]
fn top_frequency_candidates(
    frequencies: Option<&BTreeMap<usize, u64>>,
    budget: usize,
) -> Option<BTreeSet<usize>> {
    let mut rows = frequencies?
        .iter()
        .map(|(expert, count)| (*expert, *count))
        .collect::<Vec<_>>();
    if rows.is_empty() {
        return None;
    }
    rows.sort_by(|left, right| right.1.cmp(&left.1).then_with(|| left.0.cmp(&right.0)));
    Some(
        rows.into_iter()
            .take(budget)
            .map(|(expert, _)| expert)
            .collect(),
    )
}

#[cfg(target_os = "linux")]
fn main() -> Result<(), Box<dyn Error>> {
    let mut args = env::args_os().skip(1);
    let pack_root =
        PathBuf::from(args.next().ok_or(
            "usage: qwen38_cached_mlf_routing_probe PACK_ROOT AUTHORING_RECEIPT TOKEN_IDS",
        )?);
    let receipt = PathBuf::from(args.next().ok_or("missing authoring receipt")?);
    let token_ids = args
        .next()
        .ok_or("missing comma-delimited token IDs")?
        .to_string_lossy()
        .split(',')
        .map(|value| value.trim().parse::<u32>())
        .collect::<Result<Vec<_>, _>>()?;
    if token_ids.is_empty() || args.next().is_some() {
        return Err("provide one non-empty token-ID sequence".into());
    }
    let generation_steps = env::var("LOKAI_QWEN4EXP_PROBE_GENERATE_STEPS")
        .ok()
        .map(|value| {
            value
                .parse::<usize>()
                .map_err(|error| format!("invalid_qwen4exp_probe_generate_steps:{value}:{error}"))
        })
        .transpose()?
        .unwrap_or(0);
    // The caller declares this diagnostic's work budget. EOS still ends the
    // sequence early; do not silently restrict useful-answer tests to 256 tokens.
    let warm_replay_enabled = match env::var("LOKAI_QWEN4EXP_PROBE_WARM_REPLAY") {
        Ok(value) if matches!(value.trim(), "1" | "true" | "on") => true,
        Ok(value) if matches!(value.trim(), "0" | "false" | "off" | "") => false,
        Ok(value) => return Err(format!("invalid_qwen4exp_probe_warm_replay:{value}").into()),
        Err(env::VarError::NotPresent) => false,
        Err(error) => return Err(format!("invalid_qwen4exp_probe_warm_replay_env:{error}").into()),
    };
    let compact_output_topk = match env::var("LOKAI_QWEN4EXP_CUDA_OUTPUT_TOPK") {
        Ok(value) if matches!(value.trim(), "1" | "true" | "on") => true,
        Ok(value) if matches!(value.trim(), "0" | "false" | "off" | "") => false,
        Ok(value) => return Err(format!("invalid_qwen4exp_cuda_output_topk:{value}").into()),
        Err(env::VarError::NotPresent) => false,
        Err(error) => return Err(format!("invalid_qwen4exp_cuda_output_topk_env:{error}").into()),
    };
    let prompt_chunk_enabled = match env::var("LOKAI_QWEN4EXP_CACHED_PROMPT_CHUNK") {
        Ok(value) if matches!(value.trim(), "1" | "true" | "on") => true,
        Ok(value) if matches!(value.trim(), "0" | "false" | "off" | "") => false,
        Ok(value) => return Err(format!("invalid_qwen4exp_cached_prompt_chunk:{value}").into()),
        Err(env::VarError::NotPresent) => false,
        Err(error) => {
            return Err(format!("invalid_qwen4exp_cached_prompt_chunk_env:{error}").into())
        }
    };
    let qualified_prefill_enabled = match env::var("LOKAI_QWEN4EXP_DIRECT_QUALIFIED_PREFILL") {
        Ok(value) if matches!(value.trim(), "1" | "true" | "on") => true,
        Ok(value) if matches!(value.trim(), "0" | "false" | "off" | "") => false,
        Ok(value) => {
            return Err(format!("invalid_qwen4exp_direct_qualified_prefill:{value}").into())
        }
        Err(env::VarError::NotPresent) => false,
        Err(error) => {
            return Err(format!("invalid_qwen4exp_direct_qualified_prefill_env:{error}").into())
        }
    };
    if qualified_prefill_enabled && !prompt_chunk_enabled {
        return Err("qwen4exp_direct_qualified_prefill_requires_prompt_chunk".into());
    }
    let async_expert_prefetch = match env::var("LOKAI_QWEN4EXP_ASYNC_EXPERT_PREFETCH_CANARY") {
        Ok(value) if matches!(value.trim(), "1" | "true" | "on") => true,
        Ok(value) if matches!(value.trim(), "0" | "false" | "off" | "") => false,
        Ok(value) => {
            return Err(format!("invalid_qwen4exp_async_expert_prefetch_canary:{value}").into())
        }
        Err(env::VarError::NotPresent) => false,
        Err(error) => {
            return Err(format!("invalid_qwen4exp_async_expert_prefetch_canary_env:{error}").into())
        }
    };
    let routing_trace_sidecar_path = env::var_os("LOKAI_QWEN4EXP_ROUTING_TRACE_SIDECAR")
        .filter(|value| !value.is_empty())
        .map(PathBuf::from);
    let routing_trace_max_records = env::var("LOKAI_QWEN4EXP_ROUTING_TRACE_MAX_RECORDS")
        .ok()
        .map(|value| {
            value.parse::<u64>().map_err(|error| {
                format!("invalid_qwen4exp_routing_trace_max_records:{value}:{error}")
            })
        })
        .transpose()?
        .unwrap_or(1_000_000);
    let admission_only = match env::var("LOKAI_QWEN4EXP_ADMISSION_ONLY") {
        Ok(value) if matches!(value.trim(), "1" | "true" | "on") => true,
        Ok(value) if matches!(value.trim(), "0" | "false" | "off" | "") => false,
        Ok(value) => return Err(format!("invalid_qwen4exp_admission_only:{value}").into()),
        Err(env::VarError::NotPresent) => false,
        Err(error) => return Err(format!("invalid_qwen4exp_admission_only_env:{error}").into()),
    };

    let source = Qwen4ExpMlfSource::open(&pack_root, &receipt)?;
    if admission_only {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "schema": "lokai.qwen4exp.mlf-admission-probe.v1",
                "status": "complete",
                "source_admission": source.admission_receipt(),
                "source_telemetry": source.telemetry(),
            }))?
        );
        return Ok(());
    }
    let topology = Qwen4ExpTopology::qwen38_flash_next();
    let source_admission = source.admission_receipt();
    let source_identity_sha256 = source_admission.source_identity_sha256.clone();
    let live_route_predictor = env::var_os("LOKAI_QWEN4EXP_ROUTE_PREDICTOR")
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
        .map(|path| load_live_route_predictor(path, &source_identity_sha256, &topology))
        .transpose()?;
    let mut routing_trace_sidecar = routing_trace_sidecar_path
        .as_ref()
        .map(|_| RoutingTraceSidecarCapture::new(&topology, routing_trace_max_records))
        .transpose()?;
    let bridge = Arc::new(
        lokai_model_qwen4_exp_mlf::cuda_packed_linear_bridge::Qwen4ExpCudaPackedHostBridge::bind_for_source(
            &std::env::var("LOKAI_ENGINE_CUDA_NVRTC_ARCH")
                .unwrap_or_else(|_| "compute_86".to_string()),
            &source_identity_sha256,
        )?,
    );
    let provider: Arc<dyn PackedLinearProvider> = if prompt_chunk_enabled {
        Arc::new(Qwen4ExpRowExactPrefillProvider::new(
            bridge.clone(),
            Qwen4ExpRowExactPrefillConfig {
                aggregate_lease_enabled: qualified_prefill_enabled,
                batched_linear_body_enabled: qualified_prefill_enabled,
                batched_projection_enabled: qualified_prefill_enabled,
                wide_packed_projection_enabled: qualified_prefill_enabled,
                wide_bf16_projection_enabled: qualified_prefill_enabled,
                wide_bf16_gated_residual_enabled: qualified_prefill_enabled,
                device_resident_linear_rows_enabled: qualified_prefill_enabled,
                device_resident_linear_pb1_rows_enabled: false,
                device_resident_linear_parallel_state_rows_enabled: qualified_prefill_enabled,
                device_resident_linear_tiled_rows_enabled: false,
                prompt_k_rows_projection_enabled: qualified_prefill_enabled,
                prompt_batch_lease_rows_enabled: qualified_prefill_enabled,
                batched_router_enabled: qualified_prefill_enabled,
                batched_moe_enabled: qualified_prefill_enabled,
                batched_moe_max_rows: usize::MAX,
            },
        ))
    } else {
        bridge.clone()
    };
    let executor = Qwen4ExpExecutor::with_packed_linear_provider(topology.clone(), provider)?;
    let mut state = Qwen4ExpSequenceState::new(topology.clone())?;
    let maximum_steps = token_ids
        .len()
        .checked_add(generation_steps.saturating_sub(1))
        .ok_or("qwen4exp_probe_step_count_overflow")?;
    let execution_steps = if prompt_chunk_enabled {
        generation_steps.max(1)
    } else {
        maximum_steps
    };
    let mut fed_token_ids = Vec::with_capacity(maximum_steps);
    let mut step_ms = Vec::with_capacity(execution_steps);
    let mut step_fingerprints = Vec::with_capacity(execution_steps);
    let mut step_bridge_stats = Vec::with_capacity(execution_steps);
    let mut predicted_token_ids = Vec::with_capacity(execution_steps);
    let mut routing_record_count = 0usize;
    let mut final_routes = Vec::new();
    let mut prior_routes = BTreeMap::<usize, BTreeSet<usize>>::new();
    let mut route_history = BTreeMap::<usize, VecDeque<BTreeSet<usize>>>::new();
    let mut route_frequencies = BTreeMap::<usize, BTreeMap<usize, u64>>::new();
    let mut previous_metrics = PredictionMetrics::default();
    let mut lag2_metrics = PredictionMetrics::default();
    let mut previous_two_union_metrics = PredictionMetrics::default();
    let mut cross_layer_metrics = PredictionMetrics::default();
    let mut rolling_prior_metrics = PredictionMetrics::default();
    let mut history_union_metrics = PredictionMetrics::default();
    let mut live_prefetch_steps = Vec::new();
    let mut live_prefetch_opportunities = 0u64;
    let mut live_prefetch_experts = 0u64;
    let mut live_prefetch_requested_sources = 0u64;
    let mut live_prefetch_cache_hits = 0u64;
    let mut live_prefetch_cache_loads = 0u64;
    let mut live_prefetch_bypassed_sources = 0u64;
    let mut live_prefetch_uploaded_bytes = 0u64;
    let mut live_prefetch_async_issues = 0u64;
    let mut live_prefetch_pending_ready_sources = 0u64;
    let mut live_prefetch_envelope_us = 0u64;
    let started = Instant::now();
    for execution_index in 0..execution_steps {
        let single_token_id;
        let (step_index, step_token_ids): (usize, &[u32]) =
            if prompt_chunk_enabled && execution_index == 0 {
                (0, &token_ids)
            } else {
                single_token_id = if prompt_chunk_enabled {
                    *predicted_token_ids
                        .last()
                        .ok_or("qwen4exp_probe_missing_generated_token")?
                } else if execution_index < token_ids.len() {
                    token_ids[execution_index]
                } else {
                    *predicted_token_ids
                        .last()
                        .ok_or("qwen4exp_probe_missing_generated_token")?
                };
                let step_index = if prompt_chunk_enabled {
                    token_ids
                        .len()
                        .checked_add(execution_index.saturating_sub(1))
                        .ok_or("qwen4exp_probe_step_index_overflow")?
                } else {
                    execution_index
                };
                (step_index, std::slice::from_ref(&single_token_id))
            };
        let token_id = *step_token_ids
            .last()
            .ok_or("qwen4exp_probe_step_token_ids_empty")?;
        fed_token_ids.extend_from_slice(step_token_ids);
        if let Some(predictor) = live_route_predictor.as_ref() {
            let mut step_receipts = Vec::new();
            for (layer_index, prior_experts) in &prior_routes {
                let key = (
                    *layer_index,
                    prior_experts.iter().copied().collect::<Vec<_>>(),
                );
                let Some(predicted_experts) = predictor.transitions.get(&key) else {
                    continue;
                };
                let sources = source
                    .selected_experts(*layer_index, predicted_experts)
                    .map_err(|error| error.to_string())?;
                let receipt = if async_expert_prefetch {
                    bridge.prefetch_sparse_expert_sources_async_for_validation(
                        &sources,
                        topology.expert_intermediate_size,
                        topology.geometry(),
                    )?
                } else {
                    bridge.prefetch_sparse_expert_sources_for_validation(
                        &sources,
                        topology.expert_intermediate_size,
                        topology.geometry(),
                    )?
                };
                live_prefetch_opportunities = live_prefetch_opportunities.saturating_add(1);
                live_prefetch_experts =
                    live_prefetch_experts.saturating_add(u64::try_from(receipt.experts)?);
                live_prefetch_requested_sources = live_prefetch_requested_sources
                    .saturating_add(u64::try_from(receipt.requested_sources)?);
                live_prefetch_cache_hits =
                    live_prefetch_cache_hits.saturating_add(u64::try_from(receipt.cache_hits)?);
                live_prefetch_cache_loads =
                    live_prefetch_cache_loads.saturating_add(u64::try_from(receipt.cache_loads)?);
                live_prefetch_bypassed_sources = live_prefetch_bypassed_sources
                    .saturating_add(u64::try_from(receipt.bypassed_sources)?);
                live_prefetch_uploaded_bytes = live_prefetch_uploaded_bytes
                    .saturating_add(u64::try_from(receipt.packed_weight_bytes_uploaded)?);
                live_prefetch_async_issues =
                    live_prefetch_async_issues.saturating_add(u64::from(receipt.async_copy_issued));
                live_prefetch_pending_ready_sources = live_prefetch_pending_ready_sources
                    .saturating_add(u64::try_from(receipt.pending_ready_sources)?);
                live_prefetch_envelope_us =
                    live_prefetch_envelope_us.saturating_add(receipt.envelope_us);
                step_receipts.push(json!({
                    "layer": layer_index,
                    "prior_experts": key.1,
                    "predicted_experts": predicted_experts,
                    "receipt": receipt,
                }));
            }
            if !step_receipts.is_empty() {
                live_prefetch_steps.push(json!({
                    "step": step_index,
                    "fed_token_id": token_id,
                    "transitions": step_receipts,
                }));
            }
        }
        let step_started = Instant::now();
        let (output, mut routes) = if compact_output_topk {
            executor.execute_chunk_topk_with_routing_trace(
                &source,
                step_token_ids,
                1,
                1,
                &mut state,
            )?
        } else {
            executor.execute_chunk_with_routing_trace(&source, step_token_ids, 1, &mut state)?
        };
        routes.sort_by_key(|record| (record.token_offset, record.layer_index));
        step_ms.push(step_started.elapsed().as_secs_f64() * 1000.0);
        step_fingerprints.push(step_fingerprint(&output, &routes, topology.vocab_size)?);
        routing_record_count += routes.len();
        if let Some(sidecar) = routing_trace_sidecar.as_mut() {
            if step_token_ids.len() > 1 {
                sidecar.observe_chunk(step_index, step_token_ids, &routes)?;
            } else {
                sidecar.observe(step_index, token_id, &routes)?;
            }
        }
        let mut previous_block_this_position = None::<BTreeSet<usize>>;
        let mut current_token_offset = None;
        for record in &routes {
            if current_token_offset != Some(record.token_offset) {
                current_token_offset = Some(record.token_offset);
                previous_block_this_position = None;
            }
            let exact = record
                .expert_indices
                .iter()
                .copied()
                .collect::<BTreeSet<_>>();
            let history = route_history.get(&record.layer_index);
            let previous = history.and_then(|rows| rows.back()).cloned();
            let lag2 = history.and_then(|rows| {
                rows.len()
                    .checked_sub(2)
                    .and_then(|index| rows.get(index))
                    .cloned()
            });
            let previous_two_union = previous.as_ref().map(|row| {
                let mut candidates = row.clone();
                if let Some(lag2) = &lag2 {
                    candidates.extend(lag2.iter().copied());
                }
                candidates
            });
            let rolling_prior = top_frequency_candidates(
                route_frequencies.get(&record.layer_index),
                topology.experts_per_token,
            );
            let history_union = {
                let mut candidates = BTreeSet::new();
                for feature in [
                    previous.as_ref(),
                    lag2.as_ref(),
                    previous_block_this_position.as_ref(),
                ]
                .into_iter()
                .flatten()
                {
                    candidates.extend(feature.iter().copied());
                }
                (!candidates.is_empty()).then_some(candidates)
            };

            previous_metrics.observe(previous.as_ref(), &exact);
            lag2_metrics.observe(lag2.as_ref(), &exact);
            previous_two_union_metrics.observe(previous_two_union.as_ref(), &exact);
            cross_layer_metrics.observe(previous_block_this_position.as_ref(), &exact);
            rolling_prior_metrics.observe(rolling_prior.as_ref(), &exact);
            history_union_metrics.observe(history_union.as_ref(), &exact);

            let frequencies = route_frequencies.entry(record.layer_index).or_default();
            for expert in &exact {
                let count = frequencies.entry(*expert).or_default();
                *count = count.saturating_add(1);
            }
            let history = route_history.entry(record.layer_index).or_default();
            history.push_back(exact.clone());
            while history.len() > 2 {
                history.pop_front();
            }
            prior_routes.insert(record.layer_index, exact.clone());
            previous_block_this_position = Some(exact);
        }
        let top_token_id = selected_top_token(&output, topology.vocab_size, "step")?;
        predicted_token_ids.push(top_token_id);
        step_bridge_stats.push(bridge.stats());
        final_routes = routes
            .iter()
            .map(|record| {
                json!({
                    "layer": record.layer_index,
                    "expert_ids": record.expert_indices,
                    "weights": record.scores,
                })
            })
            .collect();
        let generation_started = prompt_chunk_enabled || execution_index + 1 >= token_ids.len();
        if generation_steps > 0 && generation_started && top_token_id == 248_046 {
            break;
        }
    }
    let generated_token_ids = if generation_steps == 0 {
        Vec::new()
    } else {
        if prompt_chunk_enabled {
            predicted_token_ids.clone()
        } else {
            predicted_token_ids
                .iter()
                .skip(token_ids.len() - 1)
                .copied()
                .collect::<Vec<_>>()
        }
    };
    let primary_execute_ms = started.elapsed().as_secs_f64() * 1000.0;
    let prompt_execution_steps = if prompt_chunk_enabled {
        usize::from(!step_ms.is_empty())
    } else {
        token_ids.len().min(step_ms.len())
    };
    let prompt_step_ms = &step_ms[..prompt_execution_steps];
    let decode_step_ms = &step_ms[prompt_execution_steps..];
    let prompt_execute_ms = prompt_step_ms.iter().sum::<f64>();
    let decode_execute_ms = decode_step_ms.iter().sum::<f64>();
    let measured_model_ms = prompt_execute_ms + decode_execute_ms;
    let orchestration_ms = (primary_execute_ms - measured_model_ms).max(0.0);
    let warm_replay = if warm_replay_enabled {
        let bridge_before = bridge.stats();
        let mut replay_state = Qwen4ExpSequenceState::new(topology.clone())?;
        let mut replay_fed_token_ids = Vec::with_capacity(maximum_steps);
        let mut replay_predicted_token_ids = Vec::with_capacity(execution_steps);
        let mut replay_step_ms = Vec::with_capacity(execution_steps);
        let mut replay_step_fingerprints = Vec::with_capacity(execution_steps);
        let mut replay_final_routes = Vec::new();
        let replay_started = Instant::now();
        for execution_index in 0..execution_steps {
            let single_token_id;
            let step_token_ids: &[u32] = if prompt_chunk_enabled && execution_index == 0 {
                &token_ids
            } else {
                single_token_id = if prompt_chunk_enabled {
                    *replay_predicted_token_ids
                        .last()
                        .ok_or("qwen4exp_probe_warm_replay_missing_generated_token")?
                } else if execution_index < token_ids.len() {
                    token_ids[execution_index]
                } else {
                    *replay_predicted_token_ids
                        .last()
                        .ok_or("qwen4exp_probe_warm_replay_missing_generated_token")?
                };
                std::slice::from_ref(&single_token_id)
            };
            replay_fed_token_ids.extend_from_slice(step_token_ids);
            let step_started = Instant::now();
            let (output, mut routes) = if compact_output_topk {
                executor.execute_chunk_topk_with_routing_trace(
                    &source,
                    step_token_ids,
                    1,
                    1,
                    &mut replay_state,
                )?
            } else {
                executor.execute_chunk_with_routing_trace(
                    &source,
                    step_token_ids,
                    1,
                    &mut replay_state,
                )?
            };
            routes.sort_by_key(|record| (record.token_offset, record.layer_index));
            replay_step_ms.push(step_started.elapsed().as_secs_f64() * 1000.0);
            replay_step_fingerprints.push(step_fingerprint(&output, &routes, topology.vocab_size)?);
            let top_token_id = selected_top_token(&output, topology.vocab_size, "warm replay")?;
            replay_predicted_token_ids.push(top_token_id);
            replay_final_routes = routes
                .iter()
                .map(|record| {
                    json!({
                        "layer": record.layer_index,
                        "expert_ids": record.expert_indices,
                        "weights": record.scores,
                    })
                })
                .collect();
            let generation_started = prompt_chunk_enabled || execution_index + 1 >= token_ids.len();
            if generation_steps > 0 && generation_started && top_token_id == 248_046 {
                break;
            }
        }
        let replay_generated_token_ids = if generation_steps == 0 {
            Vec::new()
        } else {
            if prompt_chunk_enabled {
                replay_predicted_token_ids.clone()
            } else {
                replay_predicted_token_ids
                    .iter()
                    .skip(token_ids.len() - 1)
                    .copied()
                    .collect::<Vec<_>>()
            }
        };
        if replay_fed_token_ids != fed_token_ids
            || replay_predicted_token_ids != predicted_token_ids
            || replay_generated_token_ids != generated_token_ids
            || replay_final_routes != final_routes
            || replay_step_fingerprints != step_fingerprints
        {
            let first_predicted_mismatch = replay_predicted_token_ids
                .iter()
                .zip(&predicted_token_ids)
                .position(|(replay, primary)| replay != primary)
                .or_else(|| {
                    (replay_predicted_token_ids.len() != predicted_token_ids.len()).then_some(
                        replay_predicted_token_ids
                            .len()
                            .min(predicted_token_ids.len()),
                    )
                });
            let first_fingerprint_mismatch = replay_step_fingerprints
                .iter()
                .zip(&step_fingerprints)
                .position(|(replay, primary)| replay != primary)
                .or_else(|| {
                    (replay_step_fingerprints.len() != step_fingerprints.len())
                        .then_some(replay_step_fingerprints.len().min(step_fingerprints.len()))
                });
            return Err(format!(
                "qwen4exp_probe_warm_replay_exactness_failed:fed_tokens_equal={}:predicted_tokens_equal={}:generated_tokens_equal={}:final_routes_equal={}:step_fingerprints_equal={}:first_predicted_mismatch={first_predicted_mismatch:?}:first_fingerprint_mismatch={first_fingerprint_mismatch:?}:primary_token={:?}:replay_token={:?}",
                replay_fed_token_ids == fed_token_ids,
                replay_predicted_token_ids == predicted_token_ids,
                replay_generated_token_ids == generated_token_ids,
                replay_final_routes == final_routes,
                replay_step_fingerprints == step_fingerprints,
                first_predicted_mismatch.and_then(|index| predicted_token_ids.get(index)),
                first_predicted_mismatch.and_then(|index| replay_predicted_token_ids.get(index)),
            )
            .into());
        }
        let bridge_after = bridge.stats();
        Some(json!({
            "schema": "lokai.qwen4exp.warm-resident-replay.v1",
            "status": "complete",
            "execute_ms": replay_started.elapsed().as_secs_f64() * 1000.0,
            "step_ms": replay_step_ms,
            "step_fingerprints": replay_step_fingerprints,
            "fed_token_ids": replay_fed_token_ids,
            "predicted_token_ids": replay_predicted_token_ids,
            "generated_token_ids": replay_generated_token_ids,
            "final_token_routes": replay_final_routes,
            "state_valid": replay_state.valid,
            "cache_before": bridge_before,
            "cache_after": bridge_after,
            "cache_delta": {
                "packed_weight_bytes_uploaded": bridge_after.packed_weight_bytes_uploaded.saturating_sub(bridge_before.packed_weight_bytes_uploaded),
                "weight_cache_hits": bridge_after.weight_cache_hits.saturating_sub(bridge_before.weight_cache_hits),
                "weight_cache_misses": bridge_after.weight_cache_misses.saturating_sub(bridge_before.weight_cache_misses),
                "weight_cache_stores": bridge_after.weight_cache_stores.saturating_sub(bridge_before.weight_cache_stores),
                "weight_cache_resident_bytes": bridge_after.weight_cache_resident_bytes.saturating_sub(bridge_before.weight_cache_resident_bytes),
                "input_bytes_uploaded": bridge_after.input_bytes_uploaded.saturating_sub(bridge_before.input_bytes_uploaded),
                "output_bytes_read": bridge_after.output_bytes_read.saturating_sub(bridge_before.output_bytes_read),
                "cuda_envelope_us": bridge_after.cuda_envelope_us.saturating_sub(bridge_before.cuda_envelope_us),
                "router_partial_topk_calls": bridge_after.router_partial_topk_calls.saturating_sub(bridge_before.router_partial_topk_calls),
                "cuda_device_attention_injection_lease_calls": bridge_after.cuda_device_attention_injection_lease_calls.saturating_sub(bridge_before.cuda_device_attention_injection_lease_calls),
                "cuda_device_attention_injection_lease_bytes_avoided": bridge_after.cuda_device_attention_injection_lease_bytes_avoided.saturating_sub(bridge_before.cuda_device_attention_injection_lease_bytes_avoided),
            },
        }))
    } else {
        None
    };
    let finalization_started = Instant::now();
    let mut final_exact_source_plan = Vec::new();
    for (layer_index, experts) in &prior_routes {
        final_exact_source_plan.extend(source.selected_expert_source_plan(
            *layer_index,
            &experts.iter().copied().collect::<Vec<_>>(),
        )?);
    }
    final_exact_source_plan.sort_by(|left, right| {
        left.stable_identity_sha256
            .cmp(&right.stable_identity_sha256)
    });
    let source_plan_payload_bytes = final_exact_source_plan
        .iter()
        .try_fold(0u64, |total, item| total.checked_add(item.payload_bytes))
        .ok_or("qwen4exp_probe_source_plan_payload_overflow")?;
    let source_plan_identity_sha256 = {
        let mut hasher = Sha256::new();
        hasher.update(b"lokai.qwen4exp.exact-expert-source-plan.v1\0");
        for item in &final_exact_source_plan {
            hasher.update(item.stable_identity_sha256.as_bytes());
            hasher.update(b"\0");
        }
        hasher
            .finalize()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>()
    };
    let routing_trace_sidecar = match (routing_trace_sidecar, routing_trace_sidecar_path) {
        (Some(capture), Some(path)) => capture.seal(&path, &source_identity_sha256)?,
        _ => json!({
            "schema": "lokai.qwen4exp.routing-trace-sidecar.v1",
            "captured": false,
            "reason": "LOKAI_QWEN4EXP_ROUTING_TRACE_SIDECAR_not_set",
            "prediction_changes_model_math": false,
        }),
    };
    let finalization_ms = finalization_started.elapsed().as_secs_f64() * 1000.0;

    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "schema": if generation_steps == 0 {
                "lokai.qwen4exp.cached-mlf-routing-probe.v1"
            } else {
                "lokai.qwen4exp.cached-mlf-routing-probe.v2"
            },
            "status": "complete",
            "token_ids": token_ids,
            "fed_token_ids": fed_token_ids,
            "predicted_token_ids": predicted_token_ids,
            "requested_generation_steps": generation_steps,
            "generated_token_ids": generated_token_ids,
            "warm_replay": warm_replay,
            "step_ms": step_ms,
            "step_fingerprints": step_fingerprints,
            "step_bridge_stats": step_bridge_stats,
            "execute_ms": primary_execute_ms,
            "execution_geometry": {
                "prompt_mode": if prompt_chunk_enabled {
                    "row_exact_multi_token_candidate"
                } else {
                    "token_serial_pb1"
                },
                "prompt_chunk_requested": prompt_chunk_enabled,
                "qualified_prefill_requested": qualified_prefill_enabled,
                "runtime_admission": false,
                "prompt_tokens": token_ids.len(),
                "fed_tokens": fed_token_ids.len(),
                "execution_steps": step_ms.len(),
                "prompt_execution_steps": prompt_execution_steps,
                "decode_feed_steps": decode_step_ms.len(),
            },
            "timing": {
                "schema": "lokai.qwen4exp.request-timing.v1",
                "prompt_execute_ms": prompt_execute_ms,
                "time_to_first_token_ms": prompt_execute_ms,
                "decode_execute_ms": decode_execute_ms,
                "model_execute_ms": measured_model_ms,
                "orchestration_ms": orchestration_ms,
                "execution_loop_ms": primary_execute_ms,
                "finalization_ms": finalization_ms,
                "accounted_request_ms": primary_execute_ms + finalization_ms,
                "prompt_step_ms": prompt_step_ms,
                "decode_step_ms": decode_step_ms,
            },
            "tokens_seen": state.tokens_seen,
            "state_valid": state.valid,
            "packed_linear_provider": executor.packed_linear_provider_id(),
            "compact_output_topk_requested": compact_output_topk,
            "cuda_packed_bridge": bridge.stats(),
            "routing_record_count": routing_record_count,
            "final_token_routes": final_routes,
            "routing_trace_sidecar": routing_trace_sidecar,
            "source_admission": source_admission,
            "source_telemetry": source.telemetry(),
            "source_identity_sha256": source_identity_sha256,
            "final_exact_expert_source_plan": {
                "schema": "lokai.qwen4exp.exact-expert-source-plan.v1",
                "authority": "exact_router_selected_source_only",
                "layer_count": prior_routes.len(),
                "selected_experts": prior_routes.values().map(BTreeSet::len).sum::<usize>(),
                "source_slice_count": final_exact_source_plan.len(),
                "source_roles_per_expert": 3,
                "payload_bytes": source_plan_payload_bytes,
                "stable_identity_sha256": source_plan_identity_sha256,
                "device_cache_identity_consumed": live_route_predictor.is_some(),
            },
            "live_expert_cache_prefetch": match live_route_predictor.as_ref() {
                Some(predictor) => json!({
                    "schema": "lokai.qwen4exp.live-expert-cache-prefetch-canary.v1",
                    "status": "canary_only_not_admitted",
                    "mode": if async_expert_prefetch {
                        "token_boundary_async_copy_with_exact_layer_ready_wait"
                    } else {
                        "token_boundary_cache_preload_without_overlap_claim"
                    },
                    "source_router_authoritative": true,
                    "exact_miss_fallback_required": true,
                    "prediction_changes_model_math": false,
                    "runtime_prefetch_admission": false,
                    "predictor": {
                        "path": predictor.path,
                        "artifact_sha256": predictor.artifact_sha256,
                        "predictor_identity_sha256": predictor.predictor_identity_sha256,
                        "candidate_budget": predictor.candidate_budget,
                        "minimum_transition_observations": predictor.minimum_transition_observations,
                        "transition_keys": predictor.transitions.len(),
                    },
                    "steps_with_predictions": live_prefetch_steps.len(),
                    "prediction_opportunities": live_prefetch_opportunities,
                    "predicted_experts": live_prefetch_experts,
                    "requested_sources": live_prefetch_requested_sources,
                    "cache_hits": live_prefetch_cache_hits,
                    "cache_loads": live_prefetch_cache_loads,
                    "bypassed_sources": live_prefetch_bypassed_sources,
                    "packed_weight_bytes_uploaded": live_prefetch_uploaded_bytes,
                    "async_copy_canary_requested": async_expert_prefetch,
                    "async_copy_issues": live_prefetch_async_issues,
                    "pending_ready_sources_issued": live_prefetch_pending_ready_sources,
                    "envelope_us": live_prefetch_envelope_us,
                    "steps": live_prefetch_steps,
                }),
                None => json!({
                    "schema": "lokai.qwen4exp.live-expert-cache-prefetch-canary.v1",
                    "status": "disabled",
                    "reason": "LOKAI_QWEN4EXP_ROUTE_PREDICTOR_not_set",
                    "source_router_authoritative": true,
                    "prediction_changes_model_math": false,
                    "runtime_prefetch_admission": false,
                }),
            },
            "expert_prefetch_prediction": {
                "schema": "lokai.qwen4exp.expert-prefetch-prediction.v2",
                "mode": "shadow_feature_measurement_only",
                "authority": "source_prefetch_hint_only",
                "router_authoritative": true,
                "exact_miss_fallback_required": true,
                "prediction_changes_model_math": false,
                "source_reads_issued": 0,
                "source_admissions": 0,
                "feature_families": [
                    previous_metrics.receipt("previous_exact_route_same_layer", topology.experts_per_token),
                    lag2_metrics.receipt("lag2_exact_route_same_layer", topology.experts_per_token),
                    previous_two_union_metrics.receipt("previous_two_exact_routes_union", topology.experts_per_token * 2),
                    cross_layer_metrics.receipt("previous_block_same_position", topology.experts_per_token),
                    rolling_prior_metrics.receipt("rolling_per_layer_global_prior", topology.experts_per_token),
                    history_union_metrics.receipt("lag1_lag2_cross_layer_union", topology.experts_per_token * 3),
                ],
            },
        }))?
    );
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("qwen38_cached_mlf_routing_probe requires Linux CUDA");
}
