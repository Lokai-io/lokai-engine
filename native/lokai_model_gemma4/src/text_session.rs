use crate::{
    Gemma4CpuTextStack, Gemma4FinalNorm, Gemma4OutputHead, Gemma4PreparedTextInputs,
    Gemma4TextInputPreparer, Gemma4TextStackForward, Gemma4TextStackForwardReceipt,
};
use lokai_runtime_core::{AdaptiveCompletionContract, AdaptiveCompletionState};
use serde::Serialize;
use serde_json::{json, Value};
use std::fmt;
use std::path::Path;
use std::time::Instant;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Gemma4TextSessionError {
    message: String,
}

impl Gemma4TextSessionError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for Gemma4TextSessionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for Gemma4TextSessionError {}

#[derive(Clone, Debug, Serialize)]
pub struct Gemma4PreparedTextTopKReceipt {
    pub schema_version: &'static str,
    pub ok: bool,
    pub status: &'static str,
    pub execution_owner: &'static str,
    pub layer_sequence: Vec<usize>,
    pub full_stack: bool,
    pub seq_len: usize,
    pub hidden_size: usize,
    pub top_k: usize,
    pub ids: Vec<usize>,
    pub values: Vec<f32>,
    pub final_hidden_summary: Vec<f32>,
    pub shared_kv_store_layers: Vec<usize>,
    pub shared_kv_reuse_events: Vec<Value>,
    pub stage_timings_ms: Value,
    pub retained_source_bytes: usize,
    pub elapsed_ms: f64,
    pub execution_ready: bool,
    pub promotion_allowed: bool,
    pub route_allowed: bool,
}

pub struct Gemma4CpuPreparedTextSession {
    stack: Gemma4CpuTextStack,
    final_norm: Gemma4FinalNorm,
    output_head: Gemma4OutputHead,
}

#[derive(Clone, Debug, Serialize)]
pub struct Gemma4TokenTextTopKReceipt {
    pub schema_version: &'static str,
    pub ok: bool,
    pub status: &'static str,
    pub execution_owner: &'static str,
    pub token_ids: Vec<usize>,
    pub input_prepare_elapsed_ms: f64,
    pub prepared: Gemma4PreparedTextTopKReceipt,
    pub retained_source_bytes: usize,
    pub elapsed_ms: f64,
    pub execution_ready: bool,
    pub promotion_allowed: bool,
    pub route_allowed: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct Gemma4TokenTextDecodeReceipt {
    pub schema_version: &'static str,
    pub ok: bool,
    pub status: &'static str,
    pub execution_owner: &'static str,
    pub initial_token_ids: Vec<usize>,
    pub generated_ids: Vec<usize>,
    pub final_token_ids: Vec<usize>,
    pub requested_steps: usize,
    pub generated_steps: usize,
    pub top_k: usize,
    pub prefill: Value,
    pub decode_steps: Vec<Value>,
    pub layer_kv_cache_entries: usize,
    pub shared_kv_cache_entries: usize,
    pub stopped_by: &'static str,
    pub stopped_token_id: Option<usize>,
    pub retained_source_bytes: usize,
    pub elapsed_ms: f64,
    pub execution_ready: bool,
    pub promotion_allowed: bool,
    pub route_allowed: bool,
}

pub struct Gemma4CpuTokenTextSession {
    pack_root: std::path::PathBuf,
    prepared: Gemma4CpuPreparedTextSession,
    input_preparer: Gemma4TextInputPreparer,
}

impl Gemma4CpuPreparedTextSession {
    pub fn open(
        bindings_json_path: impl AsRef<Path>,
        bridge_plan_path: impl AsRef<Path>,
        pack_dir: impl AsRef<Path>,
        layer_sequence: &[usize],
    ) -> Result<Self, Gemma4TextSessionError> {
        let bindings = bindings_json_path.as_ref();
        let bridge = bridge_plan_path.as_ref();
        let pack = pack_dir.as_ref();
        let stack = Gemma4CpuTextStack::open(bindings, bridge, pack, layer_sequence)
            .map_err(|error| Gemma4TextSessionError::new(format!("stack_open_failed:{error}")))?;
        let final_norm = Gemma4FinalNorm::open(bindings, pack).map_err(|error| {
            Gemma4TextSessionError::new(format!("final_norm_open_failed:{error}"))
        })?;
        let output_head = Gemma4OutputHead::open(bindings, pack).map_err(|error| {
            Gemma4TextSessionError::new(format!("output_head_open_failed:{error}"))
        })?;
        if final_norm.hidden_size() != output_head.hidden_size() {
            return Err(Gemma4TextSessionError::new(format!(
                "session_hidden_size_mismatch:norm={} head={}",
                final_norm.hidden_size(),
                output_head.hidden_size()
            )));
        }
        Ok(Self {
            stack,
            final_norm,
            output_head,
        })
    }

    pub fn open_from_values(
        bindings: &Value,
        bindings_label: impl Into<String>,
        bridge_plan: &Value,
        pack_dir: impl AsRef<Path>,
        layer_sequence: &[usize],
    ) -> Result<Self, Gemma4TextSessionError> {
        let pack = pack_dir.as_ref();
        let stack =
            Gemma4CpuTextStack::open_from_values(bindings, bridge_plan, pack, layer_sequence)
                .map_err(|error| {
                    Gemma4TextSessionError::new(format!("stack_open_failed:{error}"))
                })?;
        let final_norm = Gemma4FinalNorm::open_from_bindings(bindings, pack).map_err(|error| {
            Gemma4TextSessionError::new(format!("final_norm_open_failed:{error}"))
        })?;
        let output_head = Gemma4OutputHead::open_from_bindings(bindings, bindings_label, pack)
            .map_err(|error| {
                Gemma4TextSessionError::new(format!("output_head_open_failed:{error}"))
            })?;
        if final_norm.hidden_size() != output_head.hidden_size() {
            return Err(Gemma4TextSessionError::new(format!(
                "session_hidden_size_mismatch:norm={} head={}",
                final_norm.hidden_size(),
                output_head.hidden_size()
            )));
        }
        Ok(Self {
            stack,
            final_norm,
            output_head,
        })
    }

    pub fn retained_source_bytes(&self) -> usize {
        self.stack
            .retained_source_bytes()
            .saturating_add(self.final_norm.retained_source_bytes())
            .saturating_add(self.output_head.retained_source_bytes())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_topk(
        &self,
        hidden_in: &[f32],
        per_layer_inputs_flat: &[f32],
        seq_len: usize,
        layer_count: usize,
        layer_width: usize,
        rms_eps: f32,
        top_k: usize,
        chunk_rows: usize,
        softcap: f32,
    ) -> Result<Gemma4PreparedTextTopKReceipt, Gemma4TextSessionError> {
        let started = Instant::now();
        let stack_receipt = self
            .stack
            .forward(
                hidden_in,
                per_layer_inputs_flat,
                seq_len,
                layer_count,
                layer_width,
                rms_eps,
            )
            .map_err(|error| {
                Gemma4TextSessionError::new(format!("stack_forward_failed:{error}"))
            })?;
        let final_norm_started = Instant::now();
        let final_hidden = self
            .final_norm
            .normalize_last(&stack_receipt.output_flat, seq_len, rms_eps)
            .map_err(|error| Gemma4TextSessionError::new(format!("final_norm_failed:{error}")))?;
        let final_norm_elapsed_ms = final_norm_started.elapsed().as_secs_f64() * 1000.0;
        let head_receipt = self
            .output_head
            .topk(&final_hidden, top_k, chunk_rows, softcap)
            .map_err(|error| Gemma4TextSessionError::new(format!("output_head_failed:{error}")))?;
        let Gemma4TextStackForwardReceipt {
            layer_sequence,
            full_stack,
            hidden_size,
            shared_kv_store_layers,
            shared_kv_reuse_events,
            elapsed_ms: stack_elapsed_ms,
            ..
        } = stack_receipt;
        Ok(Gemma4PreparedTextTopKReceipt {
            schema_version: "lokai.gemma4.model-owned-cpu-prepared-text-topk.v1",
            ok: true,
            status: "passed_fail_closed",
            execution_owner: "lokai_model_gemma4",
            layer_sequence,
            full_stack,
            seq_len,
            hidden_size,
            top_k,
            ids: head_receipt.ids,
            values: head_receipt.values,
            final_hidden_summary: final_hidden.iter().copied().take(8).collect(),
            shared_kv_store_layers,
            shared_kv_reuse_events,
            stage_timings_ms: json!({
                "stack": stack_elapsed_ms,
                "final_norm": final_norm_elapsed_ms,
                "output_head": head_receipt.elapsed_ms,
            }),
            retained_source_bytes: self.retained_source_bytes(),
            elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
            execution_ready: false,
            promotion_allowed: false,
            route_allowed: false,
        })
    }
}

impl Gemma4CpuTokenTextSession {
    pub fn open(
        bindings_json_path: impl AsRef<Path>,
        bridge_plan_path: impl AsRef<Path>,
        pack_dir: impl AsRef<Path>,
        layer_sequence: &[usize],
    ) -> Result<Self, Gemma4TextSessionError> {
        let bindings = bindings_json_path.as_ref();
        let bridge = bridge_plan_path.as_ref();
        let pack = pack_dir.as_ref();
        let prepared = Gemma4CpuPreparedTextSession::open(bindings, bridge, pack, layer_sequence)?;
        let input_preparer = Gemma4TextInputPreparer::open(bindings, pack).map_err(|error| {
            Gemma4TextSessionError::new(format!("input_preparer_open_failed:{error}"))
        })?;
        if input_preparer.hidden_size() != prepared.output_head.hidden_size() {
            return Err(Gemma4TextSessionError::new(format!(
                "token_session_hidden_size_mismatch:prepare={} head={}",
                input_preparer.hidden_size(),
                prepared.output_head.hidden_size()
            )));
        }
        Ok(Self {
            pack_root: pack
                .canonicalize()
                .map_err(|e| Gemma4TextSessionError::new(e.to_string()))?,
            prepared,
            input_preparer,
        })
    }

    pub fn open_from_values(
        bindings: &Value,
        bindings_label: impl Into<String>,
        bridge_plan: &Value,
        pack_dir: impl AsRef<Path>,
        layer_sequence: &[usize],
    ) -> Result<Self, Gemma4TextSessionError> {
        let pack = pack_dir.as_ref();
        let prepared = Gemma4CpuPreparedTextSession::open_from_values(
            bindings,
            bindings_label,
            bridge_plan,
            pack,
            layer_sequence,
        )?;
        let input_preparer =
            Gemma4TextInputPreparer::open_from_bindings(bindings, pack).map_err(|error| {
                Gemma4TextSessionError::new(format!("input_preparer_open_failed:{error}"))
            })?;
        if input_preparer.hidden_size() != prepared.output_head.hidden_size() {
            return Err(Gemma4TextSessionError::new(format!(
                "token_session_hidden_size_mismatch:prepare={} head={}",
                input_preparer.hidden_size(),
                prepared.output_head.hidden_size()
            )));
        }
        Ok(Self {
            pack_root: pack
                .canonicalize()
                .map_err(|e| Gemma4TextSessionError::new(e.to_string()))?,
            prepared,
            input_preparer,
        })
    }

    pub fn retained_source_bytes(&self) -> usize {
        self.prepared
            .retained_source_bytes()
            .saturating_add(self.input_preparer.retained_source_bytes())
    }

    pub fn vocabulary_size(&self) -> usize {
        self.prepared.output_head.vocab_size()
    }

    pub fn prepare_token_ids(
        &self,
        token_ids: &[usize],
        rms_eps: f32,
    ) -> Result<Gemma4PreparedTextInputs, Gemma4TextSessionError> {
        self.input_preparer
            .prepare(&self.prepared.output_head, token_ids, rms_eps)
            .map_err(|error| Gemma4TextSessionError::new(format!("input_prepare_failed:{error}")))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_token_ids_topk(
        &self,
        token_ids: &[usize],
        rms_eps: f32,
        top_k: usize,
        chunk_rows: usize,
        softcap: f32,
    ) -> Result<Gemma4TokenTextTopKReceipt, Gemma4TextSessionError> {
        let started = Instant::now();
        let inputs = self.prepare_token_ids(token_ids, rms_eps)?;
        let input_prepare_elapsed_ms = inputs.elapsed_ms;
        let prepared = self.prepared.forward_topk(
            &inputs.inputs_flat,
            &inputs.per_layer_inputs_flat,
            inputs.seq_len,
            inputs.layer_count,
            inputs.layer_width,
            rms_eps,
            top_k,
            chunk_rows,
            softcap,
        )?;
        Ok(Gemma4TokenTextTopKReceipt {
            schema_version: "lokai.gemma4.model-owned-cpu-token-text-topk.v1",
            ok: true,
            status: "passed_fail_closed",
            execution_owner: "lokai_model_gemma4",
            token_ids: token_ids.to_vec(),
            input_prepare_elapsed_ms,
            prepared,
            retained_source_bytes: self.retained_source_bytes(),
            elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
            execution_ready: false,
            promotion_allowed: false,
            route_allowed: false,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn generate_greedy(
        &self,
        initial_token_ids: &[usize],
        steps: usize,
        top_k: usize,
        chunk_rows: usize,
        rms_eps: f32,
        softcap: f32,
        stop_ids: &[usize],
    ) -> Result<Gemma4TokenTextDecodeReceipt, Gemma4TextSessionError> {
        self.generate_greedy_controlled(
            initial_token_ids,
            None,
            steps,
            top_k,
            chunk_rows,
            rms_eps,
            softcap,
            stop_ids,
            None,
        )
        .map(|(receipt, _)| receipt)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn generate_image_greedy(
        &self,
        initial_token_ids: &[usize],
        image: &crate::Gemma4Image<'_>,
        steps: usize,
        top_k: usize,
        chunk_rows: usize,
        rms_eps: f32,
        softcap: f32,
        stop_ids: &[usize],
    ) -> Result<Gemma4TokenTextDecodeReceipt, Gemma4TextSessionError> {
        self.generate_greedy_controlled(
            initial_token_ids,
            Some(image),
            steps,
            top_k,
            chunk_rows,
            rms_eps,
            softcap,
            stop_ids,
            None,
        )
        .map(|(receipt, _)| receipt)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn generate_adaptive_greedy(
        &self,
        initial_token_ids: &[usize],
        maximum_steps: usize,
        top_k: usize,
        chunk_rows: usize,
        rms_eps: f32,
        softcap: f32,
        contract: &AdaptiveCompletionContract,
    ) -> Result<(Gemma4TokenTextDecodeReceipt, Value), Gemma4TextSessionError> {
        if !contract.enabled {
            return Err(Gemma4TextSessionError::new(
                "adaptive_completion_contract_disabled",
            ));
        }
        let mut warden = AdaptiveCompletionState::new(contract);
        let (receipt, _) = self.generate_greedy_controlled(
            initial_token_ids,
            None,
            maximum_steps,
            top_k,
            chunk_rows,
            rms_eps,
            softcap,
            &contract.stop_token_ids,
            Some((contract, &mut warden)),
        )?;
        warden.finalize_budget(contract);
        let warden_receipt = warden.as_json(contract, receipt.generated_steps);
        Ok((receipt, warden_receipt))
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_greedy_controlled(
        &self,
        initial_token_ids: &[usize],
        image: Option<&crate::Gemma4Image<'_>>,
        steps: usize,
        top_k: usize,
        chunk_rows: usize,
        rms_eps: f32,
        softcap: f32,
        stop_ids: &[usize],
        mut native_completion: Option<(&AdaptiveCompletionContract, &mut AdaptiveCompletionState)>,
    ) -> Result<(Gemma4TokenTextDecodeReceipt, bool), Gemma4TextSessionError> {
        let started = Instant::now();
        if initial_token_ids.is_empty() {
            return Err(Gemma4TextSessionError::new("initial_token_ids_empty"));
        }
        if steps == 0 {
            return Err(Gemma4TextSessionError::new("steps_must_be_positive"));
        }
        if self
            .prepared
            .stack
            .max_positions
            .is_some_and(|max| initial_token_ids.len().saturating_add(steps) > max)
        {
            return Err(Gemma4TextSessionError::new("request_exceeds_model_context"));
        }
        let input_started = Instant::now();
        let inputs = if let Some(image) = image {
            image
                .validate_prompt(initial_token_ids)
                .map_err(|e| Gemma4TextSessionError::new(e.to_string()))?;
            let features = image
                .encode(&self.pack_root)
                .map_err(|e| Gemma4TextSessionError::new(format!("image_encode_failed:{e}")))?;
            self.input_preparer
                .prepare_with_features(
                    &self.prepared.output_head,
                    initial_token_ids,
                    rms_eps,
                    Some(&features),
                )
                .map_err(|e| Gemma4TextSessionError::new(e.to_string()))?
        } else {
            self.prepare_token_ids(initial_token_ids, rms_eps)?
        };
        let input_elapsed_ms = input_started.elapsed().as_secs_f64() * 1000.0;
        let stack_started = Instant::now();
        let Gemma4TextStackForward {
            receipt: prefill_receipt,
            mut layer_kv_cache,
            mut shared_kv_cache,
        } = self
            .prepared
            .stack
            .forward_with_cache(
                &inputs.inputs_flat,
                &inputs.per_layer_inputs_flat,
                inputs.seq_len,
                inputs.layer_count,
                inputs.layer_width,
                rms_eps,
            )
            .map_err(|error| {
                Gemma4TextSessionError::new(format!("prefill_stack_failed:{error}"))
            })?;
        let stack_elapsed_ms = stack_started.elapsed().as_secs_f64() * 1000.0;
        let mut hidden = prefill_receipt.output_flat;
        let mut hidden_seq_len = inputs.seq_len;
        let mut token_ids = initial_token_ids.to_vec();
        let mut generated_ids = Vec::new();
        let mut decode_steps = Vec::new();
        let mut stopped_token_id = None;
        let mut native_warden_stopped = false;

        for step in 0..steps {
            let select_started = Instant::now();
            let final_hidden = self
                .prepared
                .final_norm
                .normalize_last(&hidden, hidden_seq_len, rms_eps)
                .map_err(|error| {
                    Gemma4TextSessionError::new(format!("decode_final_norm_failed:{error}"))
                })?;
            let topk = self
                .prepared
                .output_head
                .topk(&final_hidden, top_k, chunk_rows, softcap)
                .map_err(|error| {
                    Gemma4TextSessionError::new(format!("decode_output_head_failed:{error}"))
                })?;
            let next_id = *topk
                .ids
                .first()
                .ok_or_else(|| Gemma4TextSessionError::new("decode_topk_missing_next_id"))?;
            let select_elapsed_ms = select_started.elapsed().as_secs_f64() * 1000.0;
            let input_len_before_decode = token_ids.len();
            token_ids.push(next_id);
            generated_ids.push(next_id);
            let stop_token_hit = stop_ids.contains(&next_id);

            let prepare_started = Instant::now();
            let step_inputs = self.prepare_token_ids(&[next_id], rms_eps)?;
            let prepare_elapsed_ms = prepare_started.elapsed().as_secs_f64() * 1000.0;
            let stack_started = Instant::now();
            let step_receipt = self
                .prepared
                .stack
                .forward_cached_step(
                    &step_inputs.inputs_flat,
                    &step_inputs.per_layer_inputs_flat,
                    step_inputs.layer_count,
                    step_inputs.layer_width,
                    input_len_before_decode,
                    rms_eps,
                    &mut layer_kv_cache,
                    &mut shared_kv_cache,
                )
                .map_err(|error| {
                    Gemma4TextSessionError::new(format!("decode_stack_failed:{error}"))
                })?;
            let stack_elapsed_ms = stack_started.elapsed().as_secs_f64() * 1000.0;
            hidden = step_receipt.output_flat;
            hidden_seq_len = 1;
            decode_steps.push(json!({
                "step": step,
                "input_len_before_decode": input_len_before_decode,
                "decode_position": step_receipt.decode_position,
                "next_token_id": next_id,
                "topk_ids": topk.ids,
                "topk_values": topk.values,
                "stop_token_hit": stop_token_hit,
                "final_hidden": final_hidden.iter().copied().take(8).collect::<Vec<_>>(),
                "shared_kv_store_layers": step_receipt.shared_kv_store_layers,
                "shared_kv_reuse_event_count": step_receipt.shared_kv_reuse_events.len(),
                "layer_kv_cache_entries": step_receipt.layer_kv_cache_entries,
                "shared_kv_cache_entries": step_receipt.shared_kv_cache_entries,
                "timings_ms": {
                    "select": select_elapsed_ms,
                    "input_prepare": prepare_elapsed_ms,
                    "stack": stack_elapsed_ms,
                    "total": select_elapsed_ms + prepare_elapsed_ms + stack_elapsed_ms,
                },
                "stage_summaries": step_receipt.stage_summaries,
            }));
            let legacy_stop = native_completion.is_none() && stop_token_hit;
            let (warden_stop, warden_stop_token) = match native_completion.as_mut() {
                Some((contract, state)) => {
                    let stopped = state.observe(contract, &generated_ids);
                    (
                        stopped,
                        stopped && state.terminated_by == "accepted_stop_token",
                    )
                }
                None => (false, false),
            };
            if legacy_stop || warden_stop {
                native_warden_stopped = warden_stop;
                if legacy_stop || warden_stop_token {
                    stopped_token_id = Some(next_id);
                }
                break;
            }
        }

        let receipt = Gemma4TokenTextDecodeReceipt {
            schema_version: if image.is_some() {
                "lokai.gemma4.model-owned-cpu-image-decode.v1"
            } else {
                "lokai.gemma4.model-owned-cpu-token-text-decode.v1"
            },
            ok: true,
            status: "passed_fail_closed",
            execution_owner: "lokai_model_gemma4",
            initial_token_ids: initial_token_ids.to_vec(),
            generated_ids,
            final_token_ids: token_ids,
            requested_steps: steps,
            generated_steps: decode_steps.len(),
            top_k,
            prefill: json!({
                "seq_len": inputs.seq_len,
                "input_prepare_elapsed_ms": input_elapsed_ms,
                "stack_elapsed_ms": stack_elapsed_ms,
                "shared_kv_store_layers": prefill_receipt.shared_kv_store_layers,
                "shared_kv_reuse_event_count": prefill_receipt.shared_kv_reuse_events.len(),
                "layer_kv_cache_entries": layer_kv_cache.len(),
                "shared_kv_cache_entries": shared_kv_cache.len(),
            }),
            decode_steps,
            layer_kv_cache_entries: layer_kv_cache.len(),
            shared_kv_cache_entries: shared_kv_cache.len(),
            stopped_by: if stopped_token_id.is_some() {
                "stop_token"
            } else if native_warden_stopped {
                "native_warden"
            } else {
                "requested_steps"
            },
            stopped_token_id,
            retained_source_bytes: self.retained_source_bytes(),
            elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
            execution_ready: false,
            promotion_allowed: false,
            route_allowed: false,
        };
        Ok((receipt, native_warden_stopped))
    }
}
