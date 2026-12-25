#![recursion_limit = "256"]

#[cfg(target_os = "linux")]
mod probe {
    use lokai_model_qwen4_exp_core::executor::{
        Qwen4ExpChunkOutput, Qwen4ExpExecutor, Qwen4ExpRoutingTraceRecord, Qwen4ExpSequenceState,
        Qwen4ExpTopology,
    };
    use lokai_model_qwen4_exp_core::PackedLinearProvider;
    use lokai_model_qwen4_exp_mlf::cuda_packed_linear_bridge::{
        Qwen4ExpCudaPackedBridgeStats, Qwen4ExpCudaPackedHostBridge,
    };
    use lokai_model_qwen4_exp_mlf::row_exact_prefill_provider::Qwen4ExpRowExactPrefillProvider;
    use lokai_model_qwen4_exp_mlf::Qwen4ExpMlfSource;
    use serde_json::json;
    use sha2::{Digest, Sha256};
    use std::error::Error;
    use std::sync::Arc;
    use std::time::Instant;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum ExecutionMode {
        Sequential,
        Chunk,
    }

    impl ExecutionMode {
        fn parse(value: &str) -> Result<Self, Box<dyn Error>> {
            match value {
                "sequential" => Ok(Self::Sequential),
                "chunk" => Ok(Self::Chunk),
                _ => Err(format!("invalid execution mode {value}").into()),
            }
        }

        const fn label(self) -> &'static str {
            match self {
                Self::Sequential => "sequential",
                Self::Chunk => "chunk",
            }
        }
    }

    struct ModeResult {
        mode: ExecutionMode,
        warmup_execute_ms: Option<f64>,
        execute_ms: f64,
        state: Qwen4ExpSequenceState,
        output: Qwen4ExpChunkOutput,
        routes: Vec<Qwen4ExpRoutingTraceRecord>,
        bridge: Qwen4ExpCudaPackedBridgeStats,
    }

    fn row_exact_projection_enabled(mode: ExecutionMode) -> bool {
        match std::env::var("LOKAI_QWEN4EXP_PROMPT_CHUNK_ROW_EXACT").as_deref() {
            Ok("all") => true,
            Ok("1" | "chunk") => mode == ExecutionMode::Chunk,
            _ => false,
        }
    }

    fn warmup_enabled() -> bool {
        std::env::var("LOKAI_QWEN4EXP_PROMPT_CHUNK_WARMUP")
            .map(|value| value == "1")
            .unwrap_or(false)
    }

    fn configured_chunk_rows(token_count: usize) -> Result<usize, Box<dyn Error>> {
        let Some(value) = std::env::var("LOKAI_QWEN4EXP_PROMPT_CHUNK_ROWS").ok() else {
            return Ok(token_count);
        };
        let rows = value
            .parse::<usize>()
            .map_err(|_| "prompt chunk rows must be a positive integer")?;
        if rows == 0 {
            return Err("prompt chunk rows must be a positive integer".into());
        }
        Ok(rows.min(token_count))
    }

    fn execute_with_executor(
        mode: ExecutionMode,
        executor: &Qwen4ExpExecutor,
        source: &Qwen4ExpMlfSource,
        topology: &Qwen4ExpTopology,
        token_ids: &[u32],
        state: &mut Qwen4ExpSequenceState,
    ) -> Result<(Qwen4ExpChunkOutput, Vec<Qwen4ExpRoutingTraceRecord>), Box<dyn Error>> {
        match mode {
            ExecutionMode::Chunk => {
                let chunk_rows = configured_chunk_rows(token_ids.len())?;
                let mut final_output = None;
                let mut all_routes = Vec::with_capacity(
                    token_ids
                        .len()
                        .checked_mul(topology.layer_kinds.len())
                        .ok_or("chunk route capacity overflow")?,
                );
                for (chunk_index, chunk) in token_ids.chunks(chunk_rows).enumerate() {
                    let token_offset = chunk_index
                        .checked_mul(chunk_rows)
                        .ok_or("chunk token offset overflow")?;
                    let (output, mut routes) = executor
                        .execute_chunk_topk_with_routing_trace(source, chunk, 1, 1, state)?;
                    for route in &mut routes {
                        route.token_offset = route
                            .token_offset
                            .checked_add(token_offset)
                            .ok_or("chunk route token offset overflow")?;
                    }
                    all_routes.extend(routes);
                    final_output = Some(output);
                }
                Ok((
                    final_output.ok_or("chunk execution produced no output")?,
                    all_routes,
                ))
            }
            ExecutionMode::Sequential => {
                let mut final_output = None;
                let mut all_routes = Vec::with_capacity(
                    token_ids
                        .len()
                        .checked_mul(topology.layer_kinds.len())
                        .ok_or("sequential route capacity overflow")?,
                );
                for (token_offset, token_id) in token_ids.iter().copied().enumerate() {
                    let (output, mut routes) = executor.execute_chunk_topk_with_routing_trace(
                        source,
                        &[token_id],
                        1,
                        1,
                        state,
                    )?;
                    for route in &mut routes {
                        route.token_offset = token_offset;
                    }
                    all_routes.extend(routes);
                    final_output = Some(output);
                }
                Ok((
                    final_output.ok_or("sequential execution produced no output")?,
                    all_routes,
                ))
            }
        }
    }

    fn execute_mode(
        mode: ExecutionMode,
        source: &Qwen4ExpMlfSource,
        topology: &Qwen4ExpTopology,
        token_ids: &[u32],
    ) -> Result<ModeResult, Box<dyn Error>> {
        let bridge = Arc::new(Qwen4ExpCudaPackedHostBridge::bind_for_source(
            &std::env::var("LOKAI_ENGINE_CUDA_NVRTC_ARCH")
                .unwrap_or_else(|_| "compute_86".to_string()),
            &source.admission_receipt().source_identity_sha256,
        )?);
        let provider: Arc<dyn PackedLinearProvider> = if row_exact_projection_enabled(mode) {
            Arc::new(Qwen4ExpRowExactPrefillProvider::from_environment(
                bridge.clone(),
            ))
        } else {
            bridge.clone()
        };
        let executor = Qwen4ExpExecutor::with_packed_linear_provider(topology.clone(), provider)?;
        let warmup_execute_ms = if warmup_enabled() {
            let mut warmup_state = Qwen4ExpSequenceState::new(topology.clone())?;
            let warmup_started = Instant::now();
            let _ = execute_with_executor(
                mode,
                &executor,
                source,
                topology,
                token_ids,
                &mut warmup_state,
            )?;
            Some(warmup_started.elapsed().as_secs_f64() * 1000.0)
        } else {
            None
        };
        let mut state = Qwen4ExpSequenceState::new(topology.clone())?;
        let started = Instant::now();
        let (output, routes) =
            execute_with_executor(mode, &executor, source, topology, token_ids, &mut state)?;
        let execute_ms = started.elapsed().as_secs_f64() * 1000.0;
        let stats = bridge.stats();
        drop(executor);
        drop(bridge);
        Ok(ModeResult {
            mode,
            warmup_execute_ms,
            execute_ms,
            state,
            output,
            routes,
            bridge: stats,
        })
    }

    fn final_hidden_row<'a>(
        output: &'a Qwen4ExpChunkOutput,
        hidden_size: usize,
    ) -> Result<&'a [f32], Box<dyn Error>> {
        if output.hidden_states.len() < hidden_size {
            return Err("output hidden state is shorter than one terminal row".into());
        }
        Ok(&output.hidden_states[output.hidden_states.len() - hidden_size..])
    }

    fn maximum_absolute_difference(left: &[f32], right: &[f32]) -> Option<f32> {
        (left.len() == right.len()).then(|| {
            left.iter()
                .zip(right)
                .map(|(a, b)| (*a - *b).abs())
                .fold(0.0f32, f32::max)
        })
    }

    fn root_mean_square(values: &[f32]) -> Option<f32> {
        (!values.is_empty()).then(|| {
            (values
                .iter()
                .map(|value| f64::from(*value) * f64::from(*value))
                .sum::<f64>()
                / values.len() as f64)
                .sqrt() as f32
        })
    }

    fn root_mean_square_difference(left: &[f32], right: &[f32]) -> Option<f32> {
        (left.len() == right.len() && !left.is_empty()).then(|| {
            (left
                .iter()
                .zip(right)
                .map(|(a, b)| {
                    let difference = f64::from(*a) - f64::from(*b);
                    difference * difference
                })
                .sum::<f64>()
                / left.len() as f64)
                .sqrt() as f32
        })
    }

    fn hex_sha256(hasher: Sha256) -> String {
        hasher
            .finalize()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    }

    fn sha256_f32(values: &[f32]) -> String {
        let mut hasher = Sha256::new();
        for value in values {
            hasher.update(value.to_le_bytes());
        }
        hex_sha256(hasher)
    }

    fn sha256_u32(values: &[u32]) -> String {
        let mut hasher = Sha256::new();
        for value in values {
            hasher.update(value.to_le_bytes());
        }
        hex_sha256(hasher)
    }

    fn sha256_routes(routes: &[Qwen4ExpRoutingTraceRecord]) -> String {
        let mut hasher = Sha256::new();
        for route in routes {
            hasher.update(route.token_offset.to_le_bytes());
            hasher.update(route.layer_index.to_le_bytes());
            for expert in &route.expert_indices {
                hasher.update(expert.to_le_bytes());
            }
            for score in &route.scores {
                hasher.update(score.to_le_bytes());
            }
        }
        hex_sha256(hasher)
    }

    fn routing_record_json(record: Option<&Qwen4ExpRoutingTraceRecord>) -> serde_json::Value {
        record.map_or(serde_json::Value::Null, |record| {
            json!({
                "token_offset": record.token_offset,
                "layer_index": record.layer_index,
                "expert_indices": record.expert_indices,
                "scores": record.scores,
            })
        })
    }

    fn first_route_mismatch(
        sequential: &[Qwen4ExpRoutingTraceRecord],
        chunk: &[Qwen4ExpRoutingTraceRecord],
    ) -> serde_json::Value {
        let mismatch_index = sequential
            .iter()
            .zip(chunk)
            .position(|(left, right)| left != right)
            .or_else(|| {
                (sequential.len() != chunk.len()).then_some(sequential.len().min(chunk.len()))
            });
        mismatch_index.map_or(serde_json::Value::Null, |index| {
            json!({
                "record_index": index,
                "sequential": routing_record_json(sequential.get(index)),
                "chunk": routing_record_json(chunk.get(index)),
            })
        })
    }

    fn canonical_routes(routes: &[Qwen4ExpRoutingTraceRecord]) -> Vec<Qwen4ExpRoutingTraceRecord> {
        let mut routes = routes.to_vec();
        routes.sort_by_key(|record| (record.token_offset, record.layer_index));
        routes
    }

    pub fn run() -> Result<(), Box<dyn Error>> {
        let args = std::env::args().skip(1).collect::<Vec<_>>();
        if args.len() != 4 {
            return Err(
                "usage: qwen38_prompt_chunk_parity_probe PACK RECEIPT TOKEN_IDS FIRST_MODE".into(),
            );
        }
        let token_ids = args[2]
            .split(',')
            .map(str::parse::<u32>)
            .collect::<Result<Vec<_>, _>>()?;
        if token_ids.len() < 2 {
            return Err("prompt chunk parity requires at least two token IDs".into());
        }
        let first_mode = ExecutionMode::parse(&args[3])?;
        let second_mode = match first_mode {
            ExecutionMode::Sequential => ExecutionMode::Chunk,
            ExecutionMode::Chunk => ExecutionMode::Sequential,
        };
        let source = Qwen4ExpMlfSource::open(&args[0], &args[1])?;
        let topology = Qwen4ExpTopology::qwen38_flash_next();
        let first = execute_mode(first_mode, &source, &topology, &token_ids)?;
        let second = execute_mode(second_mode, &source, &topology, &token_ids)?;
        let (sequential, chunk) = if first.mode == ExecutionMode::Sequential {
            (&first, &second)
        } else {
            (&second, &first)
        };
        // The terminal hyperconnection mixer collapses hc_count lanes back to hidden_size.
        let sequential_hidden = final_hidden_row(&sequential.output, topology.hidden_size)?;
        let chunk_hidden = final_hidden_row(&chunk.output, topology.hidden_size)?;
        let hidden_max_abs_diff = maximum_absolute_difference(sequential_hidden, chunk_hidden);
        let hidden_rms_diff = root_mean_square_difference(sequential_hidden, chunk_hidden);
        let sequential_hidden_rms = root_mean_square(sequential_hidden);
        let hidden_exact = sequential_hidden == chunk_hidden;
        let topk_exact = sequential.output.terminal_topk == chunk.output.terminal_topk;
        let (terminal_token_ids_exact, terminal_logit_max_abs_diff) = sequential
            .output
            .terminal_topk
            .as_ref()
            .zip(chunk.output.terminal_topk.as_ref())
            .map_or((false, None), |(left, right)| {
                (
                    left.token_ids == right.token_ids,
                    maximum_absolute_difference(&left.logit_values, &right.logit_values),
                )
            });
        let sequential_routes = canonical_routes(&sequential.routes);
        let chunk_routes = canonical_routes(&chunk.routes);
        let routes_exact = sequential_routes == chunk_routes;
        let route_expert_index_mismatches = sequential_routes
            .iter()
            .zip(&chunk_routes)
            .filter(|(left, right)| left.expert_indices != right.expert_indices)
            .count()
            .saturating_add(sequential_routes.len().abs_diff(chunk_routes.len()));
        let route_score_max_abs_diff = sequential_routes
            .iter()
            .zip(&chunk_routes)
            .filter_map(|(left, right)| maximum_absolute_difference(&left.scores, &right.scores))
            .fold(0.0f32, f32::max);
        let first_route_mismatch = first_route_mismatch(&sequential_routes, &chunk_routes);
        let state_exact = sequential.state == chunk.state;
        let tokens_seen_exact = sequential.output.tokens_seen == chunk.output.tokens_seen;
        let exact = hidden_exact && topk_exact && routes_exact && state_exact && tokens_seen_exact;

        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "schema": "lokai.qwen4exp.prompt-chunk-parity.v1",
                "status": if exact { "exact" } else { "mismatch" },
                "runtime_admission": false,
                "promotion_allowed": false,
                "source_identity_sha256": source.admission_receipt().source_identity_sha256,
                "prompt_tokens": token_ids.len(),
                "prompt_chunk_rows": configured_chunk_rows(token_ids.len())?,
                "prompt_chunk_count": token_ids.len().div_ceil(configured_chunk_rows(token_ids.len())?),
                "warmup": {
                    "scope": "resident_per_mode_fresh_sequence_state",
                    "sequential_execute_ms": sequential.warmup_execute_ms,
                    "chunk_execute_ms": chunk.warmup_execute_ms,
                },
                "row_exact_projection_scope": std::env::var("LOKAI_QWEN4EXP_PROMPT_CHUNK_ROW_EXACT").ok(),
                "aggregate_lease_scope": std::env::var("LOKAI_QWEN4EXP_PROMPT_CHUNK_AGGREGATE_LEASE").ok(),
                "batched_linear_body_scope": std::env::var("LOKAI_QWEN4EXP_PROMPT_CHUNK_BATCHED_LINEAR_BODY").ok(),
                "wide_bf16_gated_residual_scope": std::env::var("LOKAI_QWEN4EXP_PROMPT_CHUNK_WIDE_BF16_GATED_RESIDUAL").ok(),
                "device_resident_linear_rows_scope": std::env::var("LOKAI_QWEN4EXP_CUDA_LINEAR_PROJECTION_BODY_ROWS").ok(),
                "device_resident_linear_pb1_rows_scope": std::env::var("LOKAI_QWEN4EXP_CUDA_LINEAR_PROJECTION_BODY_PB1_ROWS").ok(),
                "device_resident_linear_tiled_rows_scope": std::env::var("LOKAI_QWEN4EXP_CUDA_LINEAR_ATTENTION_TILED_RECURRENT_ROWS").ok(),
                "device_resident_linear_parallel_state_rows_scope": std::env::var("LOKAI_QWEN4EXP_CUDA_LINEAR_ATTENTION_PARALLEL_STATE_ROWS").ok(),
                "prompt_k_rows_projection_scope": std::env::var("LOKAI_QWEN4EXP_CUDA_PROMPT_K_PROJECTION_ROWS").ok(),
                "prompt_batch_lease_rows_scope": std::env::var("LOKAI_QWEN4EXP_CUDA_PROMPT_BATCH_LEASE_ROWS").ok(),
                "moe_row_batch_staging_scope": std::env::var("LOKAI_QWEN4EXP_CUDA_MOE_ROW_BATCH_STAGING").ok(),
                "moe_row_batch_packed_staging_scope": std::env::var("LOKAI_QWEN4EXP_CUDA_MOE_ROW_BATCH_PACKED_STAGING").ok(),
                "tiled_recurrent_tile_cols_scope": std::env::var("LOKAI_ENGINE_CUDA_Q4_PROMPT_TILED_RECURRENT_TILE_COLS").ok(),
                "tiled_recurrent_key_slices_scope": std::env::var("LOKAI_ENGINE_CUDA_Q4_PROMPT_TILED_RECURRENT_KEY_SLICES").ok(),
                "batched_projection_scope": std::env::var("LOKAI_QWEN4EXP_PROMPT_CHUNK_BATCHED_PROJECTIONS").ok(),
                "wide_bf16_projection_scope": std::env::var("LOKAI_QWEN4EXP_PROMPT_CHUNK_WIDE_BF16_PROJECTIONS").ok(),
                "batched_moe_scope": std::env::var("LOKAI_QWEN4EXP_PROMPT_CHUNK_BATCHED_MOE").ok(),
                "order": [first.mode.label(), second.mode.label()],
                "exactness": {
                    "state_exact": state_exact,
                    "routes_exact": routes_exact,
                    "first_route_mismatch": first_route_mismatch,
                    "terminal_topk_exact": topk_exact,
                    "terminal_token_ids_exact": terminal_token_ids_exact,
                    "terminal_logit_max_abs_diff": terminal_logit_max_abs_diff,
                    "final_hidden_exact": hidden_exact,
                    "final_hidden_max_abs_diff": hidden_max_abs_diff,
                    "final_hidden_rms_diff": hidden_rms_diff,
                    "sequential_final_hidden_rms": sequential_hidden_rms,
                    "tokens_seen_exact": tokens_seen_exact,
                    "sequential_route_records": sequential.routes.len(),
                    "chunk_route_records": chunk.routes.len(),
                    "route_expert_index_mismatches": route_expert_index_mismatches,
                    "route_score_max_abs_diff": route_score_max_abs_diff,
                    "final_hidden_sha256": sha256_f32(sequential_hidden),
                    "terminal_token_ids_sha256": sequential.output.terminal_topk.as_ref().map(|topk| sha256_u32(&topk.token_ids)),
                    "terminal_logit_values_sha256": sequential.output.terminal_topk.as_ref().map(|topk| sha256_f32(&topk.logit_values)),
                    "routing_trace_sha256": sha256_routes(&sequential_routes),
                },
                "sequential": {
                    "execute_ms": sequential.execute_ms,
                    "tokens_seen": sequential.output.tokens_seen,
                    "bridge": sequential.bridge,
                },
                "chunk": {
                    "execute_ms": chunk.execute_ms,
                    "tokens_seen": chunk.output.tokens_seen,
                    "bridge": chunk.bridge,
                },
            }))?
        );
        Ok(())
    }
}

#[cfg(target_os = "linux")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    probe::run()
}

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("qwen38_prompt_chunk_parity_probe requires Linux CUDA");
}
