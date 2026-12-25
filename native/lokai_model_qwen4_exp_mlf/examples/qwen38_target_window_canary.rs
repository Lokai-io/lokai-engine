#![recursion_limit = "256"]

#[cfg(target_os = "linux")]
mod canary {
    use lokai_model_qwen4_exp_core::executor::{
        Qwen4ExpChunkOutput, Qwen4ExpExecutor, Qwen4ExpSequenceState, Qwen4ExpTopology,
    };
    use lokai_model_qwen4_exp_core::PackedLinearProvider;
    use lokai_model_qwen4_exp_mlf::cuda_packed_linear_bridge::Qwen4ExpCudaPackedHostBridge;
    use lokai_model_qwen4_exp_mlf::row_exact_prefill_provider::Qwen4ExpRowExactPrefillProvider;
    use lokai_model_qwen4_exp_mlf::Qwen4ExpMlfSource;
    use serde_json::json;
    use std::error::Error;
    use std::sync::Arc;
    use std::time::Instant;

    struct OracleReceipt {
        input_tokens: Vec<u32>,
        output_tokens: Vec<u32>,
        pre_terminal_hyper: Vec<f32>,
        step_ms: Vec<f64>,
        bridge: serde_json::Value,
    }

    fn parse_token_ids(value: &str) -> Result<Vec<u32>, Box<dyn Error>> {
        let token_ids = value
            .split(',')
            .map(str::trim)
            .filter(|part| !part.is_empty())
            .map(str::parse::<u32>)
            .collect::<Result<Vec<_>, _>>()?;
        if token_ids.is_empty() {
            return Err("target-window prompt is empty".into());
        }
        Ok(token_ids)
    }

    fn top1_token(output: &Qwen4ExpChunkOutput, row: usize) -> Result<u32, Box<dyn Error>> {
        let topk = output
            .terminal_topk
            .as_ref()
            .ok_or("terminal top-k output missing")?;
        if topk.top_k != 1 || row >= topk.rows || topk.token_ids.len() != topk.rows {
            return Err(format!(
                "terminal top-k shape rows={} top_k={} ids={}",
                topk.rows,
                topk.top_k,
                topk.token_ids.len()
            )
            .into());
        }
        Ok(topk.token_ids[row])
    }

    fn bind_target(
        source: &Qwen4ExpMlfSource,
        arch: &str,
    ) -> Result<
        (
            Arc<Qwen4ExpCudaPackedHostBridge>,
            Qwen4ExpExecutor,
            Qwen4ExpTopology,
        ),
        Box<dyn Error>,
    > {
        let topology = Qwen4ExpTopology::qwen38_flash_next();
        let bridge = Arc::new(Qwen4ExpCudaPackedHostBridge::bind_for_source(
            arch,
            &source.admission_receipt().source_identity_sha256,
        )?);
        let provider = Arc::new(Qwen4ExpRowExactPrefillProvider::from_environment(
            bridge.clone(),
        ));
        let packed_provider: Arc<dyn PackedLinearProvider> = provider;
        let executor =
            Qwen4ExpExecutor::with_packed_linear_provider(topology.clone(), packed_provider)?;
        Ok((bridge, executor, topology))
    }

    fn run_oracle(
        source: &Qwen4ExpMlfSource,
        arch: &str,
        prompt: &[u32],
        rows: usize,
    ) -> Result<OracleReceipt, Box<dyn Error>> {
        let (bridge, executor, topology) = bind_target(source, arch)?;
        let mut state = Qwen4ExpSequenceState::new(topology.clone())?;
        let (prompt_output, _) = executor.execute_chunk_topk_with_routing_trace(
            source,
            prompt,
            prompt.len(),
            1,
            &mut state,
        )?;
        let mut current_token = top1_token(&prompt_output, prompt.len() - 1)?;
        let _ = bridge.release_prompt_workspaces_before_decode()?;

        let hyper_width = topology.hidden_size * topology.hc_count;
        let mut input_tokens = Vec::with_capacity(rows);
        let mut output_tokens = Vec::with_capacity(rows);
        let mut pre_terminal_hyper = Vec::with_capacity(rows * hyper_width);
        let mut step_ms = Vec::with_capacity(rows);
        for _ in 0..rows {
            input_tokens.push(current_token);
            let started = Instant::now();
            let (output, _, hyper) = executor
                .execute_chunk_topk_with_pre_terminal_hyper_for_validation(
                    source,
                    &[current_token],
                    1,
                    1,
                    &mut state,
                )?;
            step_ms.push(started.elapsed().as_secs_f64() * 1_000.0);
            if hyper.len() != hyper_width {
                return Err(format!(
                    "oracle hyper shape {} does not match {}",
                    hyper.len(),
                    hyper_width
                )
                .into());
            }
            pre_terminal_hyper.extend(hyper);
            current_token = top1_token(&output, 0)?;
            output_tokens.push(current_token);
        }
        Ok(OracleReceipt {
            input_tokens,
            output_tokens,
            pre_terminal_hyper,
            step_ms,
            bridge: serde_json::to_value(bridge.stats())?,
        })
    }

    fn compare_hyper(
        expected: &[f32],
        actual: &[f32],
    ) -> Result<serde_json::Value, Box<dyn Error>> {
        if expected.len() != actual.len() {
            return Err(format!(
                "hyper comparison shape mismatch expected={} actual={}",
                expected.len(),
                actual.len()
            )
            .into());
        }
        let mut exact_values = 0usize;
        let mut max_abs_error = 0.0f32;
        let mut squared_error = 0.0f64;
        let mut expected_squared = 0.0f64;
        for (expected, actual) in expected.iter().zip(actual) {
            exact_values += usize::from(expected.to_bits() == actual.to_bits());
            let difference = f64::from(*actual) - f64::from(*expected);
            max_abs_error = max_abs_error.max(difference.abs() as f32);
            squared_error += difference * difference;
            expected_squared += f64::from(*expected) * f64::from(*expected);
        }
        Ok(json!({
            "values": expected.len(),
            "exact_values": exact_values,
            "exact_fraction": exact_values as f64 / expected.len() as f64,
            "max_abs_error": max_abs_error,
            "relative_l2": if expected_squared == 0.0 {
                squared_error.sqrt()
            } else {
                (squared_error / expected_squared).sqrt()
            },
        }))
    }

    pub fn run() -> Result<(), Box<dyn Error>> {
        let args = std::env::args().skip(1).collect::<Vec<_>>();
        if args.len() != 3 {
            return Err("usage: qwen38_target_window_canary PACK RECEIPT TOKEN_IDS".into());
        }
        let prompt = parse_token_ids(&args[2])?;
        let rows = std::env::var("LOKAI_QWEN4EXP_TARGET_WINDOW_ROWS")
            .ok()
            .map(|value| value.parse::<usize>())
            .transpose()?
            .unwrap_or(2);
        if !(2..=16).contains(&rows) {
            return Err("target window rows must be in 2..=16".into());
        }
        let source = Qwen4ExpMlfSource::open(&args[0], &args[1])?;
        let arch = std::env::var("LOKAI_ENGINE_CUDA_NVRTC_ARCH")
            .unwrap_or_else(|_| "compute_86".to_owned());

        eprintln!("target_window:oracle_start:rows={rows}");
        let oracle_started = Instant::now();
        let oracle = run_oracle(&source, &arch, &prompt, rows)?;
        let oracle_wall_ms = oracle_started.elapsed().as_secs_f64() * 1_000.0;
        // `run_oracle` owns its bridge. It is fully dropped here before the
        // verifier binds, so provider-owned KV and graph state cannot overlap.

        eprintln!("target_window:verifier_start:rows={rows}");
        let (bridge, executor, topology) = bind_target(&source, &arch)?;
        let mut state = Qwen4ExpSequenceState::new(topology.clone())?;
        let (prompt_output, _) = executor.execute_chunk_topk_with_routing_trace(
            &source,
            &prompt,
            prompt.len(),
            1,
            &mut state,
        )?;
        let selected = top1_token(&prompt_output, prompt.len() - 1)?;
        if selected != oracle.input_tokens[0] {
            return Err(format!(
                "fresh verifier prompt token mismatch oracle={} verifier={selected}",
                oracle.input_tokens[0]
            )
            .into());
        }
        let released_bytes = bridge.release_prompt_workspaces_before_decode()?;
        let bridge_before = serde_json::to_value(bridge.stats())?;
        let window_started = Instant::now();
        let (window_output, _, window_hyper) = executor
            .execute_chunk_topk_with_pre_terminal_hyper_for_validation(
                &source,
                &oracle.input_tokens,
                rows,
                1,
                &mut state,
            )?;
        let window_ms = window_started.elapsed().as_secs_f64() * 1_000.0;
        let output_tokens = (0..rows)
            .map(|row| top1_token(&window_output, row))
            .collect::<Result<Vec<_>, _>>()?;
        let baseline_ms = oracle.step_ms.iter().sum::<f64>();
        let tokens_exact = output_tokens == oracle.output_tokens;
        let hyper_comparison = compare_hyper(&oracle.pre_terminal_hyper, &window_hyper)?;
        let hyper_exact = hyper_comparison["exact_values"].as_u64()
            == Some(oracle.pre_terminal_hyper.len() as u64);

        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "schema": "lokai.qwen38-flash-next.target-window-isolated.v1",
                "status": "complete",
                "runtime_admission": false,
                "promotion_allowed": false,
                "rows": rows,
                "prompt_tokens": prompt.len(),
                "input_tokens": oracle.input_tokens,
                "expected_output_tokens": oracle.output_tokens,
                "output_tokens": output_tokens,
                "exact": tokens_exact && hyper_exact,
                "tokens_exact": tokens_exact,
                "hyper_exact": hyper_exact,
                "hyper_comparison": hyper_comparison,
                "timing_ms": {
                    "oracle_process_wall": oracle_wall_ms,
                    "sequential_steps": baseline_ms,
                    "sequential_step_ms": oracle.step_ms,
                    "window": window_ms,
                },
                "throughput": {
                    "sequential_rows_per_second": rows as f64 * 1_000.0 / baseline_ms,
                    "window_rows_per_second": rows as f64 * 1_000.0 / window_ms,
                    "window_speedup": baseline_ms / window_ms,
                },
                "prompt_workspace_released_bytes": released_bytes,
                "oracle_bridge": oracle.bridge,
                "window_bridge_before": bridge_before,
                "window_bridge_after": bridge.stats(),
            }))?
        );
        Ok(())
    }
}

#[cfg(target_os = "linux")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    canary::run()
}

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("qwen38_target_window_canary is Linux-only");
}
