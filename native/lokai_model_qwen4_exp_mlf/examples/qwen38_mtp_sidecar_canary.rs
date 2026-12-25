#![recursion_limit = "256"]

#[cfg(target_os = "linux")]
mod canary {
    use lokai_model_qwen4_exp_core::executor::{
        Qwen4ExpExecutor, Qwen4ExpSequenceState, Qwen4ExpTopology,
    };
    use lokai_model_qwen4_exp_core::PackedLinearProvider;
    use lokai_model_qwen4_exp_mlf::cuda_packed_linear_bridge::Qwen4ExpCudaPackedHostBridge;
    use lokai_model_qwen4_exp_mlf::row_exact_prefill_provider::Qwen4ExpRowExactPrefillProvider;
    use lokai_model_qwen4_exp_mlf::Qwen4ExpMlfSource;
    use serde_json::json;
    use std::collections::BTreeSet;
    use std::error::Error;
    use std::ffi::OsString;
    use std::path::Path;
    use std::sync::Arc;
    use std::time::Instant;

    struct EnvironmentRestore {
        saved: Vec<(&'static str, Option<OsString>)>,
    }

    impl EnvironmentRestore {
        fn mtp_generic_control() -> Self {
            let removed = [
                "LOKAI_QWEN4EXP_CUDA_EXPERT_RESIDENCY_PROFILE",
                "LOKAI_QWEN4EXP_CUDA_EXPERT_RESIDENCY_GLOBAL_SLOTS",
            ];
            let disabled = [
                "LOKAI_QWEN4EXP_CUDA_ATTENTION_FFN_ENTRY_FUSION",
                "LOKAI_QWEN4EXP_CUDA_ATTENTION_FFN_ENTRY_WIDE_ROWS",
                "LOKAI_QWEN4EXP_CUDA_FULL_LAYER_DEVICE_LEASE",
                "LOKAI_QWEN4EXP_CUDA_CROSS_LAYER_DEVICE_STATE",
                "LOKAI_QWEN4EXP_CUDA_FULL_ATTENTION_DEVICE_LEASE",
                "LOKAI_QWEN4EXP_CUDA_FULL_ATTENTION_PROMPT_BATCH_LEASE",
                "LOKAI_QWEN4EXP_CUDA_PROMPT_BATCH_LEASE_ROWS",
                "LOKAI_QWEN4EXP_CUDA_MOE_ROW_BATCH_STAGING",
                "LOKAI_QWEN4EXP_CUDA_MOE_ROW_BATCH_PACKED_STAGING",
                "LOKAI_QWEN4EXP_CUDA_DEVICE_ATTENTION_INJECTION_LEASE",
                "LOKAI_QWEN4EXP_CUDA_TERMINAL_DEVICE_ISLAND",
                "LOKAI_QWEN4EXP_CUDA_DEVICE_ROUTER_HANDOFF",
                "LOKAI_QWEN4EXP_CUDA_DEVICE_ROUTER_TOPK",
                "LOKAI_QWEN4EXP_CUDA_ROUTER_ROW_BATCH_DEVICE_TOPK",
                "LOKAI_QWEN4EXP_CUDA_ROUTER_ROW_BATCH_CONTIGUOUS_INPUT",
                "LOKAI_QWEN4EXP_CUDA_DEVICE_EXPERT_CATALOG",
                "LOKAI_QWEN4EXP_CUDA_DEVICE_EXPERT_CATALOG_TOPK_REUSE",
                "LOKAI_QWEN4EXP_CUDA_COMPLETE_MOE_DEVICE_SHARED_GATE_FINALIZE",
                "LOKAI_QWEN4EXP_CUDA_Q3_Q4_K_PB1_ATTENTION_OUTPUT",
                "LOKAI_QWEN4EXP_CUDA_IQ4_XS_PB1_ATTENTION",
            ];
            let mut saved = Vec::with_capacity(removed.len() + disabled.len());
            for name in removed {
                saved.push((name, std::env::var_os(name)));
                std::env::remove_var(name);
            }
            for name in disabled {
                saved.push((name, std::env::var_os(name)));
                std::env::set_var(name, "0");
            }
            Self { saved }
        }
    }

    impl Drop for EnvironmentRestore {
        fn drop(&mut self) {
            for (name, value) in self.saved.drain(..).rev() {
                if let Some(value) = value {
                    std::env::set_var(name, value);
                } else {
                    std::env::remove_var(name);
                }
            }
        }
    }

    fn top1_token(
        output: &lokai_model_qwen4_exp_core::executor::Qwen4ExpChunkOutput,
        row: usize,
    ) -> Result<u32, Box<dyn Error>> {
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

    fn f32_fingerprint(values: &[f32]) -> String {
        let fingerprint = values.iter().fold(0xcbf2_9ce4_8422_2325u64, |hash, value| {
            hash.wrapping_mul(0x0000_0100_0000_01b3) ^ u64::from(value.to_bits())
        });
        format!("{fingerprint:016x}")
    }

    fn compare_f32_rows(
        expected: &[f32],
        actual: &[f32],
        rows: usize,
        width: usize,
    ) -> Result<serde_json::Value, Box<dyn Error>> {
        let values = rows
            .checked_mul(width)
            .ok_or("row comparison geometry overflow")?;
        if expected.len() != values || actual.len() != values {
            return Err(format!(
                "row comparison shape mismatch expected={} actual={} rows={} width={}",
                expected.len(),
                actual.len(),
                rows,
                width
            )
            .into());
        }

        let mut row_receipts = Vec::with_capacity(rows);
        let mut total_exact = 0usize;
        let mut total_abs_error = 0.0f64;
        let mut total_squared_error = 0.0f64;
        let mut total_expected_squared = 0.0f64;
        let mut total_dot = 0.0f64;
        let mut total_actual_squared = 0.0f64;
        let mut total_max_abs_error = 0.0f32;
        let mut total_max_abs_index = 0usize;
        for row in 0..rows {
            let start = row * width;
            let expected_row = &expected[start..start + width];
            let actual_row = &actual[start..start + width];
            let mut exact = 0usize;
            let mut abs_error_sum = 0.0f64;
            let mut squared_error_sum = 0.0f64;
            let mut expected_squared_sum = 0.0f64;
            let mut actual_squared_sum = 0.0f64;
            let mut dot = 0.0f64;
            let mut max_abs_error = 0.0f32;
            let mut max_abs_index = 0usize;
            for (index, (expected_value, actual_value)) in
                expected_row.iter().zip(actual_row).enumerate()
            {
                exact += usize::from(expected_value.to_bits() == actual_value.to_bits());
                let expected_f64 = f64::from(*expected_value);
                let actual_f64 = f64::from(*actual_value);
                let difference = actual_f64 - expected_f64;
                let absolute = difference.abs();
                abs_error_sum += absolute;
                squared_error_sum += difference * difference;
                expected_squared_sum += expected_f64 * expected_f64;
                actual_squared_sum += actual_f64 * actual_f64;
                dot += expected_f64 * actual_f64;
                if absolute as f32 > max_abs_error {
                    max_abs_error = absolute as f32;
                    max_abs_index = index;
                }
            }
            let rms_error = (squared_error_sum / width as f64).sqrt();
            let expected_rms = (expected_squared_sum / width as f64).sqrt();
            let cosine_similarity = if expected_squared_sum > 0.0 && actual_squared_sum > 0.0 {
                dot / (expected_squared_sum.sqrt() * actual_squared_sum.sqrt())
            } else {
                0.0
            };
            row_receipts.push(json!({
                "row": row,
                "exact_values": exact,
                "exact_fraction": exact as f64 / width as f64,
                "mean_absolute_error": abs_error_sum / width as f64,
                "rms_error": rms_error,
                "expected_rms": expected_rms,
                "normalized_rms_error": if expected_rms > 0.0 { rms_error / expected_rms } else { 0.0 },
                "cosine_similarity": cosine_similarity,
                "max_absolute_error": max_abs_error,
                "max_absolute_error_index": max_abs_index,
                "expected_fingerprint": f32_fingerprint(expected_row),
                "actual_fingerprint": f32_fingerprint(actual_row),
            }));
            total_exact += exact;
            total_abs_error += abs_error_sum;
            total_squared_error += squared_error_sum;
            total_expected_squared += expected_squared_sum;
            total_actual_squared += actual_squared_sum;
            total_dot += dot;
            if max_abs_error > total_max_abs_error {
                total_max_abs_error = max_abs_error;
                total_max_abs_index = start + max_abs_index;
            }
        }
        let total_rms_error = (total_squared_error / values as f64).sqrt();
        let total_expected_rms = (total_expected_squared / values as f64).sqrt();
        let total_cosine_similarity = if total_expected_squared > 0.0 && total_actual_squared > 0.0
        {
            total_dot / (total_expected_squared.sqrt() * total_actual_squared.sqrt())
        } else {
            0.0
        };
        Ok(json!({
            "rows": rows,
            "width": width,
            "exact_values": total_exact,
            "exact_fraction": total_exact as f64 / values as f64,
            "mean_absolute_error": total_abs_error / values as f64,
            "rms_error": total_rms_error,
            "expected_rms": total_expected_rms,
            "normalized_rms_error": if total_expected_rms > 0.0 { total_rms_error / total_expected_rms } else { 0.0 },
            "cosine_similarity": total_cosine_similarity,
            "max_absolute_error": total_max_abs_error,
            "max_absolute_error_flat_index": total_max_abs_index,
            "expected_fingerprint": f32_fingerprint(expected),
            "actual_fingerprint": f32_fingerprint(actual),
            "row_receipts": row_receipts,
        }))
    }

    fn parse_token_sets(value: &str) -> Result<Vec<Vec<u32>>, Box<dyn Error>> {
        let token_sets = value
            .split(';')
            .map(|token_set| {
                token_set
                    .split(',')
                    .map(str::parse::<u32>)
                    .collect::<Result<Vec<_>, _>>()
            })
            .collect::<Result<Vec<_>, _>>()?;
        if token_sets.is_empty() || token_sets.iter().any(Vec::is_empty) {
            return Err("MTP canary requires non-empty semicolon-delimited token sets".into());
        }
        Ok(token_sets)
    }

    fn run_hybrid_oracle(
        source: &Qwen4ExpMlfSource,
        arch: &str,
        token_ids: &[u32],
    ) -> Result<(), Box<dyn Error>> {
        let target_topology = Qwen4ExpTopology::qwen38_flash_next();
        let target_bridge = Arc::new(Qwen4ExpCudaPackedHostBridge::bind_for_source(
            arch,
            &source.admission_receipt().source_identity_sha256,
        )?);
        let target_provider: Arc<dyn PackedLinearProvider> = Arc::new(
            Qwen4ExpRowExactPrefillProvider::from_environment(target_bridge.clone()),
        );
        let target_executor = Qwen4ExpExecutor::with_packed_linear_provider(
            target_topology.clone(),
            target_provider,
        )?;
        let hyper_width = target_topology.hidden_size * target_topology.hc_count;

        eprintln!("mtp_hybrid:target_start");
        let mut target_state = Qwen4ExpSequenceState::new(target_topology)?;
        let target_started = Instant::now();
        let (target_output, target_routes, target_hyper) = target_executor
            .execute_chunk_topk_with_pre_terminal_hyper_for_validation(
                source,
                token_ids,
                token_ids.len(),
                1,
                &mut target_state,
            )?;
        let target_ms = target_started.elapsed().as_secs_f64() * 1_000.0;
        let target_selected_token = top1_token(&target_output, token_ids.len() - 1)?;
        if target_hyper.len() != token_ids.len() * hyper_width {
            return Err("hybrid target hyper shape mismatch".into());
        }

        eprintln!("mtp_hybrid:verify_start");
        let verify_started = Instant::now();
        let (verification, verification_routes) = target_executor
            .execute_chunk_topk_with_routing_trace(
                source,
                &[target_selected_token],
                1,
                1,
                &mut target_state,
            )?;
        let verify_ms = verify_started.elapsed().as_secs_f64() * 1_000.0;
        let target_verified_draft = top1_token(&verification, 0)?;
        let target_bridge_receipt = serde_json::to_value(target_bridge.stats())?;

        // The qualified target cache consumes nearly the full RTX 3090. Its
        // outputs are sealed above, so release it before binding the Q4 MTP
        // correctness lane rather than measuring an artificial OOM boundary.
        drop(target_executor);
        drop(target_bridge);

        let generic_environment = EnvironmentRestore::mtp_generic_control();
        let mtp_bridge = Arc::new(Qwen4ExpCudaPackedHostBridge::bind_for_source(
            arch,
            &source.admission_receipt().source_identity_sha256,
        )?);
        drop(generic_environment);
        let mtp_provider: Arc<dyn PackedLinearProvider> = Arc::new(
            Qwen4ExpRowExactPrefillProvider::from_environment(mtp_bridge.clone()),
        );
        let mtp_topology = Qwen4ExpTopology::qwen38_flash_next_mtp();
        let mtp_executor =
            Qwen4ExpExecutor::with_packed_linear_provider(mtp_topology.clone(), mtp_provider)?;
        let mtp_source = source.mtp_runtime_source()?;

        let mut mtp_prompt_target_hyper = vec![0.0f32; target_hyper.len()];
        if token_ids.len() > 1 {
            let shifted_values = (token_ids.len() - 1) * hyper_width;
            mtp_prompt_target_hyper[hyper_width..hyper_width + shifted_values]
                .copy_from_slice(&target_hyper[..shifted_values]);
        }
        let mtp_prompt_embeddings = source.mtp_token_embeddings_f32(token_ids)?;
        let mtp_prompt_prefc_started = Instant::now();
        let mtp_prompt_input = mtp_executor.execute_mtp_prefc(
            &mtp_prompt_embeddings,
            &mtp_prompt_target_hyper,
            token_ids.len(),
            source.mtp_prefc_weights()?,
        )?;
        let mtp_prompt_prefc_ms = mtp_prompt_prefc_started.elapsed().as_secs_f64() * 1_000.0;
        let mut mtp_state = Qwen4ExpSequenceState::new(mtp_topology)?;
        eprintln!("mtp_hybrid:mtp_prompt_start");
        let mtp_prompt_started = Instant::now();
        let (_mtp_prompt_output, mtp_prompt_routes) = mtp_executor
            .execute_hyper_chunk_topk_with_routing_trace(
                &mtp_source,
                token_ids,
                &mtp_prompt_input.hyper_states,
                1,
                1,
                &mut mtp_state,
            )?;
        let mtp_prompt_body_ms = mtp_prompt_started.elapsed().as_secs_f64() * 1_000.0;

        let selected_embedding = source.mtp_token_embeddings_f32(&[target_selected_token])?;
        let last_target_hyper = &target_hyper[target_hyper.len() - hyper_width..];
        let mtp_draft_prefc_started = Instant::now();
        let mtp_input = mtp_executor.execute_mtp_prefc(
            &selected_embedding,
            last_target_hyper,
            1,
            source.mtp_prefc_weights()?,
        )?;
        let mtp_draft_prefc_ms = mtp_draft_prefc_started.elapsed().as_secs_f64() * 1_000.0;
        eprintln!("mtp_hybrid:mtp_draft_start");
        let mtp_started = Instant::now();
        let (mtp_output, mtp_routes) = mtp_executor.execute_hyper_chunk_topk_with_routing_trace(
            &mtp_source,
            &[target_selected_token],
            &mtp_input.hyper_states,
            1,
            1,
            &mut mtp_state,
        )?;
        let mtp_body_ms = mtp_started.elapsed().as_secs_f64() * 1_000.0;
        let draft_token = top1_token(&mtp_output, 0)?;
        let accepted = draft_token == target_verified_draft;
        eprintln!("mtp_hybrid:complete:{accepted}");

        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "schema": "lokai.qwen38-flash-next.mtp-hybrid-oracle.v1",
                "status": "complete",
                "runtime_admission": false,
                "promotion_allowed": false,
                "target_lane": "qualified_fast_k",
                "mtp_lane": "format_generic_precision_control",
                "source_identity_sha256": source.admission_receipt().source_identity_sha256,
                "prompt_token_ids": token_ids,
                "tokens": {
                    "target_selected": target_selected_token,
                    "target_verified_draft": target_verified_draft,
                    "mtp_draft": draft_token,
                    "accepted": accepted,
                },
                "timing_ms": {
                    "target_prompt_with_hyper_capture": target_ms,
                    "target_one_token_verification": verify_ms,
                    "mtp_prompt_prefc": mtp_prompt_prefc_ms,
                    "mtp_prompt_body": mtp_prompt_body_ms,
                    "mtp_draft_prefc": mtp_draft_prefc_ms,
                    "mtp_draft_body": mtp_body_ms,
                },
                "work": {
                    "target_prompt_route_records": target_routes.len(),
                    "verification_route_records": verification_routes.len(),
                    "mtp_prompt_route_records": mtp_prompt_routes.len(),
                    "mtp_draft_route_records": mtp_routes.len(),
                    "target_hyper_values": target_hyper.len(),
                },
                "target_bridge": target_bridge_receipt,
                "mtp_bridge": mtp_bridge.stats(),
            }))?
        );
        Ok(())
    }

    pub fn run() -> Result<(), Box<dyn Error>> {
        let args = std::env::args().skip(1).collect::<Vec<_>>();
        if args.len() != 3 {
            return Err("usage: qwen38_mtp_sidecar_canary PACK RECEIPT TOKEN_IDS".into());
        }
        let token_sets = parse_token_sets(&args[2])?;

        let source = Qwen4ExpMlfSource::open(&args[0], &args[1])?;
        let arch = std::env::var("LOKAI_ENGINE_CUDA_NVRTC_ARCH")
            .unwrap_or_else(|_| "compute_86".to_owned());
        if matches!(
            std::env::var("LOKAI_QWEN4EXP_MTP_HYBRID_ORACLE").as_deref(),
            Ok("1" | "true" | "on")
        ) {
            if token_sets.len() != 1 {
                return Err("MTP hybrid oracle requires exactly one token set".into());
            }
            return run_hybrid_oracle(&source, &arch, &token_sets[0]);
        }
        if token_sets.len() != 1 {
            return Err(
                "MTP shared-bridge canary requires one token set per process; bridge KV state is sequence scoped"
                    .into(),
            );
        }
        let mtp_candidate_override_root = std::env::var("LOKAI_QWEN4EXP_MTP_SOURCE_CANDIDATE_ROOT")
            .ok()
            .filter(|value| !value.trim().is_empty());
        let mtp_source_override = mtp_candidate_override_root
            .as_deref()
            .map(|root| {
                let root = Path::new(root);
                Qwen4ExpMlfSource::open(root.join("pack"), root.join("author_receipt.json"))
            })
            .transpose()?;
        let mtp_weight_source = mtp_source_override.as_ref().unwrap_or(&source);
        let target_topology = Qwen4ExpTopology::qwen38_flash_next();
        let target_bridge = Arc::new(Qwen4ExpCudaPackedHostBridge::bind_for_source(
            &arch,
            &source.admission_receipt().source_identity_sha256,
        )?);
        let row_exact_provider = Arc::new(Qwen4ExpRowExactPrefillProvider::from_environment(
            target_bridge.clone(),
        ));
        let target_provider: Arc<dyn PackedLinearProvider> = row_exact_provider.clone();
        let target_executor = Qwen4ExpExecutor::with_packed_linear_provider(
            target_topology.clone(),
            target_provider,
        )?;
        // Target and MTP share one physical cache, but their logical expert
        // catalogs use disjoint layer domains so an MTP row cannot alias a
        // target row with the same model-local layer index.
        let mtp_bridge = target_bridge.clone();
        let mtp_provider: Arc<dyn PackedLinearProvider> = row_exact_provider;
        let mtp_topology = Qwen4ExpTopology::qwen38_flash_next_mtp();
        let mtp_executor =
            Qwen4ExpExecutor::with_packed_linear_provider(mtp_topology.clone(), mtp_provider)?;
        let mtp_source = mtp_weight_source.mtp_runtime_source()?;
        let hyper_width = target_topology.hidden_size * target_topology.hc_count;
        let bridge_after_bind = serde_json::to_value(target_bridge.stats())?;
        let mtp_draft_replay_probe_count = std::env::var("LOKAI_QWEN4EXP_MTP_DRAFT_REPLAY_PROBES")
            .ok()
            .map(|value| value.parse::<usize>())
            .transpose()?
            .unwrap_or(0);
        if mtp_draft_replay_probe_count > 8 {
            return Err("MTP draft replay probes must not exceed 8".into());
        }
        let target_replay_probe_count = std::env::var("LOKAI_QWEN4EXP_TARGET_REPLAY_PROBES")
            .ok()
            .map(|value| value.parse::<usize>())
            .transpose()?
            .unwrap_or(0);
        if target_replay_probe_count > 8 {
            return Err("target replay probes must not exceed 8".into());
        }
        let pair_verify_probe_enabled = matches!(
            std::env::var("LOKAI_QWEN4EXP_MTP_PAIR_VERIFY_CANARY")
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase()
                .as_str(),
            "1" | "true" | "yes" | "on"
        );
        let pair_replay_probe_count = std::env::var("LOKAI_QWEN4EXP_MTP_PAIR_REPLAY_PROBES")
            .ok()
            .map(|value| value.parse::<usize>())
            .transpose()?
            .unwrap_or(0);
        if pair_replay_probe_count > 8 {
            return Err("MTP pair replay probes must not exceed 8".into());
        }
        if pair_replay_probe_count > 0 && !pair_verify_probe_enabled {
            return Err("MTP pair replay probes require pair verification".into());
        }
        let target_window_rows = std::env::var("LOKAI_QWEN4EXP_MTP_TARGET_WINDOW_ROWS")
            .ok()
            .map(|value| value.parse::<usize>())
            .transpose()?
            .unwrap_or(0);
        if target_window_rows != 0 && !(2..=16).contains(&target_window_rows) {
            return Err("MTP target verifier window rows must be 0 or 2..=16".into());
        }
        let target_window_single_pass = matches!(
            std::env::var("LOKAI_QWEN4EXP_MTP_TARGET_WINDOW_SINGLE_PASS")
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase()
                .as_str(),
            "1" | "true" | "yes" | "on"
        );
        let iterative_decode_steps = std::env::var("LOKAI_QWEN4EXP_MTP_ITERATIVE_STEPS")
            .ok()
            .map(|value| value.parse::<usize>())
            .transpose()?
            .unwrap_or(0);
        if iterative_decode_steps > 32 {
            return Err("MTP iterative decode steps must not exceed 32".into());
        }
        let target_device_hyper_enabled = matches!(
            std::env::var("LOKAI_QWEN4EXP_MTP_TARGET_DEVICE_HYPER_CANARY")
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase()
                .as_str(),
            "1" | "true" | "yes" | "on"
        );
        let hotpath_routing_trace_enabled = !matches!(
            std::env::var("LOKAI_QWEN4EXP_MTP_HOTPATH_ROUTING_TRACE")
                .unwrap_or_else(|_| "1".to_owned())
                .trim()
                .to_ascii_lowercase()
                .as_str(),
            "0" | "false" | "no" | "off"
        );
        let recursive_chain_drafts = std::env::var("LOKAI_QWEN4EXP_MTP_RECURSIVE_CHAIN_DRAFTS")
            .ok()
            .map(|value| value.parse::<usize>())
            .transpose()?
            .unwrap_or(0);
        if recursive_chain_drafts > 15 {
            return Err("MTP recursive chain drafts must not exceed 15".into());
        }
        if iterative_decode_steps > 0
            && (mtp_draft_replay_probe_count > 0
                || target_replay_probe_count > 0
                || pair_verify_probe_enabled
                || target_window_rows > 0
                || recursive_chain_drafts > 0)
        {
            return Err(
                "MTP iterative decode cannot share sequence state with replay, pair, or window probes"
                    .into(),
            );
        }
        if recursive_chain_drafts > 0
            && (mtp_draft_replay_probe_count > 0
                || target_replay_probe_count > 0
                || pair_verify_probe_enabled
                || target_window_rows > 0)
        {
            return Err(
                "MTP recursive chain cannot share sequence state with replay, pair, or window probes"
                    .into(),
            );
        }
        let mut cases = Vec::with_capacity(token_sets.len());
        let mut accepted_count = 0usize;
        let mut total_target_ms = 0.0f64;
        let mut total_mtp_prompt_prefc_ms = 0.0f64;
        let mut total_mtp_prompt_body_ms = 0.0f64;
        let mut total_mtp_draft_prefc_ms = 0.0f64;
        let mut total_mtp_draft_body_ms = 0.0f64;
        let mut total_verify_ms = 0.0f64;

        for (case_index, token_ids) in token_sets.iter().enumerate() {
            eprintln!("mtp_canary_case:{case_index}:target_start");
            let mut target_state = Qwen4ExpSequenceState::new(target_topology.clone())?;
            let target_started = Instant::now();
            let (target_output, target_routes, target_hyper) = target_executor
                .execute_chunk_topk_with_pre_terminal_hyper_for_validation(
                    &source,
                    token_ids,
                    token_ids.len(),
                    1,
                    &mut target_state,
                )?;
            let target_ms = target_started.elapsed().as_secs_f64() * 1_000.0;
            let bridge_after_target_prompt = serde_json::to_value(target_bridge.stats())?;
            let target_selected_token = top1_token(&target_output, token_ids.len() - 1)?;
            if target_hyper.len() != token_ids.len() * hyper_width {
                return Err(format!(
                    "target hyper shape {} does not match full prompt {}",
                    target_hyper.len(),
                    token_ids.len() * hyper_width
                )
                .into());
            }
            let last_target_hyper = &target_hyper[target_hyper.len() - hyper_width..];
            let selected_embedding =
                mtp_weight_source.mtp_token_embeddings_f32(&[target_selected_token])?;

            let target_prompt_workspace_released_bytes = if matches!(
                std::env::var("LOKAI_QWEN4EXP_MTP_RELEASE_TARGET_PROMPT_WORKSPACES")
                    .unwrap_or_default()
                    .trim()
                    .to_ascii_lowercase()
                    .as_str(),
                "1" | "true" | "yes" | "on"
            ) {
                target_bridge
                    .release_prompt_workspaces_before_decode()
                    .map_err(std::io::Error::other)?
            } else {
                0
            };

            // Seal the target's exact next-token decision before loading MTP
            // state. This avoids an artificial target-plus-draft workspace
            // peak while preserving the target prompt position for MTP.
            eprintln!("mtp_canary_case:{case_index}:verify_start");
            let verify_started = Instant::now();
            let (
                verification,
                verification_routes,
                verification_hyper,
                verify_execution_ms,
                verify_materialize_ms,
            ) = if target_device_hyper_enabled {
                let execution_started = Instant::now();
                let (output, routes, retained) = target_executor
                    .execute_chunk_topk_with_pre_terminal_device_state_for_validation(
                        &source,
                        &[target_selected_token],
                        1,
                        &mut target_state,
                    )?;
                let execution_ms = execution_started.elapsed().as_secs_f64() * 1_000.0;
                let materialize_started = Instant::now();
                let hyper = target_executor
                    .materialize_pre_terminal_device_state_for_validation(retained)?;
                let materialize_ms = materialize_started.elapsed().as_secs_f64() * 1_000.0;
                (output, routes, hyper, execution_ms, materialize_ms)
            } else {
                let execution_started = Instant::now();
                let (output, routes, hyper) = target_executor
                    .execute_chunk_topk_with_pre_terminal_hyper_for_validation(
                        &source,
                        &[target_selected_token],
                        1,
                        1,
                        &mut target_state,
                    )?;
                (
                    output,
                    routes,
                    hyper,
                    execution_started.elapsed().as_secs_f64() * 1_000.0,
                    0.0,
                )
            };
            let verify_ms = verify_started.elapsed().as_secs_f64() * 1_000.0;
            if verification_hyper.len() != hyper_width {
                return Err(format!(
                    "target verification hyper shape {} does not match {}",
                    verification_hyper.len(),
                    hyper_width
                )
                .into());
            }
            let bridge_after_target_verification = serde_json::to_value(target_bridge.stats())?;
            let target_verified_draft = top1_token(&verification, 0)?;
            let mut target_replay_probes = Vec::with_capacity(target_replay_probe_count);
            for probe_index in 0..target_replay_probe_count {
                let bridge_before = serde_json::to_value(target_bridge.stats())?;
                let probe_started = Instant::now();
                let (probe_output, probe_routes, probe_hyper) = target_executor
                    .execute_chunk_topk_with_pre_terminal_hyper_for_validation(
                        &source,
                        &[target_selected_token],
                        1,
                        1,
                        &mut target_state,
                    )?;
                let body_ms = probe_started.elapsed().as_secs_f64() * 1_000.0;
                target_replay_probes.push(json!({
                    "probe_index": probe_index,
                    "body_ms": body_ms,
                    "token": top1_token(&probe_output, 0)?,
                    "route_records": probe_routes.len(),
                    "hyper_values": probe_hyper.len(),
                    "bridge_before": bridge_before,
                    "bridge_after": target_bridge.stats(),
                }));
            }

            // Seal the full target oracle before any MTP work touches the
            // shared bridge. Interleaving target and draft execution would
            // make the oracle observe MTP-resident recurrent/device state.
            let (recursive_expected_tokens, recursive_target_steps) = if recursive_chain_drafts > 0
            {
                let mut expected_tokens = Vec::with_capacity(recursive_chain_drafts);
                let mut target_steps = Vec::with_capacity(recursive_chain_drafts.saturating_sub(1));
                expected_tokens.push(target_verified_draft);
                for step_index in 1..recursive_chain_drafts {
                    let target_input = *expected_tokens
                        .last()
                        .ok_or("MTP recursive chain target oracle is empty")?;
                    let target_started = Instant::now();
                    let (target_output, target_routes, target_hyper) = target_executor
                        .execute_chunk_topk_with_pre_terminal_hyper_for_validation(
                            &source,
                            &[target_input],
                            1,
                            1,
                            &mut target_state,
                        )?;
                    let target_ms = target_started.elapsed().as_secs_f64() * 1_000.0;
                    if target_hyper.len() != hyper_width {
                        return Err(format!(
                                "MTP recursive target step {step_index} hyper shape {} does not match {}",
                                target_hyper.len(),
                                hyper_width
                            )
                            .into());
                    }
                    let expected_token = top1_token(&target_output, 0)?;
                    expected_tokens.push(expected_token);
                    target_steps.push(json!({
                        "step_index": step_index,
                        "input_token": target_input,
                        "expected_token": expected_token,
                        "body_ms": target_ms,
                        "route_records": target_routes.len(),
                    }));
                }
                (expected_tokens, target_steps)
            } else {
                (Vec::new(), Vec::new())
            };

            let mut mtp_state = Qwen4ExpSequenceState::new(mtp_topology.clone())?;
            let mut mtp_unique_experts = BTreeSet::new();
            let mut mtp_prompt_unique_experts = BTreeSet::new();
            let mut mtp_decode_unique_experts = BTreeSet::new();
            // Target residual q pairs with token q + 1 at MTP cache cell q.
            // The selected target token below supplies the final prompt pair.
            let mtp_prompt_tokens = &token_ids[1..];
            let mtp_prompt_hyper_values = mtp_prompt_tokens.len() * hyper_width;
            let (
                mtp_prompt_prefc_ms,
                mtp_prompt_body_ms,
                mtp_prompt_route_records,
                mtp_prompt_input_values,
            ) = if mtp_prompt_tokens.is_empty() {
                (0.0, 0.0, 0usize, 0usize)
            } else {
                let mtp_prompt_embeddings =
                    mtp_weight_source.mtp_token_embeddings_f32(mtp_prompt_tokens)?;
                let mtp_prompt_prefc_started = Instant::now();
                let mtp_prompt_input = mtp_executor.execute_mtp_prefc(
                    &mtp_prompt_embeddings,
                    &target_hyper[..mtp_prompt_hyper_values],
                    mtp_prompt_tokens.len(),
                    mtp_weight_source.mtp_prefc_weights()?,
                )?;
                let prefc_ms = mtp_prompt_prefc_started.elapsed().as_secs_f64() * 1_000.0;
                eprintln!("mtp_canary_case:{case_index}:mtp_prompt_start");
                let mtp_prompt_started = Instant::now();
                let (_mtp_prompt_output, mtp_prompt_routes) = mtp_executor
                    .execute_hyper_chunk_topk_with_routing_trace(
                        &mtp_source,
                        mtp_prompt_tokens,
                        &mtp_prompt_input.hyper_states,
                        1,
                        1,
                        &mut mtp_state,
                    )?;
                for route in &mtp_prompt_routes {
                    mtp_unique_experts.extend(route.expert_indices.iter().copied());
                    mtp_prompt_unique_experts.extend(route.expert_indices.iter().copied());
                }
                (
                    prefc_ms,
                    mtp_prompt_started.elapsed().as_secs_f64() * 1_000.0,
                    mtp_prompt_routes.len(),
                    mtp_prompt_input.hyper_states.len(),
                )
            };
            let bridge_after_mtp_prompt = serde_json::to_value(mtp_bridge.stats())?;
            let mtp_prompt_workspace_released_bytes = if matches!(
                std::env::var("LOKAI_QWEN4EXP_MTP_RELEASE_DRAFT_PROMPT_WORKSPACES")
                    .unwrap_or_default()
                    .trim()
                    .to_ascii_lowercase()
                    .as_str(),
                "1" | "true" | "yes" | "on"
            ) {
                mtp_bridge
                    .release_prompt_workspaces_before_decode()
                    .map_err(std::io::Error::other)?
            } else {
                0
            };
            if mtp_state.tokens_seen != mtp_prompt_tokens.len() {
                return Err(format!(
                    "MTP prompt position {} does not match {}",
                    mtp_state.tokens_seen,
                    mtp_prompt_tokens.len()
                )
                .into());
            }

            let mtp_draft_prefc_started = Instant::now();
            let mtp_input = mtp_executor.execute_mtp_prefc(
                &selected_embedding,
                last_target_hyper,
                1,
                mtp_weight_source.mtp_prefc_weights()?,
            )?;
            let mtp_draft_prefc_ms = mtp_draft_prefc_started.elapsed().as_secs_f64() * 1_000.0;
            eprintln!("mtp_canary_case:{case_index}:mtp_start");
            let mtp_started = Instant::now();
            let (mtp_output, mtp_routes, mtp_pre_terminal_hyper) = if recursive_chain_drafts > 0 {
                mtp_executor.execute_hyper_chunk_topk_with_pre_terminal_hyper_for_validation(
                    &mtp_source,
                    &[target_selected_token],
                    &mtp_input.hyper_states,
                    1,
                    1,
                    &mut mtp_state,
                )?
            } else {
                let (output, routes) = mtp_executor.execute_hyper_chunk_topk_with_routing_trace(
                    &mtp_source,
                    &[target_selected_token],
                    &mtp_input.hyper_states,
                    1,
                    1,
                    &mut mtp_state,
                )?;
                (output, routes, Vec::new())
            };
            let mtp_body_ms = mtp_started.elapsed().as_secs_f64() * 1_000.0;
            for route in &mtp_routes {
                mtp_unique_experts.extend(route.expert_indices.iter().copied());
                mtp_decode_unique_experts.extend(route.expert_indices.iter().copied());
            }
            let bridge_after_mtp_draft = serde_json::to_value(mtp_bridge.stats())?;
            let draft_token = top1_token(&mtp_output, 0)?;
            let accepted = target_verified_draft == draft_token;
            let recursive_chain = if recursive_chain_drafts > 0 {
                if mtp_pre_terminal_hyper.len() != hyper_width {
                    return Err(format!(
                        "MTP recursive chain hyper shape {} does not match {}",
                        mtp_pre_terminal_hyper.len(),
                        hyper_width
                    )
                    .into());
                }
                let mut draft_tokens = Vec::with_capacity(recursive_chain_drafts);
                let mut draft_steps = Vec::with_capacity(recursive_chain_drafts.saturating_sub(1));
                let mut current_draft_token = draft_token;
                let mut current_mtp_hyper = mtp_pre_terminal_hyper;
                draft_tokens.push(draft_token);

                for step_index in 1..recursive_chain_drafts {
                    let embedding =
                        mtp_weight_source.mtp_token_embeddings_f32(&[current_draft_token])?;
                    let prefc_started = Instant::now();
                    let input = mtp_executor.execute_mtp_prefc(
                        &embedding,
                        &current_mtp_hyper,
                        1,
                        mtp_weight_source.mtp_prefc_weights()?,
                    )?;
                    let prefc_ms = prefc_started.elapsed().as_secs_f64() * 1_000.0;
                    let body_started = Instant::now();
                    let (output, routes, next_mtp_hyper) = mtp_executor
                        .execute_hyper_chunk_topk_with_pre_terminal_hyper_for_validation(
                            &mtp_source,
                            &[current_draft_token],
                            &input.hyper_states,
                            1,
                            1,
                            &mut mtp_state,
                        )?;
                    let body_ms = body_started.elapsed().as_secs_f64() * 1_000.0;
                    if next_mtp_hyper.len() != hyper_width {
                        return Err(format!(
                            "MTP recursive chain step {step_index} hyper shape {} does not match {}",
                            next_mtp_hyper.len(),
                            hyper_width
                        )
                        .into());
                    }
                    current_draft_token = top1_token(&output, 0)?;
                    current_mtp_hyper = next_mtp_hyper;
                    draft_tokens.push(current_draft_token);
                    draft_steps.push(json!({
                        "step_index": step_index,
                        "input_token": draft_tokens[step_index - 1],
                        "draft_token": current_draft_token,
                        "prefc_ms": prefc_ms,
                        "body_ms": body_ms,
                        "route_records": routes.len(),
                    }));
                }

                let accepted_prefix = draft_tokens
                    .iter()
                    .zip(recursive_expected_tokens.iter())
                    .take_while(|(draft, expected)| draft == expected)
                    .count();
                json!({
                    "requested_drafts": recursive_chain_drafts,
                    "completed_drafts": draft_tokens.len(),
                    "draft_tokens": draft_tokens,
                    "expected_tokens": recursive_expected_tokens,
                    "accepted_prefix": accepted_prefix,
                    "all_drafts_accepted": accepted_prefix == recursive_chain_drafts,
                    "draft_steps": draft_steps,
                    "target_steps": recursive_target_steps,
                })
            } else {
                serde_json::Value::Null
            };
            let mut iterative_steps = Vec::with_capacity(iterative_decode_steps);
            let mut iterative_accepted = 0usize;
            let mut iterative_mtp_prefc_ms = 0.0f64;
            let mut iterative_mtp_body_ms = 0.0f64;
            let mut iterative_target_verify_ms = 0.0f64;
            let mut iterative_target_execution_ms = 0.0f64;
            let mut iterative_target_materialize_ms = 0.0f64;
            let mut current_target_token = target_verified_draft;
            let mut current_target_hyper = verification_hyper;
            for step_index in 0..iterative_decode_steps {
                let current_embedding =
                    mtp_weight_source.mtp_token_embeddings_f32(&[current_target_token])?;
                let mtp_prefc_started = Instant::now();
                let current_mtp_input = mtp_executor.execute_mtp_prefc(
                    &current_embedding,
                    &current_target_hyper,
                    1,
                    mtp_weight_source.mtp_prefc_weights()?,
                )?;
                let mtp_prefc_ms = mtp_prefc_started.elapsed().as_secs_f64() * 1_000.0;
                let mtp_bridge_before = mtp_bridge.stats();
                let mtp_started = Instant::now();
                let (current_mtp_output, current_mtp_routes) = if hotpath_routing_trace_enabled {
                    mtp_executor.execute_hyper_chunk_topk_with_routing_trace(
                        &mtp_source,
                        &[current_target_token],
                        &current_mtp_input.hyper_states,
                        1,
                        1,
                        &mut mtp_state,
                    )?
                } else {
                    (
                        mtp_executor.execute_hyper_chunk_topk(
                            &mtp_source,
                            &[current_target_token],
                            &current_mtp_input.hyper_states,
                            1,
                            1,
                            &mut mtp_state,
                        )?,
                        Vec::new(),
                    )
                };
                let mtp_body_ms = mtp_started.elapsed().as_secs_f64() * 1_000.0;
                for route in &current_mtp_routes {
                    mtp_unique_experts.extend(route.expert_indices.iter().copied());
                    mtp_decode_unique_experts.extend(route.expert_indices.iter().copied());
                }
                let mtp_bridge_after = mtp_bridge.stats();
                let current_mtp_draft = top1_token(&current_mtp_output, 0)?;

                let target_bridge_before = target_bridge.stats();
                let target_verify_started = Instant::now();
                let (
                    current_target_output,
                    current_target_routes,
                    next_target_hyper,
                    target_execution_ms,
                    target_materialize_ms,
                ) = if target_device_hyper_enabled {
                    let execution_started = Instant::now();
                    let (output, routes, retained) = if hotpath_routing_trace_enabled {
                        target_executor
                            .execute_chunk_topk_with_pre_terminal_device_state_for_validation(
                                &source,
                                &[current_target_token],
                                1,
                                &mut target_state,
                            )?
                    } else {
                        let (output, retained) = target_executor
                            .execute_chunk_topk_with_pre_terminal_device_state(
                                &source,
                                &[current_target_token],
                                1,
                                &mut target_state,
                            )?;
                        (output, Vec::new(), retained)
                    };
                    let execution_ms = execution_started.elapsed().as_secs_f64() * 1_000.0;
                    let materialize_started = Instant::now();
                    let hyper = target_executor
                        .materialize_pre_terminal_device_state_for_validation(retained)?;
                    let materialize_ms = materialize_started.elapsed().as_secs_f64() * 1_000.0;
                    (output, routes, hyper, execution_ms, materialize_ms)
                } else {
                    let execution_started = Instant::now();
                    let (output, routes, hyper) = target_executor
                        .execute_chunk_topk_with_pre_terminal_hyper_for_validation(
                            &source,
                            &[current_target_token],
                            1,
                            1,
                            &mut target_state,
                        )?;
                    (
                        output,
                        routes,
                        hyper,
                        execution_started.elapsed().as_secs_f64() * 1_000.0,
                        0.0,
                    )
                };
                let target_verify_ms = target_verify_started.elapsed().as_secs_f64() * 1_000.0;
                let target_bridge_after = target_bridge.stats();
                if next_target_hyper.len() != hyper_width {
                    return Err(format!(
                        "iterative target hyper shape {} does not match {}",
                        next_target_hyper.len(),
                        hyper_width
                    )
                    .into());
                }
                let next_target_token = top1_token(&current_target_output, 0)?;
                let step_accepted = current_mtp_draft == next_target_token;
                iterative_accepted += usize::from(step_accepted);
                iterative_mtp_prefc_ms += mtp_prefc_ms;
                iterative_mtp_body_ms += mtp_body_ms;
                iterative_target_verify_ms += target_verify_ms;
                iterative_target_execution_ms += target_execution_ms;
                iterative_target_materialize_ms += target_materialize_ms;
                iterative_steps.push(json!({
                    "step_index": step_index,
                    "input_token": current_target_token,
                    "mtp_draft": current_mtp_draft,
                    "target_token": next_target_token,
                    "accepted": step_accepted,
                    "mtp_prefc_ms": mtp_prefc_ms,
                    "mtp_body_ms": mtp_body_ms,
                    "target_verify_ms": target_verify_ms,
                    "target_execution_ms": target_execution_ms,
                    "target_materialize_ms": target_materialize_ms,
                    "mtp_route_records": current_mtp_routes.len(),
                    "target_route_records": current_target_routes.len(),
                    "mtp_weight_upload_bytes": mtp_bridge_after
                        .packed_weight_bytes_uploaded
                        .saturating_sub(mtp_bridge_before.packed_weight_bytes_uploaded),
                    "target_weight_upload_bytes": target_bridge_after
                        .packed_weight_bytes_uploaded
                        .saturating_sub(target_bridge_before.packed_weight_bytes_uploaded),
                }));
                current_target_token = next_target_token;
                current_target_hyper = next_target_hyper;
            }
            let iterative_decode = json!({
                "requested_steps": iterative_decode_steps,
                "completed_steps": iterative_steps.len(),
                "accepted_steps": iterative_accepted,
                "rejected_steps": iterative_steps.len().saturating_sub(iterative_accepted),
                "acceptance_rate": if iterative_steps.is_empty() {
                    0.0
                } else {
                    iterative_accepted as f64 / iterative_steps.len() as f64
                },
                "aggregate_timing_ms": {
                    "mtp_prefc": iterative_mtp_prefc_ms,
                    "mtp_body": iterative_mtp_body_ms,
                    "target_verify": iterative_target_verify_ms,
                    "target_execution_before_hyper_materialization": iterative_target_execution_ms,
                    "target_hyper_materialization_after_topk": iterative_target_materialize_ms,
                    "combined": iterative_mtp_prefc_ms
                        + iterative_mtp_body_ms
                        + iterative_target_verify_ms,
                },
                "steps": iterative_steps,
            });
            let mut replay_probes = Vec::with_capacity(mtp_draft_replay_probe_count);
            for probe_index in 0..mtp_draft_replay_probe_count {
                let bridge_before = serde_json::to_value(mtp_bridge.stats())?;
                let probe_started = Instant::now();
                let (probe_output, probe_routes) = mtp_executor
                    .execute_hyper_chunk_topk_with_routing_trace(
                        &mtp_source,
                        &[target_selected_token],
                        &mtp_input.hyper_states,
                        1,
                        1,
                        &mut mtp_state,
                    )?;
                let body_ms = probe_started.elapsed().as_secs_f64() * 1_000.0;
                replay_probes.push(json!({
                    "probe_index": probe_index,
                    "body_ms": body_ms,
                    "token": top1_token(&probe_output, 0)?,
                    "route_records": probe_routes.len(),
                    "bridge_before": bridge_before,
                    "bridge_after": mtp_bridge.stats(),
                }));
            }
            let pair_verify_probe = if pair_verify_probe_enabled {
                let mut pair_state = Qwen4ExpSequenceState::new(target_topology.clone())?;
                let prompt_started = Instant::now();
                let (pair_prompt_output, pair_prompt_routes) = target_executor
                    .execute_chunk_topk_with_routing_trace(
                        &source,
                        token_ids,
                        token_ids.len(),
                        1,
                        &mut pair_state,
                    )?;
                let prompt_ms = prompt_started.elapsed().as_secs_f64() * 1_000.0;
                let pair_selected = top1_token(&pair_prompt_output, token_ids.len() - 1)?;
                if pair_selected != target_selected_token {
                    return Err("pair verifier prompt token mismatch".into());
                }
                let bridge_before = serde_json::to_value(target_bridge.stats())?;
                let verify_started = Instant::now();
                let (pair_output, pair_routes) = target_executor
                    .execute_chunk_topk_with_routing_trace(
                        &source,
                        &[target_selected_token, draft_token],
                        2,
                        1,
                        &mut pair_state,
                    )?;
                let verify_ms = verify_started.elapsed().as_secs_f64() * 1_000.0;
                let verified_draft = top1_token(&pair_output, 0)?;
                let mut replay_probes = Vec::with_capacity(pair_replay_probe_count);
                for probe_index in 0..pair_replay_probe_count {
                    let bridge_before = serde_json::to_value(target_bridge.stats())?;
                    let probe_started = Instant::now();
                    let (probe_output, probe_routes) = target_executor
                        .execute_chunk_topk_with_routing_trace(
                            &source,
                            &[target_selected_token, draft_token],
                            2,
                            1,
                            &mut pair_state,
                        )?;
                    replay_probes.push(json!({
                        "probe_index": probe_index,
                        "verify_ms": probe_started.elapsed().as_secs_f64() * 1_000.0,
                        "verified_draft": top1_token(&probe_output, 0)?,
                        "next_token": top1_token(&probe_output, 1)?,
                        "route_records": probe_routes.len(),
                        "bridge_before": bridge_before,
                        "bridge_after": target_bridge.stats(),
                    }));
                }
                json!({
                    "prompt_ms": prompt_ms,
                    "verify_ms": verify_ms,
                    "prompt_route_records": pair_prompt_routes.len(),
                    "verify_route_records": pair_routes.len(),
                    "verified_draft": verified_draft,
                    "next_token": top1_token(&pair_output, 1)?,
                    "accepted": verified_draft == draft_token,
                    "replay_probes": replay_probes,
                    "bridge_before": bridge_before,
                    "bridge_after": target_bridge.stats(),
                })
            } else {
                serde_json::Value::Null
            };
            let target_window_probe = if target_window_rows > 0 {
                eprintln!("mtp_target_window:oracle_prompt_start");
                let mut oracle_state = Qwen4ExpSequenceState::new(target_topology.clone())?;
                let (oracle_prompt, oracle_prompt_routes) = target_executor
                    .execute_chunk_topk_with_routing_trace(
                        &source,
                        token_ids,
                        token_ids.len(),
                        1,
                        &mut oracle_state,
                    )?;
                let oracle_selected = top1_token(&oracle_prompt, token_ids.len() - 1)?;
                if oracle_selected != target_selected_token {
                    return Err(format!(
                        "target window oracle prompt token mismatch:target={target_selected_token}:oracle={oracle_selected}"
                    )
                    .into());
                }
                let mut window_inputs = Vec::with_capacity(target_window_rows);
                let mut expected_outputs = Vec::with_capacity(target_window_rows);
                let mut expected_pre_terminal_hyper =
                    Vec::with_capacity(target_window_rows * hyper_width);
                let mut baseline_first_steps_ms = Vec::with_capacity(target_window_rows);
                let mut current_token = oracle_selected;
                let baseline_first_started = Instant::now();
                for step_index in 0..target_window_rows {
                    eprintln!("mtp_target_window:oracle_step:{step_index}");
                    window_inputs.push(current_token);
                    let step_started = Instant::now();
                    let (step_output, _, step_hyper) = target_executor
                        .execute_chunk_topk_with_pre_terminal_hyper_for_validation(
                            &source,
                            &[current_token],
                            1,
                            1,
                            &mut oracle_state,
                        )?;
                    if step_hyper.len() != hyper_width {
                        return Err(format!(
                            "target window oracle hyper shape {} does not match {}",
                            step_hyper.len(),
                            hyper_width
                        )
                        .into());
                    }
                    expected_pre_terminal_hyper.extend(step_hyper);
                    baseline_first_steps_ms.push(step_started.elapsed().as_secs_f64() * 1_000.0);
                    current_token = top1_token(&step_output, 0)?;
                    expected_outputs.push(current_token);
                }
                let baseline_first_ms = baseline_first_started.elapsed().as_secs_f64() * 1_000.0;

                let run_window = |label: &str| -> Result<serde_json::Value, Box<dyn Error>> {
                    eprintln!("mtp_target_window:{label}:prompt_start");
                    let mut state = Qwen4ExpSequenceState::new(target_topology.clone())?;
                    let (prompt_output, prompt_routes) = target_executor
                        .execute_chunk_topk_with_routing_trace(
                            &source,
                            token_ids,
                            token_ids.len(),
                            1,
                            &mut state,
                        )?;
                    if top1_token(&prompt_output, token_ids.len() - 1)? != target_selected_token {
                        return Err(format!("target window {label} prompt token mismatch").into());
                    }
                    let bridge_before = target_bridge.stats();
                    eprintln!("mtp_target_window:{label}:body_start");
                    let started = Instant::now();
                    let (output, routes, window_hyper) = target_executor
                        .execute_chunk_topk_with_pre_terminal_hyper_for_validation(
                            &source,
                            &window_inputs,
                            target_window_rows,
                            1,
                            &mut state,
                        )?;
                    let elapsed_ms = started.elapsed().as_secs_f64() * 1_000.0;
                    let bridge_after = target_bridge.stats();
                    let output_tokens = (0..target_window_rows)
                        .map(|row| top1_token(&output, row))
                        .collect::<Result<Vec<_>, _>>()?;
                    let pre_terminal_hyper_comparison = compare_f32_rows(
                        &expected_pre_terminal_hyper,
                        &window_hyper,
                        target_window_rows,
                        hyper_width,
                    )?;
                    Ok(json!({
                        "label": label,
                        "elapsed_ms": elapsed_ms,
                        "effective_rows_per_second": target_window_rows as f64 * 1_000.0 / elapsed_ms,
                        "prompt_route_records": prompt_routes.len(),
                        "verify_route_records": routes.len(),
                        "output_tokens": output_tokens,
                        "exact": output_tokens == expected_outputs,
                        "pre_terminal_hyper_comparison": pre_terminal_hyper_comparison,
                        "weight_upload_bytes": bridge_after
                            .packed_weight_bytes_uploaded
                            .saturating_sub(bridge_before.packed_weight_bytes_uploaded),
                        "bridge_before": bridge_before,
                        "bridge_after": bridge_after,
                    }))
                };

                let window_first = run_window("first")?;
                if target_window_single_pass {
                    let first_window_ms = window_first["elapsed_ms"]
                        .as_f64()
                        .ok_or("target window first elapsed time missing")?;
                    json!({
                        "window_rows": target_window_rows,
                        "single_pass": true,
                        "oracle_prompt_route_records": oracle_prompt_routes.len(),
                        "input_tokens": window_inputs,
                        "expected_output_tokens": expected_outputs,
                        "baseline_first": {
                            "elapsed_ms": baseline_first_ms,
                            "step_ms": baseline_first_steps_ms,
                            "effective_rows_per_second": target_window_rows as f64 * 1_000.0 / baseline_first_ms,
                        },
                        "window_first": window_first,
                        "window_warm": serde_json::Value::Null,
                        "baseline_repeat": serde_json::Value::Null,
                        "first_window_speedup_over_first_baseline": baseline_first_ms / first_window_ms,
                        "exact": window_first["exact"] == true,
                    })
                } else {
                    let window_warm = run_window("warm")?;

                    let mut baseline_repeat_state =
                        Qwen4ExpSequenceState::new(target_topology.clone())?;
                    eprintln!("mtp_target_window:repeat:prompt_start");
                    let (baseline_repeat_prompt, baseline_repeat_prompt_routes) = target_executor
                        .execute_chunk_topk_with_routing_trace(
                        &source,
                        token_ids,
                        token_ids.len(),
                        1,
                        &mut baseline_repeat_state,
                    )?;
                    if top1_token(&baseline_repeat_prompt, token_ids.len() - 1)?
                        != target_selected_token
                    {
                        return Err("target window repeat baseline prompt token mismatch".into());
                    }
                    let baseline_repeat_bridge_before = target_bridge.stats();
                    let baseline_repeat_started = Instant::now();
                    let mut baseline_repeat_outputs = Vec::with_capacity(target_window_rows);
                    let mut baseline_repeat_pre_terminal_hyper =
                        Vec::with_capacity(target_window_rows * hyper_width);
                    let mut baseline_repeat_steps_ms = Vec::with_capacity(target_window_rows);
                    for (step_index, input_token) in window_inputs.iter().copied().enumerate() {
                        eprintln!("mtp_target_window:repeat_step:{step_index}");
                        let step_started = Instant::now();
                        let (step_output, _, step_hyper) = target_executor
                            .execute_chunk_topk_with_pre_terminal_hyper_for_validation(
                                &source,
                                &[input_token],
                                1,
                                1,
                                &mut baseline_repeat_state,
                            )?;
                        if step_hyper.len() != hyper_width {
                            return Err(format!(
                                "target window repeat hyper shape {} does not match {}",
                                step_hyper.len(),
                                hyper_width
                            )
                            .into());
                        }
                        baseline_repeat_pre_terminal_hyper.extend(step_hyper);
                        baseline_repeat_steps_ms
                            .push(step_started.elapsed().as_secs_f64() * 1_000.0);
                        baseline_repeat_outputs.push(top1_token(&step_output, 0)?);
                    }
                    let baseline_repeat_ms =
                        baseline_repeat_started.elapsed().as_secs_f64() * 1_000.0;
                    let baseline_repeat_bridge_after = target_bridge.stats();
                    let warm_window_ms = window_warm["elapsed_ms"]
                        .as_f64()
                        .ok_or("target window warm elapsed time missing")?;

                    json!({
                        "window_rows": target_window_rows,
                        "single_pass": false,
                        "oracle_prompt_route_records": oracle_prompt_routes.len(),
                        "input_tokens": window_inputs,
                        "expected_output_tokens": expected_outputs,
                        "baseline_first": {
                            "elapsed_ms": baseline_first_ms,
                            "step_ms": baseline_first_steps_ms,
                            "effective_rows_per_second": target_window_rows as f64 * 1_000.0 / baseline_first_ms,
                        },
                        "window_first": window_first,
                        "window_warm": window_warm,
                        "baseline_repeat": {
                            "elapsed_ms": baseline_repeat_ms,
                            "step_ms": baseline_repeat_steps_ms,
                            "output_tokens": baseline_repeat_outputs,
                            "exact": baseline_repeat_outputs == expected_outputs,
                            "pre_terminal_hyper_comparison": compare_f32_rows(
                                &expected_pre_terminal_hyper,
                                &baseline_repeat_pre_terminal_hyper,
                                target_window_rows,
                                hyper_width,
                            )?,
                            "effective_rows_per_second": target_window_rows as f64 * 1_000.0 / baseline_repeat_ms,
                            "prompt_route_records": baseline_repeat_prompt_routes.len(),
                            "weight_upload_bytes": baseline_repeat_bridge_after
                                .packed_weight_bytes_uploaded
                                .saturating_sub(baseline_repeat_bridge_before.packed_weight_bytes_uploaded),
                        },
                        "warm_window_speedup_over_first_baseline": baseline_first_ms / warm_window_ms,
                        "warm_window_speedup_over_repeat_baseline": baseline_repeat_ms / warm_window_ms,
                        "exact": window_first["exact"] == true
                            && window_warm["exact"] == true
                            && baseline_repeat_outputs == expected_outputs,
                    })
                }
            } else {
                serde_json::Value::Null
            };
            eprintln!("mtp_canary_case:{case_index}:complete:{accepted}");
            accepted_count += usize::from(accepted);
            total_target_ms += target_ms;
            total_mtp_prompt_prefc_ms += mtp_prompt_prefc_ms;
            total_mtp_prompt_body_ms += mtp_prompt_body_ms;
            total_mtp_draft_prefc_ms += mtp_draft_prefc_ms;
            total_mtp_draft_body_ms += mtp_body_ms;
            total_verify_ms += verify_ms;
            cases.push(json!({
                "case_index": case_index,
                "cache_state": if case_index == 0 { "cold" } else { "warm" },
                "prompt_token_ids": token_ids,
                "tokens": {
                    "target_selected": target_selected_token,
                    "mtp_draft": draft_token,
                    "target_verified_draft": target_verified_draft,
                    "accepted": accepted,
                },
                "timing_ms": {
                    "target_prompt_with_hyper_capture": target_ms,
                    "mtp_prompt_prefc": mtp_prompt_prefc_ms,
                    "mtp_prompt_body": mtp_prompt_body_ms,
                    "mtp_draft_prefc": mtp_draft_prefc_ms,
                    "mtp_draft_body": mtp_body_ms,
                    "target_one_token_verification": verify_ms,
                    "target_execution_before_hyper_materialization": verify_execution_ms,
                    "target_hyper_materialization_after_topk": verify_materialize_ms,
                },
                "work": {
                    "target_device_hyper_enabled": target_device_hyper_enabled,
                    "hotpath_routing_trace_enabled": hotpath_routing_trace_enabled,
                    "target_prompt_route_records": target_routes.len(),
                    "target_prompt_workspace_released_bytes": target_prompt_workspace_released_bytes,
                    "mtp_prompt_workspace_released_bytes": mtp_prompt_workspace_released_bytes,
                    "mtp_prompt_route_records": mtp_prompt_route_records,
                    "mtp_draft_route_records": mtp_routes.len(),
                    "mtp_unique_expert_count": mtp_unique_experts.len(),
                    "mtp_unique_experts": mtp_unique_experts,
                    "mtp_prompt_unique_expert_count": mtp_prompt_unique_experts.len(),
                    "mtp_prompt_unique_experts": mtp_prompt_unique_experts,
                    "mtp_decode_unique_expert_count": mtp_decode_unique_experts.len(),
                    "mtp_decode_unique_experts": mtp_decode_unique_experts,
                    "verification_route_records": verification_routes.len(),
                    "target_hyper_values": target_hyper.len(),
                    "mtp_prompt_input_values": mtp_prompt_input_values,
                    "mtp_input_values": mtp_input.hyper_states.len(),
                },
                "bridge_stage_snapshots": {
                    "after_bind": bridge_after_bind.clone(),
                    "after_target_prompt": bridge_after_target_prompt,
                    "after_target_verification": bridge_after_target_verification,
                    "after_mtp_prompt": bridge_after_mtp_prompt,
                    "after_mtp_draft": bridge_after_mtp_draft,
                },
                "target_replay_probes": target_replay_probes,
                "mtp_draft_replay_probes": replay_probes,
                "recursive_chain": recursive_chain,
                "pair_verify_probe": pair_verify_probe,
                "target_window_probe": target_window_probe,
                "iterative_decode": iterative_decode,
            }));
        }

        let case_count = cases.len();

        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "schema": "lokai.qwen38-flash-next.mtp-sidecar-canary.v12",
                "status": "matrix_complete",
                "runtime_admission": false,
                "promotion_allowed": false,
                "sequence_isolation": "one_shared_bridge_per_process",
                "validation_only_host_hyper_materialization": true,
                "source_identity_sha256": source.admission_receipt().source_identity_sha256,
                "target_model_id": source.admission_receipt().model_id,
                "mtp_model_id": mtp_weight_source.admission_receipt().model_id,
                "mtp_source_identity_sha256": mtp_weight_source
                    .admission_receipt()
                    .source_identity_sha256,
                "mtp_source_candidate_override": mtp_candidate_override_root,
                "summary": {
                    "case_count": case_count,
                    "accepted_count": accepted_count,
                    "rejected_count": case_count - accepted_count,
                    "acceptance_rate": accepted_count as f64 / case_count as f64,
                    "cold_cases": usize::from(case_count > 0),
                    "warm_cases": case_count.saturating_sub(1),
                },
                "aggregate_timing_ms": {
                    "target_prompt_with_hyper_capture": total_target_ms,
                    "mtp_prompt_prefc": total_mtp_prompt_prefc_ms,
                    "mtp_prompt_body": total_mtp_prompt_body_ms,
                    "mtp_draft_prefc": total_mtp_draft_prefc_ms,
                    "mtp_draft_body": total_mtp_draft_body_ms,
                    "target_one_token_verification": total_verify_ms,
                },
                "cases": cases,
                "target_bridge": target_bridge.stats(),
                "mtp_bridge": mtp_bridge.stats(),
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
    eprintln!("qwen38_mtp_sidecar_canary requires Linux CUDA");
}
