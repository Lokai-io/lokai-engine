//! Modular Qwen3.6 Q4 target plus BF16 MTP pre-FC qualification.

#![recursion_limit = "256"]

#[cfg(target_os = "linux")]
use lokai_backend_cuda::q4_q8_body_source::CudaQ4Q8BodyVariant;
#[cfg(target_os = "linux")]
use lokai_model_qwen36::{
    default_mtp_source_specs, execute_qwen35_mtp_body_for_validation,
    execute_qwen35_mtp_body_step_for_validation, execute_qwen35_mtp_prefc,
    execute_qwen35_mtp_prefc_batch, execute_qwen35_mtp_prefc_batch_device_for_validation,
    execute_qwen35_mtp_prefc_for_validation,
    execute_qwen35_mtp_prompt_body_device_ffn_for_validation,
    execute_qwen35_mtp_prompt_body_for_validation,
    execute_qwen35_mtp_prompt_body_fused_device_for_validation, open_qwen35_q4_native_owner,
    Qwen35AdaptiveCompletionContract, Qwen35MtpDeviceFfnContext, Qwen35MtpDraftAdmission,
    Qwen35MtpDraftCapContract, Qwen35MtpDraftCapWarden, Qwen35MtpDraftObservation,
    Qwen35MtpPreFcConfig, Qwen35MtpSidecar, Qwen35MtpSidecarConfig, Qwen35MtpTemporaryKv,
    Qwen35Q4MtpPreFcInputs, Qwen35Q4NativeOwnerConfig, Qwen35Q4NativeSession,
    Qwen35RuntimeActivation, QWEN35_PHASE_A_MODULE_BINDING_SCHEMA_V1,
};
#[cfg(target_os = "linux")]
use rayon::prelude::*;
#[cfg(target_os = "linux")]
use serde_json::{json, Value};
#[cfg(target_os = "linux")]
use sha2::{Digest, Sha256};
#[cfg(target_os = "linux")]
use std::env;
#[cfg(target_os = "linux")]
use std::fs::{self, File};
#[cfg(target_os = "linux")]
use std::io::Read;
#[cfg(target_os = "linux")]
use std::path::{Path, PathBuf};
#[cfg(target_os = "linux")]
use std::time::Instant;

#[cfg(target_os = "linux")]
const MODEL_ID: &str = "qwen3_6_27b_q4_k_pure";
#[cfg(target_os = "linux")]
const BACKEND_ID: &str = "cuda";
#[cfg(target_os = "linux")]
const VOCAB_SIZE: usize = 248_320;
#[cfg(target_os = "linux")]
const DEFAULT_PROMPT: &str = "248045,846,198,15666,440,6681,799,11316,25,15451,369,42371,11,799,207853,314,10679,466,799,207853,314,54020,11,321,3069,30,248046,198,248045,74455,198,248068,271,248069,271";

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("q4_mtp_prefc_canary_requires_linux_cuda");
    std::process::exit(2);
}

#[cfg(target_os = "linux")]
fn main() {
    match run() {
        Ok(receipt) => {
            let encoded = serde_json::to_string_pretty(&receipt).expect("serialize receipt");
            if let Some(path) = optional_arg("--out") {
                fs::write(&path, format!("{encoded}\n")).expect("write receipt");
            }
            println!("{encoded}");
            if !receipt.get("ok").and_then(Value::as_bool).unwrap_or(false) {
                std::process::exit(1);
            }
        }
        Err(error) => {
            eprintln!("q4_mtp_prefc_canary_failed:{error}");
            std::process::exit(2);
        }
    }
}

#[cfg(target_os = "linux")]
fn run() -> Result<Value, String> {
    let started = Instant::now();
    let runtime_payload_path = PathBuf::from(required_arg("--runtime-payload")?);
    let runtime_payload =
        fs::read(&runtime_payload_path).map_err(|error| format!("runtime_payload_read:{error}"))?;
    let mtp_pack_root = PathBuf::from(required_arg("--mtp-pack-root")?);
    let model_config_path = PathBuf::from(required_arg("--model-config")?);
    let tokenizer_path = PathBuf::from(required_arg("--tokenizer")?);
    let prompt =
        parse_ids(&optional_arg("--prompt-token-ids").unwrap_or_else(|| DEFAULT_PROMPT.into()))?;
    let include_body = has_flag("--include-body");
    let include_speed_ab = has_flag("--include-speed-ab");
    let include_prompt_synchronized_chunk = has_flag("--include-prompt-synchronized-chunk");
    let adaptive_draft_cap = has_flag("--adaptive-draft-cap");
    let persistent_adaptive_session_tokens = optional_arg("--persistent-adaptive-session-tokens")
        .map(|value| value.parse::<usize>())
        .transpose()
        .map_err(|error| format!("persistent_adaptive_session_tokens_invalid:{error}"))?
        .unwrap_or(0);
    let persistent_prompt_boundary_mtp_only = has_flag("--persistent-prompt-boundary-mtp-only");
    let target_device_profile = has_flag("--target-device-profile");
    let batched_prompt_sync = has_flag("--batched-prompt-sync");
    let device_ffn = has_flag("--device-ffn");
    let device_attention = has_flag("--device-attention");
    let device_prefc = has_flag("--device-prefc");
    let device_body = has_flag("--device-body");
    let device_recurrence = has_flag("--device-recurrence");
    let compare_device_ffn_host = has_flag("--compare-device-ffn-host");
    let compare_device_prefc_host = has_flag("--compare-device-prefc-host");
    let compare_device_body_split = has_flag("--compare-device-body-split");
    let draft_depth = optional_arg("--draft-depth")
        .map(|value| value.parse::<usize>())
        .transpose()
        .map_err(|error| format!("draft_depth_invalid:{error}"))?
        .unwrap_or(3);
    if !(1..=4).contains(&draft_depth) {
        return Err(format!(
            "draft_depth_out_of_range:{draft_depth}:expected=1..=4"
        ));
    }
    if include_speed_ab && !include_body {
        return Err("include_speed_ab_requires_include_body".into());
    }
    if include_prompt_synchronized_chunk && !include_body {
        return Err("include_prompt_synchronized_chunk_requires_include_body".into());
    }
    if adaptive_draft_cap && !include_prompt_synchronized_chunk {
        return Err("adaptive_draft_cap_requires_prompt_synchronized_chunk".into());
    }
    if persistent_adaptive_session_tokens > 64 {
        return Err(format!(
            "persistent_adaptive_session_tokens_out_of_range:{persistent_adaptive_session_tokens}:expected=0..=64"
        ));
    }
    if persistent_adaptive_session_tokens > 0
        && !(adaptive_draft_cap && batched_prompt_sync && device_body && device_recurrence)
    {
        return Err(
            "persistent_adaptive_session_requires_adaptive_batched_device_body_recurrence".into(),
        );
    }
    if persistent_prompt_boundary_mtp_only && persistent_adaptive_session_tokens == 0 {
        return Err(
            "persistent_prompt_boundary_mtp_only_requires_persistent_adaptive_session".into(),
        );
    }
    if target_device_profile && !include_prompt_synchronized_chunk {
        return Err("target_device_profile_requires_prompt_synchronized_chunk".into());
    }
    if adaptive_draft_cap && draft_depth != 3 {
        return Err(format!(
            "adaptive_draft_cap_requires_qualified_depth_three:{draft_depth}"
        ));
    }
    if batched_prompt_sync && !include_prompt_synchronized_chunk {
        return Err("batched_prompt_sync_requires_prompt_synchronized_chunk".into());
    }
    if device_ffn && !batched_prompt_sync {
        return Err("device_ffn_requires_batched_prompt_sync".into());
    }
    if compare_device_ffn_host && !device_ffn {
        return Err("compare_device_ffn_host_requires_device_ffn".into());
    }
    if device_attention && !device_ffn {
        return Err("device_attention_requires_device_ffn_context".into());
    }
    if device_prefc && !device_ffn {
        return Err("device_prefc_requires_device_ffn_context".into());
    }
    if compare_device_prefc_host && !device_prefc {
        return Err("compare_device_prefc_host_requires_device_prefc".into());
    }
    if device_body && (!device_attention || !device_ffn) {
        return Err("device_body_requires_device_attention_and_ffn".into());
    }
    if compare_device_body_split && !device_body {
        return Err("compare_device_body_split_requires_device_body".into());
    }
    if device_recurrence && !device_body {
        return Err("device_recurrence_requires_device_body".into());
    }

    let mut session = open_session(&runtime_payload, 4, "q4_mtp_prefc_canary")?;
    session.execute_prompt(&prompt)?;
    let mtp_input_materialization_started = Instant::now();
    let target = session.mtp_prefc_inputs_for_validation()?;
    let mtp_input_materialization_us = elapsed_us(mtp_input_materialization_started);

    let source_hash_started = Instant::now();
    let sources = default_mtp_source_specs(&mtp_pack_root)?;
    let source_manifest = serde_json::to_vec(&sources)
        .map_err(|error| format!("mtp_source_manifest_serialize:{error}"))?;
    let admitted_manifest_sha256: [u8; 32] = Sha256::digest(&source_manifest).into();
    let sidecar = Qwen35MtpSidecar::open(Qwen35MtpSidecarConfig {
        model_id: MODEL_ID.into(),
        pack_root: mtp_pack_root.clone(),
        admitted_manifest_sha256,
        model_config_sha256: sha256_file(&model_config_path)?,
        tokenizer_sha256: sha256_file(&tokenizer_path)?,
        sources,
    })?;
    let source_hash_and_bind_us = elapsed_us(source_hash_started);
    let projection_config = Qwen35MtpPreFcConfig {
        rms_epsilon: 1e-6,
        maximum_resident_bytes: optional_arg("--maximum-resident-bytes")
            .map(|value| value.parse::<u64>())
            .transpose()
            .map_err(|error| format!("maximum_resident_bytes_invalid:{error}"))?
            .unwrap_or(1024 * 1024 * 1024),
        reserve_bytes: optional_arg("--reserve-bytes")
            .map(|value| value.parse::<u64>())
            .transpose()
            .map_err(|error| format!("reserve_bytes_invalid:{error}"))?
            .unwrap_or(1024 * 1024 * 1024),
        source_chunk_bytes: 64 * 1024 * 1024,
    };
    let cold = execute_qwen35_mtp_prefc_for_validation(
        &sidecar,
        target.selected_token_id,
        &target.selected_token_embedding,
        &target.target_hidden_after_final_norm,
        &projection_config,
    )?;
    let warm = execute_qwen35_mtp_prefc_for_validation(
        &sidecar,
        target.selected_token_id,
        &target.selected_token_embedding,
        &target.target_hidden_after_final_norm,
        &projection_config,
    )?;
    let repeat_bits_exact = cold
        .output
        .iter()
        .zip(&warm.output)
        .all(|(left, right)| left.to_bits() == right.to_bits());
    let cold_ok = cold
        .receipt
        .get("ok")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let warm_ok = warm
        .receipt
        .get("ok")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let warm_cache_hit = warm
        .receipt
        .pointer("/projection/residency/cache_hit")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let (body, body_ok) = if include_body {
        let cold_body = execute_qwen35_mtp_body_for_validation(
            &sidecar,
            &cold.output,
            prompt.len(),
            &projection_config,
            true,
        )?;
        let warm_body = execute_qwen35_mtp_body_for_validation(
            &sidecar,
            &warm.output,
            prompt.len(),
            &projection_config,
            false,
        )?;
        let (cold_proposal, cold_proposal_head) =
            session.mtp_proposal_from_normalized_host_for_validation(&cold_body.final_norm)?;
        let (warm_proposal, warm_proposal_head) =
            session.mtp_proposal_from_normalized_host_for_validation(&warm_body.final_norm)?;
        let proposal_repeat_exact = cold_proposal.indices == warm_proposal.indices
            && cold_proposal
                .values
                .iter()
                .zip(&warm_proposal.values)
                .all(|(left, right)| left.to_bits() == right.to_bits())
            && cold_proposal.nonfinite_count == warm_proposal.nonfinite_count;
        let proposal_token_id = cold_proposal
            .indices
            .first()
            .copied()
            .ok_or_else(|| "mtp_proposal_selection_missing".to_string())?;

        let (warm_end_to_end_speed_ab, warm_end_to_end_speed_ok) = if include_speed_ab {
            let (receipt, qualified) = run_warm_end_to_end_speed_ab(
                session,
                &runtime_payload,
                &prompt,
                &sidecar,
                &target,
                &projection_config,
            )?;
            (Some(receipt), qualified)
        } else {
            drop(session);
            (None, true)
        };

        // The remaining verifier is intentionally sequential. Multiple
        // independent target owners are not part of this rung's resource contract.
        let mut target_verifier = open_session(&runtime_payload, 4, "q4_mtp_target_verifier")?;
        target_verifier.execute_prompt(&prompt)?;
        let target_verification = target_verifier.execute_cached_chunk_transaction_for_validation(
            &[target.selected_token_id, proposal_token_id],
            0,
        )?;
        let target_next = target_verification
            .verification
            .selections
            .first()
            .cloned()
            .ok_or_else(|| "mtp_target_verification_selection_missing".to_string())?;
        let target_next_token_id = target_next
            .indices
            .first()
            .copied()
            .ok_or_else(|| "mtp_target_next_selection_missing".to_string())?;
        let exact_greedy_accept = proposal_token_id == target_next_token_id;
        let target_topk_accept = target_next.indices.contains(&proposal_token_id);
        let target_cache_unchanged = target_verification.cache_rows_after
            == target_verification.checkpoint.cache_rows_before;
        let accepted_prefix_len = if exact_greedy_accept { 2 } else { 1 };
        let verify_commit = target_verifier.execute_mtp_pair_transaction_for_validation(
            target.selected_token_id,
            proposal_token_id,
        )?;
        let verify_commit_transaction = &verify_commit.transaction;
        let dynamic_acceptance_exact = verify_commit.draft_accepted == exact_greedy_accept
            && verify_commit.verify_target_token_id == target_next_token_id
            && verify_commit_transaction.accepted_prefix_len == accepted_prefix_len;
        let expected_committed_rows = verify_commit_transaction
            .checkpoint
            .cache_rows_before
            .saturating_add(accepted_prefix_len as u64);
        let committed_rows_exact =
            verify_commit_transaction.cache_rows_after == expected_committed_rows;
        let replay_selection = verify_commit_transaction
            .accepted_prefix_replay
            .as_ref()
            .and_then(|replay| replay.selections.last());
        let replay_topk_ids_exact = replay_selection
            .map(|selection| {
                selection.indices == target_next.indices
                    && selection.nonfinite_count == target_next.nonfinite_count
            })
            .unwrap_or(exact_greedy_accept);
        let replay_maximum_logit_delta = replay_selection
            .map(|selection| {
                selection
                    .values
                    .iter()
                    .zip(&target_next.values)
                    .fold(0.0f32, |maximum, (left, right)| {
                        maximum.max((*left - *right).abs())
                    })
            })
            .unwrap_or(0.0);
        let cold_body_ok = cold_body
            .receipt
            .get("ok")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let warm_body_ok = warm_body
            .receipt
            .get("ok")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let warm_body_cache_hits = warm_body
            .receipt
            .pointer("/qualification/resident_cache_hits")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let final_norm_bits_exact = cold_body
            .final_norm
            .iter()
            .zip(&warm_body.final_norm)
            .all(|(left, right)| left.to_bits() == right.to_bits());
        let body_ok = cold_body_ok
            && warm_body_ok
            && warm_body_cache_hits == 7
            && final_norm_bits_exact
            && proposal_repeat_exact
            && cold_proposal.nonfinite_count == 0
            && target_next.nonfinite_count == 0
            && target_cache_unchanged
            && committed_rows_exact
            && dynamic_acceptance_exact
            && replay_topk_ids_exact
            && warm_end_to_end_speed_ok;
        (
            Some(json!({
                "ok": body_ok,
                "cold": cold_body.receipt,
                "warm": warm_body.receipt,
                "gates": {
                    "cold_cpu_projection_references_qualified": cold_body_ok,
                    "warm_execution_qualified": warm_body_ok,
                    "warm_resident_weight_hits": warm_body_cache_hits,
                    "warm_resident_weight_hits_required": 7,
                    "cold_warm_final_norm_bits_exact": final_norm_bits_exact,
                    "cold_warm_proposal_exact": proposal_repeat_exact,
                    "proposal_nonfinite_count_zero": cold_proposal.nonfinite_count == 0,
                    "target_verification_nonfinite_count_zero": target_next.nonfinite_count == 0,
                    "target_cache_unchanged_after_verification": target_cache_unchanged,
                    "verify_commit_rows_exact": committed_rows_exact,
                    "verify_commit_dynamic_acceptance_exact": dynamic_acceptance_exact,
                    "verify_commit_replay_topk_ids_exact": replay_topk_ids_exact,
                    "warm_end_to_end_speed_qualified": warm_end_to_end_speed_ok,
                },
                "proposal": {
                    "token_id": proposal_token_id,
                    "topk_ids": cold_proposal.indices,
                    "topk_value_bits": cold_proposal.values.iter().map(|value| format!("{:08x}", value.to_bits())).collect::<Vec<_>>(),
                    "nonfinite_count": cold_proposal.nonfinite_count,
                    "shared_q4_output_head": {
                        "projection": cold_proposal_head.projection,
                        "topk_stages": cold_proposal_head.topk_stages,
                    },
                    "warm_shared_q4_output_head": {
                        "projection": warm_proposal_head.projection,
                        "topk_stages": warm_proposal_head.topk_stages,
                    },
                },
                "multi_token_target_verification_without_commit": {
                    "target_next_token_id": target_next_token_id,
                    "target_topk_ids": target_next.indices,
                    "target_topk_value_bits": target_next.values.iter().map(|value| format!("{:08x}", value.to_bits())).collect::<Vec<_>>(),
                    "proposal_exact_greedy_accept": exact_greedy_accept,
                    "proposal_in_target_topk": target_topk_accept,
                    "verification_mode": "two_row_block_major_target_body_then_full_rollback",
                    "verified_input_token_ids": [target.selected_token_id, proposal_token_id],
                    "target_cache_rows_before": target_verification.checkpoint.cache_rows_before,
                    "target_cache_rows_during_verification": target_verification.verification.cache_rows_after,
                    "target_cache_rows_after_rollback": target_verification.cache_rows_after,
                    "target_cache_unchanged_after_verification": target_cache_unchanged,
                    "verification_elapsed_us": target_verification.verification.elapsed_us,
                    "transaction_elapsed_us": target_verification.elapsed_us,
                    "rollback": {
                        "operation": target_verification.transaction_resolution.operation,
                        "state_copy_bytes": target_verification.transaction_resolution.state_copy_bytes,
                        "state_copy_count": target_verification.transaction_resolution.state_copy_count,
                        "state_copy_elapsed_us": target_verification.transaction_resolution.state_copy_elapsed_us,
                        "component_rewind_elapsed_us": target_verification.transaction_resolution.component_rewind_elapsed_us,
                    },
                    "disposable_verifier_only": true,
                    "production_target_kv_committed": false,
                },
                "verify_and_commit": {
                    "accepted_prefix_len": accepted_prefix_len,
                    "draft_accepted": exact_greedy_accept,
                    "expected_committed_rows": expected_committed_rows,
                    "committed_rows": verify_commit_transaction.cache_rows_after,
                    "committed_rows_exact": committed_rows_exact,
                    "dynamic_acceptance_exact": dynamic_acceptance_exact,
                    "transaction_operation": verify_commit_transaction.transaction_resolution.operation,
                    "accepted_prefix_replay_mode": verify_commit_transaction.accepted_prefix_replay_mode,
                    "replay_topk_ids_exact": replay_topk_ids_exact,
                    "replay_maximum_logit_delta": replay_maximum_logit_delta,
                    "replay_numeric_contract": "qualified_q8_single_token_replay_must_preserve_ordered_topk_ids_not_logit_bits",
                    "verification_elapsed_us": verify_commit_transaction.verification.elapsed_us,
                    "transaction_elapsed_us": verify_commit_transaction.elapsed_us,
                    "state_copy_bytes": verify_commit_transaction.transaction_resolution.state_copy_bytes,
                    "state_copy_count": verify_commit_transaction.transaction_resolution.state_copy_count,
                    "state_copy_elapsed_us": verify_commit_transaction.transaction_resolution.state_copy_elapsed_us,
                    "component_rewind_elapsed_us": verify_commit_transaction.transaction_resolution.component_rewind_elapsed_us,
                    "disposable_verifier_committed": true,
                    "production_route_committed": false,
                },
                "warm_end_to_end_speed_ab": warm_end_to_end_speed_ab,
            })),
            body_ok,
        )
    } else {
        (None, true)
    };
    let (prompt_synchronized_chunk, prompt_synchronized_chunk_ok) =
        if include_prompt_synchronized_chunk {
            let (receipt, qualified) = run_prompt_synchronized_chunk_probe(
                &runtime_payload,
                &prompt,
                &sidecar,
                &projection_config,
                draft_depth,
                adaptive_draft_cap,
                target_device_profile,
                batched_prompt_sync,
                device_ffn,
                device_attention,
                device_prefc,
                device_body,
                device_recurrence,
                compare_device_ffn_host,
                compare_device_prefc_host,
                compare_device_body_split,
            )?;
            (Some(receipt), qualified)
        } else {
            (None, true)
        };
    let (persistent_adaptive_session, persistent_adaptive_session_ok) =
        if persistent_adaptive_session_tokens > 0 {
            let (receipt, qualified) = run_persistent_adaptive_session_probe(
                &runtime_payload,
                &prompt,
                &sidecar,
                &projection_config,
                draft_depth,
                persistent_adaptive_session_tokens,
                persistent_prompt_boundary_mtp_only,
                compare_device_body_split,
            )?;
            (Some(receipt), qualified)
        } else {
            (None, true)
        };
    let ok = cold_ok
        && warm_ok
        && warm_cache_hit
        && repeat_bits_exact
        && body_ok
        && prompt_synchronized_chunk_ok
        && persistent_adaptive_session_ok;
    Ok(json!({
        "schema_version": "lokai.qwen35.q4_mtp_drafter_canary.v4",
        "ok": ok,
        "status": if ok { "passed_fail_closed" } else { "failed" },
        "promotion_allowed": false,
        "route_allowed": false,
        "execution_ready": false,
        "model_id": MODEL_ID,
        "runtime_payload_path": runtime_payload_path,
        "runtime_payload_sha256": hex_digest(&Sha256::digest(&runtime_payload).into()),
        "mtp_pack_root": mtp_pack_root,
        "source_manifest_sha256": hex_digest(&admitted_manifest_sha256),
        "source_hash_and_bind_us": source_hash_and_bind_us,
        "prompt_token_count": prompt.len(),
        "include_body": include_body,
        "include_speed_ab": include_speed_ab,
        "include_prompt_synchronized_chunk": include_prompt_synchronized_chunk,
        "adaptive_draft_cap": adaptive_draft_cap,
        "persistent_adaptive_session_tokens": persistent_adaptive_session_tokens,
        "persistent_prompt_boundary_mtp_only": persistent_prompt_boundary_mtp_only,
        "target_device_profile": target_device_profile,
        "batched_prompt_sync": batched_prompt_sync,
        "device_ffn": device_ffn,
        "device_attention": device_attention,
        "device_prefc": device_prefc,
        "device_body": device_body,
        "device_recurrence": device_recurrence,
        "compare_device_ffn_host": compare_device_ffn_host,
        "compare_device_prefc_host": compare_device_prefc_host,
        "compare_device_body_split": compare_device_body_split,
        "draft_depth": draft_depth,
        "target": {
            "selected_token_id": target.selected_token_id,
            "topk_ids": target.target_selection.indices,
            "topk_value_bits": target.target_selection.values.iter().map(|value| format!("{:08x}", value.to_bits())).collect::<Vec<_>>(),
            "nonfinite_count": target.target_selection.nonfinite_count,
            "qualification_input_materialization_us": mtp_input_materialization_us,
        },
        "cold": cold.receipt,
        "warm": warm.receipt,
        "body": body,
        "prompt_synchronized_chunk": prompt_synchronized_chunk,
        "persistent_adaptive_session": persistent_adaptive_session,
        "gates": {
            "cold_cpu_reference_qualified": cold_ok,
            "warm_cpu_reference_qualified": warm_ok,
            "warm_resident_weight_hit": warm_cache_hit,
            "cold_warm_output_bits_exact": repeat_bits_exact,
        },
        "ownership": {
            "target": "lokai_model_qwen36_q4_modular_spine",
            "drafter_sidecar": "lokai_model_qwen36_mtp_bf16_sidecar",
            "projection": "lokai_backend_cuda_resident_bf16_projection",
            "python_used": false,
            "torch_used": false,
            "monolith_callback": false,
        },
        "timing_us": {
            "total": elapsed_us(started),
        },
        "remaining_boundary": if persistent_adaptive_session_tokens > 0 {
            "persistent_session_speed_quality_panel_and_runtime_promotion_gate"
        } else if include_prompt_synchronized_chunk {
            "device_resident_mtp_recurrence_and_adaptive_draft_cap_speed_gate"
        } else if include_speed_ab {
            "adaptive_draft_cap_warden_and_broader_speed_quality_ab"
        } else if include_body {
            "adaptive_draft_cap_and_end_to_end_speed_quality_ab"
        } else {
            "mtp_full_attention_layer_body_with_temporary_kv"
        },
    }))
}

#[cfg(target_os = "linux")]
struct PersistentMtpAdvance {
    hidden: Vec<f32>,
    elapsed_us: u64,
    finite: bool,
}

#[cfg(target_os = "linux")]
fn advance_persistent_mtp_hidden(
    session: &mut Qwen35Q4NativeSession,
    sidecar: &Qwen35MtpSidecar,
    config: &Qwen35MtpPreFcConfig,
    temporary_kv: &mut Qwen35MtpTemporaryKv,
    context: &Qwen35MtpDeviceFfnContext,
    previous_hidden: &[f32],
    token_id: u32,
    compare_device_body_split: bool,
) -> Result<PersistentMtpAdvance, String> {
    let started = Instant::now();
    let embedding = session.mtp_token_embedding_for_validation(token_id)?;
    let position = temporary_kv.rows();
    let body = execute_qwen35_mtp_prompt_body_fused_device_for_validation(
        sidecar,
        std::slice::from_ref(&token_id),
        std::slice::from_ref(&embedding),
        std::slice::from_ref(&previous_hidden.to_vec()),
        position,
        config,
        temporary_kv,
        context,
        compare_device_body_split,
    )?;
    let hidden = body
        .final_norm_rows
        .into_iter()
        .next()
        .ok_or_else(|| "persistent_mtp_advance_hidden_missing".to_string())?;
    let finite = hidden.iter().all(|value| value.is_finite())
        && body.receipt.get("ok").and_then(Value::as_bool) == Some(true);
    Ok(PersistentMtpAdvance {
        hidden,
        elapsed_us: elapsed_us(started),
        finite,
    })
}

#[cfg(target_os = "linux")]
fn run_persistent_adaptive_session_probe(
    runtime_payload: &[u8],
    prompt: &[u32],
    sidecar: &Qwen35MtpSidecar,
    config: &Qwen35MtpPreFcConfig,
    draft_depth: usize,
    validation_token_horizon: usize,
    prompt_boundary_mtp_only: bool,
    compare_device_body_split: bool,
) -> Result<(Value, bool), String> {
    let admitted_steps = validation_token_horizon
        .saturating_add(draft_depth)
        .saturating_add(8);
    let mut candidate_session = open_session(
        runtime_payload,
        admitted_steps,
        "q4_mtp_persistent_adaptive_candidate",
    )?;
    let context = candidate_session.mtp_device_prompt_context_for_validation(
        prompt.len(),
        prompt
            .len()
            .saturating_add(validation_token_horizon)
            .saturating_add(draft_depth)
            .saturating_add(2),
    )?;
    let prompt_inputs = candidate_session.mtp_prompt_inputs_for_validation(prompt)?;
    let mut pending_target_token_id = prompt_inputs
        .target_selection
        .indices
        .first()
        .copied()
        .ok_or_else(|| "persistent_mtp_prompt_target_missing".to_string())?;
    let mut temporary_kv = Qwen35MtpTemporaryKv::default();
    let prompt_sync_started = Instant::now();
    let prompt_body = execute_qwen35_mtp_prompt_body_fused_device_for_validation(
        sidecar,
        &prompt_inputs.shifted_token_ids,
        &prompt_inputs.shifted_token_embeddings,
        &prompt_inputs.target_hidden_after_final_norm_rows,
        0,
        config,
        &mut temporary_kv,
        &context,
        compare_device_body_split,
    )?;
    let prompt_sync_us = elapsed_us(prompt_sync_started);
    let mut current_mtp_hidden = prompt_body
        .final_norm_rows
        .last()
        .cloned()
        .ok_or_else(|| "persistent_mtp_prompt_terminal_hidden_missing".to_string())?;
    let prompt_sync_finite = current_mtp_hidden.iter().all(|value| value.is_finite())
        && prompt_body.receipt.get("ok").and_then(Value::as_bool) == Some(true);
    if temporary_kv.rows() != prompt.len() {
        return Err(format!(
            "persistent_mtp_prompt_kv_rows:{}!={}",
            temporary_kv.rows(),
            prompt.len()
        ));
    }

    let admission = Qwen35MtpDraftAdmission {
        route_qualified: true,
        deterministic_greedy: true,
        sidecar_ready: true,
        target_transaction_ready: true,
        available_depth: draft_depth,
    };
    let mut warden =
        Qwen35MtpDraftCapWarden::new(Qwen35MtpDraftCapContract::depth_three_qualified())?;
    let mut trace = Vec::new();
    let mut committed_token_ids = Vec::new();
    let mut all_greedy_exact = true;
    let mut all_topk_ids_exact = true;
    let mut all_nonfinite_exact = prompt_inputs.target_selection.nonfinite_count == 0;
    let mut all_cache_exact = true;
    let mut all_mtp_kv_exact = true;
    let mut all_mtp_finite = prompt_sync_finite;
    let mut total_candidate_us = 0u64;
    let mut total_baseline_us = 0u64;
    let mut target_passes_avoided = 0usize;
    let mut target_transactions = 0usize;
    let mut autoregressive_cooldown_tokens = 0usize;
    let mut autoregressive_after_retirement_tokens = 0usize;
    let mut cooldown_retries = 0usize;
    let mut cooldown_completed = false;
    let mut mtp_retired = false;
    let mut iteration = 0usize;

    while committed_token_ids.len() < validation_token_horizon {
        iteration = iteration.saturating_add(1);
        if iteration > validation_token_horizon.saturating_add(8) {
            return Err("persistent_mtp_iteration_bound_exceeded".into());
        }
        let mut iteration_admission = admission.clone();
        if mtp_retired {
            iteration_admission.sidecar_ready = false;
        }
        let decision = warden.admit(&iteration_admission);
        if decision.safety_blocked {
            break;
        }
        if decision.effective_depth > 0 {
            if cooldown_completed {
                cooldown_retries = cooldown_retries.saturating_add(1);
                cooldown_completed = false;
            }
            let effective_depth = decision.effective_depth;
            let mtp_rows_before = temporary_kv.rows();
            let target_rows_before = prompt.len().saturating_add(committed_token_ids.len());
            let proposal_phase_started = Instant::now();
            let mut hidden_states = Vec::with_capacity(effective_depth.saturating_add(1));
            hidden_states.push(current_mtp_hidden.clone());
            let mut draft_token_ids = Vec::with_capacity(effective_depth);
            let mut proposal_confidence_trace = Vec::with_capacity(effective_depth);
            let mut proposal_head_us = 0u64;
            let mut proposal_recurrence_us = 0u64;
            let mut proposal_finite = true;

            for draft_index in 0..effective_depth {
                if draft_index > 0 {
                    let prior_token_id = draft_token_ids[draft_index - 1];
                    let advance = advance_persistent_mtp_hidden(
                        &mut candidate_session,
                        sidecar,
                        config,
                        &mut temporary_kv,
                        &context,
                        hidden_states
                            .last()
                            .ok_or_else(|| "persistent_mtp_hidden_chain_empty".to_string())?,
                        prior_token_id,
                        compare_device_body_split,
                    )?;
                    proposal_recurrence_us =
                        proposal_recurrence_us.saturating_add(advance.elapsed_us);
                    proposal_finite &= advance.finite;
                    hidden_states.push(advance.hidden);
                }
                let head_started = Instant::now();
                let (proposal, _) = candidate_session
                    .mtp_proposal_from_normalized_host_for_validation(
                        hidden_states
                            .last()
                            .ok_or_else(|| "persistent_mtp_proposal_hidden_missing".to_string())?,
                    )?;
                proposal_head_us = proposal_head_us.saturating_add(elapsed_us(head_started));
                proposal_finite &= proposal.nonfinite_count == 0;
                let proposal_token_id = proposal
                    .indices
                    .first()
                    .copied()
                    .ok_or_else(|| "persistent_mtp_proposal_token_missing".to_string())?;
                let top1_top2_margin = proposal
                    .values
                    .first()
                    .zip(proposal.values.get(1))
                    .map(|(top1, top2)| f64::from(*top1 - *top2));
                proposal_confidence_trace.push(json!({
                    "draft_index": draft_index,
                    "token_id": proposal_token_id,
                    "top1_top2_logit_margin": top1_top2_margin,
                    "selection": selection_json(&proposal),
                }));
                draft_token_ids.push(proposal_token_id);
            }
            let proposal_phase_us = elapsed_us(proposal_phase_started);

            let reference_token_ids = std::iter::once(pending_target_token_id)
                .chain(draft_token_ids.iter().copied())
                .collect::<Vec<_>>();
            let (baseline_reference, baseline_rollback) = candidate_session
                .execute_cached_sequence_reference_without_commit_for_validation(
                    &reference_token_ids,
                )?;

            let transaction_started = Instant::now();
            let transaction = candidate_session.execute_mtp_chunk_transaction_for_validation(
                pending_target_token_id,
                &draft_token_ids,
            )?;
            let transaction_outer_us = elapsed_us(transaction_started);
            let accepted_drafts = transaction.accepted_draft_count;
            let accepted_token_ids = std::iter::once(pending_target_token_id)
                .chain(draft_token_ids.iter().take(accepted_drafts).copied())
                .collect::<Vec<_>>();
            let candidate_selections = if accepted_drafts == draft_token_ids.len() {
                transaction.transaction.verification.selections.clone()
            } else {
                transaction
                    .transaction
                    .accepted_prefix_replay
                    .as_ref()
                    .ok_or_else(|| "persistent_mtp_prefix_replay_missing".to_string())?
                    .selections
                    .clone()
            };

            let baseline_us = *baseline_reference
                .prefix_elapsed_us
                .get(accepted_token_ids.len().saturating_sub(1))
                .ok_or_else(|| "persistent_mtp_baseline_prefix_timing_missing".to_string())?;
            let baseline_selections = baseline_reference
                .selections
                .get(..accepted_token_ids.len())
                .ok_or_else(|| "persistent_mtp_baseline_prefix_selection_missing".to_string())?;
            let row_count_exact = candidate_selections.len() == baseline_selections.len()
                && candidate_selections.len() == accepted_token_ids.len();
            let greedy_exact = row_count_exact
                && candidate_selections.iter().zip(baseline_selections).all(
                    |(candidate, baseline)| candidate.indices.first() == baseline.indices.first(),
                );
            let topk_ids_exact = row_count_exact
                && candidate_selections
                    .iter()
                    .zip(baseline_selections)
                    .all(|(candidate, baseline)| candidate.indices == baseline.indices);
            let nonfinite_exact = row_count_exact
                && candidate_selections.iter().zip(baseline_selections).all(
                    |(candidate, baseline)| {
                        candidate.nonfinite_count == 0 && baseline.nonfinite_count == 0
                    },
                );
            let next_candidate = candidate_selections
                .last()
                .and_then(|selection| selection.indices.first())
                .copied()
                .ok_or_else(|| "persistent_mtp_candidate_continuation_missing".to_string())?;
            let next_baseline = baseline_selections
                .last()
                .and_then(|selection| selection.indices.first())
                .copied()
                .ok_or_else(|| "persistent_mtp_baseline_continuation_missing".to_string())?;
            let continuation_exact = next_candidate == next_baseline;
            let expected_rows_after = target_rows_before.saturating_add(accepted_token_ids.len());
            let cache_exact = transaction.transaction.checkpoint.cache_rows_before
                == target_rows_before as u64
                && baseline_reference.cache_rows_before == target_rows_before as u64
                && baseline_rollback.cache_rows_after == target_rows_before as u64
                && transaction.transaction.cache_rows_after == expected_rows_after as u64
                && target_rows_before.saturating_add(accepted_token_ids.len())
                    == expected_rows_after;

            let mut resync_us = 0u64;
            let mtp_rows_exact = if prompt_boundary_mtp_only {
                mtp_retired = true;
                true
            } else {
                let retained_mtp_rows = mtp_rows_before.saturating_add(accepted_drafts);
                if accepted_drafts < effective_depth {
                    temporary_kv.truncate_rows_for_validation(retained_mtp_rows)?;
                    current_mtp_hidden = hidden_states
                        .get(accepted_drafts)
                        .cloned()
                        .ok_or_else(|| "persistent_mtp_rollback_hidden_missing".to_string())?;
                } else {
                    let advance = advance_persistent_mtp_hidden(
                        &mut candidate_session,
                        sidecar,
                        config,
                        &mut temporary_kv,
                        &context,
                        hidden_states.last().ok_or_else(|| {
                            "persistent_mtp_full_accept_hidden_missing".to_string()
                        })?,
                        *draft_token_ids
                            .last()
                            .ok_or_else(|| "persistent_mtp_last_draft_missing".to_string())?,
                        compare_device_body_split,
                    )?;
                    resync_us = resync_us.saturating_add(advance.elapsed_us);
                    all_mtp_finite &= advance.finite;
                    current_mtp_hidden = advance.hidden;
                }
                let pending_advance = advance_persistent_mtp_hidden(
                    &mut candidate_session,
                    sidecar,
                    config,
                    &mut temporary_kv,
                    &context,
                    &current_mtp_hidden,
                    next_candidate,
                    compare_device_body_split,
                )?;
                resync_us = resync_us.saturating_add(pending_advance.elapsed_us);
                all_mtp_finite &= pending_advance.finite;
                current_mtp_hidden = pending_advance.hidden;
                temporary_kv.rows() == expected_rows_after
            };
            all_mtp_finite &= proposal_finite;
            pending_target_token_id = next_candidate;
            let candidate_us = proposal_phase_us
                .saturating_add(transaction_outer_us)
                .saturating_add(resync_us);
            let target_body_invocations = 1usize
                .saturating_add(transaction.transaction.accepted_prefix_replay.is_some() as usize);
            let observation = Qwen35MtpDraftObservation {
                proposed_depth: effective_depth,
                accepted_drafts,
                sequential_equivalent_us: baseline_us,
                candidate_us,
                exact_greedy_tokens: greedy_exact && continuation_exact,
                ordered_topk_ids_exact: topk_ids_exact,
                continuation_exact,
                cache_commit_exact: cache_exact && mtp_rows_exact,
                nonfinite_count: usize::from(!nonfinite_exact || !proposal_finite),
                hidden_fallback_count: 0,
            };
            let observation_json = observation.as_json();
            let next_decision = warden.observe(&observation)?;

            total_candidate_us = total_candidate_us.saturating_add(candidate_us);
            total_baseline_us = total_baseline_us.saturating_add(baseline_us);
            target_passes_avoided = target_passes_avoided.saturating_add(
                accepted_token_ids
                    .len()
                    .saturating_sub(target_body_invocations),
            );
            target_transactions = target_transactions.saturating_add(1);
            all_greedy_exact &= greedy_exact && continuation_exact;
            all_topk_ids_exact &= topk_ids_exact;
            all_nonfinite_exact &= nonfinite_exact;
            all_cache_exact &= cache_exact;
            all_mtp_kv_exact &= mtp_rows_exact;
            committed_token_ids.extend_from_slice(&accepted_token_ids);
            trace.push(json!({
                "iteration": iteration,
                "mode": "mtp_transaction",
                "decision": decision.as_json(),
                "pending_target_token_id": accepted_token_ids.first(),
                "draft_token_ids": draft_token_ids,
                "proposal_confidence_trace": proposal_confidence_trace,
                "accepted_drafts": accepted_drafts,
                "committed_token_ids": accepted_token_ids,
                "next_pending_target_token_id": pending_target_token_id,
                "candidate_us": candidate_us,
                "baseline_us": baseline_us,
                "speedup": ratio(baseline_us, candidate_us),
                "proposal_head_us": proposal_head_us,
                "proposal_recurrence_us": proposal_recurrence_us,
                "proposal_phase_us": proposal_phase_us,
                "target_transaction_outer_us": transaction_outer_us,
                "mtp_resynchronization_us": resync_us,
                "target_body_invocations": target_body_invocations,
                "sequential_target_passes": accepted_token_ids.len(),
                "target_passes_avoided": accepted_token_ids.len().saturating_sub(target_body_invocations),
                "target_cache_rows_after": transaction.transaction.cache_rows_after,
                "baseline_reference_probe_rows_after": baseline_reference.cache_rows_after,
                "baseline_reference_rollback_rows_after": baseline_rollback.cache_rows_after,
                "baseline_prefix_logical_rows_after": expected_rows_after,
                "mtp_kv_rows_after": temporary_kv.rows(),
                "mtp_state_retired_after_transaction": mtp_retired,
                "observation": observation_json,
                "next_decision": next_decision.as_json(),
                "gates": {
                    "greedy_exact": greedy_exact,
                    "ordered_topk_ids_exact": topk_ids_exact,
                    "continuation_exact": continuation_exact,
                    "nonfinite_counts_zero": nonfinite_exact,
                    "cache_exact": cache_exact,
                    "mtp_kv_rows_exact": mtp_rows_exact,
                    "mtp_finite": proposal_finite,
                },
            }));
        } else {
            let target_rows_before = prompt.len().saturating_add(committed_token_ids.len());
            let current_pending = pending_target_token_id;
            let (baseline, baseline_rollback) = candidate_session
                .execute_cached_sequence_reference_without_commit_for_validation(&[
                    current_pending,
                ])?;
            let baseline_us = *baseline
                .prefix_elapsed_us
                .first()
                .ok_or_else(|| "persistent_mtp_ar_baseline_timing_missing".to_string())?;
            let candidate_started = Instant::now();
            let candidate =
                candidate_session.execute_cached_sequence_for_validation(&[current_pending])?;
            let next_candidate = candidate
                .selections
                .first()
                .and_then(|selection| selection.indices.first())
                .copied()
                .ok_or_else(|| "persistent_mtp_ar_candidate_next_missing".to_string())?;
            let (mtp_resynchronization_us, mtp_finite, mtp_rows_exact, next_decision, mode) =
                if mtp_retired {
                    autoregressive_after_retirement_tokens =
                        autoregressive_after_retirement_tokens.saturating_add(1);
                    (
                        0,
                        true,
                        true,
                        warden.decision(),
                        "autoregressive_after_prompt_boundary_mtp",
                    )
                } else {
                    let advance = advance_persistent_mtp_hidden(
                        &mut candidate_session,
                        sidecar,
                        config,
                        &mut temporary_kv,
                        &context,
                        &current_mtp_hidden,
                        next_candidate,
                        compare_device_body_split,
                    )?;
                    let elapsed_us = advance.elapsed_us;
                    let finite = advance.finite;
                    current_mtp_hidden = advance.hidden;
                    let next_decision = warden.observe_autoregressive_token();
                    cooldown_completed |= next_decision.cooldown_remaining == 0;
                    autoregressive_cooldown_tokens =
                        autoregressive_cooldown_tokens.saturating_add(1);
                    (
                        elapsed_us,
                        finite,
                        temporary_kv.rows() == target_rows_before.saturating_add(1),
                        next_decision,
                        "autoregressive_cooldown",
                    )
                };
            let candidate_us = elapsed_us(candidate_started);
            let next_baseline = baseline
                .selections
                .first()
                .and_then(|selection| selection.indices.first())
                .copied()
                .ok_or_else(|| "persistent_mtp_ar_baseline_next_missing".to_string())?;
            let greedy_exact = next_candidate == next_baseline;
            let topk_ids_exact = candidate.selections[0].indices == baseline.selections[0].indices;
            let nonfinite_exact = candidate.selections[0].nonfinite_count == 0
                && baseline.selections[0].nonfinite_count == 0;
            let expected_rows_after = target_rows_before.saturating_add(1);
            let cache_exact = candidate.cache_rows_before == target_rows_before as u64
                && baseline.cache_rows_before == target_rows_before as u64
                && baseline_rollback.cache_rows_after == target_rows_before as u64
                && candidate.cache_rows_after == expected_rows_after as u64
                && baseline.cache_rows_after == expected_rows_after as u64;
            pending_target_token_id = next_candidate;
            committed_token_ids.push(current_pending);
            total_candidate_us = total_candidate_us.saturating_add(candidate_us);
            total_baseline_us = total_baseline_us.saturating_add(baseline_us);
            all_greedy_exact &= greedy_exact;
            all_topk_ids_exact &= topk_ids_exact;
            all_nonfinite_exact &= nonfinite_exact;
            all_cache_exact &= cache_exact;
            all_mtp_kv_exact &= mtp_rows_exact;
            all_mtp_finite &= mtp_finite;
            trace.push(json!({
                "iteration": iteration,
                "mode": mode,
                "decision": decision.as_json(),
                "pending_target_token_id": current_pending,
                "committed_token_ids": [current_pending],
                "next_pending_target_token_id": pending_target_token_id,
                "candidate_us": candidate_us,
                "baseline_us": baseline_us,
                "speedup": ratio(baseline_us, candidate_us),
                "mtp_resynchronization_us": mtp_resynchronization_us,
                "target_cache_rows_after": candidate.cache_rows_after,
                "baseline_reference_probe_rows_after": baseline.cache_rows_after,
                "baseline_reference_rollback_rows_after": baseline_rollback.cache_rows_after,
                "mtp_kv_rows_after": temporary_kv.rows(),
                "mtp_state_retired": mtp_retired,
                "next_decision": next_decision.as_json(),
                "gates": {
                    "greedy_exact": greedy_exact,
                    "ordered_topk_ids_exact": topk_ids_exact,
                    "nonfinite_counts_zero": nonfinite_exact,
                    "cache_exact": cache_exact,
                    "mtp_kv_rows_exact": mtp_rows_exact,
                    "mtp_finite": mtp_finite,
                },
            }));
        }
    }

    let final_warden = warden.as_json();
    let safety_blocked = final_warden
        .get("safety_blocked")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let cooldown_behavior_qualified = prompt_boundary_mtp_only
        || autoregressive_cooldown_tokens == 0
        || (autoregressive_cooldown_tokens >= 4 && cooldown_retries > 0);
    let prompt_boundary_policy_qualified = !prompt_boundary_mtp_only
        || (mtp_retired && target_transactions == 1 && cooldown_retries == 0);
    let horizon_reached = committed_token_ids.len() >= validation_token_horizon;
    let target_cache_rows = prompt.len().saturating_add(committed_token_ids.len());
    let final_mtp_state_qualified = mtp_retired || temporary_kv.rows() == target_cache_rows;
    let qualified = horizon_reached
        && target_transactions > 0
        && all_greedy_exact
        && all_topk_ids_exact
        && all_nonfinite_exact
        && all_cache_exact
        && all_mtp_kv_exact
        && all_mtp_finite
        && final_mtp_state_qualified
        && cooldown_behavior_qualified
        && prompt_boundary_policy_qualified
        && !safety_blocked;
    let speed_claim = qualified && total_candidate_us < total_baseline_us;

    Ok((
        json!({
            "schema_version": "lokai.qwen35.q4_mtp_persistent_adaptive_session.v1",
            "ok": qualified,
            "status": if qualified { "passed_fail_closed" } else { "blocked" },
            "promotion_allowed": false,
            "route_allowed": false,
            "speed_claim": speed_claim,
            "prompt_boundary_mtp_only": prompt_boundary_mtp_only,
            "mtp_retired_after_boundary_transaction": mtp_retired,
            "validation_token_horizon": validation_token_horizon,
            "validation_tokens_committed": committed_token_ids.len(),
            "validation_horizon_is_not_generation_cap": true,
            "generation_completion_owned_by_warden": true,
            "committed_token_ids": committed_token_ids,
            "next_pending_target_token_id": pending_target_token_id,
            "prompt_sync": {
                "elapsed_us": prompt_sync_us,
                "temporary_kv_rows": prompt.len(),
                "finite": prompt_sync_finite,
                "receipt_ok": prompt_body.receipt.get("ok").and_then(Value::as_bool),
            },
            "adaptive_warden": final_warden,
            "trace": trace,
            "performance": {
                "candidate_total_us": total_candidate_us,
                "baseline_sequential_total_us": total_baseline_us,
                "end_to_end_speedup": ratio(total_baseline_us, total_candidate_us),
                "wall_reduction_pct": reduction_pct(total_baseline_us, total_candidate_us),
                "target_transactions": target_transactions,
                "target_passes_avoided": target_passes_avoided,
                "autoregressive_cooldown_tokens": autoregressive_cooldown_tokens,
                "autoregressive_after_retirement_tokens": autoregressive_after_retirement_tokens,
                "cooldown_retries": cooldown_retries,
            },
            "gates": {
                "validation_horizon_reached": horizon_reached,
                "target_transaction_executed": target_transactions > 0,
                "exact_greedy_tokens": all_greedy_exact,
                "ordered_topk_ids_exact": all_topk_ids_exact,
                "nonfinite_counts_zero": all_nonfinite_exact,
                "target_cache_exact": all_cache_exact,
                "temporary_mtp_kv_exact": all_mtp_kv_exact,
                "temporary_mtp_kv_final_or_retired": final_mtp_state_qualified,
                "mtp_outputs_finite": all_mtp_finite,
                "cooldown_and_retry_qualified_when_exercised": cooldown_behavior_qualified,
                "prompt_boundary_retirement_qualified_when_requested": prompt_boundary_policy_qualified,
                "safety_blocked": safety_blocked,
                "candidate_session_restarts": 0,
                "second_target_owner_count": 0,
                "temporary_mtp_kv_reinitializations": 0,
            },
            "ownership": {
                "candidate_target_session": "single_persistent_lokai_model_qwen36_q4_session",
                "sequential_reference": "same_target_session_transactional_probe_then_exact_rollback",
                "drafter_state": "single_persistent_qwen35_mtp_temporary_kv",
                "scheduler": "rust_owned_adaptive_mtp_warden",
                "python_used": false,
                "torch_used": false,
                "monolith_callback": false,
            },
            "remaining_boundary": if speed_claim {
                "broader_persistent_prompt_panel_and_runtime_route_gate"
            } else if qualified {
                "persistent_lifecycle_correct_speed_policy_without_relaxing_exactness"
            } else {
                "persistent_session_semantic_or_state_repair"
            },
        }),
        qualified,
    ))
}

#[cfg(target_os = "linux")]
fn run_prompt_synchronized_chunk_probe(
    runtime_payload: &[u8],
    prompt: &[u32],
    sidecar: &Qwen35MtpSidecar,
    config: &Qwen35MtpPreFcConfig,
    draft_depth: usize,
    adaptive_draft_cap: bool,
    target_device_profile: bool,
    batched_prompt_sync: bool,
    device_ffn: bool,
    device_attention: bool,
    device_prefc: bool,
    device_body: bool,
    device_recurrence: bool,
    compare_device_ffn_host: bool,
    compare_device_prefc_host: bool,
    compare_device_body_split: bool,
) -> Result<(Value, bool), String> {
    let draft_cap_admission = adaptive_draft_cap.then_some(Qwen35MtpDraftAdmission {
        route_qualified: device_body && device_recurrence && batched_prompt_sync,
        deterministic_greedy: true,
        sidecar_ready: true,
        target_transaction_ready: true,
        available_depth: draft_depth,
    });
    let mut draft_cap_warden = if adaptive_draft_cap {
        Some(Qwen35MtpDraftCapWarden::new(
            Qwen35MtpDraftCapContract::depth_three_qualified(),
        )?)
    } else {
        None
    };
    let draft_cap_initial_decision = match (draft_cap_warden.as_mut(), draft_cap_admission.as_ref())
    {
        (Some(warden), Some(admission)) => {
            let decision = warden.admit(admission);
            if decision.effective_depth != draft_depth {
                return Err(format!(
                    "adaptive_draft_cap_admission_blocked:{}:reason={}",
                    decision.effective_depth, decision.reason
                ));
            }
            Some(decision)
        }
        (None, None) => None,
        _ => return Err("adaptive_draft_cap_internal_admission_mismatch".into()),
    };
    let rayon_prewarm_started = Instant::now();
    let rayon_threads = rayon::current_num_threads();
    (0..rayon_threads).into_par_iter().for_each(|_| {});
    let rayon_prewarm_us = elapsed_us(rayon_prewarm_started);
    let mut candidate_session = open_session(
        runtime_payload,
        draft_depth.saturating_add(3),
        "q4_mtp_prompt_synchronized_candidate",
    )?;
    if target_device_profile {
        candidate_session.enable_decode_device_profile_for_validation()?;
    }
    let device_ffn_context = if device_body {
        Some(
            candidate_session.mtp_device_prompt_context_for_validation(
                prompt.len(),
                prompt
                    .len()
                    .saturating_add(device_recurrence as usize * draft_depth.saturating_sub(1)),
            )?,
        )
    } else if device_ffn {
        Some(candidate_session.mtp_device_ffn_context_for_validation()?)
    } else {
        None
    };
    let candidate_first_turn_started = Instant::now();
    let prompt_inputs_started = Instant::now();
    let prompt_inputs = candidate_session.mtp_prompt_inputs_for_validation(prompt)?;
    let prompt_inputs_us = elapsed_us(prompt_inputs_started);
    let target_token_id = prompt_inputs
        .target_selection
        .indices
        .first()
        .copied()
        .ok_or_else(|| "mtp_prompt_sync_target_selection_missing".to_string())?;

    let expected_shifted_token_ids = prompt
        .get(1..)
        .unwrap_or_default()
        .iter()
        .copied()
        .chain(std::iter::once(target_token_id))
        .collect::<Vec<_>>();
    let prompt_shapes_exact = prompt_inputs.shifted_token_ids.len() == prompt.len()
        && prompt_inputs.shifted_token_embeddings.len() == prompt.len()
        && prompt_inputs.target_hidden_after_final_norm_rows.len() == prompt.len();
    let shifted_token_ids_exact = prompt_inputs.shifted_token_ids == expected_shifted_token_ids;
    if !prompt_shapes_exact || !shifted_token_ids_exact {
        return Err(format!(
            "mtp_prompt_sync_shape_or_shift:shape={prompt_shapes_exact}:shift={shifted_token_ids_exact}"
        ));
    }

    let prompt_sync_started = Instant::now();
    let mut temporary_kv = Qwen35MtpTemporaryKv::default();
    let (
        prompt_sync_rows,
        prompt_sync_execution_ok,
        prompt_sync_outputs_finite,
        terminal_drafter_hidden,
    ) =
        if batched_prompt_sync {
            if device_body {
                let context = device_ffn_context
                    .as_ref()
                    .ok_or_else(|| "device_body_context_missing".to_string())?;
                let chain_started = Instant::now();
                let body = execute_qwen35_mtp_prompt_body_fused_device_for_validation(
                    sidecar,
                    &prompt_inputs.shifted_token_ids,
                    &prompt_inputs.shifted_token_embeddings,
                    &prompt_inputs.target_hidden_after_final_norm_rows,
                    0,
                    config,
                    &mut temporary_kv,
                    context,
                    compare_device_body_split,
                )?;
                let chain_us = elapsed_us(chain_started);
                let body_ok = body.receipt.get("ok").and_then(Value::as_bool) == Some(true);
                let finite = body
                    .final_norm_rows
                    .iter()
                    .flatten()
                    .all(|value| value.is_finite());
                let terminal =
                    body.final_norm_rows.last().cloned().ok_or_else(|| {
                        "mtp_prompt_sync_fused_terminal_hidden_missing".to_string()
                    })?;
                (
                    vec![json!({
                        "mode": "fused_prefc_prompt_body",
                        "rows": prompt.len(),
                        "temporary_kv_rows_after": temporary_kv.rows(),
                        "pre_fc_us": 0,
                        "body_us": chain_us,
                        "pre_fc_ok": true,
                        "body_ok": body_ok,
                        "finite": finite,
                        "pre_fc_receipt": Value::Null,
                        "body_receipt": body.receipt,
                    })],
                    body_ok,
                    finite,
                    terminal,
                )
            } else {
                let pre_fc_started = Instant::now();
                let pre_fc = match (device_prefc, device_ffn_context.as_ref()) {
                    (true, Some(context)) => execute_qwen35_mtp_prefc_batch_device_for_validation(
                        sidecar,
                        &prompt_inputs.shifted_token_ids,
                        &prompt_inputs.shifted_token_embeddings,
                        &prompt_inputs.target_hidden_after_final_norm_rows,
                        config,
                        context,
                        compare_device_prefc_host,
                    )?,
                    (true, None) => return Err("device_prefc_context_missing".into()),
                    (false, _) => execute_qwen35_mtp_prefc_batch(
                        sidecar,
                        &prompt_inputs.shifted_token_ids,
                        &prompt_inputs.shifted_token_embeddings,
                        &prompt_inputs.target_hidden_after_final_norm_rows,
                        config,
                    )?,
                };
                let pre_fc_us = elapsed_us(pre_fc_started);
                let pre_fc_rows = pre_fc
                    .output
                    .chunks_exact(5_120)
                    .map(|row| row.to_vec())
                    .collect::<Vec<_>>();
                if pre_fc_rows.len() != prompt.len() {
                    return Err(format!(
                        "mtp_prompt_sync_batch_prefc_rows:{}!={}",
                        pre_fc_rows.len(),
                        prompt.len()
                    ));
                }
                let body_started = Instant::now();
                let body = match device_ffn_context.as_ref() {
                    Some(context) => execute_qwen35_mtp_prompt_body_device_ffn_for_validation(
                        sidecar,
                        &pre_fc_rows,
                        0,
                        config,
                        &mut temporary_kv,
                        context,
                        compare_device_ffn_host,
                        device_attention,
                    )?,
                    None => execute_qwen35_mtp_prompt_body_for_validation(
                        sidecar,
                        &pre_fc_rows,
                        0,
                        config,
                        &mut temporary_kv,
                    )?,
                };
                let body_us = elapsed_us(body_started);
                let pre_fc_oracle_executed = pre_fc
                    .receipt
                    .get("qualification_oracle_executed")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let pre_fc_compare_exact = pre_fc
                    .receipt
                    .pointer("/device_host_comparison/bitwise_exact")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let pre_fc_ok = pre_fc.receipt.get("ok").and_then(Value::as_bool) == Some(true)
                    && (!pre_fc_oracle_executed || pre_fc_compare_exact);
                let body_ok = body.receipt.get("ok").and_then(Value::as_bool) == Some(true);
                let finite = pre_fc.output.iter().all(|value| value.is_finite())
                    && body
                        .final_norm_rows
                        .iter()
                        .flatten()
                        .all(|value| value.is_finite());
                let terminal =
                    body.final_norm_rows.last().cloned().ok_or_else(|| {
                        "mtp_prompt_sync_batch_terminal_hidden_missing".to_string()
                    })?;
                (
                    vec![json!({
                        "mode": "batched_prompt_projection_body",
                        "rows": prompt.len(),
                        "temporary_kv_rows_after": temporary_kv.rows(),
                        "pre_fc_us": pre_fc_us,
                        "body_us": body_us,
                        "pre_fc_ok": pre_fc_ok,
                        "body_ok": body_ok,
                        "finite": finite,
                        "pre_fc_receipt": pre_fc.receipt,
                        "body_receipt": body.receipt,
                    })],
                    pre_fc_ok && body_ok,
                    finite,
                    terminal,
                )
            }
        } else {
            let mut rows = Vec::with_capacity(prompt.len());
            let mut execution_ok = true;
            let mut outputs_finite = true;
            let mut terminal = None;
            for row_index in 0..prompt.len() {
                let pre_fc_started = Instant::now();
                let pre_fc = execute_qwen35_mtp_prefc(
                    sidecar,
                    prompt_inputs.shifted_token_ids[row_index],
                    &prompt_inputs.shifted_token_embeddings[row_index],
                    &prompt_inputs.target_hidden_after_final_norm_rows[row_index],
                    config,
                )?;
                let pre_fc_us = elapsed_us(pre_fc_started);
                let body_started = Instant::now();
                let body = execute_qwen35_mtp_body_step_for_validation(
                    sidecar,
                    &pre_fc.output,
                    row_index,
                    config,
                    false,
                    &mut temporary_kv,
                )?;
                let body_us = elapsed_us(body_started);
                let pre_fc_ok = pre_fc.receipt.get("ok").and_then(Value::as_bool) == Some(true)
                    && pre_fc
                        .receipt
                        .get("qualification_oracle_executed")
                        .and_then(Value::as_bool)
                        == Some(false);
                let body_ok = body.receipt.get("ok").and_then(Value::as_bool) == Some(true)
                    && body
                        .receipt
                        .pointer("/qualification/cpu_projection_comparison_requested")
                        .and_then(Value::as_bool)
                        == Some(false);
                let row_finite = pre_fc.output.iter().all(|value| value.is_finite())
                    && body.final_norm.iter().all(|value| value.is_finite());
                execution_ok &= pre_fc_ok && body_ok;
                outputs_finite &= row_finite;
                rows.push(json!({
                    "row_index": row_index,
                    "shifted_token_id": prompt_inputs.shifted_token_ids[row_index],
                    "local_position": row_index,
                    "temporary_kv_rows_after": temporary_kv.rows(),
                    "pre_fc_us": pre_fc_us,
                    "body_us": body_us,
                    "pre_fc_ok": pre_fc_ok,
                    "body_ok": body_ok,
                    "finite": row_finite,
                }));
                terminal = Some(body.final_norm);
            }
            (
                rows,
                execution_ok,
                outputs_finite,
                terminal.ok_or_else(|| "mtp_prompt_sync_terminal_hidden_missing".to_string())?,
            )
        };
    let prompt_sync_us = elapsed_us(prompt_sync_started);
    let mut previous_drafter_hidden = terminal_drafter_hidden;

    let incremental_generation_started = Instant::now();
    let mut draft_token_ids = Vec::with_capacity(draft_depth);
    let mut proposal_trace = Vec::with_capacity(draft_depth);
    let mut recurrence_trace = Vec::with_capacity(draft_depth.saturating_sub(1));
    let mut proposal_outputs_finite = true;
    let mut recurrence_execution_ok = true;
    let mut proposal_head_us_total = 0u64;
    let mut recurrence_pre_fc_us_total = 0u64;
    let mut recurrence_body_us_total = 0u64;

    let first_proposal_started = Instant::now();
    let (first_proposal, _) = candidate_session
        .mtp_proposal_from_normalized_host_for_validation(&previous_drafter_hidden)?;
    let first_proposal_head_us = elapsed_us(first_proposal_started);
    proposal_head_us_total = proposal_head_us_total.saturating_add(first_proposal_head_us);
    let mut previous_proposal_token_id = first_proposal
        .indices
        .first()
        .copied()
        .ok_or_else(|| "mtp_prompt_sync_first_proposal_missing".to_string())?;
    proposal_outputs_finite &= first_proposal.nonfinite_count == 0;
    draft_token_ids.push(previous_proposal_token_id);
    proposal_trace.push(json!({
        "draft_index": 0,
        "source": "prompt_synchronized_terminal_row",
        "selection": selection_json(&first_proposal),
        "head_us": first_proposal_head_us,
    }));

    for draft_index in 1..draft_depth {
        let embedding_started = Instant::now();
        let proposal_embedding =
            candidate_session.mtp_token_embedding_for_validation(previous_proposal_token_id)?;
        let embedding_us = elapsed_us(embedding_started);
        let local_position = prompt.len().saturating_add(draft_index).saturating_sub(1);
        let (
            next_drafter_hidden,
            pre_fc_us,
            body_us,
            pre_fc_ok,
            body_ok,
            recurrence_finite,
            body_receipt,
        ) = if device_recurrence {
            let context = device_ffn_context
                .as_ref()
                .ok_or_else(|| "device_body_context_missing_for_recurrence".to_string())?;
            let body_started = Instant::now();
            let body = execute_qwen35_mtp_prompt_body_fused_device_for_validation(
                sidecar,
                std::slice::from_ref(&previous_proposal_token_id),
                std::slice::from_ref(&proposal_embedding),
                std::slice::from_ref(&previous_drafter_hidden),
                local_position,
                config,
                &mut temporary_kv,
                context,
                compare_device_body_split,
            )?;
            let body_us = elapsed_us(body_started);
            let body_ok = body.receipt.get("ok").and_then(Value::as_bool) == Some(true);
            let next_drafter_hidden = body
                .final_norm_rows
                .first()
                .cloned()
                .ok_or_else(|| "device_body_recurrence_output_missing".to_string())?;
            let recurrence_finite = next_drafter_hidden.iter().all(|value| value.is_finite());
            (
                next_drafter_hidden,
                0,
                body_us,
                true,
                body_ok,
                recurrence_finite,
                body.receipt,
            )
        } else {
            let pre_fc_started = Instant::now();
            let pre_fc = execute_qwen35_mtp_prefc(
                sidecar,
                previous_proposal_token_id,
                &proposal_embedding,
                &previous_drafter_hidden,
                config,
            )?;
            let pre_fc_us = elapsed_us(pre_fc_started);
            let body_started = Instant::now();
            let body = execute_qwen35_mtp_body_step_for_validation(
                sidecar,
                &pre_fc.output,
                local_position,
                config,
                false,
                &mut temporary_kv,
            )?;
            let body_us = elapsed_us(body_started);
            let pre_fc_ok = pre_fc.receipt.get("ok").and_then(Value::as_bool) == Some(true)
                && pre_fc
                    .receipt
                    .get("qualification_oracle_executed")
                    .and_then(Value::as_bool)
                    == Some(false);
            let body_ok = body.receipt.get("ok").and_then(Value::as_bool) == Some(true)
                && body
                    .receipt
                    .pointer("/qualification/cpu_projection_comparison_requested")
                    .and_then(Value::as_bool)
                    == Some(false);
            let recurrence_finite = pre_fc.output.iter().all(|value| value.is_finite())
                && body.final_norm.iter().all(|value| value.is_finite());
            (
                body.final_norm,
                pre_fc_us,
                body_us,
                pre_fc_ok,
                body_ok,
                recurrence_finite,
                body.receipt,
            )
        };
        recurrence_pre_fc_us_total = recurrence_pre_fc_us_total.saturating_add(pre_fc_us);
        recurrence_body_us_total = recurrence_body_us_total.saturating_add(body_us);
        recurrence_execution_ok &= pre_fc_ok && body_ok;
        proposal_outputs_finite &= recurrence_finite;
        previous_drafter_hidden = next_drafter_hidden;

        let proposal_started = Instant::now();
        let (proposal, _) = candidate_session
            .mtp_proposal_from_normalized_host_for_validation(&previous_drafter_hidden)?;
        let proposal_head_us = elapsed_us(proposal_started);
        proposal_head_us_total = proposal_head_us_total.saturating_add(proposal_head_us);
        previous_proposal_token_id = proposal
            .indices
            .first()
            .copied()
            .ok_or_else(|| format!("mtp_prompt_sync_proposal_missing:{draft_index}"))?;
        proposal_outputs_finite &= proposal.nonfinite_count == 0;
        draft_token_ids.push(previous_proposal_token_id);
        recurrence_trace.push(json!({
            "draft_index": draft_index,
            "input_token_id": draft_token_ids[draft_index - 1],
            "local_position": local_position,
            "temporary_kv_rows_after": temporary_kv.rows(),
            "embedding_us": embedding_us,
            "pre_fc_us": pre_fc_us,
            "body_us": body_us,
            "pre_fc_ok": pre_fc_ok,
            "body_ok": body_ok,
            "finite": recurrence_finite,
            "body_receipt": body_receipt,
        }));
        proposal_trace.push(json!({
            "draft_index": draft_index,
            "source": "autoregressive_mtp_recurrence",
            "selection": selection_json(&proposal),
            "head_us": proposal_head_us,
        }));
    }

    let target_transaction_started = Instant::now();
    let target_transaction = candidate_session
        .execute_mtp_chunk_transaction_for_validation(target_token_id, &draft_token_ids)?;
    let target_transaction_us = elapsed_us(target_transaction_started);
    let incremental_generation_us = elapsed_us(incremental_generation_started);
    let candidate_first_turn_through_commit_us = elapsed_us(candidate_first_turn_started);

    let accepted_prefix_len = target_transaction.transaction.accepted_prefix_len;
    let accepted_draft_count = target_transaction.accepted_draft_count;
    let committed_token_ids = std::iter::once(target_token_id)
        .chain(draft_token_ids.iter().take(accepted_draft_count).copied())
        .collect::<Vec<_>>();
    let acceptance_accounting_exact = accepted_prefix_len == committed_token_ids.len()
        && accepted_prefix_len == accepted_draft_count.saturating_add(1)
        && target_transaction.verify_target_token_ids.len() == draft_token_ids.len()
        && target_transaction.first_rejected_draft_index
            == (accepted_draft_count < draft_token_ids.len()).then_some(accepted_draft_count);
    let fully_accepted = accepted_draft_count == draft_token_ids.len();
    let candidate_target_selections = if fully_accepted {
        target_transaction
            .transaction
            .verification
            .selections
            .clone()
    } else {
        target_transaction
            .transaction
            .accepted_prefix_replay
            .as_ref()
            .ok_or_else(|| "mtp_prompt_sync_accepted_prefix_replay_missing".to_string())?
            .selections
            .clone()
    };
    let continuation_token_id = candidate_target_selections
        .last()
        .and_then(|selection| selection.indices.first())
        .copied()
        .ok_or_else(|| "mtp_prompt_sync_continuation_token_missing".to_string())?;
    let candidate_continuation =
        candidate_session.execute_cached_sequence_for_validation(&[continuation_token_id])?;
    drop(candidate_session);

    let mut baseline_session = open_session(
        runtime_payload,
        draft_depth.saturating_add(3),
        "q4_mtp_prompt_synchronized_baseline",
    )?;
    let baseline_first_turn_started = Instant::now();
    baseline_session.execute_prompt(prompt)?;
    let baseline_generation_started = Instant::now();
    let baseline_sequence =
        baseline_session.execute_cached_sequence_for_validation(&committed_token_ids)?;
    let baseline_generation_us = elapsed_us(baseline_generation_started);
    let baseline_first_turn_through_commit_us = elapsed_us(baseline_first_turn_started);
    let baseline_continuation =
        baseline_session.execute_cached_sequence_for_validation(&[continuation_token_id])?;

    let target_row_count_exact = baseline_sequence.selections.len()
        == candidate_target_selections.len()
        && baseline_sequence.selections.len() == committed_token_ids.len();
    let target_greedy_exact = target_row_count_exact
        && baseline_sequence
            .selections
            .iter()
            .zip(&candidate_target_selections)
            .all(|(baseline, candidate)| baseline.indices.first() == candidate.indices.first());
    let target_topk_ids_exact = target_row_count_exact
        && baseline_sequence
            .selections
            .iter()
            .zip(&candidate_target_selections)
            .all(|(baseline, candidate)| baseline.indices == candidate.indices);
    let target_topk_values_exact = target_row_count_exact
        && baseline_sequence
            .selections
            .iter()
            .zip(&candidate_target_selections)
            .all(|(baseline, candidate)| {
                baseline.values.len() == candidate.values.len()
                    && baseline
                        .values
                        .iter()
                        .zip(&candidate.values)
                        .all(|(left, right)| left.to_bits() == right.to_bits())
            });
    let target_nonfinite_exact = target_row_count_exact
        && baseline_sequence
            .selections
            .iter()
            .zip(&candidate_target_selections)
            .all(|(baseline, candidate)| {
                baseline.nonfinite_count == candidate.nonfinite_count
                    && candidate.nonfinite_count == 0
            });
    let continuation_row_count_exact =
        candidate_continuation.selections.len() == 1 && baseline_continuation.selections.len() == 1;
    let continuation_greedy_exact = continuation_row_count_exact
        && candidate_continuation.selections[0].indices.first()
            == baseline_continuation.selections[0].indices.first()
        && candidate_continuation.selections[0].nonfinite_count
            == baseline_continuation.selections[0].nonfinite_count;
    let continuation_topk_exact = continuation_row_count_exact
        && candidate_continuation.selections[0].indices
            == baseline_continuation.selections[0].indices
        && candidate_continuation.selections[0].nonfinite_count
            == baseline_continuation.selections[0].nonfinite_count;
    let expected_cache_rows_after = prompt.len().saturating_add(committed_token_ids.len()) as u64;
    let cache_rows_exact = target_transaction.transaction.checkpoint.cache_rows_before
        == prompt.len() as u64
        && target_transaction.transaction.cache_rows_after == expected_cache_rows_after
        && baseline_sequence.cache_rows_before == prompt.len() as u64
        && baseline_sequence.cache_rows_after == expected_cache_rows_after
        && candidate_continuation.cache_rows_before == expected_cache_rows_after
        && baseline_continuation.cache_rows_before == expected_cache_rows_after
        && candidate_continuation.cache_rows_after == baseline_continuation.cache_rows_after;
    let expected_mtp_kv_rows = prompt.len().saturating_add(draft_depth).saturating_sub(1);
    let mtp_kv_rows_exact = temporary_kv.rows() == expected_mtp_kv_rows;
    let candidate_outputs_finite = prompt_inputs.target_selection.nonfinite_count == 0
        && prompt_sync_outputs_finite
        && proposal_outputs_finite
        && target_nonfinite_exact
        && candidate_continuation.selections[0].nonfinite_count == 0;
    let architecture_and_transaction_qualified = prompt_shapes_exact
        && shifted_token_ids_exact
        && prompt_sync_execution_ok
        && recurrence_execution_ok
        && mtp_kv_rows_exact
        && acceptance_accounting_exact
        && target_greedy_exact
        && target_nonfinite_exact
        && continuation_greedy_exact
        && cache_rows_exact
        && candidate_outputs_finite;
    let useful_acceptance = accepted_draft_count > 0;
    let first_turn_wall_reduction =
        candidate_first_turn_through_commit_us < baseline_first_turn_through_commit_us;
    let incremental_wall_reduction = incremental_generation_us < baseline_generation_us;
    let ordered_topk_contract_exact = target_topk_ids_exact
        && target_nonfinite_exact
        && continuation_topk_exact
        && cache_rows_exact;
    let (draft_cap_warden_receipt, draft_cap_warden_qualified, draft_cap_continues) = if let Some(
        warden,
    ) =
        draft_cap_warden.as_mut()
    {
        let observation = Qwen35MtpDraftObservation {
            proposed_depth: draft_depth,
            accepted_drafts: accepted_draft_count,
            sequential_equivalent_us: baseline_generation_us,
            candidate_us: incremental_generation_us,
            exact_greedy_tokens: target_greedy_exact && continuation_greedy_exact,
            ordered_topk_ids_exact: ordered_topk_contract_exact,
            continuation_exact: continuation_topk_exact,
            cache_commit_exact: cache_rows_exact,
            nonfinite_count: usize::from(!candidate_outputs_finite),
            hidden_fallback_count: 0,
        };
        let observation_json = observation.as_json();
        let next_decision = warden.observe(&observation)?;
        let continues = next_decision.effective_depth > 0 && !next_decision.safety_blocked;
        (
            json!({
                "enabled": true,
                "admission": draft_cap_admission.as_ref().map(Qwen35MtpDraftAdmission::as_json),
                "initial_decision": draft_cap_initial_decision.as_ref().map(|decision| decision.as_json()),
                "observation": observation_json,
                "next_decision": next_decision.as_json(),
                "state": warden.as_json(),
                "controls_generation_completion": false,
                "depth_zero_behavior": "ordinary_autoregressive_decode_until_cooldown_or_completion",
            }),
            !next_decision.safety_blocked,
            continues,
        )
    } else {
        (
            json!({
                "enabled": false,
                "controls_generation_completion": false,
            }),
            true,
            true,
        )
    };
    let adaptive_policy_fallback_qualified =
        adaptive_draft_cap && draft_cap_warden_qualified && !draft_cap_continues;
    let qualified = architecture_and_transaction_qualified
        && (useful_acceptance || adaptive_policy_fallback_qualified);
    let speed_claim = qualified
        && ordered_topk_contract_exact
        && first_turn_wall_reduction
        && incremental_wall_reduction
        && draft_cap_continues
        && !target_device_profile;
    let target_body_invocations = 1usize.saturating_add(
        target_transaction
            .transaction
            .accepted_prefix_replay
            .is_some() as usize,
    );

    Ok((
        json!({
            "schema_version": "lokai.qwen35.q4_mtp_prompt_synchronized_chunk.v1",
            "ok": qualified,
            "status": if qualified { "passed_fail_closed" } else { "blocked" },
            "promotion_allowed": false,
            "route_allowed": false,
            "execution_ready": false,
            "speed_claim": speed_claim,
            "draft_depth": draft_depth,
            "target_device_profile": target_device_profile,
            "adaptive_draft_cap": draft_cap_warden_receipt,
            "architecture": {
                "prompt_shift": "target_token_ids_rotated_left_then_target_next_appended",
                "prompt_positions": "zero_through_prompt_len_minus_one",
                "recurrence": "previous_proposal_embedding_plus_previous_drafter_hidden",
                "temporary_mtp_kv_rows": temporary_kv.rows(),
                "expected_temporary_mtp_kv_rows": expected_mtp_kv_rows,
                "target_kv_separate_from_mtp_kv": true,
            },
            "target_prompt": {
                "token_count": prompt.len(),
                "target_token_id": target_token_id,
                "target_selection": selection_json(&prompt_inputs.target_selection),
                "shifted_token_ids": prompt_inputs.shifted_token_ids,
            },
            "prompt_synchronization": {
                "mode": if batched_prompt_sync {
                    if device_attention {
                        "row_batched_device_authoritative_attention_ffn"
                    } else if device_ffn {
                        "row_batched_device_authoritative_ffn"
                    } else {
                        "row_batched_resident_projections"
                    }
                } else {
                    "sequential_row_projections"
                },
                "device_ffn": device_ffn,
                "device_attention": device_attention,
                "device_prefc": device_prefc,
                "device_body": device_body,
                "device_recurrence": device_recurrence,
                "compare_device_ffn_host": compare_device_ffn_host,
                "compare_device_prefc_host": compare_device_prefc_host,
                "compare_device_body_split": compare_device_body_split,
                "rows": prompt_sync_rows,
                "all_executions_ok": prompt_sync_execution_ok,
                "all_outputs_finite": prompt_sync_outputs_finite,
            },
            "draft": {
                "token_ids": draft_token_ids,
                "proposal_trace": proposal_trace,
                "recurrence_trace": recurrence_trace,
                "outputs_finite": proposal_outputs_finite,
            },
            "transaction": {
                "verify_target_token_ids": target_transaction.verify_target_token_ids,
                "accepted_draft_count": accepted_draft_count,
                "accepted_prefix_len": accepted_prefix_len,
                "first_rejected_draft_index": target_transaction.first_rejected_draft_index,
                "committed_token_ids": committed_token_ids,
                "fully_accepted": fully_accepted,
                "cache_rows_before": target_transaction.transaction.checkpoint.cache_rows_before,
                "cache_rows_after_verification": target_transaction.transaction.verification.cache_rows_after,
                "cache_rows_after_commit": target_transaction.transaction.cache_rows_after,
                "resolution_operation": target_transaction.transaction.transaction_resolution.operation,
                "accepted_prefix_replay_mode": target_transaction.transaction.accepted_prefix_replay_mode,
                "target_body_invocations": target_body_invocations,
            },
            "target_transaction_profile": {
                "transaction_elapsed_us": target_transaction.transaction.elapsed_us,
                "verification_elapsed_us": target_transaction.transaction.verification.elapsed_us,
                "body_outer_elapsed_us": target_transaction.transaction.verification.body_outer_elapsed_us,
                "output_head_submit_elapsed_us": target_transaction.transaction.verification.output_head_submit_elapsed_us,
                "selection_materialize_elapsed_us": target_transaction.transaction.verification.selection_materialize_elapsed_us,
                "body": {
                    "elapsed_us": target_transaction.transaction.verification.body.elapsed_us,
                    "linear_elapsed_us": target_transaction.transaction.verification.body.linear_elapsed_us,
                    "full_elapsed_us": target_transaction.transaction.verification.body.full_elapsed_us,
                    "attention_norm_elapsed_us": target_transaction.transaction.verification.body.attention_norm_elapsed_us,
                    "device_body_ns": target_transaction.transaction.verification.body.device_body_ns,
                    "device_attention_norm_ns": target_transaction.transaction.verification.body.device_attention_norm_ns,
                    "device_linear_block_ns": target_transaction.transaction.verification.body.device_linear_block_ns,
                    "device_full_block_ns": target_transaction.transaction.verification.body.device_full_block_ns,
                    "device_event_record_count": target_transaction.transaction.verification.body.device_event_record_count,
                    "device_sync_count": target_transaction.transaction.verification.body.device_sync_count,
                    "kernel_launch_count": target_transaction.transaction.verification.body.kernel_launch_count,
                    "component_entry_count": target_transaction.transaction.verification.body.component_entry_count,
                    "host_stage_returns_avoided": target_transaction.transaction.verification.body.host_stage_returns_avoided,
                    "static_plan_reuses": target_transaction.transaction.verification.body.static_plan_reuses,
                },
                "output_head": {
                    "rows": target_transaction.transaction.verification.output_head.len(),
                    "projection_elapsed_us": target_transaction.transaction.verification.output_head.iter().map(|receipt| receipt.projection.elapsed_us).sum::<u64>(),
                    "projection_quantize_us": target_transaction.transaction.verification.output_head.iter().map(|receipt| receipt.projection.quantize_us).sum::<u64>(),
                    "projection_launches": target_transaction.transaction.verification.output_head.iter().map(|receipt| u64::from(receipt.projection.launch_count)).sum::<u64>(),
                    "topk_elapsed_us": target_transaction.transaction.verification.output_head.iter().flat_map(|receipt| receipt.topk_stages.iter()).map(|stage| stage.elapsed_us).sum::<u64>(),
                    "topk_launches": target_transaction.transaction.verification.output_head.iter().map(|receipt| receipt.topk_stages.len() as u64).sum::<u64>(),
                },
                "checkpoint": {
                    "state_copy_elapsed_us": target_transaction.transaction.checkpoint.state_copy_elapsed_us,
                    "state_copy_bytes": target_transaction.transaction.checkpoint.state_copy_bytes,
                    "state_copy_count": target_transaction.transaction.checkpoint.state_copy_count,
                    "component_rewind_elapsed_us": target_transaction.transaction.checkpoint.component_rewind_elapsed_us,
                },
                "resolution": {
                    "operation": target_transaction.transaction.transaction_resolution.operation,
                    "state_copy_elapsed_us": target_transaction.transaction.transaction_resolution.state_copy_elapsed_us,
                    "state_copy_bytes": target_transaction.transaction.transaction_resolution.state_copy_bytes,
                    "state_copy_count": target_transaction.transaction.transaction_resolution.state_copy_count,
                    "component_rewind_elapsed_us": target_transaction.transaction.transaction_resolution.component_rewind_elapsed_us,
                },
            },
            "candidate": {
                "target_trace": candidate_target_selections.iter().map(selection_json).collect::<Vec<_>>(),
                "continuation_trace": candidate_continuation.selections.iter().map(selection_json).collect::<Vec<_>>(),
            },
            "baseline": {
                "target_trace": baseline_sequence.selections.iter().map(selection_json).collect::<Vec<_>>(),
                "continuation_trace": baseline_continuation.selections.iter().map(selection_json).collect::<Vec<_>>(),
                "sequential_target_body_passes": baseline_sequence.body.len(),
            },
            "gates": {
                "prompt_shapes_exact": prompt_shapes_exact,
                "shifted_token_ids_exact": shifted_token_ids_exact,
                "prompt_sync_execution_ok": prompt_sync_execution_ok,
                "recurrence_execution_ok": recurrence_execution_ok,
                "temporary_mtp_kv_rows_exact": mtp_kv_rows_exact,
                "acceptance_accounting_exact": acceptance_accounting_exact,
                "at_least_one_draft_accepted": useful_acceptance,
                "target_row_count_exact": target_row_count_exact,
                "target_greedy_ids_exact": target_greedy_exact,
                "target_ordered_topk_ids_exact": target_topk_ids_exact,
                "target_topk_f32_bits_exact": target_topk_values_exact,
                "target_nonfinite_counts_zero_and_exact": target_nonfinite_exact,
                "committed_prefix_continuation_greedy_exact": continuation_greedy_exact,
                "committed_prefix_continuation_ordered_topk_exact": continuation_topk_exact,
                "cache_commit_exact": cache_rows_exact,
                "candidate_outputs_finite": candidate_outputs_finite,
                "architecture_and_transaction_qualified": architecture_and_transaction_qualified,
                "positive_first_turn_wall_reduction": first_turn_wall_reduction,
                "positive_incremental_generation_wall_reduction": incremental_wall_reduction,
                "adaptive_draft_cap_warden_qualified": draft_cap_warden_qualified,
                "adaptive_policy_fallback_qualified": adaptive_policy_fallback_qualified,
            },
            "timing_us": {
                "rayon_service_activation_prewarm": rayon_prewarm_us,
                "candidate_target_prompt_and_input_materialization": prompt_inputs_us,
                "candidate_mtp_prompt_synchronization": prompt_sync_us,
                "candidate_recurrence_pre_fc": recurrence_pre_fc_us_total,
                "candidate_recurrence_body": recurrence_body_us_total,
                "candidate_proposal_heads": proposal_head_us_total,
                "candidate_target_transaction": target_transaction_us,
                "candidate_incremental_generation": incremental_generation_us,
                "candidate_first_turn_through_commit": candidate_first_turn_through_commit_us,
                "baseline_sequential_generation": baseline_generation_us,
                "baseline_first_turn_through_commit": baseline_first_turn_through_commit_us,
            },
            "performance": {
                "accepted_tokens_per_target_transaction": accepted_prefix_len,
                "accepted_drafts_per_target_transaction": accepted_draft_count,
                "incremental_generation_speedup": ratio(baseline_generation_us, incremental_generation_us),
                "first_turn_speedup": ratio(baseline_first_turn_through_commit_us, candidate_first_turn_through_commit_us),
                "first_turn_wall_reduction_pct": reduction_pct(baseline_first_turn_through_commit_us, candidate_first_turn_through_commit_us),
                "target_transaction_only_speedup": ratio(baseline_sequence.elapsed_us, target_transaction.transaction.elapsed_us),
                "sequential_target_passes": baseline_sequence.body.len(),
                "candidate_target_body_invocations": target_body_invocations,
                "sequential_target_passes_avoided": baseline_sequence.body.len().saturating_sub(target_body_invocations),
            },
            "continuation_token_id": continuation_token_id,
            "ownership": {
                "prompt_capture": "lokai_model_qwen36_q4_modular_spine",
                "drafter": "lokai_model_qwen36_mtp_bf16_sidecar",
                "target_transaction": "lokai_model_qwen36_q4_modular_spine",
                "python_used": false,
                "torch_used": false,
                "monolith_callback": false,
                "rayon_threads": rayon_threads,
            },
            "remaining_boundary": if speed_claim {
                if adaptive_draft_cap {
                    "broader_prompt_quality_and_acceptance_distribution_ab"
                } else {
                    "adaptive_draft_cap_warden_and_broader_prompt_quality_ab"
                }
            } else if target_device_profile && qualified {
                "profile_only_select_next_physical_body_boundary"
            } else if adaptive_policy_fallback_qualified {
                "persistent_session_autoregressive_cooldown_and_mtp_retry"
            } else if qualified {
                "device_resident_mtp_recurrence_and_first_turn_wall_reduction"
            } else {
                "mtp_semantic_or_acceptance_repair_before_speed_work"
            },
        }),
        qualified,
    ))
}

#[cfg(target_os = "linux")]
fn run_warm_end_to_end_speed_ab(
    mut candidate_session: Qwen35Q4NativeSession,
    runtime_payload: &[u8],
    prompt: &[u32],
    sidecar: &Qwen35MtpSidecar,
    target: &Qwen35Q4MtpPreFcInputs,
    config: &Qwen35MtpPreFcConfig,
) -> Result<(Value, bool), String> {
    let candidate_started = Instant::now();

    let pre_fc_started = Instant::now();
    let pre_fc = execute_qwen35_mtp_prefc(
        sidecar,
        target.selected_token_id,
        &target.selected_token_embedding,
        &target.target_hidden_after_final_norm,
        config,
    )?;
    let pre_fc_us = elapsed_us(pre_fc_started);

    let drafter_body_started = Instant::now();
    let drafter_body = execute_qwen35_mtp_body_for_validation(
        sidecar,
        &pre_fc.output,
        prompt.len(),
        config,
        false,
    )?;
    let drafter_body_us = elapsed_us(drafter_body_started);

    let proposal_head_started = Instant::now();
    let (proposal, proposal_head) = candidate_session
        .mtp_proposal_from_normalized_host_for_validation(&drafter_body.final_norm)?;
    let proposal_head_us = elapsed_us(proposal_head_started);
    let proposal_token_id = proposal
        .indices
        .first()
        .copied()
        .ok_or_else(|| "mtp_speed_candidate_proposal_missing".to_string())?;

    let target_transaction_started = Instant::now();
    let target_transaction = candidate_session
        .execute_mtp_pair_transaction_for_validation(target.selected_token_id, proposal_token_id)?;
    let target_transaction_us = elapsed_us(target_transaction_started);
    let candidate_total_us = elapsed_us(candidate_started);

    let accepted_prefix_len = target_transaction.transaction.accepted_prefix_len;
    let committed_token_ids = if target_transaction.draft_accepted {
        vec![target.selected_token_id, proposal_token_id]
    } else {
        vec![target.selected_token_id]
    };
    if accepted_prefix_len != committed_token_ids.len() {
        return Err(format!(
            "mtp_speed_candidate_acceptance_mismatch:{accepted_prefix_len}!={}",
            committed_token_ids.len()
        ));
    }

    let candidate_target_selections = if target_transaction.draft_accepted {
        target_transaction
            .transaction
            .verification
            .selections
            .clone()
    } else {
        target_transaction
            .transaction
            .accepted_prefix_replay
            .as_ref()
            .ok_or_else(|| "mtp_speed_candidate_replay_missing".to_string())?
            .selections
            .clone()
    };
    let continuation_token_id = candidate_target_selections
        .last()
        .and_then(|selection| selection.indices.first())
        .copied()
        .ok_or_else(|| "mtp_speed_candidate_continuation_token_missing".to_string())?;
    let candidate_continuation =
        candidate_session.execute_cached_sequence_for_validation(&[continuation_token_id])?;
    drop(candidate_session);

    let mut baseline_session = open_session(runtime_payload, 4, "q4_mtp_speed_baseline")?;
    baseline_session.execute_prompt(prompt)?;
    let baseline_started = Instant::now();
    let baseline_sequence =
        baseline_session.execute_cached_sequence_for_validation(&committed_token_ids)?;
    let baseline_total_us = elapsed_us(baseline_started);
    let baseline_continuation =
        baseline_session.execute_cached_sequence_for_validation(&[continuation_token_id])?;

    let target_row_count_exact = baseline_sequence.selections.len()
        == candidate_target_selections.len()
        && baseline_sequence.selections.len() == committed_token_ids.len();
    let target_greedy_exact = target_row_count_exact
        && baseline_sequence
            .selections
            .iter()
            .zip(&candidate_target_selections)
            .all(|(baseline, candidate)| baseline.indices.first() == candidate.indices.first());
    let target_topk_ids_exact = target_row_count_exact
        && baseline_sequence
            .selections
            .iter()
            .zip(&candidate_target_selections)
            .all(|(baseline, candidate)| baseline.indices == candidate.indices);
    let target_topk_values_exact = target_row_count_exact
        && baseline_sequence
            .selections
            .iter()
            .zip(&candidate_target_selections)
            .all(|(baseline, candidate)| {
                baseline.values.len() == candidate.values.len()
                    && baseline
                        .values
                        .iter()
                        .zip(&candidate.values)
                        .all(|(left, right)| left.to_bits() == right.to_bits())
            });
    let target_nonfinite_exact = target_row_count_exact
        && baseline_sequence
            .selections
            .iter()
            .zip(&candidate_target_selections)
            .all(|(baseline, candidate)| {
                baseline.nonfinite_count == candidate.nonfinite_count
                    && candidate.nonfinite_count == 0
            });
    let continuation_row_count_exact =
        baseline_continuation.selections.len() == 1 && candidate_continuation.selections.len() == 1;
    let continuation_greedy_exact = continuation_row_count_exact
        && baseline_continuation.selections[0].indices.first()
            == candidate_continuation.selections[0].indices.first()
        && baseline_continuation.selections[0].nonfinite_count
            == candidate_continuation.selections[0].nonfinite_count;
    let continuation_topk_exact = continuation_row_count_exact
        && baseline_continuation.selections[0].indices
            == candidate_continuation.selections[0].indices
        && baseline_continuation.selections[0].nonfinite_count
            == candidate_continuation.selections[0].nonfinite_count;
    let cache_rows_exact = baseline_sequence.cache_rows_before == prompt.len() as u64
        && target_transaction.transaction.checkpoint.cache_rows_before == prompt.len() as u64
        && baseline_sequence.cache_rows_after
            == prompt.len().saturating_add(committed_token_ids.len()) as u64
        && target_transaction.transaction.cache_rows_after == baseline_sequence.cache_rows_after
        && baseline_continuation.cache_rows_before == baseline_sequence.cache_rows_after
        && candidate_continuation.cache_rows_before
            == target_transaction.transaction.cache_rows_after
        && baseline_continuation.cache_rows_after == candidate_continuation.cache_rows_after;
    let execution_without_oracle = pre_fc
        .receipt
        .get("qualification_oracle_executed")
        .and_then(Value::as_bool)
        == Some(false)
        && drafter_body
            .receipt
            .pointer("/qualification/cpu_projection_comparison_requested")
            .and_then(Value::as_bool)
            == Some(false);
    let candidate_outputs_finite = proposal.nonfinite_count == 0
        && candidate_target_selections
            .iter()
            .all(|selection| selection.nonfinite_count == 0)
        && candidate_continuation.selections[0].nonfinite_count == 0;
    let ordered_topk_contract_exact = target_topk_ids_exact
        && target_nonfinite_exact
        && continuation_topk_exact
        && cache_rows_exact;
    let greedy_contract_exact = target_greedy_exact
        && target_nonfinite_exact
        && continuation_greedy_exact
        && cache_rows_exact;
    let positive_wall_reduction = candidate_total_us < baseline_total_us;
    let end_to_end_speedup = ratio(baseline_total_us, candidate_total_us);
    let end_to_end_reduction_pct = reduction_pct(baseline_total_us, candidate_total_us);
    let target_only_speedup = ratio(
        baseline_sequence.elapsed_us,
        target_transaction.transaction.elapsed_us,
    );
    let ordered_topk_speed_claim = target_transaction.draft_accepted
        && ordered_topk_contract_exact
        && execution_without_oracle
        && candidate_outputs_finite
        && positive_wall_reduction;
    let greedy_speed_claim = target_transaction.draft_accepted
        && greedy_contract_exact
        && execution_without_oracle
        && candidate_outputs_finite
        && positive_wall_reduction;
    let qualified = greedy_speed_claim;

    Ok((
        json!({
            "schema_version": "lokai.qwen35.q4_mtp_warm_speed_ab.v1",
            "ok": qualified,
            "status": if qualified { "passed_bounded_greedy" } else { "blocked" },
            "promotion_allowed": false,
            "route_allowed": false,
            "measurement_boundary": "warm_drafter_prefc_through_atomic_target_commit",
            "excluded_qualification_work": [
                "prompt_prefill",
                "target_selection_and_mtp_architecture_input_materialization",
                "cpu_projection_oracles",
                "post_commit_continuation_probe"
            ],
            "decode_policy_eligibility": if ordered_topk_speed_claim {
                "ordered_topk"
            } else if greedy_speed_claim {
                "greedy_only"
            } else {
                "none"
            },
            "speed_claim": ordered_topk_speed_claim,
            "greedy_speed_claim": greedy_speed_claim,
            "proposal": {
                "token_id": proposal_token_id,
                "topk_ids": proposal.indices,
                "topk_value_bits": proposal.values.iter().map(|value| format!("{:08x}", value.to_bits())).collect::<Vec<_>>(),
                "nonfinite_count": proposal.nonfinite_count,
            },
            "transaction": {
                "target_token_id": target.selected_token_id,
                "draft_token_id": proposal_token_id,
                "draft_accepted": target_transaction.draft_accepted,
                "accepted_prefix_len": accepted_prefix_len,
                "committed_token_ids": committed_token_ids,
                "verify_target_token_id": target_transaction.verify_target_token_id,
                "cache_rows_before": target_transaction.transaction.checkpoint.cache_rows_before,
                "cache_rows_after_verification": target_transaction.transaction.verification.cache_rows_after,
                "cache_rows_after_commit": target_transaction.transaction.cache_rows_after,
                "resolution_operation": target_transaction.transaction.transaction_resolution.operation,
                "state_copy_count": target_transaction.transaction.transaction_resolution.state_copy_count,
                "accepted_prefix_replay_mode": target_transaction.transaction.accepted_prefix_replay_mode,
            },
            "candidate": {
                "target_trace": candidate_target_selections.iter().map(selection_json).collect::<Vec<_>>(),
                "continuation_trace": candidate_continuation.selections.iter().map(selection_json).collect::<Vec<_>>(),
                "target_body_passes": 1,
                "target_kernel_launch_count": target_transaction.transaction.verification.body.kernel_launch_count,
                "pre_fc": pre_fc.receipt,
                "drafter_body": drafter_body.receipt,
                "proposal_head": {
                    "projection": proposal_head.projection,
                    "topk_stages": proposal_head.topk_stages,
                },
            },
            "baseline": {
                "target_trace": baseline_sequence.selections.iter().map(selection_json).collect::<Vec<_>>(),
                "continuation_trace": baseline_continuation.selections.iter().map(selection_json).collect::<Vec<_>>(),
                "target_body_passes": baseline_sequence.body.len(),
                "target_kernel_launch_count": baseline_sequence.body.iter().map(|receipt| receipt.kernel_launch_count).sum::<u64>(),
            },
            "gates": {
                "draft_accepted": target_transaction.draft_accepted,
                "target_row_count_exact": target_row_count_exact,
                "target_greedy_ids_exact": target_greedy_exact,
                "target_ordered_topk_ids_exact": target_topk_ids_exact,
                "target_topk_f32_bits_exact": target_topk_values_exact,
                "target_nonfinite_counts_zero_and_exact": target_nonfinite_exact,
                "committed_prefix_continuation_greedy_exact": continuation_greedy_exact,
                "committed_prefix_continuation_ordered_topk_exact": continuation_topk_exact,
                "cache_commit_exact": cache_rows_exact,
                "execution_without_cpu_oracle": execution_without_oracle,
                "candidate_outputs_finite": candidate_outputs_finite,
                "positive_total_wall_reduction": positive_wall_reduction,
                "ordered_topk_contract_exact": ordered_topk_contract_exact,
                "greedy_contract_exact": greedy_contract_exact,
            },
            "timing_us": {
                "candidate_total": candidate_total_us,
                "candidate_pre_fc": pre_fc_us,
                "candidate_drafter_body": drafter_body_us,
                "candidate_proposal_head": proposal_head_us,
                "candidate_target_transaction": target_transaction_us,
                "candidate_target_transaction_receipt": target_transaction.transaction.elapsed_us,
                "candidate_target_verification": target_transaction.transaction.verification.elapsed_us,
                "baseline_sequential_total": baseline_total_us,
                "baseline_sequential_receipt": baseline_sequence.elapsed_us,
            },
            "performance": {
                "end_to_end_speedup": end_to_end_speedup,
                "end_to_end_wall_reduction_pct": end_to_end_reduction_pct,
                "target_only_speedup": target_only_speedup,
                "sequential_target_passes": baseline_sequence.body.len(),
                "chunk_target_passes": 1,
                "sequential_target_passes_avoided": baseline_sequence.body.len().saturating_sub(1),
            },
            "continuation_token_id": continuation_token_id,
        }),
        qualified,
    ))
}

#[cfg(target_os = "linux")]
fn open_session(
    runtime_payload: &[u8],
    admitted_steps: usize,
    stream_label: &str,
) -> Result<Qwen35Q4NativeSession, String> {
    let payload_sha256: [u8; 32] = Sha256::digest(runtime_payload).into();
    let phase_a = serde_json::to_vec(&json!({
        "schema_version": QWEN35_PHASE_A_MODULE_BINDING_SCHEMA_V1,
        "model_id": MODEL_ID,
        "backend_id": BACKEND_ID,
        "runtime_path_id": "qwen3_5_hybrid.q4.cuda.mtp_prefc_canary",
        "runtime_payload_sha256": hex_digest(&payload_sha256),
    }))
    .map_err(|error| format!("phase_a_contract_serialize:{error}"))?;
    let phase_a_sha256: [u8; 32] = Sha256::digest(&phase_a).into();
    let activation = Qwen35RuntimeActivation::open(
        MODEL_ID,
        BACKEND_ID,
        1,
        &phase_a,
        phase_a_sha256,
        runtime_payload,
    )
    .map_err(|error| format!("runtime_activation:{error}"))?;
    let binding = activation
        .q4_runtime()
        .cloned()
        .ok_or_else(|| "q4_runtime_binding_missing".to_string())?;
    let body_variant = CudaQ4Q8BodyVariant::from_name(&binding.body_variant)?;
    let owner = open_qwen35_q4_native_owner(
        activation,
        Qwen35Q4NativeOwnerConfig {
            cuda_architecture: binding.cuda_architecture,
            component_artifact: binding.component_artifact,
            component_sha256: hex_digest(&binding.component_sha256),
            body_variant,
            cache_capacity_rows: binding.cache_capacity_rows,
            primary_kv_dtype: lokai_backend_cuda::kv_cache_dtype::KvCacheDtype::F32,
            projection_threads: binding.projection_threads,
            rope_theta: binding.rope_theta,
            top_k: binding.top_k,
            rms_epsilon: binding.rms_epsilon,
            prompt_prefill_mode: binding.prompt_prefill_mode,
            input_rms_norm_mode: binding.input_rms_norm_mode,
            attention_input_mode: binding.attention_input_mode,
            output_head_mode: binding.output_head_mode,
            stream_label: stream_label.into(),
        },
    )?;
    let completion = Qwen35AdaptiveCompletionContract::from_json("{}", admitted_steps, VOCAB_SIZE)?;
    owner.into_session(completion, admitted_steps)
}

#[cfg(target_os = "linux")]
fn sha256_file(path: &Path) -> Result<[u8; 32], String> {
    let mut file =
        File::open(path).map_err(|error| format!("sha256_open:{}:{error}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 8 * 1024 * 1024];
    loop {
        let count = file
            .read(&mut buffer)
            .map_err(|error| format!("sha256_read:{}:{error}", path.display()))?;
        if count == 0 {
            break;
        }
        hasher.update(&buffer[..count]);
    }
    Ok(hasher.finalize().into())
}

#[cfg(target_os = "linux")]
fn parse_ids(raw: &str) -> Result<Vec<u32>, String> {
    let values = raw
        .split(',')
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(|value| {
            value
                .parse::<u32>()
                .map_err(|error| format!("token_id_invalid:{value}:{error}"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    if values.is_empty() {
        return Err("token_ids_empty".into());
    }
    Ok(values)
}

#[cfg(target_os = "linux")]
fn required_arg(flag: &str) -> Result<String, String> {
    optional_arg(flag).ok_or_else(|| format!("missing_argument:{flag}"))
}

#[cfg(target_os = "linux")]
fn optional_arg(flag: &str) -> Option<String> {
    let mut args = env::args().skip(1);
    while let Some(argument) = args.next() {
        if argument == flag {
            return args.next();
        }
    }
    None
}

#[cfg(target_os = "linux")]
fn has_flag(flag: &str) -> bool {
    env::args().skip(1).any(|argument| argument == flag)
}

#[cfg(target_os = "linux")]
fn elapsed_us(started: Instant) -> u64 {
    started.elapsed().as_micros().try_into().unwrap_or(u64::MAX)
}

#[cfg(target_os = "linux")]
fn ratio(numerator: u64, denominator: u64) -> f64 {
    if denominator == 0 {
        0.0
    } else {
        numerator as f64 / denominator as f64
    }
}

#[cfg(target_os = "linux")]
fn reduction_pct(control: u64, candidate: u64) -> f64 {
    if control == 0 {
        0.0
    } else {
        (1.0 - candidate as f64 / control as f64) * 100.0
    }
}

#[cfg(target_os = "linux")]
fn selection_json(selection: &lokai_backend_cuda::q4_token_io_session::Q4TokenSelection) -> Value {
    json!({
        "token_id": selection.indices.first().copied(),
        "topk_ids": selection.indices,
        "topk_value_bits": selection.values.iter().map(|value| format!("{:08x}", value.to_bits())).collect::<Vec<_>>(),
        "nonfinite_count": selection.nonfinite_count,
    })
}

#[cfg(target_os = "linux")]
fn hex_digest(digest: &[u8; 32]) -> String {
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}
