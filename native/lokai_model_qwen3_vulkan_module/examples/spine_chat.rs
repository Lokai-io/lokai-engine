//! Independent, opt-in whole-session experiment. Only use a locally built
//! library you trust. This does not write bindings or change product defaults.
use lokai_model_qwen3_vulkan_module::route::{hardware_document, VulkanRoute};
use lokai_runtime_abi::*;
use lokai_runtime_host::{
    admit_candidate_packet_route, inspect_runtime_module_artifact, open_candidate_packet_session,
    CandidateRuntimeSession, HostError,
};
use lokai_runtime_loader::LoaderError;
use lokai_tokenizer::StreamingTokenDecoder;
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    env, fs, io,
    path::PathBuf,
    time::{Duration, Instant},
};

#[path = "../../lokai_model_qwen3_vulkan/examples/runner/template.rs"]
mod template;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const FLAGS: u64 = LOKAI_EXECUTION_FLAG_REQUIRE_NATIVE_WARDEN
    | LOKAI_EXECUTION_FLAG_CAPTURE_OUTPUT_SHA256
    | LOKAI_EXECUTION_FLAG_ALLOW_ADAPTIVE_STEPS;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Study {
    vulkan: VulkanRoute,
    context_rows: u32,
    #[serde(default)]
    conversations: Vec<Vec<Input>>,
    #[serde(default)]
    exercise_recovery: bool,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Input {
    Message(String),
    Tokenized { ids: Vec<u32> },
}

fn sha(b: &[u8]) -> String {
    format!("{:x}", Sha256::digest(b))
}

fn bytes(v: &Value) -> Vec<u8> {
    serde_json::to_vec(v).expect("JSON")
}

fn work(seal: &Value, ordinal: u64, thread: usize, iteration: usize, input: &[u32]) -> Vec<u8> {
    let mut w = seal.clone();
    w.as_object_mut().unwrap().remove("hardware_snapshot");
    w["schema_version"] = json!("lokai.phase_a.work_authority.v1");
    w["phase_a_epoch"] = json!(ordinal);
    w["request_id"] = json!(format!("vulkan-work-{ordinal}"));
    let scope = json!({"purpose":"local_text_comparison","backend":"vulkan","epoch":ordinal,
        "prompt_sha256":sha(&bytes(&json!(input))),"actions":[]});
    w["capability_route_receipt_sha256"] = json!(sha(&bytes(&scope)));
    bytes(&json!({"phase_a_work_authority":w,"candidate_scope":scope,
        "schema_version":"lokai.adaptive_completion.v1","enabled":true,
        "initial_decode_steps":1,"continuation_enabled":true,"stop_token_ids":[151645],
        "harness_session":{
        "schema_version":"lokai.qwen35_hybrid_session.v1","enabled":true,
        "session_id":format!("candidate-chat-{thread}"),"iteration":iteration,
        "reset":iteration==1,"mode":if iteration==1 {"start"} else {"append"}
    }}))
}

fn expect_status<T>(out: std::result::Result<T, HostError>, expected: i32) -> Result<()> {
    match out {
        Err(HostError::Loader(LoaderError::SessionExecuteFailed(status))) if status == expected => {
            Ok(())
        }
        Err(e) => Err(e.into()),
        Ok(_) => Err("unexpected module acceptance".into()),
    }
}

fn main() -> Result<()> {
    let mut args = env::args_os().skip(1).collect::<Vec<_>>();
    let describe = args.first().is_some_and(|s| s == "--describe");
    if describe {
        args.remove(0);
    }
    if args.len() != 4 {
        return Err(
            "usage: spine_chat [--describe] LIBRARY EXPECTED_LIBRARY_SHA256 PACK IDENTITY < study.json".into(),
        );
    }
    let study: Study = serde_json::from_reader(io::stdin().lock())?;
    let bound = study.context_rows;
    if bound < 2 {
        return Err("invalid context reservation".into());
    }
    if !describe
        && (study.conversations.is_empty()
            || study.conversations.iter().any(Vec::is_empty)
            || study.exercise_recovery && study.conversations[0].len() < 2)
    {
        return Err("include conversations with a follow-up for rollback testing".into());
    }
    let library = PathBuf::from(&args[0]).canonicalize()?;
    let expected = args[1].to_str().ok_or("expected sha256")?;
    if sha(&fs::read(&library)?) != expected {
        return Err("library identity changed".into());
    }
    let pack = PathBuf::from(&args[2]).canonicalize()?;
    let identity = PathBuf::from(&args[3]).canonicalize()?;
    let tok = pack.join("tokenizer.json");
    let tokenizer = tok.to_str().ok_or("tokenizer path")?;
    let module = inspect_runtime_module_artifact(&library)?;
    let manifest: Value = serde_json::from_slice(&module.manifest)?;
    let caps = module.module_kind_flags & LOKAI_MODULE_KNOWN_CAPABILITY_MASK;
    let model = &manifest["model_ids"][0];
    let qtype = &manifest["qtypes"][0];
    if module.artifact_sha256 != expected
        || module.claims_full_glass_box_capabilities
        || !module.cancellation_supported
        || module.external_opaque_executor
        || manifest["module_id"] != module.module_id
        || manifest["backend_ids"] != json!(["vulkan"])
        || manifest["identity_manifest_sha256"] != sha(&fs::read(&identity)?)
        || caps
            != (LOKAI_MODULE_CAP_NATIVE_WARDEN_TOKEN_CONTROL
                | LOKAI_MODULE_CAP_MLF_SOURCE_OWNERSHIP
                | LOKAI_MODULE_CAP_EXACT_LIFECYCLE_RECEIPTS)
    {
        return Err("unexpected module or pack".into());
    }
    let hw = study.vulkan.hardware()?;
    let hardware = hardware_document(&hw);
    let payload = bytes(&json!({
        "schema_version":"lokai.qwen35.runtime_pack_locator.v1",
        "model_id":model, "backend_id":"vulkan", "runtime_path_id":manifest["runtime_path_id"],
        "qtype":qtype, "identity_manifest_path":identity,"pack_root":pack,
        "identity_manifest_sha256":manifest["identity_manifest_sha256"],
        "kernel_module_sha256":module.module_build_sha256,
        "context_capacity_rows":bound,"vulkan":study.vulkan,"vulkan_hardware":hardware
    }));
    let binding = json!({
        "enabled":true,"path_id":manifest["runtime_path_id"],"module_id":module.module_id,
        "readiness":"canary","model_ids":[model],"architecture_ids":manifest["architecture_ids"],
        "backend_ids":["vulkan"],"qtypes":[qtype],"phase_path_ids":manifest["phase_path_ids"],
        "policy_ids":manifest["policy_ids"],"artifact_sha256":expected,
        "module_build_sha256":module.module_build_sha256,"implemented_capability_flags":caps,
        "required_capability_flags":caps,"min_device_bytes":hw.available_device_bytes,
        "min_host_bytes":hw.available_host_bytes,"required_hardware_features":hw.feature_ids
    });
    let mut packet = json!({
        "schema_version":"lokai.runtime_candidate_execution.v1","artifact_path":library,"route_binding":binding,
        "route_request":{"model_id":model,"architecture_id":"standard_qwen3","backend_id":"vulkan",
            "qtype":qtype,"required_phase_path_ids":manifest["phase_path_ids"],
            "required_capability_flags":caps,"allow_unpromoted":true},
        "hardware":hardware,
        "session":{"request_id":"vulkan-local-example","model_id":model,"backend_id":"vulkan",
            "phase_a_epoch":1,"module_policy_flags":0,"runtime_payload_sha256":sha(&payload),
            "sealed_phase_a_contract_sha256":""},
        "execution":{"requested_steps":1,"maximum_steps":bound,"topk_trace_width":0,
            "execution_flags":FLAGS,"work_unit_contract_sha256":""}
    });
    let route = admit_candidate_packet_route(&bytes(&packet))?;
    if describe {
        // Emit a canary description only. The installer must still bind the exact
        // serialized payload and the module re-probes the adapters at activation.
        let locator: Value = serde_json::from_slice(&payload)?;
        println!(
            "{}",
            json!({
                "schema_version":"lokai.vulkan.candidate_description.v1",
                "admission":route,"runtime_payload":locator,
                "candidate":{
                    "schema_version":"lokai.runtime_candidate_installation.v1",
                    "production_admission":false,"artifact_path":library,
                    "route_binding":binding,"route_request":packet["route_request"],
                    "runtime_features":{"per_work_phase_a_authority_reseal":true,
                        "phase_a_hardware_snapshot":true,"vulkan_resident_graph":true,
                    "numeric_literal_repetition":true,"cross_request_kv_continuation":true},
                    "runtime_payload_schema_version":locator["schema_version"],
                    "execution_limits":{"row_count":1,"maximum_context_rows":bound,
                        "maximum_steps":bound,"maximum_topk_trace_width":0}
                }
            })
        );
        return Ok(());
    }
    let seal = json!({"schema_version":"lokai.phase_a.runtime_module_binding.v1",
        "model_id":model,"backend_id":"vulkan","runtime_path_id":route["path_id"],
        "runtime_payload_sha256":sha(&payload),"route_binding_sha256":route["route_binding_sha256"],
        "hardware_snapshot_sha256":route["hardware_snapshot_sha256"],"hardware_snapshot":hardware,
        "runtime_path_admission_sha256":route["admission_sha256"]});
    let first = bytes(&seal);
    packet["session"]["sealed_phase_a_contract_sha256"] = json!(sha(&first));
    let start = Instant::now();
    let mut session = open_candidate_packet_session(&bytes(&packet), &payload, &first)?;
    println!(
        "{}",
        json!({"kind":"activation","route":session.runtime_path_receipt(),
        "open_us":start.elapsed().as_micros() as u64,"production_admission":false})
    );
    run(&mut session, &study, &seal, tokenizer)
}

fn hex_hash(h: &[u8; 32]) -> String {
    h.iter().map(|b| format!("{b:02x}")).collect()
}

fn run(
    session: &mut CandidateRuntimeSession,
    study: &Study,
    seal: &Value,
    tokenizer: &str,
) -> Result<()> {
    let limit = study.context_rows;
    let mut epoch = 0;
    for (thread, conversation) in study.conversations.iter().enumerate() {
        let mut retained = 0;
        for (i, prompt) in conversation.iter().enumerate() {
            let ids = match prompt {
                Input::Message(text) => template::prompt(tokenizer, text, i > 0)?,
                Input::Tokenized { ids } => ids.clone(),
            };
            if ids.is_empty() {
                return Err("empty prompt".into());
            }
            if study.exercise_recovery && thread == 0 && i == 1 {
                // All retries must see the original prefix, even after a partial append.
                epoch += 1;
                let partial = work(seal, epoch, thread, i + 1, &ids);
                expect_status(
                    session.execute_work(
                        1,
                        1,
                        0,
                        FLAGS | LOKAI_EXECUTION_FLAG_CAPTURE_TENSOR_TOUCH_TRACE,
                        &partial,
                        &ids,
                        &[0],
                    ),
                    LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT,
                )?;
                let result = session
                    .execute_work(1, 1, 0, FLAGS, &partial, &ids, &[0])?
                    .result;
                let r: Value = serde_json::from_slice(&result.receipt)?;
                if r["committed"] != false
                    || r["cache_rows_after"] != retained
                    || r["stop_reason"] != "maximum_steps"
                    || r["warden"]["completion_accepted"] != false
                    || r["conversation_session"]["iteration"] != i
                    || r["conversation_session"]["next_append_pending_rows"] != 1
                {
                    return Err("incomplete turn committed".into());
                }
                expect_status(
                    session.execute_work(1, 1, 0, FLAGS, &partial, &ids, &[0]),
                    LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED,
                )?;
                epoch += 1;
                let mut guarded: Value =
                    serde_json::from_slice(&work(seal, epoch, thread, i + 1, &ids))?;
                guarded["forbidden_completion_token_ids"] = json!([result.output_token_ids[0]]);
                let rejected = session
                    .execute_work(1, limit, 0, FLAGS, &bytes(&guarded), &ids, &[0])?
                    .result;
                let r: Value = serde_json::from_slice(&rejected.receipt)?;
                if r["committed"] != false
                    || r["cache_rows_after"] != retained
                    || r["warden"]["terminated_by"] != "invalid_completion_control_token"
                    || rejected.output_token_ids.len() != 1
                {
                    return Err("invalid control token was not stopped before append".into());
                }
                epoch += 1;
                let unrelated = work(seal, epoch, thread + 1, i + 1, &ids);
                expect_status(
                    session.execute_work(1, 1, 0, FLAGS, &unrelated, &ids, &[0]),
                    LOKAI_RUNTIME_STATUS_EXECUTION_FAILED,
                )?;
                epoch += 1;
                let huge = vec![ids[0]; limit as usize];
                let oversize = work(seal, epoch, thread, i + 1, &huge);
                expect_status(
                    session.execute_work(1, 1, 0, FLAGS, &oversize, &huge, &[0]),
                    LOKAI_RUNTIME_STATUS_EXECUTION_FAILED,
                )?;
                println!(
                    "{}",
                    json!({"kind":"rollback","retained":retained,
                    "rejected":["unsupported_trace","replay","invalid_control_token","wrong_conversation","overflow"],"uncommitted":true})
                );
            }
            epoch += 1;
            let contract = work(seal, epoch, thread, i + 1, &ids);
            let started = Instant::now();
            let result = session
                .execute_work(1, limit, 0, FLAGS, &contract, &ids, &[0])?
                .result;
            let us = started.elapsed().as_micros() as u64;
            let r: Value = serde_json::from_slice(&result.receipt)?;
            let tokens = &result.output_token_ids;
            let prompt_rows = ids.len() + usize::from(i > 0);
            let new_rows = retained + prompt_rows + tokens.len() - 1;
            let hash = hex_hash(&result.generated_token_ids_sha256);
            if tokens.last() != Some(&151645)
                || r["committed"] != true
                || r["prompt_token_count"] != prompt_rows
                || r["cache_rows_before"] != retained
                || r["cache_rows_after"] != new_rows
                || r["conversation_session"]["iteration"] != i + 1
                || r["native_warden"]["required"] != true
                || r["warden"]["completion_accepted"] != true
                || r["warden"]["actual_decode_steps"] != tokens.len()
                || r["conversation_session"]["next_append_pending_rows"] != 1
                || r["phase_a_work_authority"]["phase_a_epoch"] != epoch
                || r["work_unit_contract_sha256"] != sha(&contract)
                || r["generated_token_ids_sha256"] != hash
            {
                return Err(format!(
                    "uncommitted or inconsistent turn {thread}:{i} ({})",
                    r["stop_reason"]
                )
                .into());
            }
            let text = StreamingTokenDecoder::new(tokenizer)?.push(&tokens[..tokens.len() - 1])?;
            if thread == 0 && i == 0 {
                println!("{}", json!({"kind":"loaded","vulkan":r["vulkan"]}));
            }
            println!(
                "{}",
                json!({"kind":"turn","thread":thread,"iteration":i+1,"text":text,
                "host_us":us,"module_ns":result.module_elapsed_ns,"receipt_sha256":hex_hash(&result.receipt_sha256),
                "output_ids_sha256":hash,"reused":retained,"retained":new_rows,
                "prompt":prompt_rows,"steps":tokens.len(),"prefill_us":r["prompt_wall_us"],
                "decode_us":r["decode_wall_us"],"elapsed_us":r["elapsed_us"],"reason":r["stop_reason"]})
            );
            retained = new_rows;
        }
    }
    if study.exercise_recovery {
        let cancel = session.cancellation_handle()?;
        let ids = vec![198; limit as usize / 2];
        let contract = work(seal, epoch + 1, study.conversations.len(), 1, &ids);
        let started = Instant::now();
        let task = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(150));
            let request = LokaiSessionCancelV1 {
                header: LokaiAbiHeaderV1::new::<LokaiSessionCancelV1>(),
                reason: LokaiBytesV1::empty(),
                cancellation_epoch: 1,
                flags: 0,
                reserved: [0; 4],
            };
            cancel.cancel(&request).map_err(|e| e.to_string())
        });
        let result = session.execute_work(1, limit, 0, FLAGS, &contract, &ids, &[0]);
        task.join().map_err(|_| "cancel thread")??;
        expect_status(result, LOKAI_RUNTIME_STATUS_CANCELLED)?;
        expect_status(
            session.execute_work(1, limit, 0, FLAGS, &contract, &ids, &[0]),
            LOKAI_RUNTIME_STATUS_CANCELLED,
        )?;
        println!(
            "{}",
            json!({"kind":"cancelled","sticky":true,"elapsed_us":started.elapsed().as_micros() as u64})
        );
    }
    Ok(())
}
