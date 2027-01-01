//! The host executes and releases one result at a time. Only cancellation may
//! race execution and it touches a different field of the live owner.
use crate::{
    authority::{Activation, Work},
    hash, hex, manifest,
    route::Locator,
    BACKEND, BUILD, CAPS, MODEL, MODULE, PATH, QTYPE,
};
use lokai_model_qwen3_vulkan::{Conversation, TokenDecision, Turn, VOCAB};
use lokai_runtime_abi::*;
use lokai_runtime_core::{AdaptiveCompletionContract, AdaptiveCompletionState};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    panic::{catch_unwind, AssertUnwindSafe},
    ptr, slice,
    sync::atomic::{AtomicU64, Ordering},
    time::Instant,
};

const INVALID: i32 = LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT;
const REJECT: i32 = LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED;
const FAILED: i32 = LOKAI_RUNTIME_STATUS_EXECUTION_FAILED;
const CANCELLED: i32 = LOKAI_RUNTIME_STATUS_CANCELLED;
const MAX_CONTRACT_BYTES: u64 = 4 * 1024 * 1024;

struct Output {
    tokens: Vec<u32>,
    receipt: Vec<u8>,
}

struct Execution {
    activation: Activation,
    chat: Conversation,
    launch: Value,
    output: Option<Output>,
    poisoned: bool,
}

struct Owner {
    cancelled: AtomicU64,
    execution: Execution,
}

fn view(bytes: &[u8]) -> LokaiBytesV1 {
    LokaiBytesV1 {
        ptr: bytes.as_ptr(),
        len: bytes.len() as u64,
    }
}

// SAFETY: the host owns the pointed-to bytes until its ABI call returns.
unsafe fn bytes<'a>(v: &'a LokaiBytesV1) -> Result<&'a [u8], i32> {
    if v.len == 0 || v.len > MAX_CONTRACT_BYTES || v.ptr.is_null() {
        return Err(INVALID);
    }
    Ok(unsafe { slice::from_raw_parts(v.ptr, v.len as usize) })
}

fn guarded(job: impl FnOnce() -> Result<(), i32>) -> i32 {
    match catch_unwind(AssertUnwindSafe(job)) {
        Ok(Ok(())) => LOKAI_RUNTIME_STATUS_OK,
        Ok(Err(status)) => status,
        Err(_) => FAILED,
    }
}

unsafe extern "C" fn create(
    request: *const LokaiSessionOpenV1,
    out: *mut LokaiSessionHandleV1,
) -> i32 {
    if out.is_null() {
        return INVALID;
    }
    unsafe {
        *out = ptr::null_mut();
    }
    guarded(|| {
        let r = unsafe { request.as_ref() }
            .filter(|r| r.is_well_formed())
            .ok_or(INVALID)?;
        if unsafe { bytes(&r.model_id)? } != MODEL.as_bytes()
            || unsafe { bytes(&r.backend_id)? } != BACKEND.as_bytes()
            || r.module_policy_flags != 0
            || r.reserved != [0; 8]
        {
            return Err(REJECT);
        }
        let payload = unsafe { bytes(&r.runtime_payload_handle)? };
        let seal = unsafe { bytes(&r.sealed_phase_a_contract)? };
        let activation = Activation::verify(
            seal,
            r.sealed_phase_a_contract_sha256,
            payload,
            r.phase_a_epoch,
        )
        .ok_or(REJECT)?;
        let locator = Locator::parse(payload).map_err(|_| REJECT)?;
        let (chat, launch) = locator.activate(activation.hardware()).map_err(|error| {
            // The v1 session ABI has no error string. Report only the typed,
            // path-free integrity diagnostic, never raw driver or OS errors.
            if let Some(check) =
                error.downcast_ref::<lokai_model_qwen3_vulkan::verified::PackCheckError>()
            {
                use std::io::Write;
                let _ = writeln!(std::io::stderr().lock(), "{check}");
            }
            FAILED
        })?;
        let execution = Execution {
            activation,
            chat,
            launch,
            output: None,
            poisoned: false,
        };
        let owner = Box::new(Owner {
            cancelled: AtomicU64::new(0),
            execution,
        });
        unsafe {
            *out = Box::into_raw(owner).cast();
        }
        Ok(())
    })
}

struct Request<'a> {
    abi: &'a LokaiExecuteRequestV1,
    contract: &'a [u8],
    input: &'a [u32],
    adaptive: bool,
    budget: usize,
}

impl<'a> Request<'a> {
    unsafe fn read(r: &'a LokaiExecuteRequestV1, capacity: usize) -> Result<Self, i32> {
        const ALLOWED: u64 = LOKAI_EXECUTION_FLAG_REQUIRE_NATIVE_WARDEN
            | LOKAI_EXECUTION_FLAG_CAPTURE_OUTPUT_SHA256
            | LOKAI_EXECUTION_FLAG_ALLOW_ADAPTIVE_STEPS;
        if !r.is_well_formed()
            || r.input.row_count != 1
            || r.input.token_count == 0
            || r.input.token_count > capacity as u64
            || r.input.reserved != 0
            || r.requested_steps == 0
            || r.topk_trace_width != 0
            || r.execution_flags & LOKAI_EXECUTION_FLAG_REQUIRE_NATIVE_WARDEN == 0
            || r.execution_flags & !ALLOWED != 0
            || r.reserved_u32 != 0
            || r.reserved != [0; 8]
            || !r.input.token_ids.is_aligned()
            || !r.input.row_offsets.is_aligned()
            || unsafe { *r.input.row_offsets } != 0
        {
            return Err(INVALID);
        }
        let input =
            unsafe { slice::from_raw_parts(r.input.token_ids, r.input.token_count as usize) };
        let contract = unsafe { bytes(&r.work_unit_contract)? };
        let adaptive = r.execution_flags & LOKAI_EXECUTION_FLAG_ALLOW_ADAPTIVE_STEPS != 0;
        let budget = if adaptive {
            r.maximum_steps
        } else {
            r.requested_steps
        } as usize;
        Ok(Self {
            abi: r,
            contract,
            input,
            adaptive,
            budget,
        })
    }
}

fn completion(raw: &[u8], steps: usize, eos: &[u32]) -> Result<AdaptiveCompletionContract, i32> {
    let root: Value = serde_json::from_slice(raw).map_err(|_| REJECT)?;
    let policy = match root["schema_version"].as_str() {
        Some("lokai.adaptive_completion.v1" | "lokai.qwen35_adaptive_completion.v1") => &root,
        _ => root
            .get("adaptive_completion")
            .or_else(|| root.get("warden"))
            .ok_or(REJECT)?,
    };
    let control = AdaptiveCompletionContract::from_json(&policy.to_string(), steps, VOCAB)
        .map_err(|_| REJECT)?;
    if !control.enabled
        || control
            .stop_token_ids
            .iter()
            .any(|&id| !eos.contains(&(id as u32)))
    {
        return Err(REJECT);
    }
    Ok(control)
}

fn per_second(count: usize, micros: u64) -> f64 {
    if micros == 0 {
        0.0
    } else {
        count as f64 * 1e6 / micros as f64
    }
}

impl Execution {
    fn run(&mut self, cancel: &AtomicU64, r: Request<'_>) -> Result<LokaiExecutionResultV1, i32> {
        if cancel.load(Ordering::Acquire) > 0 {
            return Err(CANCELLED);
        }
        if self.poisoned || self.output.is_some() {
            return Err(REJECT);
        }
        let work = self
            .activation
            .authorize(r.contract, r.abi.work_unit_contract_sha256)
            .ok_or(REJECT)?;
        if !r.adaptive {
            return Err(INVALID);
        }
        let control = completion(r.contract, r.budget, self.chat.session().stop_tokens())?;
        let mut state = AdaptiveCompletionState::new(&control);
        self.poisoned = true;
        let started = Instant::now();
        let result = self.chat.execute_controlled(
            r.contract,
            r.input,
            r.budget,
            r.adaptive,
            |_| {
                if cancel.load(Ordering::Acquire) > 0 {
                    return Err("cancelled".into());
                }
                Ok(())
            },
            |token, _| {
                if !state.observe_next(&control, token as usize) {
                    TokenDecision::Continue
                } else if state.terminated_by == "accepted_stop_token" {
                    TokenDecision::Accept
                } else {
                    TokenDecision::Reject
                }
            },
        );
        let turn = match result {
            Ok(t) => t,
            Err(_) => {
                // The conversation owns rollback. A device error also latches
                // the affected arena, preventing a later submission to it.
                self.poisoned = false;
                return Err(if cancel.load(Ordering::Acquire) > 0 {
                    CANCELLED
                } else {
                    FAILED
                });
            }
        };
        let mut h = Sha256::new();
        for t in &turn.tokens {
            h.update(t.to_le_bytes());
        }
        let tokens = h.finalize().into();
        state.finalize_budget(&control);
        let warden = state.as_json(&control, turn.tokens.len());
        let receipt = self.receipt(&r, &work, &turn, &tokens, warden)?;
        let receipt_sha256 = hash(&receipt);
        let output = self.output.insert(Output {
            tokens: turn.tokens,
            receipt,
        });
        self.poisoned = false;
        Ok(LokaiExecutionResultV1 {
            status: LOKAI_RUNTIME_STATUS_OK,
            output_token_ids: output.tokens.as_ptr(),
            output_token_count: output.tokens.len() as u64,
            receipt: view(&output.receipt),
            generated_token_ids_sha256: tokens,
            receipt_sha256,
            module_elapsed_ns: started.elapsed().as_nanos().min(u64::MAX as u128) as u64,
            ..LokaiExecutionResultV1::empty()
        })
    }

    fn receipt(
        &self,
        r: &Request<'_>,
        work: &Work,
        turn: &Turn,
        tokens: &[u8; 32],
        mut warden: Value,
    ) -> Result<Vec<u8>, i32> {
        let capacity = self.chat.session().capacity();
        let bound = lokai_prefill_engine::context_bounded_generation_steps(
            turn.rows_before,
            turn.prompt,
            capacity,
            r.budget,
            r.adaptive,
        )
        .map_err(|_| FAILED)?;
        let stop = if turn.stopped {
            "stop_token"
        } else if warden["terminated_by"] != "max_decode_steps" {
            "warden_rejected"
        } else if bound < r.budget {
            "context_capacity"
        } else {
            "maximum_steps"
        };
        let carried = usize::from(turn.carried);
        let steps = turn.tokens.len();
        let initial = steps.min(r.abi.requested_steps as usize);
        let active = self.chat.active();
        let conversation=active.map(|(id,iteration)| json!({
            "mode":if turn.carried {"append"} else {"start"}, "iteration":iteration,
            "session_id_sha256":hex(&hash(id.as_bytes())),"cache_rows":turn.committed_rows,
            "reused_rows":turn.rows_before,"appended_rows":if turn.stopped {turn.prompt} else {0},
            "carried_terminal_rows":carried,"avoided_cold_prefill_rows":turn.rows_before,
            "stored_for_next_turn":turn.stopped,"next_append_pending_rows":1,
            "status":if turn.stopped {"retained_exact_native_state"} else {"rolled_back"}
        }));
        let mut report = json!({
            "schema_version":"lokai.qwen3.packed.vulkan.greedy-execution.v1",
            "runtime_module_id":MODULE,"runtime_path_id":PATH,"runtime_qtype":QTYPE,"qtype":QTYPE,
            "model_id":MODEL,"backend_id":BACKEND,"runtime_owner":"rust_whole_session",
            "module_build_sha256":hex(&BUILD),"activation_authority_sha256":hex(&self.activation.digest),
            "work_unit_contract_sha256":hex(&r.abi.work_unit_contract_sha256),
            "vulkan":self.launch,"prompt_token_count":turn.prompt,"generated_token_count":steps,
            "generated_token_ids_sha256":hex(tokens),"prompt_wall_us":turn.prompt_us,
            "decode_wall_us":turn.decode_us,"decode_step_count":steps-1,"elapsed_us":turn.prompt_us+turn.decode_us,
            "prompt_prefill_mode":"resident_vulkan_prompt_tiles","prompt_tiles":turn.prompt_tiles,
            "last_tile_rows":turn.last_tile_rows,"last_graph_width":turn.last_graph_width,
            "full_depth_executed":true, "model_block_count":36,"executed_block_count":36,
            "monolith_callback":false,"python_hot_callback":false,"torch_used":false
        });
        report["phase_a_work_authority"] = json!({
            "phase_a_epoch":work.epoch,"request_id":work.request,"authority_sha256":hex(&work.digest),
            "capability_route_receipt_sha256":work.capability,"per_work_phase_a_authority_reseal":true
        });
        report["native_warden"] = json!({
            "required":true,"adaptive_steps":r.adaptive,
            "requested_steps":r.abi.requested_steps,"maximum_steps":r.abi.maximum_steps,
            "effective_generation_bound":bound,"bound_is_product_hard_cap":false,
            "native_continuation_enabled":r.adaptive,"native_continued":steps>initial,
            "initial_decode_steps":initial,"continuation_decode_steps":steps-initial,
            "continuation_reused_live_state":steps>initial,"stop_reason":stop,
            "nonfinite_count":0,"nonfinite_output_accepted":false
        });
        // The standard Warden owns the decision. This executor rolls back
        // every unaccepted turn, so a suffix cannot be continued in place.
        warden["bounded_continuation_eligible"] = json!(false);
        warden["content_complete"] = json!(turn.stopped);
        warden["source_stop_reason"] = json!(stop);
        warden["source"] = json!("sealed_native_module_receipt");
        report["warden"] = warden;
        let storage = self.launch["kv_storage"].as_str().ok_or(FAILED)?;
        let mut lifecycle = json!({
            "cache_rows_before":turn.rows_before,"cache_rows_after":turn.committed_rows,
            "rows_computed_before_commit":turn.rows_after,"context_capacity_rows":capacity,
            "pending_token_injected":turn.carried,"same_response_parent":turn.same_response,
            "cross_request_kv_continuation":active.is_some()&&turn.stopped,
            "conversation_session":conversation, "committed":turn.stopped, "stop_reason":stop,
            "backend":BACKEND,"native_prompt_embedding":true,"native_token_loop":true,
            "prompt_tokens":turn.prompt,"generated_tokens":steps,"prefill_produced_token_count":1,
            "prompt_prefill_chunk_rows":self.chat.session().tile(),
            "prompt_prefill_chunk_count":turn.prompt_tiles,"prompt_prefill_chunked":turn.prompt_tiles>1,
            "decode_steps_per_second":per_second(steps-1,turn.decode_us),
            "prompt_tokens_per_second":per_second(turn.prompt,turn.prompt_us),
            "decode_projection_path":"resident_vulkan_packed",
            "decode_attention_path":format!("resident_vulkan_{storage}")
        });
        report
            .as_object_mut()
            .ok_or(FAILED)?
            .append(lifecycle.as_object_mut().ok_or(FAILED)?);
        serde_json::to_vec(&report).map_err(|_| FAILED)
    }
}

unsafe extern "C" fn execute(
    handle: LokaiSessionHandleV1,
    request: *const LokaiExecuteRequestV1,
    out: *mut LokaiExecutionResultV1,
) -> i32 {
    if handle.is_null() || request.is_null() || out.is_null() {
        return INVALID;
    }
    unsafe {
        *out = LokaiExecutionResultV1::empty();
    }
    guarded(|| {
        let owner = handle.cast::<Owner>();
        // The host serializes execute/release. Borrow neither the whole Owner
        // nor the cancellation field mutably, including while observing progress.
        let state = unsafe { &mut *ptr::addr_of_mut!((*owner).execution) };
        let cancelled = unsafe { &*ptr::addr_of!((*owner).cancelled) };
        let r = unsafe { Request::read(&*request, state.chat.session().capacity())? };
        let result = state.run(cancelled, r)?;
        unsafe {
            *out = result;
        }
        Ok(())
    })
}

unsafe extern "C" fn release(handle: LokaiSessionHandleV1, result: *mut LokaiExecutionResultV1) {
    if handle.is_null() || result.is_null() {
        return;
    }
    let state = unsafe { &mut *ptr::addr_of_mut!((*handle.cast::<Owner>()).execution) };
    let result = unsafe { &mut *result };
    if state.output.as_ref().is_some_and(|current| {
        current.tokens.as_ptr() == result.output_token_ids
            && current.receipt.as_ptr() == result.receipt.ptr
    }) {
        state.output = None;
        *result = LokaiExecutionResultV1::empty();
    }
}

unsafe extern "C" fn destroy(handle: LokaiSessionHandleV1) {
    if !handle.is_null() {
        let _ = catch_unwind(|| unsafe { drop(Box::from_raw(handle.cast::<Owner>())) });
    }
}

/// # Safety
/// The loader must keep the session and cancel request live until return.
#[no_mangle]
pub unsafe extern "C" fn lokai_runtime_cancel_session_v1(
    handle: LokaiSessionHandleV1,
    request: *const LokaiSessionCancelV1,
) -> i32 {
    if handle.is_null() || request.is_null() {
        return INVALID;
    }
    let r = unsafe { &*request };
    if !r.is_well_formed() {
        return INVALID;
    }
    let cancelled = unsafe { &*ptr::addr_of!((*handle.cast::<Owner>()).cancelled) };
    if cancelled.fetch_max(r.cancellation_epoch, Ordering::AcqRel) > r.cancellation_epoch {
        return REJECT;
    }
    LOKAI_RUNTIME_STATUS_OK
}

unsafe extern "C" fn query(out: *mut LokaiBytesV1) -> i32 {
    if out.is_null() {
        return INVALID;
    }
    guarded(|| {
        unsafe {
            *out = view(manifest());
        }
        Ok(())
    })
}

// SAFETY: opaque ABI pointers here refer only to immutable static storage.
struct Descriptor(LokaiRuntimeModuleV1);
unsafe impl Sync for Descriptor {}

static DESCRIPTOR: Descriptor = Descriptor(LokaiRuntimeModuleV1 {
    header: LokaiAbiHeaderV1::new::<LokaiRuntimeModuleV1>(),
    module_kind_flags: LOKAI_MODULE_KIND_MODEL_EXECUTOR
        | LOKAI_MODULE_TRUST_REQUIRES_SANDBOX
        | CAPS,
    module_id: LokaiBytesV1 {
        ptr: MODULE.as_ptr(),
        len: MODULE.len() as u64,
    },
    module_build_sha256: BUILD,
    create_session: Some(create),
    execute_session: Some(execute),
    release_result: Some(release),
    destroy_session: Some(destroy),
    query_manifest: Some(query),
    reserved: [0; 8],
});

#[no_mangle]
pub extern "C" fn lokai_runtime_module_v1(abi: u32) -> *const LokaiRuntimeModuleV1 {
    if abi == LOKAI_RUNTIME_ABI_VERSION_V1 {
        &DESCRIPTOR.0
    } else {
        ptr::null()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn warden_rejects_non_model_stops_and_loops() {
        let mut policy = json!({"schema_version":"lokai.adaptive_completion.v1","enabled":true,
            "stop_token_ids":[151645],"repeat_token_run_limit":3});
        let parse = |p: &Value| completion(p.to_string().as_bytes(), 40, &[151645]);
        let c = parse(&policy).unwrap();
        let mut state = AdaptiveCompletionState::new(&c);
        assert!(!state.observe_next(&c, 7));
        assert!(!state.observe_next(&c, 7));
        assert!(state.observe_next(&c, 7));
        assert_eq!(state.terminated_by, "repeat_token_run");
        assert!(parse(&json!({"adaptive_completion":policy})).is_ok());
        policy["stop_token_ids"] = json!([13]);
        assert!(parse(&policy).is_err());
        policy["enabled"] = json!(false);
        assert!(parse(&policy).is_err());
        assert!(parse(&json!({})).is_err());
    }

    #[test]
    fn manifest_is_one_variant_not_full_assurance() {
        assert!(lokai_runtime_module_v1(0).is_null());
        let module = unsafe { &*lokai_runtime_module_v1(1) };
        assert!(module.is_well_formed());
        assert!(!module.claims_full_glass_box_capabilities());
        assert_ne!(module.module_build_sha256, [0; 32]);
        let m: Value = serde_json::from_slice(manifest()).unwrap();
        assert_eq!(m["model_ids"], json!([MODEL]));
        assert_eq!(m["backend_ids"], json!(["vulkan"]));
        assert_eq!(m["qtypes"], json!([QTYPE]));
        assert_eq!(m["runtime_path_id"], PATH);
        assert_eq!(m["execution_assurance"]["production_admission"], false);
    }

    #[test]
    fn rejects_malformed_or_unsupported_requests_before_touching_model() {
        let ids = [22u32];
        let row = [0u64];
        let mut r = LokaiExecuteRequestV1 {
            header: LokaiAbiHeaderV1::new::<LokaiExecuteRequestV1>(),
            input: LokaiTokenRowsV1 {
                token_ids: ids.as_ptr(),
                token_count: 1,
                row_offsets: row.as_ptr(),
                row_count: 1,
                reserved: 0,
            },
            requested_steps: 2,
            maximum_steps: 80,
            topk_trace_width: 0,
            reserved_u32: 0,
            execution_flags: LOKAI_EXECUTION_FLAG_REQUIRE_NATIVE_WARDEN,
            work_unit_contract: view(b"{}"),
            work_unit_contract_sha256: hash(b"{}"),
            reserved: [0; 8],
        };
        assert_eq!(unsafe { Request::read(&r, 64) }.unwrap().budget, 2);
        r.execution_flags |= LOKAI_EXECUTION_FLAG_ALLOW_ADAPTIVE_STEPS;
        assert_eq!(unsafe { Request::read(&r, 64) }.unwrap().budget, 80);
        for flag in [
            0,
            LOKAI_EXECUTION_FLAG_CAPTURE_TOPK_TRACE,
            LOKAI_EXECUTION_FLAG_CAPTURE_TENSOR_TOUCH_TRACE,
            LOKAI_EXECUTION_FLAG_REQUIRE_MULTIMODAL_WORK_UNIT,
            LOKAI_EXECUTION_FLAG_ALLOW_TOOL_PROPOSALS,
            1 << 63,
        ] {
            let mut bad = r;
            bad.execution_flags = if flag == 0 {
                0
            } else {
                r.execution_flags | flag
            };
            assert!(unsafe { Request::read(&bad, 64) }.is_err());
        }
        r.input.token_count = u64::MAX;
        assert!(unsafe { Request::read(&r, 64) }.is_err());
    }
}
