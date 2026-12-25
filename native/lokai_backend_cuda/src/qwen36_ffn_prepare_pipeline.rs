//! Bounded CUDA stream/event lifecycle for overlapping dense FFN preparation.
//!
//! Model semantics and projection kernels stay above this boundary. This owner
//! only admits rotating banks, orders preparation against prior consumption,
//! binds prepared banks to compute, and proves retirement without device-wide
//! synchronization.

use crate::qwen35_block_tail_runtime::{open_first, symbol};
use libc::{c_int, c_uint, c_void};
use serde_json::{json, Value};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

type CudaStream = *mut c_void;
type CudaEvent = *mut c_void;
type CudaStreamCreateWithFlags = unsafe extern "C" fn(*mut CudaStream, c_uint) -> c_int;
type CudaStreamDestroy = unsafe extern "C" fn(CudaStream) -> c_int;
type CudaStreamWaitEvent = unsafe extern "C" fn(CudaStream, CudaEvent, c_uint) -> c_int;
type CudaStreamSynchronize = unsafe extern "C" fn(CudaStream) -> c_int;
type CudaEventCreateWithFlags = unsafe extern "C" fn(*mut CudaEvent, c_uint) -> c_int;
type CudaEventDestroy = unsafe extern "C" fn(CudaEvent) -> c_int;
type CudaEventRecord = unsafe extern "C" fn(CudaEvent, CudaStream) -> c_int;
type CudaEventSynchronize = unsafe extern "C" fn(CudaEvent) -> c_int;

const CUDA_STREAM_NON_BLOCKING: c_uint = 1;
const CUDA_EVENT_DISABLE_TIMING: c_uint = 2;

#[derive(Clone, Copy)]
struct RuntimeApi {
    _handle: usize,
    stream_create_with_flags: CudaStreamCreateWithFlags,
    stream_destroy: CudaStreamDestroy,
    stream_wait_event: CudaStreamWaitEvent,
    stream_synchronize: CudaStreamSynchronize,
    event_create_with_flags: CudaEventCreateWithFlags,
    event_destroy: CudaEventDestroy,
    event_record: CudaEventRecord,
    event_synchronize: CudaEventSynchronize,
}

unsafe impl Send for RuntimeApi {}
unsafe impl Sync for RuntimeApi {}

static RUNTIME: OnceLock<Result<RuntimeApi, String>> = OnceLock::new();

fn runtime_api() -> Result<RuntimeApi, String> {
    RUNTIME.get_or_init(load_runtime_api).clone()
}

fn load_runtime_api() -> Result<RuntimeApi, String> {
    let handle = open_first(&[
        "libcudart.so.13",
        "libcudart.so.12",
        "libcudart.so.11.0",
        "libcudart.so",
    ])?;
    unsafe {
        Ok(RuntimeApi {
            _handle: handle,
            stream_create_with_flags: symbol(handle, "cudaStreamCreateWithFlags")?,
            stream_destroy: symbol(handle, "cudaStreamDestroy")?,
            stream_wait_event: symbol(handle, "cudaStreamWaitEvent")?,
            stream_synchronize: symbol(handle, "cudaStreamSynchronize")?,
            event_create_with_flags: symbol(handle, "cudaEventCreateWithFlags")?,
            event_destroy: symbol(handle, "cudaEventDestroy")?,
            event_record: symbol(handle, "cudaEventRecord")?,
            event_synchronize: symbol(handle, "cudaEventSynchronize")?,
        })
    }
}

struct OwnedStream {
    pointer: CudaStream,
    destroy: CudaStreamDestroy,
}

unsafe impl Send for OwnedStream {}

impl Drop for OwnedStream {
    fn drop(&mut self) {
        if !self.pointer.is_null() {
            unsafe {
                let _ = (self.destroy)(self.pointer);
            }
            self.pointer = std::ptr::null_mut();
        }
    }
}

struct OwnedEvent {
    pointer: CudaEvent,
    destroy: CudaEventDestroy,
}

unsafe impl Send for OwnedEvent {}

impl Drop for OwnedEvent {
    fn drop(&mut self) {
        if !self.pointer.is_null() {
            unsafe {
                let _ = (self.destroy)(self.pointer);
            }
            self.pointer = std::ptr::null_mut();
        }
    }
}

fn create_stream(api: RuntimeApi) -> Result<OwnedStream, String> {
    let mut pointer = std::ptr::null_mut();
    let status = unsafe { (api.stream_create_with_flags)(&mut pointer, CUDA_STREAM_NON_BLOCKING) };
    if status != 0 || pointer.is_null() {
        return Err(format!(
            "qwen36_ffn_prepare_stream_create_failed:status={status}"
        ));
    }
    Ok(OwnedStream {
        pointer,
        destroy: api.stream_destroy,
    })
}

fn create_event(api: RuntimeApi, bank: usize, kind: &str) -> Result<OwnedEvent, String> {
    let mut pointer = std::ptr::null_mut();
    let status = unsafe { (api.event_create_with_flags)(&mut pointer, CUDA_EVENT_DISABLE_TIMING) };
    if status != 0 || pointer.is_null() {
        return Err(format!(
            "qwen36_ffn_prepare_event_create_failed:bank={bank}:kind={kind}:status={status}"
        ));
    }
    Ok(OwnedEvent {
        pointer,
        destroy: api.event_destroy,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BankPhase {
    Empty,
    Preparing,
    Ready,
    Bound,
    Consumed,
}

struct Bank {
    ready: OwnedEvent,
    consumed: OwnedEvent,
    phase: BankPhase,
    block: Option<usize>,
}

struct State {
    api: RuntimeApi,
    prepare_stream: OwnedStream,
    banks: Vec<Bank>,
    preparations: u64,
    compute_binds: u64,
    consumptions: u64,
    bank_reuses: u64,
    ready_retirement_waits: u64,
    ready_retirement_wait_us: u64,
    consumed_dependencies: u64,
    external_prepare_submissions: u64,
    request_finishes: u64,
    errors: u64,
}

unsafe impl Send for State {}

/// Stable coordinates returned to the projection owner for one preparation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaFfnPrepareTicket {
    pub bank_index: usize,
    pub block: usize,
    pub prepare_stream_address: usize,
}

/// Persistent two-or-more-bank lifecycle for prepared FFN weights.
pub struct CudaFfnPreparePipeline {
    state: Mutex<State>,
}

impl CudaFfnPreparePipeline {
    pub fn new(bank_count: usize) -> Result<Self, String> {
        if bank_count < 2 {
            return Err(format!(
                "qwen36_ffn_prepare_bank_count_too_small:{bank_count}"
            ));
        }
        let api = runtime_api()?;
        let prepare_stream = create_stream(api)?;
        let mut banks = Vec::with_capacity(bank_count);
        for bank in 0..bank_count {
            banks.push(Bank {
                ready: create_event(api, bank, "ready")?,
                consumed: create_event(api, bank, "consumed")?,
                phase: BankPhase::Empty,
                block: None,
            });
        }
        Ok(Self {
            state: Mutex::new(State {
                api,
                prepare_stream,
                banks,
                preparations: 0,
                compute_binds: 0,
                consumptions: 0,
                bank_reuses: 0,
                ready_retirement_waits: 0,
                ready_retirement_wait_us: 0,
                consumed_dependencies: 0,
                external_prepare_submissions: 0,
                request_finishes: 0,
                errors: 0,
            }),
        })
    }

    pub fn bank_index(&self, block: usize) -> Result<usize, String> {
        let state = self
            .state
            .lock()
            .map_err(|_| "qwen36_ffn_prepare_state_lock_failed".to_string())?;
        Ok(block % state.banks.len())
    }

    /// Synchronize only the prior bank's preparation event so its pinned host
    /// source may be recycled. Compute completion remains stream-ordered.
    pub fn retire_source_for_reuse(&self, bank_index: usize) -> Result<Option<usize>, String> {
        let started = Instant::now();
        let mut state = self
            .state
            .lock()
            .map_err(|_| "qwen36_ffn_prepare_state_lock_failed".to_string())?;
        let (phase, prior_block, ready) = {
            let bank = state
                .banks
                .get(bank_index)
                .ok_or_else(|| format!("qwen36_ffn_prepare_bank_out_of_range:{bank_index}"))?;
            (bank.phase, bank.block, bank.ready.pointer)
        };
        match phase {
            BankPhase::Empty => return Ok(None),
            BankPhase::Consumed => {}
            _ => {
                state.errors = state.errors.saturating_add(1);
                return Err(format!(
                    "qwen36_ffn_prepare_reuse_before_consumed:bank={bank_index}:phase={phase:?}:block={prior_block:?}"
                ));
            }
        }
        let status = unsafe { (state.api.event_synchronize)(ready) };
        if status != 0 {
            state.errors = state.errors.saturating_add(1);
            return Err(format!(
                "qwen36_ffn_prepare_ready_sync_failed:bank={bank_index}:status={status}"
            ));
        }
        state.ready_retirement_waits = state.ready_retirement_waits.saturating_add(1);
        state.ready_retirement_wait_us = state
            .ready_retirement_wait_us
            .saturating_add(started.elapsed().as_micros() as u64);
        Ok(prior_block)
    }

    pub fn begin_prepare(&self, block: usize) -> Result<CudaFfnPrepareTicket, String> {
        self.begin_prepare_on(block, None)
    }

    /// Admit a bank on an externally owned stream. This preserves the same
    /// ready/consumed lifecycle while allowing the model spine to remove a
    /// host source fence without introducing a competing CUDA stream.
    pub fn begin_prepare_on_stream(
        &self,
        block: usize,
        prepare_stream_address: usize,
    ) -> Result<CudaFfnPrepareTicket, String> {
        self.begin_prepare_on(block, Some(prepare_stream_address))
    }

    fn begin_prepare_on(
        &self,
        block: usize,
        external_prepare_stream_address: Option<usize>,
    ) -> Result<CudaFfnPrepareTicket, String> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| "qwen36_ffn_prepare_state_lock_failed".to_string())?;
        let prepare_stream = external_prepare_stream_address
            .map(|address| address as CudaStream)
            .unwrap_or(state.prepare_stream.pointer);
        let bank_index = block % state.banks.len();
        let (phase, consumed_event) = {
            let bank = &state.banks[bank_index];
            (bank.phase, bank.consumed.pointer)
        };
        match phase {
            BankPhase::Empty => {}
            BankPhase::Consumed => {
                let status =
                    unsafe { (state.api.stream_wait_event)(prepare_stream, consumed_event, 0) };
                if status != 0 {
                    state.errors = state.errors.saturating_add(1);
                    return Err(format!(
                        "qwen36_ffn_prepare_consumed_dependency_failed:bank={bank_index}:status={status}"
                    ));
                }
                state.consumed_dependencies = state.consumed_dependencies.saturating_add(1);
                state.bank_reuses = state.bank_reuses.saturating_add(1);
            }
            _ => {
                state.errors = state.errors.saturating_add(1);
                return Err(format!(
                    "qwen36_ffn_prepare_begin_invalid_phase:bank={bank_index}:phase={phase:?}"
                ));
            }
        }
        if external_prepare_stream_address.is_some() {
            state.external_prepare_submissions =
                state.external_prepare_submissions.saturating_add(1);
        }
        let prepare_stream_address = prepare_stream as usize;
        let bank = &mut state.banks[bank_index];
        bank.phase = BankPhase::Preparing;
        bank.block = Some(block);
        Ok(CudaFfnPrepareTicket {
            bank_index,
            block,
            prepare_stream_address,
        })
    }

    pub fn finish_prepare(&self, ticket: CudaFfnPrepareTicket) -> Result<(), String> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| "qwen36_ffn_prepare_state_lock_failed".to_string())?;
        let (phase, actual_block, ready) = {
            let bank = state.banks.get(ticket.bank_index).ok_or_else(|| {
                format!("qwen36_ffn_prepare_bank_out_of_range:{}", ticket.bank_index)
            })?;
            (bank.phase, bank.block, bank.ready.pointer)
        };
        if phase != BankPhase::Preparing || actual_block != Some(ticket.block) {
            state.errors = state.errors.saturating_add(1);
            return Err(format!(
                "qwen36_ffn_prepare_finish_identity:bank={}:block={}:phase={phase:?}:actual={actual_block:?}",
                ticket.bank_index, ticket.block
            ));
        }
        let status =
            unsafe { (state.api.event_record)(ready, ticket.prepare_stream_address as CudaStream) };
        if status != 0 {
            state.errors = state.errors.saturating_add(1);
            return Err(format!(
                "qwen36_ffn_prepare_ready_record_failed:bank={}:status={status}",
                ticket.bank_index
            ));
        }
        state.banks[ticket.bank_index].phase = BankPhase::Ready;
        state.preparations = state.preparations.saturating_add(1);
        Ok(())
    }

    pub fn bind_compute(
        &self,
        ticket: CudaFfnPrepareTicket,
        compute_stream_address: usize,
    ) -> Result<(), String> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| "qwen36_ffn_prepare_state_lock_failed".to_string())?;
        let (phase, actual_block, ready) = {
            let bank = state.banks.get(ticket.bank_index).ok_or_else(|| {
                format!("qwen36_ffn_prepare_bank_out_of_range:{}", ticket.bank_index)
            })?;
            (bank.phase, bank.block, bank.ready.pointer)
        };
        if phase != BankPhase::Ready || actual_block != Some(ticket.block) {
            state.errors = state.errors.saturating_add(1);
            return Err(format!(
                "qwen36_ffn_prepare_bind_identity:bank={}:block={}:phase={phase:?}:actual={actual_block:?}",
                ticket.bank_index, ticket.block
            ));
        }
        let status = unsafe {
            (state.api.stream_wait_event)(compute_stream_address as CudaStream, ready, 0)
        };
        if status != 0 {
            state.errors = state.errors.saturating_add(1);
            return Err(format!(
                "qwen36_ffn_prepare_compute_wait_failed:bank={}:status={status}",
                ticket.bank_index
            ));
        }
        state.banks[ticket.bank_index].phase = BankPhase::Bound;
        state.compute_binds = state.compute_binds.saturating_add(1);
        Ok(())
    }

    pub fn finish_consume(
        &self,
        ticket: CudaFfnPrepareTicket,
        compute_stream_address: usize,
    ) -> Result<(), String> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| "qwen36_ffn_prepare_state_lock_failed".to_string())?;
        let (phase, actual_block, consumed) = {
            let bank = state.banks.get(ticket.bank_index).ok_or_else(|| {
                format!("qwen36_ffn_prepare_bank_out_of_range:{}", ticket.bank_index)
            })?;
            (bank.phase, bank.block, bank.consumed.pointer)
        };
        if phase != BankPhase::Bound || actual_block != Some(ticket.block) {
            state.errors = state.errors.saturating_add(1);
            return Err(format!(
                "qwen36_ffn_prepare_consume_identity:bank={}:block={}:phase={phase:?}:actual={actual_block:?}",
                ticket.bank_index, ticket.block
            ));
        }
        let status =
            unsafe { (state.api.event_record)(consumed, compute_stream_address as CudaStream) };
        if status != 0 {
            state.errors = state.errors.saturating_add(1);
            return Err(format!(
                "qwen36_ffn_prepare_consumed_record_failed:bank={}:status={status}",
                ticket.bank_index
            ));
        }
        state.banks[ticket.bank_index].phase = BankPhase::Consumed;
        state.consumptions = state.consumptions.saturating_add(1);
        Ok(())
    }

    pub fn finish_request(&self) -> Result<Value, String> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| "qwen36_ffn_prepare_state_lock_failed".to_string())?;
        let api = state.api;
        for bank_index in 0..state.banks.len() {
            let (phase, event) = {
                let bank = &state.banks[bank_index];
                let event = match phase_event(bank) {
                    Some(event) => event,
                    None => continue,
                };
                (bank.phase, event)
            };
            let status = unsafe { (api.event_synchronize)(event) };
            if status != 0 {
                state.errors = state.errors.saturating_add(1);
                return Err(format!(
                    "qwen36_ffn_prepare_finish_event_sync_failed:bank={bank_index}:phase={phase:?}:status={status}"
                ));
            }
            state.banks[bank_index].phase = BankPhase::Empty;
            state.banks[bank_index].block = None;
        }
        let status = unsafe { (api.stream_synchronize)(state.prepare_stream.pointer) };
        if status != 0 {
            state.errors = state.errors.saturating_add(1);
            return Err(format!(
                "qwen36_ffn_prepare_finish_stream_sync_failed:status={status}"
            ));
        }
        state.request_finishes = state.request_finishes.saturating_add(1);
        Ok(snapshot(&state))
    }

    pub fn snapshot_json(&self) -> Result<Value, String> {
        self.state
            .lock()
            .map_err(|_| "qwen36_ffn_prepare_state_lock_failed".to_string())
            .map(|state| snapshot(&state))
    }
}

fn phase_event(bank: &Bank) -> Option<CudaEvent> {
    match bank.phase {
        BankPhase::Empty => None,
        BankPhase::Preparing | BankPhase::Ready => Some(bank.ready.pointer),
        BankPhase::Bound | BankPhase::Consumed => Some(bank.consumed.pointer),
    }
}

fn snapshot(state: &State) -> Value {
    json!({
        "schema_version": "lokai.qwen3_6.ffn_prepare_pipeline.v1",
        "implementation_owner": "lokai_backend_cuda::qwen36_ffn_prepare_pipeline",
        "bank_count": state.banks.len(),
        "preparations": state.preparations,
        "compute_binds": state.compute_binds,
        "consumptions": state.consumptions,
        "bank_reuses": state.bank_reuses,
        "ready_retirement_waits": state.ready_retirement_waits,
        "ready_retirement_wait_us": state.ready_retirement_wait_us,
        "consumed_dependencies": state.consumed_dependencies,
        "external_prepare_submissions": state.external_prepare_submissions,
        "request_finishes": state.request_finishes,
        "errors": state.errors,
        "device_wide_synchronizations": 0,
        "prepare_stream": "persistent_nonblocking",
        "compute_dependency": "cudaStreamWaitEvent",
        "reuse_dependency": "prepare_stream_waits_for_prior_compute_consumption",
        "bank_states": state.banks.iter().enumerate().map(|(index, bank)| json!({
            "bank": index,
            "phase": format!("{:?}", bank.phase).to_lowercase(),
            "block": bank.block,
        })).collect::<Vec<_>>(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_single_bank_pipeline() {
        let error = CudaFfnPreparePipeline::new(1)
            .err()
            .expect("single bank must fail before CUDA discovery");
        assert!(error.contains("bank_count_too_small"));
    }

    #[test]
    #[ignore = "requires physical CUDA runtime"]
    fn physical_two_bank_lifecycle_has_no_device_wide_sync() {
        let pipeline = CudaFfnPreparePipeline::new(2).unwrap();
        for block in 0..4 {
            let bank = pipeline.bank_index(block).unwrap();
            if block >= 2 {
                assert_eq!(
                    pipeline.retire_source_for_reuse(bank).unwrap(),
                    Some(block - 2)
                );
            }
            let ticket = pipeline.begin_prepare(block).unwrap();
            pipeline.finish_prepare(ticket).unwrap();
            pipeline.bind_compute(ticket, 0).unwrap();
            pipeline.finish_consume(ticket, 0).unwrap();
        }
        let receipt = pipeline.finish_request().unwrap();
        assert_eq!(receipt["preparations"], 4);
        assert_eq!(receipt["compute_binds"], 4);
        assert_eq!(receipt["consumptions"], 4);
        assert_eq!(receipt["bank_reuses"], 2);
        assert_eq!(receipt["device_wide_synchronizations"], 0);
        assert_eq!(receipt["errors"], 0);
    }
}
