use crate::qwen35_block_tail_runtime::{open_first, symbol};
use serde_json::{json, Value};
use std::ffi::{c_int, c_uint, c_void};
use std::sync::OnceLock;
use std::time::Instant;

type CudaEventCreateWithFlags = unsafe extern "C" fn(*mut *mut c_void, c_uint) -> c_int;
type CudaEventRecord = unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int;
type CudaEventQuery = unsafe extern "C" fn(*mut c_void) -> c_int;
type CudaEventSynchronize = unsafe extern "C" fn(*mut c_void) -> c_int;
type CudaEventDestroy = unsafe extern "C" fn(*mut c_void) -> c_int;
type CudaStreamSynchronize = unsafe extern "C" fn(*mut c_void) -> c_int;

const CUDA_EVENT_DISABLE_TIMING: c_uint = 2;

#[derive(Clone, Copy)]
struct RuntimeApi {
    _handle: usize,
    event_create_with_flags: CudaEventCreateWithFlags,
    event_record: CudaEventRecord,
    event_query: CudaEventQuery,
    event_synchronize: CudaEventSynchronize,
    event_destroy: CudaEventDestroy,
    stream_synchronize: CudaStreamSynchronize,
}

unsafe impl Send for RuntimeApi {}
unsafe impl Sync for RuntimeApi {}

struct EventAllocation {
    pointer: *mut c_void,
    destroy: CudaEventDestroy,
}

unsafe impl Send for EventAllocation {}

impl Drop for EventAllocation {
    fn drop(&mut self) {
        if !self.pointer.is_null() {
            unsafe {
                let _ = (self.destroy)(self.pointer);
            }
            self.pointer = std::ptr::null_mut();
        }
    }
}

struct AttentionPayloadLease<T> {
    event: Option<EventAllocation>,
    payloads: Option<Vec<T>>,
    completion_observed: bool,
}

unsafe impl<T: Send> Send for AttentionPayloadLease<T> {}

impl<T> AttentionPayloadLease<T> {
    fn leak_unresolved(&mut self) {
        if let Some(event) = self.event.take() {
            std::mem::forget(event);
        }
        if let Some(payloads) = self.payloads.take() {
            std::mem::forget(payloads);
        }
        self.completion_observed = true;
    }
}

impl<T> Drop for AttentionPayloadLease<T> {
    fn drop(&mut self) {
        if self.completion_observed {
            return;
        }
        let event_pointer = self
            .event
            .as_ref()
            .map(|event| event.pointer)
            .unwrap_or(std::ptr::null_mut());
        let synchronized = !event_pointer.is_null()
            && runtime_api()
                .map(|api| unsafe { (api.event_synchronize)(event_pointer) } == 0)
                .unwrap_or(false);
        if !synchronized {
            // Device work may still reference both resources. Leak rather than
            // release storage whose completion cannot be proven.
            self.leak_unresolved();
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Qwen35AttentionLeasePoll {
    pub completed: usize,
    pub pending: usize,
}

/// Owns CUDA completion events and the payload sources whose device storage
/// must remain alive until attention kernels finish consuming them.
pub struct Qwen35AttentionPayloadLeaseQueue<T> {
    leases: Vec<AttentionPayloadLease<T>>,
    records: u64,
    polls: u64,
    completions: u64,
    pending_polls: u64,
    failures: u64,
    default_stream_records: u64,
    drop_syncs: u64,
    drop_sync_us: u64,
    peak: usize,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Qwen35TokenScopedPayloadScope {
    #[default]
    Attention,
    WholeTokenBody,
}

impl Qwen35TokenScopedPayloadScope {
    const fn schema_version(self) -> &'static str {
        match self {
            Self::Attention => "lokai.qwen35_token_scoped_attention_payload_lease.v1",
            Self::WholeTokenBody => "lokai.qwen35_token_scoped_body_payload_lease.v1",
        }
    }

    const fn scope_name(self) -> &'static str {
        match self {
            Self::Attention => "attention",
            Self::WholeTokenBody => "whole_token_body",
        }
    }

    const fn completion_scope(self) -> &'static str {
        match self {
            Self::Attention => "token_attention_through_existing_completion_boundary",
            Self::WholeTokenBody => "whole_token_body_through_existing_output_head_boundary",
        }
    }

    const fn empty_error(self) -> &'static str {
        match self {
            Self::Attention => "qwen35_token_scoped_attention_payload_sources_empty",
            Self::WholeTokenBody => "qwen3_5_token_scoped_body_payload_sources_empty",
        }
    }

    const fn stream_changed_error(self) -> &'static str {
        match self {
            Self::Attention => "qwen35_token_scoped_attention_stream_changed",
            Self::WholeTokenBody => "qwen3_5_token_scoped_body_stream_changed",
        }
    }

    const fn sync_error(self) -> &'static str {
        match self {
            Self::Attention => "qwen35_token_scoped_attention_fallback_stream_sync_failed",
            Self::WholeTokenBody => "qwen3_5_token_scoped_body_fallback_stream_sync_failed",
        }
    }

    const fn drop_label(self) -> &'static str {
        match self {
            Self::Attention => "qwen35_token_scoped_attention_payload_lease.drop",
            Self::WholeTokenBody => "qwen35_token_scoped_body_payload_lease.drop",
        }
    }
}

/// Retains all payload sources consumed during one token until an existing
/// completion boundary or an explicit stream fence proves retirement.
pub struct Qwen35TokenScopedPayloadLease<T> {
    scope: Qwen35TokenScopedPayloadScope,
    payloads: Vec<T>,
    stream: *mut c_void,
    peak: usize,
    retained: u64,
    retired: u64,
    completion_boundaries: u64,
    fallback_syncs: u64,
    fallback_sync_us: u64,
    failures: u64,
}

unsafe impl<T: Send> Send for Qwen35TokenScopedPayloadLease<T> {}

impl<T> Default for Qwen35TokenScopedPayloadLease<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> Qwen35TokenScopedPayloadLease<T> {
    pub const fn new() -> Self {
        Self::new_with_scope(Qwen35TokenScopedPayloadScope::Attention)
    }

    pub const fn new_with_scope(scope: Qwen35TokenScopedPayloadScope) -> Self {
        Self {
            scope,
            payloads: Vec::new(),
            stream: std::ptr::null_mut(),
            peak: 0,
            retained: 0,
            retired: 0,
            completion_boundaries: 0,
            fallback_syncs: 0,
            fallback_sync_us: 0,
            failures: 0,
        }
    }

    pub fn retain(
        &mut self,
        stream: *mut c_void,
        payloads: Vec<T>,
        label: &str,
    ) -> Result<usize, String> {
        if payloads.is_empty() {
            self.failures = self.failures.saturating_add(1);
            return Err(format!("{}:{label}", self.scope.empty_error()));
        }
        if !self.payloads.is_empty() && self.stream != stream {
            self.failures = self.failures.saturating_add(1);
            return Err(format!(
                "{}:{label}:previous={:?}:current={:?}",
                self.scope.stream_changed_error(),
                self.stream,
                stream
            ));
        }
        self.stream = stream;
        let retained = payloads.len();
        self.payloads.extend(payloads);
        self.retained = self.retained.saturating_add(retained as u64);
        self.peak = self.peak.max(self.payloads.len());
        Ok(retained)
    }

    pub fn finish(
        &mut self,
        existing_completion_observed: bool,
        requested: bool,
        label: &str,
    ) -> Result<Value, String> {
        let retained = self.payloads.len();
        if retained == 0 {
            return Ok(json!({
                "schema_version": self.scope.schema_version(),
                "owner": "lokai_backend_cuda::qwen35_attention_lease_runtime",
                "scope": self.scope.scope_name(),
                "requested": requested,
                "used": false,
                "retired_payload_sources": 0usize,
                "existing_completion_observed": existing_completion_observed,
                "fallback_stream_sync_used": false,
            }));
        }
        let mut fallback_stream_sync_us = 0u64;
        if existing_completion_observed {
            self.completion_boundaries = self.completion_boundaries.saturating_add(1);
        } else {
            let api = runtime_api().map_err(|error| {
                self.failures = self.failures.saturating_add(1);
                self.leak_unresolved();
                error
            })?;
            let started = Instant::now();
            let status = unsafe { (api.stream_synchronize)(self.stream) };
            fallback_stream_sync_us = started.elapsed().as_micros() as u64;
            self.fallback_syncs = self.fallback_syncs.saturating_add(1);
            self.fallback_sync_us = self
                .fallback_sync_us
                .saturating_add(fallback_stream_sync_us);
            if status != 0 {
                self.failures = self.failures.saturating_add(1);
                self.leak_unresolved();
                return Err(format!(
                    "{}:{label}:status={status}",
                    self.scope.sync_error()
                ));
            }
        }
        self.payloads.clear();
        self.stream = std::ptr::null_mut();
        self.retired = self.retired.saturating_add(retained as u64);
        Ok(json!({
            "schema_version": self.scope.schema_version(),
            "owner": "lokai_backend_cuda::qwen35_attention_lease_runtime",
            "scope": self.scope.scope_name(),
            "requested": requested,
            "used": true,
            "retired_payload_sources": retained,
            "existing_completion_observed": existing_completion_observed,
            "fallback_stream_sync_used": !existing_completion_observed,
            "fallback_stream_sync_us": fallback_stream_sync_us,
            "completion_scope": self.scope.completion_scope(),
        }))
    }

    pub fn as_json(&self, enabled: bool, strict: bool) -> Value {
        json!({
            "owner": "lokai_backend_cuda::qwen35_attention_lease_runtime",
            "scope": self.scope.scope_name(),
            "enabled": enabled,
            "strict": strict,
            "inflight_payload_sources": self.payloads.len(),
            "peak_payload_sources": self.peak,
            "retained_payload_sources": self.retained,
            "retired_payload_sources": self.retired,
            "existing_completion_boundaries": self.completion_boundaries,
            "fallback_stream_syncs": self.fallback_syncs,
            "fallback_stream_sync_us": self.fallback_sync_us,
            "failures": self.failures,
        })
    }

    fn leak_unresolved(&mut self) {
        let payloads = std::mem::take(&mut self.payloads);
        std::mem::forget(payloads);
        self.stream = std::ptr::null_mut();
    }
}

impl<T> Drop for Qwen35TokenScopedPayloadLease<T> {
    fn drop(&mut self) {
        let _ = self.finish(false, true, self.scope.drop_label());
    }
}

unsafe impl<T: Send> Send for Qwen35AttentionPayloadLeaseQueue<T> {}

impl<T> Default for Qwen35AttentionPayloadLeaseQueue<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> Qwen35AttentionPayloadLeaseQueue<T> {
    pub const fn new() -> Self {
        Self {
            leases: Vec::new(),
            records: 0,
            polls: 0,
            completions: 0,
            pending_polls: 0,
            failures: 0,
            default_stream_records: 0,
            drop_syncs: 0,
            drop_sync_us: 0,
            peak: 0,
        }
    }

    pub fn record(
        &mut self,
        stream: *mut c_void,
        payloads: Vec<T>,
        label: &str,
    ) -> Result<(), String> {
        if payloads.is_empty() {
            self.failures = self.failures.saturating_add(1);
            return Err(format!(
                "qwen35_attention_lease_invalid_record:{label}:stream_null={}:payloads={}",
                stream.is_null(),
                payloads.len()
            ));
        }
        // CUDA stream 0 is the default stream, not an absent stream. The
        // event must be recorded on the same handle used by the launches.
        if stream.is_null() {
            self.default_stream_records = self.default_stream_records.saturating_add(1);
        }
        let api = runtime_api().map_err(|error| {
            self.failures = self.failures.saturating_add(1);
            error
        })?;
        let mut pointer = std::ptr::null_mut();
        let create_status =
            unsafe { (api.event_create_with_flags)(&mut pointer, CUDA_EVENT_DISABLE_TIMING) };
        if create_status != 0 || pointer.is_null() {
            self.failures = self.failures.saturating_add(1);
            return Err(format!(
                "qwen35_attention_lease_event_create_failed:{label}:status={create_status}"
            ));
        }
        let event = EventAllocation {
            pointer,
            destroy: api.event_destroy,
        };
        let record_status = unsafe { (api.event_record)(event.pointer, stream) };
        if record_status != 0 {
            self.failures = self.failures.saturating_add(1);
            let fence_status = unsafe { (api.stream_synchronize)(stream) };
            if fence_status != 0 {
                std::mem::forget(event);
                std::mem::forget(payloads);
            }
            return Err(format!(
                "qwen35_attention_lease_event_record_failed:{label}:status={record_status}:stream_fence_status={fence_status}"
            ));
        }
        self.leases.push(AttentionPayloadLease {
            event: Some(event),
            payloads: Some(payloads),
            completion_observed: false,
        });
        self.records = self.records.saturating_add(1);
        self.peak = self.peak.max(self.leases.len());
        Ok(())
    }

    pub fn poll(&mut self, label: &str) -> Result<Qwen35AttentionLeasePoll, String> {
        let api = runtime_api().map_err(|error| {
            self.failures = self.failures.saturating_add(1);
            error
        })?;
        let mut report = Qwen35AttentionLeasePoll::default();
        let mut index = 0usize;
        while index < self.leases.len() {
            self.polls = self.polls.saturating_add(1);
            let event_pointer = self.leases[index]
                .event
                .as_ref()
                .map(|event| event.pointer)
                .unwrap_or(std::ptr::null_mut());
            if event_pointer.is_null() {
                self.failures = self.failures.saturating_add(1);
                return Err(format!(
                    "qwen35_attention_lease_event_missing:{label}:index={index}"
                ));
            }
            let status = unsafe { (api.event_query)(event_pointer) };
            if status == 0 {
                self.leases[index].completion_observed = true;
                self.leases.swap_remove(index);
                report.completed = report.completed.saturating_add(1);
                self.completions = self.completions.saturating_add(1);
            } else if event_query_not_ready(status) {
                report.pending = report.pending.saturating_add(1);
                self.pending_polls = self.pending_polls.saturating_add(1);
                index = index.saturating_add(1);
            } else {
                self.failures = self.failures.saturating_add(1);
                return Err(format!(
                    "qwen35_attention_lease_event_query_failed:{label}:status={status}:index={index}"
                ));
            }
        }
        Ok(report)
    }

    pub fn clear(&mut self) {
        let api = runtime_api().ok();
        for lease in &mut self.leases {
            if lease.completion_observed {
                continue;
            }
            self.drop_syncs = self.drop_syncs.saturating_add(1);
            let started = Instant::now();
            let event_pointer = lease
                .event
                .as_ref()
                .map(|event| event.pointer)
                .unwrap_or(std::ptr::null_mut());
            let synchronized = !event_pointer.is_null()
                && api
                    .map(|runtime| unsafe { (runtime.event_synchronize)(event_pointer) == 0 })
                    .unwrap_or(false);
            self.drop_sync_us = self
                .drop_sync_us
                .saturating_add(started.elapsed().as_micros() as u64);
            if synchronized {
                lease.completion_observed = true;
            } else {
                self.failures = self.failures.saturating_add(1);
                lease.leak_unresolved();
            }
        }
        self.leases.clear();
    }

    pub fn len(&self) -> usize {
        self.leases.len()
    }

    pub fn is_empty(&self) -> bool {
        self.leases.is_empty()
    }

    pub fn peak(&self) -> usize {
        self.peak
    }

    pub fn as_json(&self) -> Value {
        json!({
            "owner": "lokai_backend_cuda::qwen35_attention_lease_runtime",
            "pending": self.leases.len(),
            "peak": self.peak,
            "records": self.records,
            "polls": self.polls,
            "completions": self.completions,
            "pending_polls": self.pending_polls,
            "failures": self.failures,
            "default_stream_records": self.default_stream_records,
            "drop_syncs": self.drop_syncs,
            "drop_sync_us": self.drop_sync_us,
        })
    }
}

/// Owns every payload lifetime that can cross a Qwen3.5/Qwen3.6 CUDA
/// attention or token-body launch boundary. Keeping these queues and token
/// leases together gives session transfer and teardown one authoritative
/// fence instead of four independently ordered engine-side lifecycles.
pub struct Qwen35PayloadLeaseRuntime<T> {
    linear_attention: Qwen35AttentionPayloadLeaseQueue<T>,
    full_attention: Qwen35AttentionPayloadLeaseQueue<T>,
    token_attention: Qwen35TokenScopedPayloadLease<T>,
    token_body: Qwen35TokenScopedPayloadLease<T>,
}

unsafe impl<T: Send> Send for Qwen35PayloadLeaseRuntime<T> {}

impl<T> Default for Qwen35PayloadLeaseRuntime<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> Qwen35PayloadLeaseRuntime<T> {
    pub const fn new() -> Self {
        Self {
            linear_attention: Qwen35AttentionPayloadLeaseQueue::new(),
            full_attention: Qwen35AttentionPayloadLeaseQueue::new(),
            token_attention: Qwen35TokenScopedPayloadLease::new(),
            token_body: Qwen35TokenScopedPayloadLease::new_with_scope(
                Qwen35TokenScopedPayloadScope::WholeTokenBody,
            ),
        }
    }

    pub fn poll_linear(&mut self, label: &str) -> Result<Qwen35AttentionLeasePoll, String> {
        self.linear_attention.poll(label)
    }

    pub fn record_linear(
        &mut self,
        stream: *mut c_void,
        payloads: Vec<T>,
        label: &str,
    ) -> Result<(), String> {
        self.linear_attention.record(stream, payloads, label)
    }

    pub fn linear_len(&self) -> usize {
        self.linear_attention.len()
    }

    pub fn linear_peak(&self) -> usize {
        self.linear_attention.peak()
    }

    pub fn linear_json(&self) -> Value {
        self.linear_attention.as_json()
    }

    pub fn poll_full(&mut self, label: &str) -> Result<Qwen35AttentionLeasePoll, String> {
        self.full_attention.poll(label)
    }

    pub fn record_full(
        &mut self,
        stream: *mut c_void,
        payloads: Vec<T>,
        label: &str,
    ) -> Result<(), String> {
        self.full_attention.record(stream, payloads, label)
    }

    pub fn full_len(&self) -> usize {
        self.full_attention.len()
    }

    pub fn full_peak(&self) -> usize {
        self.full_attention.peak()
    }

    pub fn full_json(&self) -> Value {
        self.full_attention.as_json()
    }

    pub fn retain_token_attention(
        &mut self,
        stream: *mut c_void,
        payloads: Vec<T>,
        label: &str,
    ) -> Result<usize, String> {
        self.token_attention.retain(stream, payloads, label)
    }

    pub fn finish_token_attention(
        &mut self,
        existing_completion_observed: bool,
        requested: bool,
        label: &str,
    ) -> Result<Value, String> {
        self.token_attention
            .finish(existing_completion_observed, requested, label)
    }

    pub fn token_attention_json(&self, enabled: bool, strict: bool) -> Value {
        self.token_attention.as_json(enabled, strict)
    }

    pub fn retain_token_body(
        &mut self,
        stream: *mut c_void,
        payloads: Vec<T>,
        label: &str,
    ) -> Result<usize, String> {
        self.token_body.retain(stream, payloads, label)
    }

    pub fn finish_token_body(
        &mut self,
        existing_completion_observed: bool,
        requested: bool,
        label: &str,
    ) -> Result<Value, String> {
        self.token_body
            .finish(existing_completion_observed, requested, label)
    }

    pub fn token_body_json(&self, enabled: bool, strict: bool) -> Value {
        self.token_body.as_json(enabled, strict)
    }

    pub fn clear_attention_queues(&mut self) -> (usize, usize) {
        let linear = self.linear_attention.len();
        let full = self.full_attention.len();
        self.linear_attention.clear();
        self.full_attention.clear();
        (linear, full)
    }

    pub fn prepare_for_transfer(&mut self, label: &str) {
        self.clear_attention_queues();
        let _ = self.token_attention.finish(false, true, label);
        let _ = self.token_body.finish(false, true, label);
    }
}

impl<T> Drop for Qwen35PayloadLeaseRuntime<T> {
    fn drop(&mut self) {
        self.prepare_for_transfer("qwen35_payload_lease_runtime.drop");
    }
}

impl<T> Drop for Qwen35AttentionPayloadLeaseQueue<T> {
    fn drop(&mut self) {
        self.clear();
    }
}

fn event_query_not_ready(status: c_int) -> bool {
    // CUDA runtime releases have used both values for cudaErrorNotReady.
    matches!(status, 34 | 600)
}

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
            event_create_with_flags: symbol(handle, "cudaEventCreateWithFlags")?,
            event_record: symbol(handle, "cudaEventRecord")?,
            event_query: symbol(handle, "cudaEventQuery")?,
            event_synchronize: symbol(handle, "cudaEventSynchronize")?,
            event_destroy: symbol(handle, "cudaEventDestroy")?,
            stream_synchronize: symbol(handle, "cudaStreamSynchronize")?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recognizes_cuda_not_ready_statuses() {
        assert!(event_query_not_ready(34));
        assert!(event_query_not_ready(600));
        assert!(!event_query_not_ready(0));
        assert!(!event_query_not_ready(999));
    }

    #[test]
    fn whole_token_body_scope_owns_retirement_and_preserves_body_receipt() {
        let mut lease = Qwen35TokenScopedPayloadLease::new_with_scope(
            Qwen35TokenScopedPayloadScope::WholeTokenBody,
        );
        assert_eq!(
            lease.retain(1usize as *mut c_void, vec![7u32, 9u32], "body"),
            Ok(2)
        );
        let receipt = lease.finish(true, true, "body").unwrap();
        assert_eq!(
            receipt["schema_version"],
            "lokai.qwen35_token_scoped_body_payload_lease.v1"
        );
        assert_eq!(receipt["scope"], "whole_token_body");
        assert_eq!(receipt["retired_payload_sources"], 2);
        assert_eq!(receipt["existing_completion_observed"], true);
        assert_eq!(receipt["fallback_stream_sync_used"], false);
        assert_eq!(
            receipt["completion_scope"],
            "whole_token_body_through_existing_output_head_boundary"
        );
        let state = lease.as_json(true, true);
        assert_eq!(state["inflight_payload_sources"], 0);
        assert_eq!(state["retained_payload_sources"], 2);
        assert_eq!(state["retired_payload_sources"], 2);
        assert_eq!(state["existing_completion_boundaries"], 1);
        assert_eq!(state["failures"], 0);
    }

    #[test]
    fn aggregate_runtime_owns_both_token_scopes() {
        let mut runtime = Qwen35PayloadLeaseRuntime::new();
        assert_eq!(
            runtime.retain_token_attention(1usize as *mut c_void, vec![11u32, 13u32], "attention",),
            Ok(2)
        );
        assert_eq!(
            runtime.retain_token_body(1usize as *mut c_void, vec![17u32], "body"),
            Ok(1)
        );

        let attention = runtime
            .finish_token_attention(true, true, "attention")
            .unwrap();
        let body = runtime.finish_token_body(true, true, "body").unwrap();
        assert_eq!(attention["scope"], "attention");
        assert_eq!(attention["retired_payload_sources"], 2);
        assert_eq!(body["scope"], "whole_token_body");
        assert_eq!(body["retired_payload_sources"], 1);
        assert_eq!(runtime.token_attention_json(true, true)["failures"], 0);
        assert_eq!(runtime.token_body_json(true, true)["failures"], 0);
    }
}
