use super::{build_expert_routing_trace_at_offset, update_route_digest,
    Qwen4ExpRoutingTraceRecord, Qwen4ExpTopology, LOKAI_RUNTIME_STATUS_EXECUTION_FAILED,
    LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::sync::mpsc::{channel, sync_channel, Sender, SyncSender};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Instant;

const HEADER: usize = 96;

struct Batch {
    offset: usize,
    tokens: Vec<u32>,
    routes: Vec<Qwen4ExpRoutingTraceRecord>,
}

impl Batch {
    fn host_bytes(&self) -> usize {
        self.tokens.capacity().saturating_mul(4)
            .saturating_add(self.routes.capacity().saturating_mul(std::mem::size_of::<Qwen4ExpRoutingTraceRecord>()))
            .saturating_add(self.routes.iter().map(|row|
                row.expert_indices.capacity().saturating_mul(std::mem::size_of::<usize>())
                    .saturating_add(row.scores.capacity().saturating_mul(4))).sum::<usize>())
    }
}

#[derive(Default)]
struct QueueState { bytes: usize, closed: bool }

struct QueueBudget {
    limit: usize,
    state: Mutex<QueueState>,
    ready: Condvar,
}

impl QueueBudget {
    fn reserve(&self, bytes: usize) -> Result<(), i32> {
        let mut state = self.state.lock().map_err(|_| LOKAI_RUNTIME_STATUS_EXECUTION_FAILED)?;
        // One oversized work packet must remain representable. Only queued,
        // not currently consumed, packets compete for the staging budget.
        while !state.closed && state.bytes > 0 && bytes > self.limit.saturating_sub(state.bytes) {
            state = self.ready.wait(state).map_err(|_| LOKAI_RUNTIME_STATUS_EXECUTION_FAILED)?;
        }
        if state.closed { return Err(LOKAI_RUNTIME_STATUS_EXECUTION_FAILED); }
        state.bytes = state.bytes.checked_add(bytes).ok_or(LOKAI_RUNTIME_STATUS_EXECUTION_FAILED)?;
        Ok(())
    }

    fn consumed(&self, bytes: usize) {
        if let Ok(mut state) = self.state.lock() {
            state.bytes = state.bytes.saturating_sub(bytes);
            self.ready.notify_all();
        }
    }
}

struct QueueConsumer(Option<Arc<QueueBudget>>);
impl Drop for QueueConsumer {
    fn drop(&mut self) {
        if let Some(budget) = self.0.as_ref() {
            if let Ok(mut state) = budget.state.lock() { state.closed = true; budget.ready.notify_all(); }
        }
    }
}

enum EvidenceSender { Batches(SyncSender<Batch>), Bytes(Sender<Batch>, Arc<QueueBudget>) }
impl EvidenceSender {
    fn send(&self, batch: Batch) -> Result<(), i32> {
        match self {
            Self::Batches(sender) => sender.send(batch).map_err(|_| LOKAI_RUNTIME_STATUS_EXECUTION_FAILED),
            Self::Bytes(sender, budget) => {
                let bytes = batch.host_bytes();
                budget.reserve(bytes)?;
                if sender.send(batch).is_err() { budget.consumed(bytes); return Err(LOKAI_RUNTIME_STATUS_EXECUTION_FAILED); }
                Ok(())
            }
        }
    }
}

pub(super) struct RoutingEvidence {
    pub sidecar: Vec<u8>,
    pub digest: [u8; 32],
    pub record_count: u64,
    pub timing: Value,
}

pub(super) struct RoutingEvidencePipeline {
    sender: Option<EvidenceSender>,
    worker: Option<JoinHandle<Result<RoutingEvidence, i32>>>,
}

// Convert only the record prefix; expert indices and score bits are unchanged.
fn widen_records(bytes: &[u8], narrow_bytes: usize, output: &mut Vec<u8>) {
    for record in bytes.chunks_exact(narrow_bytes) {
        output.extend_from_slice(&record[..8]);
        output.extend_from_slice(&record[..4]);
        output.extend_from_slice(&record[10..14]);
        output.extend_from_slice(&[0; 4]);
        output.extend_from_slice(&record[16..]);
    }
}

impl RoutingEvidencePipeline {
    pub fn start(topology: Qwen4ExpTopology, source_identity: String) -> Result<Self, i32> {
        let bytes = std::env::var("LOKAI_QWEN4EXP_ROUTING_EVIDENCE_QUEUED_BYTES").ok()
            .map(|v| v.parse::<usize>().ok().filter(|n| *n > 0)
                .ok_or(LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT)).transpose()?;
        Self::start_with_budget(topology, source_identity, bytes)
    }

    fn start_with_budget(topology: Qwen4ExpTopology, source_identity: String, bytes: Option<usize>) -> Result<Self, i32> {
        // Backpressure bounds only queued host buffers, never captured records
        // or mission length. The consumer never accesses CUDA or model state.
        let (sender, receiver, budget) = if let Some(limit) = bytes {
            let budget = Arc::new(QueueBudget { limit, state: Mutex::new(QueueState::default()), ready: Condvar::new() });
            let (sender, receiver) = channel();
            (EvidenceSender::Bytes(sender, Arc::clone(&budget)), receiver, Some(budget))
        } else {
            let (sender, receiver) = sync_channel(2);
            (EvidenceSender::Batches(sender), receiver, None)
        };
        let worker = thread::Builder::new().name("lokai-route-evidence".into()).spawn(move || {
            let consumer = QueueConsumer(budget);
            let narrow_bytes = 16 + topology.experts_per_token * 6;
            let mut sidecar = vec![0; HEADER];
            let mut wide = false;
            let mut digest = Sha256::new();
            digest.update(b"lokai.qwen4exp.routing-trace-digest.v1");
            let mut count = 0;
            let mut previous_end = 0;
            let mut batches = 0;
            let mut digest_us = 0u64;
            let mut pack_us = 0u64;
            for mut batch in receiver {
                if let Some(budget) = consumer.0.as_ref() { budget.consumed(batch.host_bytes()); }
                if batch.offset != previous_end || batch.tokens.is_empty() {
                    return Err(LOKAI_RUNTIME_STATUS_EXECUTION_FAILED);
                }
                previous_end = batch.offset.checked_add(batch.tokens.len())
                    .ok_or(LOKAI_RUNTIME_STATUS_EXECUTION_FAILED)?;
                let started = Instant::now();
                update_route_digest(&mut digest, &mut count, &mut batch.routes, true);
                digest_us = digest_us.saturating_add(started.elapsed().as_micros() as u64);
                let started = Instant::now();
                let chunk = build_expert_routing_trace_at_offset(&topology, &source_identity,
                    &batch.tokens, batch.offset, &mut batch.routes, true)?;
                let chunk_wide = &chunk[..8] == b"LKQ4RT02";
                if chunk_wide && !wide {
                    let mut widened = Vec::with_capacity(HEADER + (sidecar.len() - HEADER) / narrow_bytes * (narrow_bytes + 4));
                    widened.extend_from_slice(&sidecar[..HEADER]);
                    widen_records(&sidecar[HEADER..], narrow_bytes, &mut widened);
                    sidecar = widened;
                    wide = true;
                }
                sidecar[..HEADER].copy_from_slice(&chunk[..HEADER]);
                if wide && !chunk_wide {
                    widen_records(&chunk[HEADER..], narrow_bytes, &mut sidecar);
                } else {
                    sidecar.extend_from_slice(&chunk[HEADER..]);
                }
                pack_us = pack_us.saturating_add(started.elapsed().as_micros() as u64);
                batches += 1;
            }
            if count == 0 { return Err(LOKAI_RUNTIME_STATUS_EXECUTION_FAILED); }
            sidecar[..8].copy_from_slice(if wide { b"LKQ4RT02" } else { b"LKQ4RT01" });
            sidecar[8..12].copy_from_slice(&(if wide { 2u32 } else { 1 }).to_le_bytes());
            sidecar[16..20].copy_from_slice(&((narrow_bytes + if wide { 4 } else { 0 }) as u32).to_le_bytes());
            sidecar[40..48].copy_from_slice(&count.to_le_bytes());
            let payload_bytes = (sidecar.len() - HEADER) as u64;
            sidecar[88..96].copy_from_slice(&payload_bytes.to_le_bytes());
            Ok(RoutingEvidence { sidecar, digest: digest.finalize().into(), record_count: count,
                timing: json!({"digest_us": digest_us, "pack_us": pack_us, "batches": batches,
                    "scope": "overlapped_cpu_work_not_additive_device_time", "records_dropped": 0,
                    "queued_host_byte_budget": consumer.0.as_ref().map(|budget| budget.limit)}) })
        }).map_err(|_| LOKAI_RUNTIME_STATUS_EXECUTION_FAILED)?;
        Ok(Self { sender: Some(sender), worker: Some(worker) })
    }

    pub fn send(&self, offset: usize, tokens: Vec<u32>, routes: Vec<Qwen4ExpRoutingTraceRecord>) -> Result<(), i32> {
        self.sender.as_ref().ok_or(LOKAI_RUNTIME_STATUS_EXECUTION_FAILED)?
            .send(Batch { offset, tokens, routes })
    }

    pub fn finish(mut self) -> Result<RoutingEvidence, i32> {
        self.sender.take();
        self.worker.take().ok_or(LOKAI_RUNTIME_STATUS_EXECUTION_FAILED)?
            .join().map_err(|_| LOKAI_RUNTIME_STATUS_EXECUTION_FAILED)?
    }
}

impl Drop for RoutingEvidencePipeline {
    fn drop(&mut self) {
        self.sender.take();
        // Cancellation/error paths must not leave a detached worker holding
        // private evidence. No receipt is published until finish succeeds.
        if let Some(worker) = self.worker.take() { let _ = worker.join(); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::{build_expert_routing_trace, tests::routing_records};

    #[test]
    fn asynchronous_evidence_matches_inline_across_format_upgrade() {
        let topology = Qwen4ExpTopology::qwen38_flash_next();
        let rows = 65_539;
        let tokens = vec![7; rows];
        let mut all = routing_records(rows, 2);
        let expected = build_expert_routing_trace(&topology, &"a".repeat(64), &tokens, &mut all, true).unwrap();
        let mut digest = Sha256::new();
        digest.update(b"lokai.qwen4exp.routing-trace-digest.v1");
        let mut count = 0;
        update_route_digest(&mut digest, &mut count, &mut all, false);
        let pipeline = RoutingEvidencePipeline::start(topology, "a".repeat(64)).unwrap();
        for (offset, len) in [(0, 65_534), (65_534, 2), (65_536, 3)] {
            let mut routes = all[offset * 2..(offset + len) * 2].to_vec();
            routes.reverse();
            pipeline.send(offset, vec![7; len], routes).unwrap();
        }
        let actual = pipeline.finish().unwrap();
        assert_eq!(actual.record_count, count);
        assert_eq!(actual.digest.as_slice(), digest.finalize().as_slice());
        assert_eq!(actual.sidecar, expected);
    }

    #[test]
    fn asynchronous_narrow_sidecar_and_worker_failure_are_preserved() {
        let topology = Qwen4ExpTopology::qwen38_flash_next();
        let mut routes = routing_records(3, 2);
        let expected = build_expert_routing_trace(&topology, &"a".repeat(64), &[1, 2, 3], &mut routes, false).unwrap();
        let pipeline = RoutingEvidencePipeline::start(topology.clone(), "a".repeat(64)).unwrap();
        pipeline.send(0, vec![1, 2, 3], routes).unwrap();
        assert_eq!(pipeline.finish().unwrap().sidecar, expected);
        let pipeline = RoutingEvidencePipeline::start(topology.clone(), "a".repeat(64)).unwrap();
        pipeline.send(1, vec![1], routing_records(1, 1)).unwrap();
        assert!(pipeline.finish().is_err());
        let pipeline = RoutingEvidencePipeline::start(topology, "a".repeat(64)).unwrap();
        assert!(pipeline.finish().is_err());
    }

    #[test]
    fn byte_budget_preserves_oversized_batches_and_exact_evidence() {
        let topology = Qwen4ExpTopology::qwen38_flash_next();
        let mut routes = routing_records(257, 2);
        let expected = build_expert_routing_trace(&topology, &"b".repeat(64),
            &vec![3;257], &mut routes, true).unwrap();
        let pipeline = RoutingEvidencePipeline::start_with_budget(topology,
            "b".repeat(64), Some(1024)).unwrap();
        for (offset,len) in [(0,128),(128,128),(256,1)] {
            pipeline.send(offset,vec![3;len],routes[offset*2..(offset+len)*2].to_vec()).unwrap();
        }
        let actual = pipeline.finish().unwrap();
        assert_eq!(actual.sidecar, expected);
        assert_eq!(actual.record_count,514);
        assert_eq!(actual.timing["queued_host_byte_budget"],1024);
    }

    #[test]
    fn byte_budget_wakes_blocked_sender_on_consumer_failure() {
        let budget = Arc::new(QueueBudget { limit: 64, state: Mutex::new(QueueState::default()), ready: Condvar::new() });
        budget.reserve(128).unwrap();
        let (ready,wait) = channel();
        let worker_budget = Arc::clone(&budget);
        let waiter = thread::spawn(move || { ready.send(()).unwrap(); worker_budget.reserve(1) });
        wait.recv().unwrap();
        drop(QueueConsumer(Some(budget)));
        assert!(waiter.join().unwrap().is_err());
    }
}
