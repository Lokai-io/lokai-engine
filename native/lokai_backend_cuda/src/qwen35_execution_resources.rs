use crate::qwen35_attention_lease_runtime::{Qwen35AttentionLeasePoll, Qwen35PayloadLeaseRuntime};
use crate::qwen35_block_tail_runtime::Qwen35BlockTailArena;
use crate::qwen35_resident_chunk_runtime::Qwen35ResidentChunkArena;
use serde_json::{json, Value};
use std::ffi::c_void;

/// Physical CUDA resources owned by one Qwen3.5/Qwen3.6 execution session.
///
/// The engine chooses model policy and tensor semantics. This owner keeps the
/// activation arenas, pinned input stage, completion events, and payload
/// leases under one transfer and teardown boundary so their lifetimes cannot
/// be reordered independently by an adapter.
pub struct Qwen35ExecutionResources<T> {
    // Declaration order is the teardown contract: payload completion is
    // fenced before pinned/resident storage and block-tail storage are freed.
    payload_leases: Qwen35PayloadLeaseRuntime<T>,
    resident_chunk_arena: Qwen35ResidentChunkArena,
    block_tail_arena: Qwen35BlockTailArena,
    transfer_fences: u64,
    resident_chunk_releases: u64,
}

unsafe impl<T: Send> Send for Qwen35ExecutionResources<T> {}

impl<T> Default for Qwen35ExecutionResources<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> Qwen35ExecutionResources<T> {
    pub const fn new() -> Self {
        Self {
            payload_leases: Qwen35PayloadLeaseRuntime::new(),
            resident_chunk_arena: Qwen35ResidentChunkArena::new(),
            block_tail_arena: Qwen35BlockTailArena::new(),
            transfer_fences: 0,
            resident_chunk_releases: 0,
        }
    }

    pub fn block_tail(&self) -> &Qwen35BlockTailArena {
        &self.block_tail_arena
    }

    pub fn block_tail_mut(&mut self) -> &mut Qwen35BlockTailArena {
        &mut self.block_tail_arena
    }

    pub fn resident_chunk(&self) -> &Qwen35ResidentChunkArena {
        &self.resident_chunk_arena
    }

    pub fn resident_chunk_mut(&mut self) -> &mut Qwen35ResidentChunkArena {
        &mut self.resident_chunk_arena
    }

    pub fn poll_linear(&mut self, label: &str) -> Result<Qwen35AttentionLeasePoll, String> {
        self.payload_leases.poll_linear(label)
    }

    pub fn record_linear(
        &mut self,
        stream: *mut c_void,
        payloads: Vec<T>,
        label: &str,
    ) -> Result<(), String> {
        self.payload_leases.record_linear(stream, payloads, label)
    }

    pub fn linear_len(&self) -> usize {
        self.payload_leases.linear_len()
    }

    pub fn linear_peak(&self) -> usize {
        self.payload_leases.linear_peak()
    }

    pub fn linear_json(&self) -> Value {
        self.payload_leases.linear_json()
    }

    pub fn poll_full(&mut self, label: &str) -> Result<Qwen35AttentionLeasePoll, String> {
        self.payload_leases.poll_full(label)
    }

    pub fn record_full(
        &mut self,
        stream: *mut c_void,
        payloads: Vec<T>,
        label: &str,
    ) -> Result<(), String> {
        self.payload_leases.record_full(stream, payloads, label)
    }

    pub fn full_len(&self) -> usize {
        self.payload_leases.full_len()
    }

    pub fn full_peak(&self) -> usize {
        self.payload_leases.full_peak()
    }

    pub fn full_json(&self) -> Value {
        self.payload_leases.full_json()
    }

    pub fn retain_token_attention(
        &mut self,
        stream: *mut c_void,
        payloads: Vec<T>,
        label: &str,
    ) -> Result<usize, String> {
        self.payload_leases
            .retain_token_attention(stream, payloads, label)
    }

    pub fn finish_token_attention(
        &mut self,
        existing_completion_observed: bool,
        requested: bool,
        label: &str,
    ) -> Result<Value, String> {
        self.payload_leases
            .finish_token_attention(existing_completion_observed, requested, label)
    }

    pub fn token_attention_json(&self, enabled: bool, strict: bool) -> Value {
        self.payload_leases.token_attention_json(enabled, strict)
    }

    pub fn retain_token_body(
        &mut self,
        stream: *mut c_void,
        payloads: Vec<T>,
        label: &str,
    ) -> Result<usize, String> {
        self.payload_leases
            .retain_token_body(stream, payloads, label)
    }

    pub fn finish_token_body(
        &mut self,
        existing_completion_observed: bool,
        requested: bool,
        label: &str,
    ) -> Result<Value, String> {
        self.payload_leases
            .finish_token_body(existing_completion_observed, requested, label)
    }

    pub fn token_body_json(&self, enabled: bool, strict: bool) -> Value {
        self.payload_leases.token_body_json(enabled, strict)
    }

    pub fn clear_attention_queues(&mut self) -> (usize, usize) {
        self.payload_leases.clear_attention_queues()
    }

    pub fn prepare_for_transfer(&mut self, label: &str) {
        self.payload_leases.prepare_for_transfer(label);
        self.transfer_fences = self.transfer_fences.saturating_add(1);
    }

    /// Release prefill-only resident chunk storage after fencing every payload
    /// that could still refer to it. Decode scratch remains live.
    pub fn release_resident_chunk_after_fence(&mut self, label: &str) -> Value {
        self.prepare_for_transfer(label);
        let release = self.resident_chunk_arena.release_physical();
        self.resident_chunk_releases = self.resident_chunk_releases.saturating_add(1);
        release
    }

    pub fn as_json(&self) -> Value {
        json!({
            "owner": "lokai_backend_cuda::qwen35_execution_resources",
            "transfer_fences": self.transfer_fences,
            "resident_chunk_releases": self.resident_chunk_releases,
            "block_tail": self.block_tail_arena.as_json(),
            "resident_chunk": self.resident_chunk_arena.as_json(),
            "payload_leases": {
                "linear": self.payload_leases.linear_json(),
                "full": self.payload_leases.full_json(),
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_owner_reports_all_physical_resource_domains() {
        let mut resources = Qwen35ExecutionResources::<Vec<u8>>::new();
        let initial = resources.as_json();
        assert_eq!(
            initial["owner"],
            "lokai_backend_cuda::qwen35_execution_resources"
        );
        assert_eq!(initial["transfer_fences"], 0);
        assert_eq!(initial["resident_chunk_releases"], 0);
        assert_eq!(initial["block_tail"]["packed_core_arena"], false);
        assert_eq!(initial["resident_chunk"]["physical_allocation_count"], 0);

        let release = resources.release_resident_chunk_after_fence("test.release");
        assert_eq!(
            release["schema_version"],
            "lokai.qwen35_resident_chunk_arena_release.v1"
        );
        let state = resources.as_json();
        assert_eq!(state["transfer_fences"], 1);
        assert_eq!(state["resident_chunk_releases"], 1);
    }
}
