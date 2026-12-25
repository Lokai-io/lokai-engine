use lokai_backend_cuda::exact_source_pipeline::CudaExactSourcePipelineReceipt;
use serde_json::{json, Value};

/// Model-owned cumulative accounting for one exact-source decode request.
///
/// The CUDA backend owns physical source stages. This object owns the Qwen
/// token/request interpretation of those stages and deliberately carries no
/// device handles or file-system state.
#[derive(Clone, Debug, Default)]
pub struct DenseExactSourceRequestLifecycle {
    receipt: CudaExactSourcePipelineReceipt,
    tokens_completed: u64,
}

impl DenseExactSourceRequestLifecycle {
    pub fn reset(&mut self) {
        self.receipt = CudaExactSourcePipelineReceipt::default();
        self.tokens_completed = 0;
    }

    pub fn complete_token(&mut self, token: &CudaExactSourcePipelineReceipt) {
        accumulate_receipt(&mut self.receipt, token);
        self.tokens_completed = self.tokens_completed.saturating_add(1);
    }

    pub const fn tokens_completed(&self) -> u64 {
        self.tokens_completed
    }

    pub fn receipt(&self) -> &CudaExactSourcePipelineReceipt {
        &self.receipt
    }

    pub fn receipt_json(
        &self,
        stages_consumed: u64,
        execution_lane_id: u64,
        persistent_lane: bool,
        lane_reused: bool,
        requests_started: u64,
    ) -> Value {
        let receipt = &self.receipt;
        json!({
            "schema_version": "lokai.qwen3_6.exact_ffn_source_pipeline.v1",
            "requested": true,
            "active": true,
            "execution_lane_id": execution_lane_id,
            "persistent_lane": persistent_lane,
            "lane_reused": lane_reused,
            "lane_requests_started": requests_started,
            "tokens_completed": self.tokens_completed,
            "memory_contract": "cuda_pinned_reusable_double_buffer",
            "source_scope": "bound_mixer_and_ffn_block_sources",
            "token_ordinal": receipt.token_ordinal,
            "admitted_islands": receipt.admitted_islands,
            "admitted_demands": receipt.admitted_demands,
            "declared_source_bytes": receipt.declared_source_bytes,
            "stages_started": receipt.stages_started,
            "stages_completed": receipt.stages_completed,
            "stages_released": receipt.stages_released,
            "stages_consumed_process": stages_consumed,
            "source_reads": receipt.source_reads,
            "source_bytes_read": receipt.source_bytes_read,
            "source_read_wall_ns": receipt.source_read_wall_ns,
            "source_read_sum_ns": receipt.source_read_sum_ns,
            "source_readers": receipt.source_readers,
            "byte_balanced_readers": receipt.byte_balanced_readers,
            "automatic_read_ahead": receipt.automatic_read_ahead,
            "explicit_advance_calls": receipt.explicit_advance_calls,
            "explicit_advance_starts": receipt.explicit_advance_starts,
            "discard_calls": receipt.discard_calls,
            "discarded_pending_islands": receipt.discarded_pending_islands,
            "discarded_inflight_stages": receipt.discarded_inflight_stages,
            "maximum_reader_planned_bytes": receipt.maximum_reader_planned_bytes,
            "minimum_reader_planned_bytes": receipt.minimum_reader_planned_bytes,
            "reader_planned_imbalance_bytes": receipt.reader_planned_imbalance_bytes,
            "buffer_reuses": receipt.buffer_reuses,
            "buffer_allocations": receipt.buffer_allocations,
            "cuda_pinned_buffer_allocations": receipt.cuda_pinned_buffer_allocations,
            "cuda_pinned_stage_reads": receipt.cuda_pinned_stage_reads,
            "live_stage_peak": receipt.live_stage_peak,
            "recycled_buffer_bytes": receipt.recycled_buffer_bytes,
        })
    }
}

fn accumulate_receipt(
    total: &mut CudaExactSourcePipelineReceipt,
    token: &CudaExactSourcePipelineReceipt,
) {
    total.token_ordinal = token.token_ordinal;
    total.admitted_islands = total
        .admitted_islands
        .saturating_add(token.admitted_islands);
    total.admitted_demands = total
        .admitted_demands
        .saturating_add(token.admitted_demands);
    total.declared_source_bytes = total
        .declared_source_bytes
        .saturating_add(token.declared_source_bytes);
    total.stages_started = total.stages_started.saturating_add(token.stages_started);
    total.stages_completed = total
        .stages_completed
        .saturating_add(token.stages_completed);
    total.stages_released = total.stages_released.saturating_add(token.stages_released);
    total.source_reads = total.source_reads.saturating_add(token.source_reads);
    total.source_bytes_read = total
        .source_bytes_read
        .saturating_add(token.source_bytes_read);
    total.source_read_wall_ns = total
        .source_read_wall_ns
        .saturating_add(token.source_read_wall_ns);
    total.source_read_sum_ns = total
        .source_read_sum_ns
        .saturating_add(token.source_read_sum_ns);
    total.source_readers = total.source_readers.max(token.source_readers);
    total.byte_balanced_readers |= token.byte_balanced_readers;
    total.automatic_read_ahead |= token.automatic_read_ahead;
    total.explicit_advance_calls = total
        .explicit_advance_calls
        .saturating_add(token.explicit_advance_calls);
    total.explicit_advance_starts = total
        .explicit_advance_starts
        .saturating_add(token.explicit_advance_starts);
    total.discard_calls = total.discard_calls.saturating_add(token.discard_calls);
    total.discarded_pending_islands = total
        .discarded_pending_islands
        .saturating_add(token.discarded_pending_islands);
    total.discarded_inflight_stages = total
        .discarded_inflight_stages
        .saturating_add(token.discarded_inflight_stages);
    total.maximum_reader_planned_bytes = total
        .maximum_reader_planned_bytes
        .max(token.maximum_reader_planned_bytes);
    total.minimum_reader_planned_bytes = if total.minimum_reader_planned_bytes == 0 {
        token.minimum_reader_planned_bytes
    } else {
        total
            .minimum_reader_planned_bytes
            .min(token.minimum_reader_planned_bytes)
    };
    total.reader_planned_imbalance_bytes = total
        .reader_planned_imbalance_bytes
        .saturating_add(token.reader_planned_imbalance_bytes);
    total.buffer_reuses = total.buffer_reuses.saturating_add(token.buffer_reuses);
    total.buffer_allocations = total
        .buffer_allocations
        .saturating_add(token.buffer_allocations);
    total.heap_buffer_allocations = total
        .heap_buffer_allocations
        .saturating_add(token.heap_buffer_allocations);
    total.cuda_pinned_buffer_allocations = total
        .cuda_pinned_buffer_allocations
        .saturating_add(token.cuda_pinned_buffer_allocations);
    total.cuda_pinned_stage_reads = total
        .cuda_pinned_stage_reads
        .saturating_add(token.cuda_pinned_stage_reads);
    total.buffer_trims = total.buffer_trims.saturating_add(token.buffer_trims);
    total.buffer_trimmed_bytes = total
        .buffer_trimmed_bytes
        .saturating_add(token.buffer_trimmed_bytes);
    total.live_stages = token.live_stages;
    total.live_stage_peak = total.live_stage_peak.max(token.live_stage_peak);
    total.recycled_buffer_bytes = token.recycled_buffer_bytes;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_receipt_accumulates_tokens_without_inflating_live_state() {
        let first = CudaExactSourcePipelineReceipt {
            token_ordinal: Some(1),
            admitted_islands: 64,
            admitted_demands: 496,
            declared_source_bytes: 48_701_112_320,
            stages_started: 64,
            stages_completed: 64,
            stages_released: 64,
            source_reads: 496,
            source_bytes_read: 48_701_112_320,
            source_read_wall_ns: 5_000,
            source_read_sum_ns: 12_000,
            source_readers: 3,
            byte_balanced_readers: true,
            automatic_read_ahead: false,
            explicit_advance_calls: 64,
            explicit_advance_starts: 63,
            maximum_reader_planned_bytes: 304,
            minimum_reader_planned_bytes: 179,
            reader_planned_imbalance_bytes: 125,
            buffer_reuses: 479,
            buffer_allocations: 17,
            cuda_pinned_buffer_allocations: 17,
            cuda_pinned_stage_reads: 64,
            live_stages: 0,
            live_stage_peak: 2,
            recycled_buffer_bytes: 1_522_401_280,
            ..Default::default()
        };
        let mut second = first.clone();
        second.token_ordinal = Some(2);
        second.buffer_allocations = 0;
        second.cuda_pinned_buffer_allocations = 0;
        second.buffer_reuses = 496;
        second.source_read_wall_ns = 4_500;

        let mut lifecycle = DenseExactSourceRequestLifecycle::default();
        lifecycle.complete_token(&first);
        lifecycle.complete_token(&second);

        let total = lifecycle.receipt();
        assert_eq!(lifecycle.tokens_completed(), 2);
        assert_eq!(total.token_ordinal, Some(2));
        assert_eq!(total.admitted_islands, 128);
        assert_eq!(total.admitted_demands, 992);
        assert_eq!(total.stages_started, 128);
        assert_eq!(total.stages_completed, 128);
        assert_eq!(total.stages_released, 128);
        assert_eq!(total.source_reads, 992);
        assert_eq!(total.source_read_wall_ns, 9_500);
        assert!(total.byte_balanced_readers);
        assert!(!total.automatic_read_ahead);
        assert_eq!(total.explicit_advance_calls, 128);
        assert_eq!(total.explicit_advance_starts, 126);
        assert_eq!(total.maximum_reader_planned_bytes, 304);
        assert_eq!(total.minimum_reader_planned_bytes, 179);
        assert_eq!(total.reader_planned_imbalance_bytes, 250);
        assert_eq!(total.buffer_allocations, 17);
        assert_eq!(total.buffer_reuses, 975);
        assert_eq!(total.live_stages, 0);
        assert_eq!(total.live_stage_peak, 2);
        assert_eq!(total.recycled_buffer_bytes, 1_522_401_280);
        assert_eq!(
            lifecycle.receipt_json(128, 7, true, true, 3)["tokens_completed"],
            2
        );
    }

    #[test]
    fn reset_starts_a_new_request_without_retaining_prior_counts() {
        let token = CudaExactSourcePipelineReceipt {
            token_ordinal: Some(9),
            admitted_islands: 64,
            stages_started: 64,
            stages_completed: 64,
            stages_released: 64,
            ..Default::default()
        };
        let mut lifecycle = DenseExactSourceRequestLifecycle::default();
        lifecycle.complete_token(&token);
        lifecycle.reset();

        assert_eq!(lifecycle.tokens_completed(), 0);
        assert_eq!(lifecycle.receipt().admitted_islands, 0);
        assert_eq!(lifecycle.receipt().token_ordinal, None);
    }
}
