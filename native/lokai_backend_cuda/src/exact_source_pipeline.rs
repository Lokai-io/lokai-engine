//! Bounded exact-source producer/consumer pipeline for streamed CUDA islands.
//!
//! This owner does not cache model weights or choose tensor roles. It accepts
//! only a sealed `StreamedBlockIsland`, validates every source coordinate
//! against that submission, and reads the next island while the caller
//! consumes the current one. Returned buffers are recycled explicitly.

use crate::execution::{
    validate_submission_batch, CudaCompletionScope, CudaDemandAuthority, CudaSubmission,
};
#[cfg(target_os = "linux")]
use crate::qwen36_dense_ffn_upload::CudaPinnedHostBuffer;
use std::collections::VecDeque;
use std::fmt;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::PathBuf;
use std::thread::JoinHandle;
use std::time::Instant;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CudaExactSourceSpec {
    pub identity_sha256: [u8; 32],
    pub plan_slot: u64,
    pub path: PathBuf,
    pub source_offset: u64,
    pub source_bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaExactSourcePipelineLimits {
    pub maximum_islands: usize,
    pub maximum_demands: usize,
    pub maximum_stage_bytes: u64,
    pub maximum_live_stages: usize,
    pub source_readers: usize,
    pub byte_balanced_readers: bool,
    pub automatic_read_ahead: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CudaExactSourceIsland {
    pub submission_id: u64,
    pub token_ordinal: u64,
    pub first_block_ordinal: u32,
    pub group_ordinal: u32,
    pub priority: u16,
    pub source_demand_block_counts: Vec<u16>,
    pub sources: Vec<CudaExactSourceSpec>,
    pub declared_source_bytes: u64,
}

impl CudaExactSourceIsland {
    pub fn bind(
        submission: &CudaSubmission,
        sources: Vec<CudaExactSourceSpec>,
    ) -> Result<Self, CudaExactSourcePipelineError> {
        validate_submission_batch(std::slice::from_ref(submission))
            .map_err(|error| CudaExactSourcePipelineError::Contract(error.to_string()))?;
        if !matches!(
            submission.completion_scope,
            CudaCompletionScope::StreamedBlockIsland | CudaCompletionScope::PersistentSourceIsland
        ) {
            return Err(CudaExactSourcePipelineError::NotStreamedBlockIsland(
                submission.submission_id,
            ));
        }
        if submission.source_demands.len() != sources.len() {
            return Err(CudaExactSourcePipelineError::SourceCountMismatch {
                submission_id: submission.submission_id,
                demands: submission.source_demands.len(),
                specs: sources.len(),
            });
        }
        let mut declared_source_bytes = 0u64;
        for (demand, source) in submission.source_demands.iter().zip(&sources) {
            if demand.authority != CudaDemandAuthority::Exact {
                return Err(CudaExactSourcePipelineError::NonExactSource(
                    demand.plan_slot,
                ));
            }
            if demand.plan_slot != source.plan_slot
                || demand.identity_sha256 != source.identity_sha256
                || demand.source_bytes != source.source_bytes
            {
                return Err(CudaExactSourcePipelineError::SourceIdentityMismatch {
                    submission_id: submission.submission_id,
                    plan_slot: demand.plan_slot,
                });
            }
            if !source.path.is_absolute() {
                return Err(CudaExactSourcePipelineError::NonAbsoluteSourcePath(
                    source.plan_slot,
                ));
            }
            source
                .source_offset
                .checked_add(source.source_bytes)
                .ok_or(CudaExactSourcePipelineError::NumericOverflow("source_end"))?;
            declared_source_bytes = declared_source_bytes
                .checked_add(source.source_bytes)
                .ok_or(CudaExactSourcePipelineError::NumericOverflow(
                    "declared_source_bytes",
                ))?;
        }
        Ok(Self {
            submission_id: submission.submission_id,
            token_ordinal: submission.token_ordinal,
            first_block_ordinal: submission.block_ordinal,
            group_ordinal: submission.group_ordinal,
            priority: submission.priority,
            source_demand_block_counts: submission.source_demand_block_counts.clone(),
            sources,
            declared_source_bytes,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CudaExactSourceMemory {
    Heap,
    #[cfg(target_os = "linux")]
    CudaPinned,
}

enum CudaExactSourceBuffer {
    Heap(Vec<u8>),
    #[cfg(target_os = "linux")]
    CudaPinned(CudaPinnedHostBuffer),
}

impl CudaExactSourceBuffer {
    fn allocate(memory: CudaExactSourceMemory, bytes: usize) -> Result<Self, String> {
        match memory {
            CudaExactSourceMemory::Heap => Ok(Self::Heap(vec![0u8; bytes])),
            #[cfg(target_os = "linux")]
            CudaExactSourceMemory::CudaPinned => {
                CudaPinnedHostBuffer::allocate(bytes).map(Self::CudaPinned)
            }
        }
    }

    fn capacity(&self) -> usize {
        match self {
            Self::Heap(buffer) => buffer.capacity(),
            #[cfg(target_os = "linux")]
            Self::CudaPinned(buffer) => buffer.len(),
        }
    }

    fn as_slice(&self, bytes: usize) -> &[u8] {
        match self {
            Self::Heap(buffer) => &buffer[..bytes],
            #[cfg(target_os = "linux")]
            Self::CudaPinned(buffer) => &buffer.as_slice()[..bytes],
        }
    }

    fn as_mut_slice(&mut self, bytes: usize) -> &mut [u8] {
        match self {
            Self::Heap(buffer) => {
                buffer.resize(bytes, 0);
                &mut buffer[..]
            }
            #[cfg(target_os = "linux")]
            Self::CudaPinned(buffer) => &mut buffer.as_mut_slice()[..bytes],
        }
    }

    fn is_cuda_pinned(&self) -> bool {
        match self {
            Self::Heap(_) => false,
            #[cfg(target_os = "linux")]
            Self::CudaPinned(_) => true,
        }
    }
}

pub struct CudaExactSourcePayload {
    pub identity_sha256: [u8; 32],
    pub plan_slot: u64,
    pub read_ns: u64,
    storage: CudaExactSourceBuffer,
    payload_bytes: usize,
}

impl CudaExactSourcePayload {
    pub fn as_slice(&self) -> &[u8] {
        self.storage.as_slice(self.payload_bytes)
    }

    pub fn as_ptr(&self) -> *const u8 {
        self.as_slice().as_ptr()
    }

    pub fn len(&self) -> usize {
        self.payload_bytes
    }

    pub fn is_empty(&self) -> bool {
        self.payload_bytes == 0
    }

    pub fn is_cuda_pinned(&self) -> bool {
        self.storage.is_cuda_pinned()
    }
}

impl fmt::Debug for CudaExactSourcePayload {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CudaExactSourcePayload")
            .field("identity_sha256", &self.identity_sha256)
            .field("plan_slot", &self.plan_slot)
            .field("payload_bytes", &self.payload_bytes)
            .field("read_ns", &self.read_ns)
            .field("cuda_pinned", &self.is_cuda_pinned())
            .finish()
    }
}

#[derive(Debug)]
pub struct CudaExactSourceStage {
    pub submission_id: u64,
    pub token_ordinal: u64,
    pub first_block_ordinal: u32,
    pub group_ordinal: u32,
    pub source_demand_block_counts: Vec<u16>,
    pub payloads: Vec<CudaExactSourcePayload>,
    pub declared_source_bytes: u64,
    pub source_read_wall_ns: u64,
    pub source_read_sum_ns: u64,
    pub source_readers: usize,
    pub byte_balanced_readers: bool,
    pub maximum_reader_planned_bytes: u64,
    pub minimum_reader_planned_bytes: u64,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CudaExactSourcePipelineReceipt {
    pub token_ordinal: Option<u64>,
    pub admitted_islands: usize,
    pub admitted_demands: usize,
    pub declared_source_bytes: u64,
    pub stages_started: u64,
    pub stages_completed: u64,
    pub stages_released: u64,
    pub source_reads: u64,
    pub source_bytes_read: u64,
    pub source_read_wall_ns: u64,
    pub source_read_sum_ns: u64,
    pub source_readers: usize,
    pub byte_balanced_readers: bool,
    pub automatic_read_ahead: bool,
    pub explicit_advance_calls: u64,
    pub explicit_advance_starts: u64,
    pub discard_calls: u64,
    pub discarded_pending_islands: u64,
    pub discarded_inflight_stages: u64,
    pub maximum_reader_planned_bytes: u64,
    pub minimum_reader_planned_bytes: u64,
    pub reader_planned_imbalance_bytes: u64,
    pub buffer_reuses: u64,
    pub buffer_allocations: u64,
    pub heap_buffer_allocations: u64,
    pub cuda_pinned_buffer_allocations: u64,
    pub cuda_pinned_stage_reads: u64,
    pub buffer_trims: u64,
    pub buffer_trimmed_bytes: u64,
    pub live_stages: usize,
    pub live_stage_peak: usize,
    pub recycled_buffer_bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CudaExactSourcePipelineError {
    EmptyLimit(&'static str),
    Contract(String),
    NotStreamedBlockIsland(u64),
    SourceCountMismatch {
        submission_id: u64,
        demands: usize,
        specs: usize,
    },
    NonExactSource(u64),
    SourceIdentityMismatch {
        submission_id: u64,
        plan_slot: u64,
    },
    NonAbsoluteSourcePath(u64),
    MixedTokenOrdinals {
        expected: u64,
        actual: u64,
    },
    UnorderedFirstBlock {
        previous: u32,
        actual: u32,
    },
    UnorderedGroup {
        block: u32,
        previous: u32,
        actual: u32,
    },
    IslandLimitExceeded {
        maximum: usize,
        actual: usize,
    },
    DemandLimitExceeded {
        maximum: usize,
        actual: usize,
    },
    StageBytesExceeded {
        maximum: u64,
        actual: u64,
    },
    AdmissionWhileActive,
    DiscardWhileStagesOutstanding {
        actual: usize,
    },
    LiveStageLimitReached,
    NoStageInFlight,
    UnknownReleasedStage,
    NumericOverflow(&'static str),
    SourceOpen {
        plan_slot: u64,
        error: String,
    },
    SourceOutOfBounds {
        plan_slot: u64,
        source_end: u64,
        file_bytes: u64,
    },
    SourceRead {
        plan_slot: u64,
        error: String,
    },
    BufferAllocation {
        bytes: usize,
        memory: CudaExactSourceMemory,
        error: String,
    },
    WorkerPanic,
}

impl fmt::Display for CudaExactSourcePipelineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for CudaExactSourcePipelineError {}

struct InflightStage {
    handle: JoinHandle<Result<CudaExactSourceStage, CudaExactSourcePipelineError>>,
}

pub struct CudaExactSourcePipeline {
    limits: CudaExactSourcePipelineLimits,
    memory: CudaExactSourceMemory,
    pending: VecDeque<CudaExactSourceIsland>,
    inflight: Option<InflightStage>,
    outstanding_stage_ids: Vec<u64>,
    recycled_buffers: Vec<CudaExactSourceBuffer>,
    receipt: CudaExactSourcePipelineReceipt,
}

impl CudaExactSourcePipeline {
    pub fn new(
        limits: CudaExactSourcePipelineLimits,
    ) -> Result<Self, CudaExactSourcePipelineError> {
        Self::new_with_memory(limits, CudaExactSourceMemory::Heap)
    }

    #[cfg(target_os = "linux")]
    pub fn new_cuda_pinned(
        limits: CudaExactSourcePipelineLimits,
    ) -> Result<Self, CudaExactSourcePipelineError> {
        Self::new_with_memory(limits, CudaExactSourceMemory::CudaPinned)
    }

    fn new_with_memory(
        limits: CudaExactSourcePipelineLimits,
        memory: CudaExactSourceMemory,
    ) -> Result<Self, CudaExactSourcePipelineError> {
        for (name, value) in [
            ("maximum_islands", limits.maximum_islands),
            ("maximum_demands", limits.maximum_demands),
            ("maximum_live_stages", limits.maximum_live_stages),
            ("source_readers", limits.source_readers),
        ] {
            if value == 0 {
                return Err(CudaExactSourcePipelineError::EmptyLimit(name));
            }
        }
        if limits.maximum_stage_bytes == 0 {
            return Err(CudaExactSourcePipelineError::EmptyLimit(
                "maximum_stage_bytes",
            ));
        }
        Ok(Self {
            limits,
            memory,
            pending: VecDeque::new(),
            inflight: None,
            outstanding_stage_ids: Vec::new(),
            recycled_buffers: Vec::new(),
            receipt: CudaExactSourcePipelineReceipt::default(),
        })
    }

    /// Atomically replace the prior token plan. Active work must first reach a
    /// governed completion boundary so no source ownership can be orphaned.
    pub fn admit_token(
        &mut self,
        islands: Vec<CudaExactSourceIsland>,
    ) -> Result<CudaExactSourcePipelineReceipt, CudaExactSourcePipelineError> {
        if self.inflight.is_some() || !self.outstanding_stage_ids.is_empty() {
            return Err(CudaExactSourcePipelineError::AdmissionWhileActive);
        }
        if islands.len() > self.limits.maximum_islands {
            return Err(CudaExactSourcePipelineError::IslandLimitExceeded {
                maximum: self.limits.maximum_islands,
                actual: islands.len(),
            });
        }
        let token_ordinal = islands.first().map(|island| island.token_ordinal);
        let mut previous_position = None;
        let mut demand_count = 0usize;
        let mut declared_source_bytes = 0u64;
        for island in &islands {
            if island.token_ordinal != token_ordinal.expect("non-empty island list") {
                return Err(CudaExactSourcePipelineError::MixedTokenOrdinals {
                    expected: token_ordinal.expect("non-empty island list"),
                    actual: island.token_ordinal,
                });
            }
            if let Some((previous_block, previous_group)) = previous_position {
                if island.first_block_ordinal < previous_block {
                    return Err(CudaExactSourcePipelineError::UnorderedFirstBlock {
                        previous: previous_block,
                        actual: island.first_block_ordinal,
                    });
                }
                if island.first_block_ordinal == previous_block
                    && island.group_ordinal <= previous_group
                {
                    return Err(CudaExactSourcePipelineError::UnorderedGroup {
                        block: island.first_block_ordinal,
                        previous: previous_group,
                        actual: island.group_ordinal,
                    });
                }
            }
            previous_position = Some((island.first_block_ordinal, island.group_ordinal));
            if island.declared_source_bytes > self.limits.maximum_stage_bytes {
                return Err(CudaExactSourcePipelineError::StageBytesExceeded {
                    maximum: self.limits.maximum_stage_bytes,
                    actual: island.declared_source_bytes,
                });
            }
            demand_count = demand_count.checked_add(island.sources.len()).ok_or(
                CudaExactSourcePipelineError::NumericOverflow("demand_count"),
            )?;
            declared_source_bytes = declared_source_bytes
                .checked_add(island.declared_source_bytes)
                .ok_or(CudaExactSourcePipelineError::NumericOverflow(
                    "token_source_bytes",
                ))?;
        }
        if demand_count > self.limits.maximum_demands {
            return Err(CudaExactSourcePipelineError::DemandLimitExceeded {
                maximum: self.limits.maximum_demands,
                actual: demand_count,
            });
        }
        self.pending = islands.into();
        self.receipt = CudaExactSourcePipelineReceipt {
            token_ordinal,
            admitted_islands: self.pending.len(),
            admitted_demands: demand_count,
            declared_source_bytes,
            source_readers: self.limits.source_readers,
            byte_balanced_readers: self.limits.byte_balanced_readers,
            automatic_read_ahead: self.limits.automatic_read_ahead,
            recycled_buffer_bytes: self
                .recycled_buffers
                .iter()
                .map(|buffer| buffer.capacity() as u64)
                .sum(),
            ..Default::default()
        };
        Ok(self.receipt.clone())
    }

    pub fn prime(&mut self) -> Result<bool, CudaExactSourcePipelineError> {
        self.start_next()
    }

    /// Wait for the current exact stage, then immediately start the next one.
    /// The caller can consume the returned stage while that next read runs.
    pub fn take_next(
        &mut self,
    ) -> Result<Option<CudaExactSourceStage>, CudaExactSourcePipelineError> {
        if self.inflight.is_none() {
            self.start_next()?;
        }
        let Some(inflight) = self.inflight.take() else {
            return Ok(None);
        };
        let stage = Self::join_inflight(inflight)?;
        self.outstanding_stage_ids.push(stage.submission_id);
        self.account_completed_stage(&stage);
        if self.limits.automatic_read_ahead {
            self.start_next()?;
        }
        Ok(Some(stage))
    }

    /// Cancel an admitted plan that has not exposed any stage to a consumer.
    /// A started read is joined and recycled; untouched stages are discarded.
    pub fn discard_active_plan(
        &mut self,
    ) -> Result<CudaExactSourcePipelineReceipt, CudaExactSourcePipelineError> {
        if !self.outstanding_stage_ids.is_empty() {
            return Err(
                CudaExactSourcePipelineError::DiscardWhileStagesOutstanding {
                    actual: self.outstanding_stage_ids.len(),
                },
            );
        }
        let discarded_pending = self.pending.len() as u64;
        self.pending.clear();
        let mut discarded_inflight = 0u64;
        if let Some(inflight) = self.inflight.take() {
            let mut stage = Self::join_inflight(inflight)?;
            self.account_completed_stage(&stage);
            for payload in stage.payloads.drain(..) {
                self.recycled_buffers.push(payload.storage);
            }
            self.trim_recycled_buffers();
            self.receipt.stages_released = self.receipt.stages_released.saturating_add(1);
            discarded_inflight = 1;
        }
        self.receipt.discard_calls = self.receipt.discard_calls.saturating_add(1);
        self.receipt.discarded_pending_islands = self
            .receipt
            .discarded_pending_islands
            .saturating_add(discarded_pending);
        self.receipt.discarded_inflight_stages = self
            .receipt
            .discarded_inflight_stages
            .saturating_add(discarded_inflight);
        self.receipt.recycled_buffer_bytes = self
            .recycled_buffers
            .iter()
            .map(|buffer| buffer.capacity() as u64)
            .sum();
        self.update_live_stage_receipt();
        Ok(self.receipt.clone())
    }

    fn join_inflight(
        inflight: InflightStage,
    ) -> Result<CudaExactSourceStage, CudaExactSourcePipelineError> {
        inflight
            .handle
            .join()
            .map_err(|_| CudaExactSourcePipelineError::WorkerPanic)?
    }

    fn account_completed_stage(&mut self, stage: &CudaExactSourceStage) {
        self.receipt.stages_completed = self.receipt.stages_completed.saturating_add(1);
        self.receipt.source_reads = self
            .receipt
            .source_reads
            .saturating_add(stage.payloads.len() as u64);
        self.receipt.source_bytes_read = self
            .receipt
            .source_bytes_read
            .saturating_add(stage.declared_source_bytes);
        self.receipt.source_read_wall_ns = self
            .receipt
            .source_read_wall_ns
            .saturating_add(stage.source_read_wall_ns);
        self.receipt.source_read_sum_ns = self
            .receipt
            .source_read_sum_ns
            .saturating_add(stage.source_read_sum_ns);
        self.receipt.maximum_reader_planned_bytes = self
            .receipt
            .maximum_reader_planned_bytes
            .max(stage.maximum_reader_planned_bytes);
        self.receipt.minimum_reader_planned_bytes =
            if self.receipt.minimum_reader_planned_bytes == 0 {
                stage.minimum_reader_planned_bytes
            } else {
                self.receipt
                    .minimum_reader_planned_bytes
                    .min(stage.minimum_reader_planned_bytes)
            };
        self.receipt.reader_planned_imbalance_bytes =
            self.receipt.reader_planned_imbalance_bytes.saturating_add(
                stage
                    .maximum_reader_planned_bytes
                    .saturating_sub(stage.minimum_reader_planned_bytes),
            );
        if !stage.payloads.is_empty()
            && stage
                .payloads
                .iter()
                .all(CudaExactSourcePayload::is_cuda_pinned)
        {
            self.receipt.cuda_pinned_stage_reads =
                self.receipt.cuda_pinned_stage_reads.saturating_add(1);
        }
        self.update_live_stage_receipt();
    }

    pub fn release(
        &mut self,
        mut stage: CudaExactSourceStage,
    ) -> Result<(), CudaExactSourcePipelineError> {
        let Some(index) = self
            .outstanding_stage_ids
            .iter()
            .position(|identity| *identity == stage.submission_id)
        else {
            return Err(CudaExactSourcePipelineError::UnknownReleasedStage);
        };
        self.outstanding_stage_ids.swap_remove(index);
        for payload in stage.payloads.drain(..) {
            self.recycled_buffers.push(payload.storage);
        }
        self.trim_recycled_buffers();
        self.receipt.stages_released = self.receipt.stages_released.saturating_add(1);
        self.receipt.recycled_buffer_bytes = self
            .recycled_buffers
            .iter()
            .map(|buffer| buffer.capacity() as u64)
            .sum();
        self.update_live_stage_receipt();
        if self.limits.automatic_read_ahead {
            self.start_next()?;
        }
        Ok(())
    }

    /// Explicitly admit the next sealed stage after the caller reaches a
    /// model-shaped compute boundary. Automatic callers retain the original
    /// behavior; demand-paced callers use this to keep source I/O away from
    /// critical host-to-device transfers.
    pub fn advance(&mut self) -> Result<bool, CudaExactSourcePipelineError> {
        self.receipt.explicit_advance_calls = self.receipt.explicit_advance_calls.saturating_add(1);
        let started = self.start_next()?;
        if started {
            self.receipt.explicit_advance_starts =
                self.receipt.explicit_advance_starts.saturating_add(1);
        }
        Ok(started)
    }

    pub fn pending_count(&self) -> usize {
        self.pending.len()
    }

    pub fn has_inflight_stage(&self) -> bool {
        self.inflight.is_some()
    }

    pub fn receipt(&self) -> &CudaExactSourcePipelineReceipt {
        &self.receipt
    }

    /// Return all idle staging memory to the allocator under hardware
    /// pressure. Active and checked-out stages are never invalidated.
    pub fn release_recycled_buffers(&mut self) -> u64 {
        let released = self
            .recycled_buffers
            .iter()
            .map(|buffer| buffer.capacity() as u64)
            .sum();
        self.receipt.buffer_trims = self
            .receipt
            .buffer_trims
            .saturating_add(self.recycled_buffers.len() as u64);
        self.receipt.buffer_trimmed_bytes =
            self.receipt.buffer_trimmed_bytes.saturating_add(released);
        self.recycled_buffers.clear();
        self.receipt.recycled_buffer_bytes = 0;
        released
    }

    fn start_next(&mut self) -> Result<bool, CudaExactSourcePipelineError> {
        if self.inflight.is_some() || self.pending.is_empty() {
            return Ok(false);
        }
        let live = self.outstanding_stage_ids.len();
        if live.saturating_add(1) > self.limits.maximum_live_stages {
            return Ok(false);
        }
        let island = self
            .pending
            .pop_front()
            .ok_or(CudaExactSourcePipelineError::NoStageInFlight)?;
        let mut buffers = Vec::with_capacity(island.sources.len());
        for source in &island.sources {
            let required = usize::try_from(source.source_bytes)
                .map_err(|_| CudaExactSourcePipelineError::NumericOverflow("source_bytes"))?;
            if let Some(index) = self
                .recycled_buffers
                .iter()
                .enumerate()
                .filter(|(_, buffer)| buffer.capacity() >= required)
                .min_by_key(|(_, buffer)| buffer.capacity())
                .map(|(index, _)| index)
            {
                buffers.push(self.recycled_buffers.swap_remove(index));
                self.receipt.buffer_reuses = self.receipt.buffer_reuses.saturating_add(1);
            } else {
                let buffer =
                    CudaExactSourceBuffer::allocate(self.memory, required).map_err(|error| {
                        CudaExactSourcePipelineError::BufferAllocation {
                            bytes: required,
                            memory: self.memory,
                            error,
                        }
                    })?;
                if buffer.is_cuda_pinned() {
                    self.receipt.cuda_pinned_buffer_allocations = self
                        .receipt
                        .cuda_pinned_buffer_allocations
                        .saturating_add(1);
                } else {
                    self.receipt.heap_buffer_allocations =
                        self.receipt.heap_buffer_allocations.saturating_add(1);
                }
                buffers.push(buffer);
                self.receipt.buffer_allocations = self.receipt.buffer_allocations.saturating_add(1);
            }
        }
        let source_readers = self.limits.source_readers.min(island.sources.len()).max(1);
        let byte_balanced_readers = self.limits.byte_balanced_readers;
        self.inflight = Some(InflightStage {
            handle: std::thread::spawn(move || {
                read_island(island, buffers, source_readers, byte_balanced_readers)
            }),
        });
        self.receipt.stages_started = self.receipt.stages_started.saturating_add(1);
        self.update_live_stage_receipt();
        Ok(true)
    }

    fn update_live_stage_receipt(&mut self) {
        self.receipt.live_stages = self
            .outstanding_stage_ids
            .len()
            .saturating_add(usize::from(self.inflight.is_some()));
        self.receipt.live_stage_peak = self.receipt.live_stage_peak.max(self.receipt.live_stages);
    }

    fn trim_recycled_buffers(&mut self) {
        // The idle pool must cover the complete bounded live window. Keeping
        // only one stage forces the second half of a double buffer to be
        // reallocated at every request boundary.
        let limit = self
            .limits
            .maximum_stage_bytes
            .saturating_mul(self.limits.maximum_live_stages as u64);
        self.recycled_buffers
            .sort_unstable_by_key(|buffer| std::cmp::Reverse(buffer.capacity()));
        let mut retained = Vec::with_capacity(self.recycled_buffers.len());
        let mut retained_bytes = 0u64;
        for buffer in self.recycled_buffers.drain(..) {
            let capacity = buffer.capacity() as u64;
            if retained_bytes.saturating_add(capacity) <= limit {
                retained_bytes = retained_bytes.saturating_add(capacity);
                retained.push(buffer);
            } else {
                self.receipt.buffer_trims = self.receipt.buffer_trims.saturating_add(1);
                self.receipt.buffer_trimmed_bytes =
                    self.receipt.buffer_trimmed_bytes.saturating_add(capacity);
            }
        }
        self.recycled_buffers = retained;
    }
}

impl Drop for CudaExactSourcePipeline {
    fn drop(&mut self) {
        if let Some(inflight) = self.inflight.take() {
            let _ = inflight.handle.join();
        }
    }
}

fn read_island(
    island: CudaExactSourceIsland,
    buffers: Vec<CudaExactSourceBuffer>,
    source_readers: usize,
    byte_balanced_readers: bool,
) -> Result<CudaExactSourceStage, CudaExactSourcePipelineError> {
    let wall_started = Instant::now();
    let (buckets, planned_reader_bytes) = partition_source_read_jobs(
        island.sources,
        buffers,
        source_readers,
        byte_balanced_readers,
    );
    let maximum_reader_planned_bytes = planned_reader_bytes.iter().copied().max().unwrap_or(0);
    let minimum_reader_planned_bytes = planned_reader_bytes.iter().copied().min().unwrap_or(0);
    let results = std::thread::scope(|scope| {
        let handles = buckets
            .into_iter()
            .map(|bucket| {
                scope.spawn(move || {
                    bucket
                        .into_iter()
                        .map(|(index, source, buffer)| {
                            read_source(source, buffer).map(|payload| (index, payload))
                        })
                        .collect::<Result<Vec<_>, _>>()
                })
            })
            .collect::<Vec<_>>();
        handles
            .into_iter()
            .map(|handle| {
                handle
                    .join()
                    .map_err(|_| CudaExactSourcePipelineError::WorkerPanic)?
            })
            .collect::<Result<Vec<_>, _>>()
    })?;
    let payload_count = results.iter().map(Vec::len).sum();
    let mut ordered: Vec<Option<CudaExactSourcePayload>> =
        (0..payload_count).map(|_| None).collect();
    for result in results {
        for (index, payload) in result {
            ordered[index] = Some(payload);
        }
    }
    let payloads = ordered
        .into_iter()
        .map(|payload| payload.ok_or(CudaExactSourcePipelineError::WorkerPanic))
        .collect::<Result<Vec<_>, _>>()?;
    let source_read_sum_ns = payloads
        .iter()
        .fold(0u64, |total, payload| total.saturating_add(payload.read_ns));
    Ok(CudaExactSourceStage {
        submission_id: island.submission_id,
        token_ordinal: island.token_ordinal,
        first_block_ordinal: island.first_block_ordinal,
        group_ordinal: island.group_ordinal,
        source_demand_block_counts: island.source_demand_block_counts,
        payloads,
        declared_source_bytes: island.declared_source_bytes,
        source_read_wall_ns: wall_started.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64,
        source_read_sum_ns,
        source_readers,
        byte_balanced_readers,
        maximum_reader_planned_bytes,
        minimum_reader_planned_bytes,
    })
}

type SourceReadJob = (usize, CudaExactSourceSpec, CudaExactSourceBuffer);

fn partition_source_read_jobs(
    sources: Vec<CudaExactSourceSpec>,
    buffers: Vec<CudaExactSourceBuffer>,
    source_readers: usize,
    byte_balanced_readers: bool,
) -> (Vec<Vec<SourceReadJob>>, Vec<u64>) {
    let mut jobs = sources
        .into_iter()
        .zip(buffers)
        .enumerate()
        .map(|(index, (source, buffer))| (index, source, buffer))
        .collect::<Vec<_>>();
    if byte_balanced_readers {
        jobs.sort_unstable_by(|left, right| {
            right
                .1
                .source_bytes
                .cmp(&left.1.source_bytes)
                .then_with(|| left.0.cmp(&right.0))
        });
    }
    let mut buckets: Vec<Vec<SourceReadJob>> = (0..source_readers).map(|_| Vec::new()).collect();
    let mut planned_reader_bytes = vec![0u64; source_readers];
    for job in jobs {
        let reader = if byte_balanced_readers {
            planned_reader_bytes
                .iter()
                .enumerate()
                .min_by_key(|(index, bytes)| (**bytes, *index))
                .map(|(index, _)| index)
                .unwrap_or(0)
        } else {
            job.0 % source_readers
        };
        planned_reader_bytes[reader] =
            planned_reader_bytes[reader].saturating_add(job.1.source_bytes);
        buckets[reader].push(job);
    }
    (buckets, planned_reader_bytes)
}

fn read_source(
    source: CudaExactSourceSpec,
    mut buffer: CudaExactSourceBuffer,
) -> Result<CudaExactSourcePayload, CudaExactSourcePipelineError> {
    let started = Instant::now();
    let mut file =
        File::open(&source.path).map_err(|error| CudaExactSourcePipelineError::SourceOpen {
            plan_slot: source.plan_slot,
            error: error.to_string(),
        })?;
    let file_bytes = file
        .metadata()
        .map_err(|error| CudaExactSourcePipelineError::SourceOpen {
            plan_slot: source.plan_slot,
            error: error.to_string(),
        })?
        .len();
    let source_end = source
        .source_offset
        .checked_add(source.source_bytes)
        .ok_or(CudaExactSourcePipelineError::NumericOverflow("source_end"))?;
    if source_end > file_bytes {
        return Err(CudaExactSourcePipelineError::SourceOutOfBounds {
            plan_slot: source.plan_slot,
            source_end,
            file_bytes,
        });
    }
    let payload_bytes = usize::try_from(source.source_bytes)
        .map_err(|_| CudaExactSourcePipelineError::NumericOverflow("source_bytes"))?;
    file.seek(SeekFrom::Start(source.source_offset))
        .and_then(|_| file.read_exact(buffer.as_mut_slice(payload_bytes)))
        .map_err(|error| CudaExactSourcePipelineError::SourceRead {
            plan_slot: source.plan_slot,
            error: error.to_string(),
        })?;
    Ok(CudaExactSourcePayload {
        identity_sha256: source.identity_sha256,
        plan_slot: source.plan_slot,
        read_ns: started.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64,
        storage: buffer,
        payload_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution::{CudaExecutionStage, CudaSourceDemand};
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_FILE: AtomicU64 = AtomicU64::new(1);

    fn source_file(bytes: &[u8]) -> PathBuf {
        let id = NEXT_FILE.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "lokai_cuda_exact_source_pipeline_{}_{}.bin",
            std::process::id(),
            id
        ));
        let mut file = File::create(&path).unwrap();
        file.write_all(bytes).unwrap();
        path.canonicalize().unwrap()
    }

    fn submission(id: u64, token: u64, block: u32, slots: &[u64]) -> CudaSubmission {
        CudaSubmission {
            submission_id: id,
            token_ordinal: token,
            block_ordinal: block,
            group_ordinal: 0,
            priority: block as u16,
            stage: CudaExecutionStage::ModelBlockBody,
            completion_scope: CudaCompletionScope::StreamedBlockIsland,
            source: None,
            source_demands: slots
                .iter()
                .map(|slot| CudaSourceDemand {
                    identity_sha256: [*slot as u8; 32],
                    plan_slot: *slot,
                    source_bytes: 4,
                    authority: CudaDemandAuthority::Exact,
                })
                .collect(),
            source_demand_block_counts: vec![slots.len() as u16],
        }
    }

    fn island(id: u64, token: u64, block: u32, slots: &[u64]) -> CudaExactSourceIsland {
        island_group(id, token, block, 0, slots)
    }

    fn island_group(
        id: u64,
        token: u64,
        block: u32,
        group: u32,
        slots: &[u64],
    ) -> CudaExactSourceIsland {
        let mut submission = submission(id, token, block, slots);
        submission.group_ordinal = group;
        let sources = slots
            .iter()
            .map(|slot| {
                let path = source_file(&[0, 1, *slot as u8, 3, 4, 5]);
                CudaExactSourceSpec {
                    identity_sha256: [*slot as u8; 32],
                    plan_slot: *slot,
                    path,
                    source_offset: 1,
                    source_bytes: 4,
                }
            })
            .collect();
        CudaExactSourceIsland::bind(&submission, sources).unwrap()
    }

    fn pipeline() -> CudaExactSourcePipeline {
        CudaExactSourcePipeline::new(CudaExactSourcePipelineLimits {
            maximum_islands: 4,
            maximum_demands: 16,
            maximum_stage_bytes: 64,
            maximum_live_stages: 2,
            source_readers: 2,
            byte_balanced_readers: false,
            automatic_read_ahead: true,
        })
        .unwrap()
    }

    #[test]
    fn byte_balanced_reader_plan_reduces_full_attention_tail_deterministically() {
        let source_bytes = [
            125_829_120,
            10_485_760,
            10_485_760,
            62_914_560,
            178_257_920,
            178_257_920,
            178_257_920,
        ];
        let make_inputs = || {
            let sources = source_bytes
                .into_iter()
                .enumerate()
                .map(|(index, source_bytes)| CudaExactSourceSpec {
                    identity_sha256: [index as u8; 32],
                    plan_slot: index as u64,
                    path: std::env::temp_dir().join(format!("source-{index}")),
                    source_offset: 0,
                    source_bytes,
                })
                .collect::<Vec<_>>();
            let buffers = (0..source_bytes.len())
                .map(|_| CudaExactSourceBuffer::Heap(Vec::new()))
                .collect::<Vec<_>>();
            (sources, buffers)
        };

        let (sources, buffers) = make_inputs();
        let (round_robin, round_robin_bytes) =
            partition_source_read_jobs(sources, buffers, 3, false);
        assert_eq!(
            round_robin_bytes,
            vec![367_001_600, 188_743_680, 188_743_680]
        );
        assert_eq!(
            round_robin
                .iter()
                .map(|bucket| bucket.iter().map(|job| job.0).collect::<Vec<_>>())
                .collect::<Vec<_>>(),
            vec![vec![0, 3, 6], vec![1, 4], vec![2, 5]]
        );

        let (sources, buffers) = make_inputs();
        let (balanced, balanced_bytes) = partition_source_read_jobs(sources, buffers, 3, true);
        assert_eq!(balanced_bytes, vec![304_087_040, 241_172_480, 199_229_440]);
        assert!(
            balanced_bytes.iter().copied().max().unwrap()
                < round_robin_bytes.iter().copied().max().unwrap()
        );
        assert_eq!(
            balanced
                .iter()
                .map(|bucket| bucket.iter().map(|job| job.0).collect::<Vec<_>>())
                .collect::<Vec<_>>(),
            vec![vec![4, 0], vec![5, 3], vec![6, 1, 2]]
        );
        let mut covered = balanced
            .iter()
            .flat_map(|bucket| bucket.iter().map(|job| job.0))
            .collect::<Vec<_>>();
        covered.sort_unstable();
        assert_eq!(covered, (0..source_bytes.len()).collect::<Vec<_>>());
    }

    #[test]
    fn exact_identity_and_coordinates_are_bound_before_read() {
        let submission = submission(7, 3, 0, &[1]);
        let mut source = CudaExactSourceSpec {
            identity_sha256: [1; 32],
            plan_slot: 1,
            path: source_file(&[0, 1, 2, 3]),
            source_offset: 0,
            source_bytes: 4,
        };
        CudaExactSourceIsland::bind(&submission, vec![source.clone()]).unwrap();
        source.identity_sha256 = [9; 32];
        assert!(matches!(
            CudaExactSourceIsland::bind(&submission, vec![source]),
            Err(CudaExactSourcePipelineError::SourceIdentityMismatch { .. })
        ));
    }

    #[test]
    fn next_stage_runs_while_current_stage_is_outstanding_and_buffers_recycle() {
        let mut pipeline = pipeline();
        pipeline
            .admit_token(vec![island(1, 5, 0, &[1, 2]), island(2, 5, 1, &[3, 4])])
            .unwrap();
        assert!(pipeline.prime().unwrap());
        let first = pipeline.take_next().unwrap().unwrap();
        assert_eq!(first.first_block_ordinal, 0);
        assert!(pipeline.has_inflight_stage());
        assert_eq!(pipeline.receipt().live_stage_peak, 2);
        assert_eq!(first.payloads[0].as_slice(), [1, 1, 3, 4]);
        assert!(!first.payloads[0].is_cuda_pinned());
        pipeline.release(first).unwrap();
        let second = pipeline.take_next().unwrap().unwrap();
        assert_eq!(second.first_block_ordinal, 1);
        pipeline.release(second).unwrap();
        assert_eq!(pipeline.receipt().stages_completed, 2);
        assert_eq!(pipeline.receipt().stages_released, 2);
        assert_eq!(pipeline.receipt().source_reads, 4);
        assert_eq!(pipeline.receipt().source_bytes_read, 16);
        assert_eq!(pipeline.receipt().source_readers, 2);
        assert_eq!(pipeline.receipt().recycled_buffer_bytes, 16);
    }

    #[test]
    fn ordered_groups_within_each_block_are_admitted_and_preserved() {
        let mut pipeline = pipeline();
        pipeline
            .admit_token(vec![
                island_group(1, 5, 0, 0, &[1]),
                island_group(2, 5, 0, 1, &[2]),
                island_group(3, 5, 1, 0, &[3]),
            ])
            .unwrap();

        let first = pipeline.take_next().unwrap().unwrap();
        assert_eq!((first.first_block_ordinal, first.group_ordinal), (0, 0));
        pipeline.release(first).unwrap();
        let second = pipeline.take_next().unwrap().unwrap();
        assert_eq!((second.first_block_ordinal, second.group_ordinal), (0, 1));
        pipeline.release(second).unwrap();
        let third = pipeline.take_next().unwrap().unwrap();
        assert_eq!((third.first_block_ordinal, third.group_ordinal), (1, 0));
        pipeline.release(third).unwrap();

        assert_eq!(pipeline.receipt().stages_completed, 3);
        assert_eq!(pipeline.receipt().stages_released, 3);
    }

    #[test]
    fn demand_paced_pipeline_waits_for_explicit_advance() {
        let mut pipeline = CudaExactSourcePipeline::new(CudaExactSourcePipelineLimits {
            maximum_islands: 3,
            maximum_demands: 3,
            maximum_stage_bytes: 8,
            maximum_live_stages: 2,
            source_readers: 1,
            byte_balanced_readers: false,
            automatic_read_ahead: false,
        })
        .unwrap();
        pipeline
            .admit_token(vec![
                island_group(1, 5, 0, 0, &[1]),
                island_group(2, 5, 0, 1, &[2]),
                island_group(3, 5, 1, 0, &[3]),
            ])
            .unwrap();
        assert!(pipeline.prime().unwrap());

        let first = pipeline.take_next().unwrap().unwrap();
        assert!(!pipeline.has_inflight_stage());
        assert_eq!(pipeline.pending_count(), 2);
        assert!(pipeline.advance().unwrap());
        assert!(pipeline.has_inflight_stage());
        pipeline.release(first).unwrap();

        let second = pipeline.take_next().unwrap().unwrap();
        assert!(!pipeline.has_inflight_stage());
        assert!(pipeline.advance().unwrap());
        pipeline.release(second).unwrap();
        let third = pipeline.take_next().unwrap().unwrap();
        assert!(!pipeline.advance().unwrap());
        pipeline.release(third).unwrap();

        assert!(!pipeline.receipt().automatic_read_ahead);
        assert_eq!(pipeline.receipt().explicit_advance_calls, 3);
        assert_eq!(pipeline.receipt().explicit_advance_starts, 2);
        assert_eq!(pipeline.receipt().stages_completed, 3);
        assert_eq!(pipeline.receipt().stages_released, 3);
    }

    #[test]
    fn unconsumed_plan_can_be_discarded_and_replaced_without_losing_buffers() {
        let mut pipeline = pipeline();
        pipeline
            .admit_token(vec![island(1, 5, 0, &[1, 2]), island(2, 5, 1, &[3, 4])])
            .unwrap();
        assert!(pipeline.prime().unwrap());

        let discarded = pipeline.discard_active_plan().unwrap();
        assert_eq!(discarded.discard_calls, 1);
        assert_eq!(discarded.discarded_pending_islands, 1);
        assert_eq!(discarded.discarded_inflight_stages, 1);
        assert_eq!(discarded.stages_completed, 1);
        assert_eq!(discarded.stages_released, 1);
        assert_eq!(pipeline.pending_count(), 0);
        assert!(!pipeline.has_inflight_stage());
        assert_eq!(discarded.live_stages, 0);
        assert!(discarded.recycled_buffer_bytes > 0);

        pipeline
            .admit_token(vec![island(3, 6, 0, &[5, 6])])
            .unwrap();
        let next = pipeline.take_next().unwrap().unwrap();
        assert_eq!(next.token_ordinal, 6);
        pipeline.release(next).unwrap();
    }

    #[test]
    fn discard_fails_closed_while_a_consumer_owns_a_stage() {
        let mut pipeline = pipeline();
        pipeline
            .admit_token(vec![island(1, 5, 0, &[1, 2])])
            .unwrap();
        let stage = pipeline.take_next().unwrap().unwrap();
        assert!(matches!(
            pipeline.discard_active_plan(),
            Err(CudaExactSourcePipelineError::DiscardWhileStagesOutstanding { actual: 1 })
        ));
        pipeline.release(stage).unwrap();
    }

    #[test]
    fn duplicate_or_reversed_group_order_fails_closed() {
        for groups in [[0, 0], [1, 0]] {
            let mut pipeline = pipeline();
            let error = pipeline
                .admit_token(vec![
                    island_group(1, 5, 0, groups[0], &[1]),
                    island_group(2, 5, 0, groups[1], &[2]),
                ])
                .unwrap_err();
            assert!(matches!(
                error,
                CudaExactSourcePipelineError::UnorderedGroup { block: 0, .. }
            ));
        }
    }

    #[test]
    fn failed_token_replacement_preserves_prior_plan() {
        let mut pipeline = pipeline();
        pipeline.admit_token(vec![island(1, 5, 0, &[1])]).unwrap();
        let error = pipeline
            .admit_token(vec![island(2, 6, 2, &[2]), island(3, 6, 1, &[3])])
            .unwrap_err();
        assert!(matches!(
            error,
            CudaExactSourcePipelineError::UnorderedFirstBlock { .. }
        ));
        assert_eq!(pipeline.pending_count(), 1);
        assert_eq!(pipeline.receipt().token_ordinal, Some(5));
    }

    #[test]
    fn bounded_live_stage_count_applies_backpressure() {
        let mut pipeline = CudaExactSourcePipeline::new(CudaExactSourcePipelineLimits {
            maximum_islands: 4,
            maximum_demands: 16,
            maximum_stage_bytes: 64,
            maximum_live_stages: 1,
            source_readers: 1,
            byte_balanced_readers: false,
            automatic_read_ahead: true,
        })
        .unwrap();
        pipeline
            .admit_token(vec![island(1, 5, 0, &[1]), island(2, 5, 1, &[2])])
            .unwrap();
        let first = pipeline.take_next().unwrap().unwrap();
        assert!(!pipeline.has_inflight_stage());
        assert_eq!(pipeline.pending_count(), 1);
        pipeline.release(first).unwrap();
        assert!(pipeline.has_inflight_stage());
    }

    #[test]
    fn idle_staging_is_bounded_and_can_be_released_under_pressure() {
        let mut pipeline = CudaExactSourcePipeline::new(CudaExactSourcePipelineLimits {
            maximum_islands: 4,
            maximum_demands: 16,
            maximum_stage_bytes: 8,
            maximum_live_stages: 2,
            source_readers: 2,
            byte_balanced_readers: false,
            automatic_read_ahead: true,
        })
        .unwrap();
        pipeline
            .admit_token(vec![island(1, 5, 0, &[1, 2]), island(2, 5, 1, &[3, 4])])
            .unwrap();
        let first = pipeline.take_next().unwrap().unwrap();
        pipeline.release(first).unwrap();
        let second = pipeline.take_next().unwrap().unwrap();
        pipeline.release(second).unwrap();
        assert!(pipeline.receipt().recycled_buffer_bytes <= 16);
        let released = pipeline.release_recycled_buffers();
        assert!(released > 0);
        assert_eq!(pipeline.receipt().recycled_buffer_bytes, 0);
    }

    #[test]
    fn full_live_window_recycles_without_allocating_on_the_next_request() {
        let mut pipeline = CudaExactSourcePipeline::new(CudaExactSourcePipelineLimits {
            maximum_islands: 4,
            maximum_demands: 16,
            maximum_stage_bytes: 8,
            maximum_live_stages: 2,
            source_readers: 2,
            byte_balanced_readers: false,
            automatic_read_ahead: true,
        })
        .unwrap();
        pipeline
            .admit_token(vec![island(1, 5, 0, &[1, 2]), island(2, 5, 1, &[3, 4])])
            .unwrap();
        let first = pipeline.take_next().unwrap().unwrap();
        pipeline.release(first).unwrap();
        let second = pipeline.take_next().unwrap().unwrap();
        pipeline.release(second).unwrap();
        assert_eq!(pipeline.receipt().buffer_allocations, 4);
        assert_eq!(pipeline.receipt().recycled_buffer_bytes, 16);

        pipeline
            .admit_token(vec![island(3, 6, 0, &[5, 6]), island(4, 6, 1, &[7, 8])])
            .unwrap();
        let first = pipeline.take_next().unwrap().unwrap();
        pipeline.release(first).unwrap();
        let second = pipeline.take_next().unwrap().unwrap();
        pipeline.release(second).unwrap();
        assert_eq!(pipeline.receipt().buffer_allocations, 0);
        assert_eq!(pipeline.receipt().buffer_reuses, 4);
        assert_eq!(pipeline.receipt().buffer_trims, 0);
        assert_eq!(pipeline.receipt().recycled_buffer_bytes, 16);
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires a physical CUDA runtime"]
    fn cuda_pinned_stages_are_exact_and_recycled() {
        let mut pipeline =
            CudaExactSourcePipeline::new_cuda_pinned(CudaExactSourcePipelineLimits {
                maximum_islands: 3,
                maximum_demands: 9,
                maximum_stage_bytes: 64,
                maximum_live_stages: 2,
                source_readers: 2,
                byte_balanced_readers: false,
                automatic_read_ahead: true,
            })
            .unwrap();
        pipeline
            .admit_token(vec![
                island(1, 5, 0, &[1, 2]),
                island(2, 5, 1, &[3, 4]),
                island(3, 5, 2, &[5, 6]),
            ])
            .unwrap();
        let first = pipeline.take_next().unwrap().unwrap();
        assert!(first
            .payloads
            .iter()
            .all(CudaExactSourcePayload::is_cuda_pinned));
        assert_eq!(first.payloads[0].as_slice(), [1, 1, 3, 4]);
        pipeline.release(first).unwrap();
        let second = pipeline.take_next().unwrap().unwrap();
        assert!(second
            .payloads
            .iter()
            .all(CudaExactSourcePayload::is_cuda_pinned));
        pipeline.release(second).unwrap();
        let third = pipeline.take_next().unwrap().unwrap();
        assert!(third
            .payloads
            .iter()
            .all(CudaExactSourcePayload::is_cuda_pinned));
        pipeline.release(third).unwrap();
        assert_eq!(pipeline.receipt().cuda_pinned_stage_reads, 3);
        assert_eq!(pipeline.receipt().heap_buffer_allocations, 0);
        assert!(pipeline.receipt().cuda_pinned_buffer_allocations > 0);
        assert!(pipeline.receipt().buffer_reuses > 0);
    }
}
