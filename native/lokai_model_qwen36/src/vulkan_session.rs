//! Qwen-shaped Vulkan session admission.
//!
//! This planner converts backend capacity into an explicit session strategy.
//! It does not allocate memory or silently weaken the model. Every selected
//! strategy preserves exact model math and changes only lifetime/segmentation.

use lokai_backend_vulkan::capacity::VulkanCapacityAdmission;
use serde_json::{json, Value};
use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VulkanRecurrentStateMode {
    Persistent,
    HostBackedWindow,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VulkanOutputHeadMode {
    PersistentSegmented,
    StreamedSegment,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QwenVulkanSessionDemand {
    /// Persistent Vulkan buffers already required by the proven body island.
    pub body_owner_device_bytes: u64,
    /// Largest individual allocation inside the body owner.
    pub largest_body_allocation_bytes: u64,
    /// Exact recurrent state for every linear-attention layer.
    pub recurrent_state_total_bytes: u64,
    /// Largest independently allocated recurrent-state unit.
    pub recurrent_state_unit_bytes: u64,
    /// Device window used when the complete state is host-backed.
    pub recurrent_state_window_bytes: u64,
    /// Exact K/V cache retained by every full-attention layer.
    pub full_attention_cache_total_bytes: u64,
    /// Largest independently allocated full-attention cache unit.
    pub full_attention_cache_unit_bytes: u64,
    /// Device window used with host-backed full-attention cache.
    pub full_attention_cache_window_bytes: u64,
    /// Complete packed output head.
    pub packed_output_head_bytes: u64,
    /// Independently addressable output-head segment.
    pub output_head_segment_bytes: u64,
    /// Host-owned Warden/trace ring; logging remains outside the hot path.
    pub trace_host_bytes: u64,
    pub desired_source_readers: u16,
    /// Reader count already included by `body_owner_device_bytes`.
    pub baseline_source_reader_count: u16,
    /// Maximum reader count with physical parity and wall proof.
    pub proven_source_reader_count: u16,
    /// Exact additional body-owner allocation for each reader above baseline.
    pub additional_device_bytes_per_source_reader: u64,
    /// Phase-A policy knob. This can change residency, never model math.
    pub prefer_source_throughput: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QwenVulkanSessionPlan {
    pub recurrent_state_mode: VulkanRecurrentStateMode,
    pub output_head_mode: VulkanOutputHeadMode,
    pub source_reader_count: u16,
    pub required_host_bytes: u64,
    pub required_device_bytes: u64,
    pub maximum_single_allocation_bytes: u64,
    pub admitted_host_budget_bytes: u64,
    pub admitted_device_budget_bytes: u64,
    pub exact_math: bool,
}

impl QwenVulkanSessionPlan {
    pub fn receipt_json(&self) -> Value {
        json!({
            "schema_version": "lokai.qwen36_vulkan_session_plan.v1",
            "recurrent_state_mode": match self.recurrent_state_mode {
                VulkanRecurrentStateMode::Persistent => "persistent",
                VulkanRecurrentStateMode::HostBackedWindow => "host_backed_window",
            },
            "output_head_mode": match self.output_head_mode {
                VulkanOutputHeadMode::PersistentSegmented => "persistent_segmented",
                VulkanOutputHeadMode::StreamedSegment => "streamed_segment",
            },
            "source_reader_count": self.source_reader_count,
            "required_host_bytes": self.required_host_bytes,
            "required_device_bytes": self.required_device_bytes,
            "maximum_single_allocation_bytes": self.maximum_single_allocation_bytes,
            "admitted_host_budget_bytes": self.admitted_host_budget_bytes,
            "admitted_device_budget_bytes": self.admitted_device_budget_bytes,
            "exact_math": self.exact_math,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum QwenVulkanSessionError {
    EmptyDemand(&'static str),
    InvalidRecurrentStateWindow,
    InvalidOutputHeadSegment,
    InvalidSourceReaderDemand,
    NumericOverflow(&'static str),
    NoExactSessionPlanFits {
        host_budget_bytes: u64,
        device_budget_bytes: u64,
    },
}

impl fmt::Display for QwenVulkanSessionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for QwenVulkanSessionError {}

pub fn plan_qwen_vulkan_session(
    capacity: &VulkanCapacityAdmission,
    demand: &QwenVulkanSessionDemand,
) -> Result<QwenVulkanSessionPlan, QwenVulkanSessionError> {
    validate_demand(demand)?;
    let baseline_source_readers = demand
        .baseline_source_reader_count
        .min(demand.desired_source_readers)
        .min(demand.proven_source_reader_count)
        .min(capacity.host_logical_threads);
    let expanded_source_readers = demand
        .desired_source_readers
        .min(demand.proven_source_reader_count)
        .min(capacity.host_logical_threads);

    let mut candidates = Vec::new();
    if demand.prefer_source_throughput && expanded_source_readers > baseline_source_readers {
        candidates.push(candidate(
            capacity,
            demand,
            VulkanRecurrentStateMode::Persistent,
            VulkanOutputHeadMode::StreamedSegment,
            expanded_source_readers,
        )?);
    }
    candidates.extend([
        candidate(
            capacity,
            demand,
            VulkanRecurrentStateMode::Persistent,
            VulkanOutputHeadMode::PersistentSegmented,
            baseline_source_readers,
        )?,
        candidate(
            capacity,
            demand,
            VulkanRecurrentStateMode::Persistent,
            VulkanOutputHeadMode::StreamedSegment,
            baseline_source_readers,
        )?,
        candidate(
            capacity,
            demand,
            VulkanRecurrentStateMode::HostBackedWindow,
            VulkanOutputHeadMode::StreamedSegment,
            baseline_source_readers,
        )?,
    ]);

    candidates
        .into_iter()
        .find(|plan| {
            plan.maximum_single_allocation_bytes <= capacity.maximum_single_allocation_bytes
                && capacity.fits(plan.required_host_bytes, plan.required_device_bytes)
        })
        .ok_or(QwenVulkanSessionError::NoExactSessionPlanFits {
            host_budget_bytes: capacity.host_budget_bytes,
            device_budget_bytes: capacity.device_budget_bytes,
        })
}

fn candidate(
    capacity: &VulkanCapacityAdmission,
    demand: &QwenVulkanSessionDemand,
    recurrent_state_mode: VulkanRecurrentStateMode,
    output_head_mode: VulkanOutputHeadMode,
    source_reader_count: u16,
) -> Result<QwenVulkanSessionPlan, QwenVulkanSessionError> {
    let state_device = match recurrent_state_mode {
        VulkanRecurrentStateMode::Persistent => checked_sum(
            [
                demand.recurrent_state_total_bytes,
                demand.full_attention_cache_total_bytes,
            ],
            "persistent_state_device_bytes",
        )?,
        VulkanRecurrentStateMode::HostBackedWindow => checked_sum(
            [
                demand.recurrent_state_window_bytes,
                demand.full_attention_cache_window_bytes,
            ],
            "windowed_state_device_bytes",
        )?,
    };
    let output_device = match output_head_mode {
        VulkanOutputHeadMode::PersistentSegmented => demand.packed_output_head_bytes,
        VulkanOutputHeadMode::StreamedSegment => demand.output_head_segment_bytes,
    };
    // The body owner already reserves the baseline windows. Running fewer
    // readers does not reclaim that memory; only proven expansion adds bytes.
    let additional_source_readers =
        source_reader_count.saturating_sub(demand.baseline_source_reader_count);
    let expanded_body_device_bytes = demand
        .additional_device_bytes_per_source_reader
        .checked_mul(u64::from(additional_source_readers))
        .and_then(|additional| demand.body_owner_device_bytes.checked_add(additional))
        .ok_or(QwenVulkanSessionError::NumericOverflow(
            "expanded_body_device_bytes",
        ))?;
    let required_device_bytes = checked_sum(
        [expanded_body_device_bytes, state_device, output_device],
        "required_device_bytes",
    )?;
    let host_state = match recurrent_state_mode {
        VulkanRecurrentStateMode::Persistent => 0,
        VulkanRecurrentStateMode::HostBackedWindow => checked_sum(
            [
                demand.recurrent_state_total_bytes,
                demand.full_attention_cache_total_bytes,
            ],
            "host_backed_state_bytes",
        )?,
    };
    let required_host_bytes =
        checked_sum([demand.trace_host_bytes, host_state], "required_host_bytes")?;
    let maximum_single_allocation_bytes = [
        demand.largest_body_allocation_bytes,
        demand.recurrent_state_unit_bytes,
        demand.full_attention_cache_unit_bytes,
        demand.output_head_segment_bytes,
    ]
    .into_iter()
    .max()
    .unwrap_or(0);

    Ok(QwenVulkanSessionPlan {
        recurrent_state_mode,
        output_head_mode,
        source_reader_count,
        required_host_bytes,
        required_device_bytes,
        maximum_single_allocation_bytes,
        admitted_host_budget_bytes: capacity.host_budget_bytes,
        admitted_device_budget_bytes: capacity.device_budget_bytes,
        exact_math: true,
    })
}

fn checked_sum(
    values: impl IntoIterator<Item = u64>,
    field: &'static str,
) -> Result<u64, QwenVulkanSessionError> {
    values.into_iter().try_fold(0u64, |total, value| {
        total
            .checked_add(value)
            .ok_or(QwenVulkanSessionError::NumericOverflow(field))
    })
}

fn validate_demand(demand: &QwenVulkanSessionDemand) -> Result<(), QwenVulkanSessionError> {
    for (name, value) in [
        ("body_owner_device_bytes", demand.body_owner_device_bytes),
        (
            "largest_body_allocation_bytes",
            demand.largest_body_allocation_bytes,
        ),
        (
            "recurrent_state_total_bytes",
            demand.recurrent_state_total_bytes,
        ),
        (
            "recurrent_state_unit_bytes",
            demand.recurrent_state_unit_bytes,
        ),
        (
            "full_attention_cache_total_bytes",
            demand.full_attention_cache_total_bytes,
        ),
        (
            "full_attention_cache_unit_bytes",
            demand.full_attention_cache_unit_bytes,
        ),
        ("packed_output_head_bytes", demand.packed_output_head_bytes),
        (
            "output_head_segment_bytes",
            demand.output_head_segment_bytes,
        ),
    ] {
        if value == 0 {
            return Err(QwenVulkanSessionError::EmptyDemand(name));
        }
    }
    if demand.recurrent_state_window_bytes == 0
        || demand.recurrent_state_window_bytes > demand.recurrent_state_total_bytes
    {
        return Err(QwenVulkanSessionError::InvalidRecurrentStateWindow);
    }
    if demand.full_attention_cache_window_bytes == 0
        || demand.full_attention_cache_window_bytes > demand.full_attention_cache_total_bytes
    {
        return Err(QwenVulkanSessionError::InvalidRecurrentStateWindow);
    }
    if demand.output_head_segment_bytes > demand.packed_output_head_bytes {
        return Err(QwenVulkanSessionError::InvalidOutputHeadSegment);
    }
    if demand.desired_source_readers == 0
        || demand.baseline_source_reader_count == 0
        || demand.proven_source_reader_count < demand.baseline_source_reader_count
    {
        return Err(QwenVulkanSessionError::InvalidSourceReaderDemand);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use lokai_backend_vulkan::capacity::{
        admit_vulkan_capacity, VulkanCapacityPolicy, VulkanCapacityProfile,
        VulkanMemoryArchitecture,
    };

    const MIB: u64 = 1024 * 1024;

    fn capacity_for(
        available_mib: u64,
        ceiling_mib: Option<u64>,
        memory_architecture: VulkanMemoryArchitecture,
    ) -> VulkanCapacityAdmission {
        admit_vulkan_capacity(
            &VulkanCapacityProfile {
                host_total_bytes: 7787844 * 1024,
                host_available_bytes: available_mib * MIB,
                device_heap_bytes: 7 * 1024 * MIB,
                maximum_single_allocation_bytes: 128 * MIB,
                host_logical_threads: 8,
                memory_architecture,
            },
            &VulkanCapacityPolicy {
                host_headroom_bytes: 768 * MIB,
                device_reserve_bytes: 256 * MIB,
                operator_device_ceiling_bytes: ceiling_mib.map(|value| value * MIB),
            },
        )
        .unwrap()
    }

    fn capacity(available_mib: u64, ceiling_mib: Option<u64>) -> VulkanCapacityAdmission {
        capacity_for(
            available_mib,
            ceiling_mib,
            VulkanMemoryArchitecture::Unified,
        )
    }

    fn pixel_qwen_demand() -> QwenVulkanSessionDemand {
        let recurrent_state_unit_bytes = (930_912u64 - 113_760) * 4;
        QwenVulkanSessionDemand {
            body_owner_device_bytes: 238_788_416,
            largest_body_allocation_bytes: 96 * MIB,
            recurrent_state_total_bytes: recurrent_state_unit_bytes * 48,
            recurrent_state_unit_bytes,
            recurrent_state_window_bytes: recurrent_state_unit_bytes * 2,
            full_attention_cache_total_bytes: 16 * 64 * 1024 * 2 * 4,
            full_attention_cache_unit_bytes: 64 * 1024 * 2 * 4,
            full_attention_cache_window_bytes: 2 * 64 * 1024 * 2 * 4,
            packed_output_head_bytes: 170 * MIB,
            output_head_segment_bytes: 32 * MIB,
            trace_host_bytes: 32 * MIB,
            desired_source_readers: 8,
            baseline_source_reader_count: 2,
            proven_source_reader_count: 2,
            additional_device_bytes_per_source_reader: 117_519_680,
            prefer_source_throughput: false,
        }
    }

    #[test]
    fn pixel_shape_admits_persistent_state_and_output_when_headroom_exists() {
        let plan = plan_qwen_vulkan_session(&capacity(2200, None), &pixel_qwen_demand()).unwrap();
        assert_eq!(
            plan.recurrent_state_mode,
            VulkanRecurrentStateMode::Persistent
        );
        assert_eq!(
            plan.output_head_mode,
            VulkanOutputHeadMode::PersistentSegmented
        );
        assert_eq!(plan.source_reader_count, 2);
        assert!(plan.exact_math);
    }

    #[test]
    fn phase_a_ceiling_selects_segmented_output_without_weakening_math() {
        let plan =
            plan_qwen_vulkan_session(&capacity(2200, Some(450)), &pixel_qwen_demand()).unwrap();
        assert_eq!(
            plan.recurrent_state_mode,
            VulkanRecurrentStateMode::Persistent
        );
        assert_eq!(plan.output_head_mode, VulkanOutputHeadMode::StreamedSegment);
        assert!(plan.exact_math);
    }

    #[test]
    fn discrete_capacity_can_select_host_backed_state_window() {
        let capacity = capacity_for(2200, Some(300), VulkanMemoryArchitecture::Discrete);
        let plan = plan_qwen_vulkan_session(&capacity, &pixel_qwen_demand()).unwrap();
        assert_eq!(
            plan.recurrent_state_mode,
            VulkanRecurrentStateMode::HostBackedWindow
        );
        assert_eq!(plan.output_head_mode, VulkanOutputHeadMode::StreamedSegment);
    }

    #[test]
    fn unified_memory_does_not_pretend_host_backing_creates_capacity() {
        let error =
            plan_qwen_vulkan_session(&capacity(2200, Some(300)), &pixel_qwen_demand()).unwrap_err();
        assert!(matches!(
            error,
            QwenVulkanSessionError::NoExactSessionPlanFits { .. }
        ));
    }

    #[test]
    fn unproven_parallel_source_path_stays_at_baseline() {
        let mut demand = pixel_qwen_demand();
        demand.baseline_source_reader_count = 1;
        demand.proven_source_reader_count = 1;
        let plan = plan_qwen_vulkan_session(&capacity(2200, None), &demand).unwrap();
        assert_eq!(plan.source_reader_count, 1);
    }

    #[test]
    fn throughput_priority_reinvests_output_residency_in_proven_source_readers() {
        let mut demand = pixel_qwen_demand();
        demand.proven_source_reader_count = 4;
        demand.prefer_source_throughput = true;
        let plan = plan_qwen_vulkan_session(&capacity(2200, Some(768)), &demand).unwrap();
        assert_eq!(plan.source_reader_count, 4);
        assert_eq!(plan.output_head_mode, VulkanOutputHeadMode::StreamedSegment);
        assert_eq!(plan.required_device_bytes, 672_664_000);
        assert!(plan.exact_math);
    }

    #[test]
    fn impossible_operator_ceiling_fails_closed() {
        let error =
            plan_qwen_vulkan_session(&capacity(2200, Some(200)), &pixel_qwen_demand()).unwrap_err();
        assert!(matches!(
            error,
            QwenVulkanSessionError::NoExactSessionPlanFits { .. }
        ));
    }

    #[test]
    fn single_thread_host_keeps_baseline_allocation_and_runs_one_reader() {
        let mut profile_capacity = capacity(2200, None);
        profile_capacity.host_logical_threads = 1;
        let plan = plan_qwen_vulkan_session(&profile_capacity, &pixel_qwen_demand()).unwrap();
        assert_eq!(plan.source_reader_count, 1);
        assert_eq!(plan.required_device_bytes, 582_328_128);
    }
}
