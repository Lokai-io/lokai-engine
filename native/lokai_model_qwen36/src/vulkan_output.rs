//! Qwen-shaped Vulkan output-head execution planning.
//!
//! This module turns the session-level residency decision into exact row-aligned
//! source segments and device working-set accounting. It does not allocate a
//! backend buffer or silently relax output math.

use crate::VulkanOutputHeadMode;
use lokai_backend_vulkan::execution::{
    validate_output_session, VulkanOutputMath, VulkanOutputResidency, VulkanOutputSegment,
    VulkanOutputSession,
};
use serde_json::{json, Value};
use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VulkanOutputActivationMode {
    ExactF32,
    Q8WardenQualified,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QwenVulkanOutputRequest {
    pub hidden_size: u32,
    pub vocabulary_size: u32,
    pub quant_block_width: u32,
    pub quant_block_bytes: u32,
    pub maximum_segment_bytes: u64,
    pub maximum_dispatch_rows: u32,
    /// Candidates synchronously returned to Warden for token selection.
    pub selection_topk_width: u32,
    /// Rich audit/training trace width, queued outside the token critical path.
    pub topk_width: u32,
    pub topk_rows_per_group: u32,
    pub asynchronous_trace: bool,
    pub activation_mode: VulkanOutputActivationMode,
    pub warden_approved_approximate_math: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QwenVulkanOutputSegment {
    pub first_row: u32,
    pub row_count: u32,
    pub source_offset_bytes: u64,
    pub source_bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QwenVulkanOutputPlan {
    pub mode: VulkanOutputHeadMode,
    pub activation_mode: VulkanOutputActivationMode,
    pub hidden_size: u32,
    pub vocabulary_size: u32,
    pub row_bytes: u64,
    pub packed_output_head_bytes: u64,
    pub resident_packed_bytes: u64,
    pub working_bytes: u64,
    pub required_device_bytes: u64,
    pub selection_topk_width: u32,
    pub topk_width: u32,
    pub asynchronous_trace: bool,
    pub segments: Vec<QwenVulkanOutputSegment>,
    pub device_normalization: bool,
    pub device_projection: bool,
    pub device_topk: bool,
    pub exact_math: bool,
}

impl QwenVulkanOutputPlan {
    pub fn execution_session(&self) -> Result<VulkanOutputSession, QwenVulkanOutputError> {
        let session = VulkanOutputSession {
            residency: match self.mode {
                VulkanOutputHeadMode::PersistentSegmented => {
                    VulkanOutputResidency::PersistentSegmented
                }
                VulkanOutputHeadMode::StreamedSegment => VulkanOutputResidency::StreamedSegment,
            },
            math: match self.activation_mode {
                VulkanOutputActivationMode::ExactF32 => VulkanOutputMath::ExactF32,
                VulkanOutputActivationMode::Q8WardenQualified => {
                    VulkanOutputMath::WardenQualifiedApproximate
                }
            },
            hidden_size: self.hidden_size,
            vocabulary_size: self.vocabulary_size,
            row_bytes: self.row_bytes,
            packed_output_head_bytes: self.packed_output_head_bytes,
            resident_packed_bytes: self.resident_packed_bytes,
            working_bytes: self.working_bytes,
            required_device_bytes: self.required_device_bytes,
            selection_topk_width: self.selection_topk_width,
            trace_topk_width: self.topk_width,
            asynchronous_trace: self.asynchronous_trace,
            warden_approved_approximate_math: matches!(
                self.activation_mode,
                VulkanOutputActivationMode::Q8WardenQualified
            ),
            segments: self
                .segments
                .iter()
                .map(|segment| VulkanOutputSegment {
                    first_row: segment.first_row,
                    row_count: segment.row_count,
                    source_offset_bytes: segment.source_offset_bytes,
                    source_bytes: segment.source_bytes,
                })
                .collect(),
        };
        validate_output_session(&session)
            .map_err(|_| QwenVulkanOutputError::InvalidExecutionSession)?;
        Ok(session)
    }

    pub fn receipt_json(&self) -> Value {
        json!({
            "schema_version":"lokai.qwen36_vulkan_output_plan.v1",
            "mode":match self.mode {
                VulkanOutputHeadMode::PersistentSegmented=>"persistent_segmented",
                VulkanOutputHeadMode::StreamedSegment=>"streamed_segment",
            },
            "activation_mode":match self.activation_mode {
                VulkanOutputActivationMode::ExactF32=>"exact_f32",
                VulkanOutputActivationMode::Q8WardenQualified=>"q8_warden_qualified",
            },
            "hidden_size":self.hidden_size,
            "vocabulary_size":self.vocabulary_size,
            "row_bytes":self.row_bytes,
            "packed_output_head_bytes":self.packed_output_head_bytes,
            "resident_packed_bytes":self.resident_packed_bytes,
            "working_bytes":self.working_bytes,
            "required_device_bytes":self.required_device_bytes,
            "selection_topk_width":self.selection_topk_width,
            "topk_width":self.topk_width,
            "asynchronous_trace":self.asynchronous_trace,
            "segments":self.segments.iter().map(|segment| json!({
                "first_row":segment.first_row,
                "row_count":segment.row_count,
                "source_offset_bytes":segment.source_offset_bytes,
                "source_bytes":segment.source_bytes,
            })).collect::<Vec<_>>(),
            "device_normalization":self.device_normalization,
            "device_projection":self.device_projection,
            "device_topk":self.device_topk,
            "exact_math":self.exact_math,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum QwenVulkanOutputError {
    EmptyField(&'static str),
    HiddenWidthNotQuantAligned,
    SegmentCannotHoldOneRow,
    ApproximateMathNotApproved,
    InvalidTopKWidths,
    RichTraceWouldBlockToken,
    InvalidExecutionSession,
    NumericOverflow(&'static str),
}

impl fmt::Display for QwenVulkanOutputError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for QwenVulkanOutputError {}

pub fn plan_qwen_vulkan_output(
    mode: VulkanOutputHeadMode,
    request: &QwenVulkanOutputRequest,
) -> Result<QwenVulkanOutputPlan, QwenVulkanOutputError> {
    for (name, value) in [
        ("hidden_size", u64::from(request.hidden_size)),
        ("vocabulary_size", u64::from(request.vocabulary_size)),
        ("quant_block_width", u64::from(request.quant_block_width)),
        ("quant_block_bytes", u64::from(request.quant_block_bytes)),
        ("maximum_segment_bytes", request.maximum_segment_bytes),
        (
            "maximum_dispatch_rows",
            u64::from(request.maximum_dispatch_rows),
        ),
        (
            "selection_topk_width",
            u64::from(request.selection_topk_width),
        ),
        ("topk_width", u64::from(request.topk_width)),
        (
            "topk_rows_per_group",
            u64::from(request.topk_rows_per_group),
        ),
    ] {
        if value == 0 {
            return Err(QwenVulkanOutputError::EmptyField(name));
        }
    }
    if request.hidden_size % request.quant_block_width != 0 {
        return Err(QwenVulkanOutputError::HiddenWidthNotQuantAligned);
    }
    if request.activation_mode == VulkanOutputActivationMode::Q8WardenQualified
        && !request.warden_approved_approximate_math
    {
        return Err(QwenVulkanOutputError::ApproximateMathNotApproved);
    }
    if request.selection_topk_width > request.topk_width
        || request.topk_width > request.vocabulary_size
    {
        return Err(QwenVulkanOutputError::InvalidTopKWidths);
    }
    if request.topk_width > request.selection_topk_width && !request.asynchronous_trace {
        return Err(QwenVulkanOutputError::RichTraceWouldBlockToken);
    }

    let row_bytes = u64::from(request.hidden_size / request.quant_block_width)
        .checked_mul(u64::from(request.quant_block_bytes))
        .ok_or(QwenVulkanOutputError::NumericOverflow("row_bytes"))?;
    let segment_rows =
        (request.maximum_segment_bytes / row_bytes).min(u64::from(request.maximum_dispatch_rows));
    if segment_rows == 0 {
        return Err(QwenVulkanOutputError::SegmentCannotHoldOneRow);
    }
    let packed_output_head_bytes = row_bytes
        .checked_mul(u64::from(request.vocabulary_size))
        .ok_or(QwenVulkanOutputError::NumericOverflow(
            "packed_output_head_bytes",
        ))?;
    let mut segments = Vec::new();
    let mut first_row = 0u64;
    while first_row < u64::from(request.vocabulary_size) {
        let rows = segment_rows.min(u64::from(request.vocabulary_size) - first_row);
        let source_offset_bytes =
            first_row
                .checked_mul(row_bytes)
                .ok_or(QwenVulkanOutputError::NumericOverflow(
                    "source_offset_bytes",
                ))?;
        let source_bytes = rows
            .checked_mul(row_bytes)
            .ok_or(QwenVulkanOutputError::NumericOverflow("source_bytes"))?;
        segments.push(QwenVulkanOutputSegment {
            first_row: u32::try_from(first_row)
                .map_err(|_| QwenVulkanOutputError::NumericOverflow("first_row"))?,
            row_count: u32::try_from(rows)
                .map_err(|_| QwenVulkanOutputError::NumericOverflow("row_count"))?,
            source_offset_bytes,
            source_bytes,
        });
        first_row += rows;
    }

    let resident_packed_bytes = match mode {
        VulkanOutputHeadMode::PersistentSegmented => packed_output_head_bytes,
        VulkanOutputHeadMode::StreamedSegment => segments
            .iter()
            .map(|segment| segment.source_bytes)
            .max()
            .unwrap_or(0),
    };
    let hidden_f32_bytes = u64::from(request.hidden_size) * 4;
    let logits_f32_bytes = u64::from(request.vocabulary_size) * 4;
    let q8_bytes = match request.activation_mode {
        VulkanOutputActivationMode::ExactF32 => 0,
        VulkanOutputActivationMode::Q8WardenQualified => {
            u64::from(request.hidden_size.div_ceil(4))
                + u64::from(request.hidden_size.div_ceil(32)) * 4
        }
    };
    let topk_groups = request
        .vocabulary_size
        .div_ceil(request.topk_rows_per_group);
    let topk_candidate_bytes = u64::from(topk_groups)
        .checked_mul(u64::from(request.topk_width))
        .and_then(|value| value.checked_mul(8))
        .ok_or(QwenVulkanOutputError::NumericOverflow(
            "topk_candidate_bytes",
        ))?;
    let topk_final_bytes = u64::from(request.topk_width) * 8;
    let working_bytes = [
        hidden_f32_bytes,
        logits_f32_bytes,
        q8_bytes,
        topk_candidate_bytes,
        topk_final_bytes,
    ]
    .into_iter()
    .try_fold(0u64, |total, value| total.checked_add(value))
    .ok_or(QwenVulkanOutputError::NumericOverflow("working_bytes"))?;
    let required_device_bytes = resident_packed_bytes.checked_add(working_bytes).ok_or(
        QwenVulkanOutputError::NumericOverflow("required_device_bytes"),
    )?;

    Ok(QwenVulkanOutputPlan {
        mode,
        activation_mode: request.activation_mode,
        hidden_size: request.hidden_size,
        vocabulary_size: request.vocabulary_size,
        row_bytes,
        packed_output_head_bytes,
        resident_packed_bytes,
        working_bytes,
        required_device_bytes,
        selection_topk_width: request.selection_topk_width,
        topk_width: request.topk_width,
        asynchronous_trace: request.asynchronous_trace,
        segments,
        device_normalization: true,
        device_projection: true,
        device_topk: true,
        exact_math: request.activation_mode == VulkanOutputActivationMode::ExactF32,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request() -> QwenVulkanOutputRequest {
        QwenVulkanOutputRequest {
            hidden_size: 5_120,
            vocabulary_size: 248_320,
            quant_block_width: 128,
            quant_block_bytes: 18,
            maximum_segment_bytes: 32 << 20,
            maximum_dispatch_rows: 65_535,
            selection_topk_width: 16,
            topk_width: 256,
            topk_rows_per_group: 256,
            asynchronous_trace: true,
            activation_mode: VulkanOutputActivationMode::ExactF32,
            warden_approved_approximate_math: false,
        }
    }

    #[test]
    fn physical_q1_head_is_six_exact_row_aligned_segments() {
        let plan =
            plan_qwen_vulkan_output(VulkanOutputHeadMode::PersistentSegmented, &request()).unwrap();
        assert_eq!(plan.row_bytes, 720);
        assert_eq!(plan.packed_output_head_bytes, 178_790_400);
        assert_eq!(plan.resident_packed_bytes, 178_790_400);
        assert_eq!(plan.segments.len(), 6);
        assert_eq!(plan.segments[0].row_count, 46_603);
        assert_eq!(plan.segments.last().unwrap().row_count, 15_305);
        assert_eq!(
            plan.segments
                .iter()
                .map(|segment| segment.source_bytes)
                .sum::<u64>(),
            plan.packed_output_head_bytes
        );
        assert!(plan.exact_math);
        assert!(plan.device_topk);
        assert_eq!(plan.selection_topk_width, 16);
        assert_eq!(plan.topk_width, 256);
        assert!(plan.asynchronous_trace);
    }

    #[test]
    fn rotating_mode_reserves_only_the_largest_segment() {
        let plan =
            plan_qwen_vulkan_output(VulkanOutputHeadMode::StreamedSegment, &request()).unwrap();
        assert_eq!(plan.segments.len(), 6);
        assert_eq!(plan.resident_packed_bytes, 46_603 * 720);
        assert!(plan.resident_packed_bytes < plan.packed_output_head_bytes);
    }

    #[test]
    fn approximate_output_requires_explicit_warden_qualification() {
        let mut request = request();
        request.activation_mode = VulkanOutputActivationMode::Q8WardenQualified;
        assert_eq!(
            plan_qwen_vulkan_output(VulkanOutputHeadMode::PersistentSegmented, &request),
            Err(QwenVulkanOutputError::ApproximateMathNotApproved)
        );
        request.warden_approved_approximate_math = true;
        let plan =
            plan_qwen_vulkan_output(VulkanOutputHeadMode::PersistentSegmented, &request).unwrap();
        assert!(!plan.exact_math);
        assert!(plan.working_bytes > 0);
    }

    #[test]
    fn rich_trace_must_not_block_warden_selection() {
        let mut request = request();
        request.asynchronous_trace = false;
        assert_eq!(
            plan_qwen_vulkan_output(VulkanOutputHeadMode::PersistentSegmented, &request),
            Err(QwenVulkanOutputError::RichTraceWouldBlockToken)
        );
    }
}
