//! Model-independent post-activation range evidence.
//!
//! Model adapters decide where an activation lives and when to sample it. This
//! module only validates bounded capture, summarizes host-visible values, and
//! emits a deterministic binary trace through the shared execution-trace sink.

use lokai_runtime_abi::LOKAI_EXECUTION_TRACE_KIND_ACTIVATION_RANGE;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::fmt;

pub const ACTIVATION_RANGE_TRACE_SCHEMA_V1: &str = "lokai.activation_range_trace.v1";
pub const ACTIVATION_RANGE_TRACE_MAGIC: &[u8; 8] = b"LKACTR1\0";
pub const ACTIVATION_RANGE_TRACE_RECORD_BYTES: u32 = 88;
const ACTIVATION_RANGE_TRACE_VERSION: u32 = 1;
const ACTIVATION_RANGE_TRACE_HEADER_BYTES: usize = 24;
const MAX_RANGE_WIDTH: u32 = 1 << 20;
const MAX_CAPTURE_BLOCKS: u32 = 1 << 16;
const MAX_CAPTURE_TOKENS_PER_BLOCK: u64 = 1 << 32;
const MAX_CAPTURE_RECORDS: u32 = 1 << 20;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActivationCaptureConfig {
    pub enabled: bool,
    pub range_width: u32,
    pub max_blocks: u32,
    pub max_tokens_per_block: u64,
    pub max_records: u32,
    pub block_selection: Option<Vec<u32>>,
}

impl Default for ActivationCaptureConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            range_width: 512,
            max_blocks: 1,
            max_tokens_per_block: 1,
            max_records: 64,
            block_selection: None,
        }
    }
}

impl ActivationCaptureConfig {
    pub fn validate(&self) -> Result<(), ActivationRangeError> {
        if !self.enabled {
            return Ok(());
        }
        if !(1..=MAX_RANGE_WIDTH).contains(&self.range_width) {
            return Err(ActivationRangeError::InvalidRangeWidth);
        }
        if !(1..=MAX_CAPTURE_BLOCKS).contains(&self.max_blocks) {
            return Err(ActivationRangeError::InvalidBlockLimit);
        }
        if !(1..=MAX_CAPTURE_TOKENS_PER_BLOCK).contains(&self.max_tokens_per_block) {
            return Err(ActivationRangeError::InvalidTokenLimit);
        }
        if !(1..=MAX_CAPTURE_RECORDS).contains(&self.max_records) {
            return Err(ActivationRangeError::InvalidRecordLimit);
        }
        if let Some(blocks) = &self.block_selection {
            let unique = blocks.iter().copied().collect::<BTreeSet<_>>();
            if blocks.is_empty()
                || blocks.len() > self.max_blocks as usize
                || unique.len() != blocks.len()
            {
                return Err(ActivationRangeError::InvalidBlockSelection);
            }
        }
        Ok(())
    }

    pub fn captures(&self, block: u32, position: u64) -> bool {
        if !self.enabled || position >= self.max_tokens_per_block {
            return false;
        }
        self.block_selection
            .as_ref()
            .map_or(block < self.max_blocks, |blocks| blocks.contains(&block))
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ActivationRangeEvidence {
    pub lineage_digest: [u8; 32],
    pub block: u32,
    pub position: u64,
    pub range_start: u32,
    pub range_end: u32,
    pub finite_count: u32,
    pub nonfinite_count: u32,
    pub rms: f32,
    pub abs_mean: f32,
    pub signed_mean: f32,
    pub min: f32,
    pub max: f32,
    pub fingerprint_fnv1a_bits: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ActivationRangeTrace {
    pub record_count: u64,
    pub payload: Vec<u8>,
    pub payload_sha256: [u8; 32],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActivationRangeError {
    Disabled,
    EmptyValues,
    InvalidRangeWidth,
    InvalidBlockLimit,
    InvalidTokenLimit,
    InvalidRecordLimit,
    InvalidBlockSelection,
    CaptureBudgetExceeded,
    NumericOverflow,
    InvalidEvidence,
}

impl fmt::Display for ActivationRangeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "activation_range_{self:?}")
    }
}

impl std::error::Error for ActivationRangeError {}

pub fn summarize_activation_ranges(
    lineage_digest: [u8; 32],
    block: u32,
    position: u64,
    values: &[f32],
    config: &ActivationCaptureConfig,
) -> Result<Vec<ActivationRangeEvidence>, ActivationRangeError> {
    config.validate()?;
    if !config.enabled || !config.captures(block, position) {
        return Ok(Vec::new());
    }
    if values.is_empty() {
        return Err(ActivationRangeError::EmptyValues);
    }
    let range_width = config.range_width as usize;
    let range_count = values.len().div_ceil(range_width);
    if range_count > config.max_records as usize {
        return Err(ActivationRangeError::CaptureBudgetExceeded);
    }

    values
        .chunks(range_width)
        .enumerate()
        .map(|(range_index, range)| {
            let start = range_index
                .checked_mul(range_width)
                .ok_or(ActivationRangeError::NumericOverflow)?;
            let end = start
                .checked_add(range.len())
                .ok_or(ActivationRangeError::NumericOverflow)?;
            let mut finite_count = 0u32;
            let mut nonfinite_count = 0u32;
            let mut sum = 0.0f64;
            let mut abs_sum = 0.0f64;
            let mut square_sum = 0.0f64;
            let mut min = f32::INFINITY;
            let mut max = f32::NEG_INFINITY;
            let mut fingerprint = 0xcbf29ce484222325u64;
            for value in range {
                fingerprint ^= u64::from(value.to_bits());
                fingerprint = fingerprint.wrapping_mul(0x100000001b3);
                if value.is_finite() {
                    finite_count = finite_count.saturating_add(1);
                    let value_f64 = f64::from(*value);
                    sum += value_f64;
                    abs_sum += value_f64.abs();
                    square_sum += value_f64 * value_f64;
                    min = min.min(*value);
                    max = max.max(*value);
                } else {
                    nonfinite_count = nonfinite_count.saturating_add(1);
                }
            }
            let divisor = f64::from(finite_count.max(1));
            Ok(ActivationRangeEvidence {
                lineage_digest,
                block,
                position,
                range_start: u32::try_from(start)
                    .map_err(|_| ActivationRangeError::NumericOverflow)?,
                range_end: u32::try_from(end).map_err(|_| ActivationRangeError::NumericOverflow)?,
                finite_count,
                nonfinite_count,
                rms: if finite_count == 0 {
                    0.0
                } else {
                    (square_sum / divisor).sqrt() as f32
                },
                abs_mean: if finite_count == 0 {
                    0.0
                } else {
                    (abs_sum / divisor) as f32
                },
                signed_mean: if finite_count == 0 {
                    0.0
                } else {
                    (sum / divisor) as f32
                },
                min: if finite_count == 0 { 0.0 } else { min },
                max: if finite_count == 0 { 0.0 } else { max },
                fingerprint_fnv1a_bits: fingerprint,
            })
        })
        .collect()
}

pub fn build_activation_range_trace(
    evidence: &[ActivationRangeEvidence],
) -> Result<ActivationRangeTrace, ActivationRangeError> {
    if evidence.is_empty() || evidence.len() > MAX_CAPTURE_RECORDS as usize {
        return Err(ActivationRangeError::InvalidEvidence);
    }
    let mut payload = Vec::with_capacity(
        ACTIVATION_RANGE_TRACE_HEADER_BYTES
            + evidence.len() * ACTIVATION_RANGE_TRACE_RECORD_BYTES as usize,
    );
    payload.extend_from_slice(ACTIVATION_RANGE_TRACE_MAGIC);
    payload.extend_from_slice(&ACTIVATION_RANGE_TRACE_VERSION.to_le_bytes());
    payload.extend_from_slice(&ACTIVATION_RANGE_TRACE_RECORD_BYTES.to_le_bytes());
    payload.extend_from_slice(&(evidence.len() as u64).to_le_bytes());
    for record in evidence {
        let range_len = record.range_end.checked_sub(record.range_start);
        if range_len.is_none_or(|length| {
            length == 0 || length != record.finite_count.saturating_add(record.nonfinite_count)
        }) {
            return Err(ActivationRangeError::InvalidEvidence);
        }
        payload.extend_from_slice(&record.lineage_digest);
        payload.extend_from_slice(&record.block.to_le_bytes());
        payload.extend_from_slice(&record.position.to_le_bytes());
        payload.extend_from_slice(&record.range_start.to_le_bytes());
        payload.extend_from_slice(&record.range_end.to_le_bytes());
        payload.extend_from_slice(&record.finite_count.to_le_bytes());
        payload.extend_from_slice(&record.nonfinite_count.to_le_bytes());
        for value in [
            record.rms,
            record.abs_mean,
            record.signed_mean,
            record.min,
            record.max,
        ] {
            payload.extend_from_slice(&value.to_bits().to_le_bytes());
        }
        payload.extend_from_slice(&record.fingerprint_fnv1a_bits.to_le_bytes());
    }
    let payload_sha256 = Sha256::digest(&payload).into();
    Ok(ActivationRangeTrace {
        record_count: evidence.len() as u64,
        payload,
        payload_sha256,
    })
}

pub fn emit_activation_range_trace(trace: &ActivationRangeTrace) -> bool {
    crate::trace::emit_execution_trace_payload(
        LOKAI_EXECUTION_TRACE_KIND_ACTIVATION_RANGE,
        trace.record_count,
        &trace.payload,
        trace.payload_sha256,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn enabled_config() -> ActivationCaptureConfig {
        ActivationCaptureConfig {
            enabled: true,
            range_width: 3,
            max_blocks: 2,
            max_tokens_per_block: 4,
            max_records: 4,
            block_selection: None,
        }
    }

    #[test]
    fn summarizes_finite_and_nonfinite_ranges_deterministically() {
        let values = [1.0, -2.0, f32::NAN, f32::INFINITY, 3.0];
        let left =
            summarize_activation_ranges([0x5a; 32], 1, 3, &values, &enabled_config()).unwrap();
        let right =
            summarize_activation_ranges([0x5a; 32], 1, 3, &values, &enabled_config()).unwrap();
        assert_eq!(left, right);
        assert_eq!(left.len(), 2);
        assert_eq!((left[0].finite_count, left[0].nonfinite_count), (2, 1));
        assert!((left[0].rms - (2.5f32).sqrt()).abs() < 1e-6);
        assert_eq!((left[1].finite_count, left[1].nonfinite_count), (1, 1));
        assert_eq!((left[1].min, left[1].max), (3.0, 3.0));
    }

    #[test]
    fn disabled_and_unselected_capture_produce_no_records() {
        let disabled = ActivationCaptureConfig::default();
        assert!(
            summarize_activation_ranges([0; 32], 0, 0, &[1.0], &disabled)
                .unwrap()
                .is_empty()
        );
        let mut selected = enabled_config();
        selected.block_selection = Some(vec![7]);
        assert!(
            summarize_activation_ranges([0; 32], 1, 0, &[1.0], &selected)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn rejects_invalid_config_and_record_budget_overflow() {
        let mut invalid = enabled_config();
        invalid.range_width = 0;
        assert_eq!(
            invalid.validate(),
            Err(ActivationRangeError::InvalidRangeWidth)
        );
        let mut duplicate = enabled_config();
        duplicate.block_selection = Some(vec![1, 1]);
        assert_eq!(
            duplicate.validate(),
            Err(ActivationRangeError::InvalidBlockSelection)
        );
        let mut bounded = enabled_config();
        bounded.max_records = 1;
        assert_eq!(
            summarize_activation_ranges([0; 32], 0, 0, &[0.0; 4], &bounded),
            Err(ActivationRangeError::CaptureBudgetExceeded)
        );
    }

    #[test]
    fn binary_trace_is_fixed_width_work_bound_and_deterministic() {
        let evidence =
            summarize_activation_ranges([0xa5; 32], 0, 0, &[1.0, 2.0, 3.0, 4.0], &enabled_config())
                .unwrap();
        let left = build_activation_range_trace(&evidence).unwrap();
        let right = build_activation_range_trace(&evidence).unwrap();
        assert_eq!(left, right);
        assert_eq!(&left.payload[..8], ACTIVATION_RANGE_TRACE_MAGIC);
        assert_eq!(left.record_count, 2);
        assert_eq!(
            left.payload.len(),
            ACTIVATION_RANGE_TRACE_HEADER_BYTES
                + evidence.len() * ACTIVATION_RANGE_TRACE_RECORD_BYTES as usize
        );
        assert_eq!(&left.payload[24..56], &[0xa5; 32]);
        assert_eq!(
            <[u8; 32]>::from(Sha256::digest(&left.payload)),
            left.payload_sha256
        );
    }
}
