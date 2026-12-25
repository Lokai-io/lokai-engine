//! Backend-owned shape contract for Phase C virtual-FFN execution.
//!
//! Selection policy and model repair authority stay above this boundary. The
//! backend receives only an admitted set of non-overlapping selected ranges.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fmt;

pub const PHASE_C_VIRTUAL_FFN_RANGE_CONTRACT_SCHEMA_V1: &str =
    "lokai.cuda.phase_c.virtual_ffn.range_contract.v1";

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PhaseCVirtualFfnRangeReceipt {
    pub schema_version: String,
    pub rows: usize,
    pub mid_columns: usize,
    pub down_rows: usize,
    pub down_columns: usize,
    pub range_count: usize,
    pub selected_mid_values: u64,
    pub maximum_selected_columns_per_row: usize,
    pub output_values: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PhaseCVirtualFfnSelectedColsGroup {
    pub row_indices: Vec<u64>,
    pub selected_cols: Vec<u64>,
    pub range_rows: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PhaseCVirtualFfnContractError {
    EmptyDimension(&'static str),
    DownInputMismatch {
        mid_columns: usize,
        down_columns: usize,
    },
    RowOffsetsLength {
        expected: usize,
        actual: usize,
    },
    RowOffsetsMustStartAtZero {
        actual: u64,
    },
    RangeArrayLength {
        starts: usize,
        ends: usize,
    },
    RowOffsetsTerminal {
        expected: usize,
        actual: u64,
    },
    RowOffsetOrder {
        row: usize,
        start: u64,
        end: u64,
    },
    RowOffsetOutOfBounds {
        row: usize,
        end: u64,
        range_count: usize,
    },
    InvalidRange {
        row: usize,
        index: usize,
        start: u64,
        end: u64,
    },
    RangeOutOfBounds {
        row: usize,
        index: usize,
        end: u64,
        mid_columns: usize,
    },
    OverlappingOrUnsortedRange {
        row: usize,
        index: usize,
        previous_end: u64,
        start: u64,
    },
    ArithmeticOverflow(&'static str),
}

impl fmt::Display for PhaseCVirtualFfnContractError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyDimension(name) => write!(formatter, "phase_c_empty_dimension:{name}"),
            Self::DownInputMismatch {
                mid_columns,
                down_columns,
            } => write!(
                formatter,
                "phase_c_down_input_mismatch:mid={mid_columns}:down={down_columns}"
            ),
            Self::RowOffsetsLength { expected, actual } => write!(
                formatter,
                "phase_c_row_offsets_length:expected={expected}:actual={actual}"
            ),
            Self::RowOffsetsMustStartAtZero { actual } => {
                write!(formatter, "phase_c_row_offsets_start:{actual}")
            }
            Self::RangeArrayLength { starts, ends } => write!(
                formatter,
                "phase_c_range_array_length:starts={starts}:ends={ends}"
            ),
            Self::RowOffsetsTerminal { expected, actual } => write!(
                formatter,
                "phase_c_row_offsets_terminal:expected={expected}:actual={actual}"
            ),
            Self::RowOffsetOrder { row, start, end } => write!(
                formatter,
                "phase_c_row_offset_order:row={row}:start={start}:end={end}"
            ),
            Self::RowOffsetOutOfBounds {
                row,
                end,
                range_count,
            } => write!(
                formatter,
                "phase_c_row_offset_bounds:row={row}:end={end}:ranges={range_count}"
            ),
            Self::InvalidRange {
                row,
                index,
                start,
                end,
            } => write!(
                formatter,
                "phase_c_invalid_range:row={row}:index={index}:start={start}:end={end}"
            ),
            Self::RangeOutOfBounds {
                row,
                index,
                end,
                mid_columns,
            } => write!(
                formatter,
                "phase_c_range_bounds:row={row}:index={index}:end={end}:mid={mid_columns}"
            ),
            Self::OverlappingOrUnsortedRange {
                row,
                index,
                previous_end,
                start,
            } => write!(
                formatter,
                "phase_c_range_order:row={row}:index={index}:previous_end={previous_end}:start={start}"
            ),
            Self::ArithmeticOverflow(label) => {
                write!(formatter, "phase_c_arithmetic_overflow:{label}")
            }
        }
    }
}

impl std::error::Error for PhaseCVirtualFfnContractError {}

pub fn validate_phase_c_virtual_ffn_ranges(
    rows: usize,
    mid_columns: usize,
    down_rows: usize,
    down_columns: usize,
    row_offsets: &[u64],
    starts: &[u64],
    ends: &[u64],
) -> Result<PhaseCVirtualFfnRangeReceipt, PhaseCVirtualFfnContractError> {
    for (name, value) in [
        ("rows", rows),
        ("mid_columns", mid_columns),
        ("down_rows", down_rows),
        ("down_columns", down_columns),
    ] {
        if value == 0 {
            return Err(PhaseCVirtualFfnContractError::EmptyDimension(name));
        }
    }
    if down_columns != mid_columns {
        return Err(PhaseCVirtualFfnContractError::DownInputMismatch {
            mid_columns,
            down_columns,
        });
    }
    let expected_offsets =
        rows.checked_add(1)
            .ok_or(PhaseCVirtualFfnContractError::ArithmeticOverflow(
                "row_offsets",
            ))?;
    if row_offsets.len() != expected_offsets {
        return Err(PhaseCVirtualFfnContractError::RowOffsetsLength {
            expected: expected_offsets,
            actual: row_offsets.len(),
        });
    }
    if row_offsets[0] != 0 {
        return Err(PhaseCVirtualFfnContractError::RowOffsetsMustStartAtZero {
            actual: row_offsets[0],
        });
    }
    if starts.len() != ends.len() {
        return Err(PhaseCVirtualFfnContractError::RangeArrayLength {
            starts: starts.len(),
            ends: ends.len(),
        });
    }
    if row_offsets[rows] != starts.len() as u64 {
        return Err(PhaseCVirtualFfnContractError::RowOffsetsTerminal {
            expected: starts.len(),
            actual: row_offsets[rows],
        });
    }

    let mut selected_mid_values = 0u64;
    let mut maximum_selected_columns_per_row = 0usize;
    for row in 0..rows {
        let row_start = row_offsets[row];
        let row_end = row_offsets[row + 1];
        if row_start > row_end {
            return Err(PhaseCVirtualFfnContractError::RowOffsetOrder {
                row,
                start: row_start,
                end: row_end,
            });
        }
        if row_end > starts.len() as u64 {
            return Err(PhaseCVirtualFfnContractError::RowOffsetOutOfBounds {
                row,
                end: row_end,
                range_count: starts.len(),
            });
        }
        let mut previous_end = 0u64;
        let mut row_selected = 0usize;
        for index in row_start as usize..row_end as usize {
            let start = starts[index];
            let end = ends[index];
            if start >= end {
                return Err(PhaseCVirtualFfnContractError::InvalidRange {
                    row,
                    index,
                    start,
                    end,
                });
            }
            if end > mid_columns as u64 {
                return Err(PhaseCVirtualFfnContractError::RangeOutOfBounds {
                    row,
                    index,
                    end,
                    mid_columns,
                });
            }
            if index != row_start as usize && start < previous_end {
                return Err(PhaseCVirtualFfnContractError::OverlappingOrUnsortedRange {
                    row,
                    index,
                    previous_end,
                    start,
                });
            }
            let width = usize::try_from(end - start).map_err(|_| {
                PhaseCVirtualFfnContractError::ArithmeticOverflow("selected_range_width")
            })?;
            row_selected = row_selected.checked_add(width).ok_or(
                PhaseCVirtualFfnContractError::ArithmeticOverflow("selected_row_values"),
            )?;
            selected_mid_values = selected_mid_values.checked_add(width as u64).ok_or(
                PhaseCVirtualFfnContractError::ArithmeticOverflow("selected_mid_values"),
            )?;
            previous_end = end;
        }
        maximum_selected_columns_per_row = maximum_selected_columns_per_row.max(row_selected);
    }

    let output_values = u64::try_from(rows)
        .ok()
        .and_then(|row_count| {
            u64::try_from(down_rows)
                .ok()
                .and_then(|width| row_count.checked_mul(width))
        })
        .ok_or(PhaseCVirtualFfnContractError::ArithmeticOverflow(
            "output_values",
        ))?;

    Ok(PhaseCVirtualFfnRangeReceipt {
        schema_version: PHASE_C_VIRTUAL_FFN_RANGE_CONTRACT_SCHEMA_V1.to_owned(),
        rows,
        mid_columns,
        down_rows,
        down_columns,
        range_count: starts.len(),
        selected_mid_values,
        maximum_selected_columns_per_row,
        output_values,
    })
}

pub fn phase_c_virtual_ffn_mid_mask_meta_key(
    rows: usize,
    mid_cols: usize,
    row_offsets: &[u64],
    starts: &[u64],
    ends: &[u64],
    block: usize,
) -> (String, u64) {
    let mut hash = 0xcbf29ce484222325u64;
    let mut mix = |value: u64| {
        hash ^= value;
        hash = hash.wrapping_mul(0x100000001b3);
    };
    mix(rows as u64);
    mix(mid_cols as u64);
    mix(block as u64);
    mix(row_offsets.len() as u64);
    mix(starts.len() as u64);
    mix(ends.len() as u64);
    for value in row_offsets {
        mix(*value);
    }
    for value in starts {
        mix(*value);
    }
    for value in ends {
        mix(*value);
    }
    (
        format!(
            "rows={rows}:mid_cols={mid_cols}:block={block}:row_offsets={}:ranges={}:hash={hash:016x}",
            row_offsets.len(),
            starts.len()
        ),
        hash,
    )
}

pub fn phase_c_virtual_ffn_selected_cols_meta_key(
    mid_cols: usize,
    selected_cols: &[u64],
    block: usize,
) -> (String, u64) {
    let mut hash = 0xcbf29ce484222325u64;
    let mut mix = |value: u64| {
        hash ^= value;
        hash = hash.wrapping_mul(0x100000001b3);
    };
    mix(mid_cols as u64);
    mix(block as u64);
    mix(selected_cols.len() as u64);
    for value in selected_cols {
        mix(*value);
    }
    (
        format!(
            "mid_cols={mid_cols}:block={block}:selected_cols={}:hash={hash:016x}",
            selected_cols.len()
        ),
        hash,
    )
}

pub fn phase_c_virtual_ffn_uniform_selected_cols(
    rows: usize,
    mid_cols: usize,
    row_offsets: &[u64],
    starts: &[u64],
    ends: &[u64],
) -> Option<Vec<u64>> {
    if rows == 0 || mid_cols == 0 || row_offsets.len() != rows.saturating_add(1) {
        return None;
    }
    let mut reference: Option<Vec<(usize, usize)>> = None;
    for row in 0..rows {
        let r0 = *row_offsets.get(row)? as usize;
        let r1 = *row_offsets.get(row + 1)? as usize;
        if r1 < r0 || r1 > starts.len() || r1 > ends.len() {
            return None;
        }
        let mut row_ranges: Vec<(usize, usize)> = Vec::new();
        for idx in r0..r1 {
            let start = starts.get(idx).copied().unwrap_or(0) as usize;
            let end = ends.get(idx).copied().unwrap_or(0) as usize;
            let start = start.min(mid_cols);
            let end = end.min(mid_cols);
            if end > start {
                row_ranges.push((start, end));
            }
        }
        if row_ranges.is_empty() {
            return None;
        }
        match reference.as_ref() {
            None => reference = Some(row_ranges),
            Some(prior) if prior.as_slice() == row_ranges.as_slice() => {}
            Some(_) => return None,
        }
    }
    let ranges = reference?;
    let mut selected_cols: Vec<u64> = Vec::new();
    for (start, end) in ranges {
        for col in start..end {
            selected_cols.push(col as u64);
        }
    }
    if selected_cols.is_empty() || selected_cols.len() >= mid_cols {
        None
    } else {
        Some(selected_cols)
    }
}

pub fn phase_c_virtual_ffn_grouped_selected_cols(
    rows: usize,
    mid_cols: usize,
    row_offsets: &[u64],
    starts: &[u64],
    ends: &[u64],
    min_selected_k: usize,
    max_selected_ratio: f64,
) -> Result<Option<Vec<PhaseCVirtualFfnSelectedColsGroup>>, String> {
    if rows == 0 || mid_cols == 0 || row_offsets.len() != rows.saturating_add(1) {
        return Ok(None);
    }
    let mut group_index: HashMap<Vec<(usize, usize)>, usize> = HashMap::new();
    let mut groups: Vec<PhaseCVirtualFfnSelectedColsGroup> = Vec::new();
    for row in 0..rows {
        let r0 = *row_offsets
            .get(row)
            .ok_or_else(|| format!("grouped selected cols missing row offset row={row}"))?
            as usize;
        let r1 = *row_offsets
            .get(row + 1)
            .ok_or_else(|| format!("grouped selected cols missing row offset row={}", row + 1))?
            as usize;
        if r1 < r0 || r1 > starts.len() || r1 > ends.len() {
            return Err(format!(
                "grouped selected cols invalid row ranges row={row} r0={r0} r1={r1} starts={} ends={}",
                starts.len(),
                ends.len()
            ));
        }
        let mut row_ranges: Vec<(usize, usize)> = Vec::new();
        for idx in r0..r1 {
            let start = starts.get(idx).copied().unwrap_or(0) as usize;
            let end = ends.get(idx).copied().unwrap_or(0) as usize;
            let start = start.min(mid_cols);
            let end = end.min(mid_cols);
            if end > start {
                row_ranges.push((start, end));
            }
        }
        if row_ranges.is_empty() {
            return Ok(None);
        }
        if let Some(&index) = group_index.get(&row_ranges) {
            groups[index].row_indices.push(row as u64);
            groups[index].range_rows = groups[index]
                .range_rows
                .saturating_add(r1.saturating_sub(r0));
        } else {
            let mut selected_cols: Vec<u64> = Vec::new();
            for (start, end) in row_ranges.iter().copied() {
                for col in start..end {
                    selected_cols.push(col as u64);
                }
            }
            let selected_k = selected_cols.len();
            if selected_k < min_selected_k {
                return Ok(None);
            }
            let selected_ratio = selected_k as f64 / mid_cols.max(1) as f64;
            if selected_k >= mid_cols || selected_ratio > max_selected_ratio {
                return Ok(None);
            }
            let index = groups.len();
            group_index.insert(row_ranges, index);
            groups.push(PhaseCVirtualFfnSelectedColsGroup {
                row_indices: vec![row as u64],
                selected_cols,
                range_rows: r1.saturating_sub(r0),
            });
        }
    }
    if groups.is_empty() {
        Ok(None)
    } else {
        Ok(Some(groups))
    }
}

pub fn phase_c_virtual_ffn_candidate_dropped_range_rows(
    rows: usize,
    mid_cols: usize,
    row_offsets: &[u64],
    starts: &[u64],
    ends: &[u64],
) -> (usize, usize) {
    let mut dropped_range_rows = 0usize;
    let mut dropped_mid_values = 0usize;
    for row in 0..rows {
        let r0 = row_offsets.get(row).copied().unwrap_or(0) as usize;
        let r1 = row_offsets.get(row + 1).copied().unwrap_or(r0 as u64) as usize;
        let mut cursor = 0usize;
        for idx in r0..r1 {
            let start = starts.get(idx).copied().unwrap_or(0) as usize;
            let end = ends.get(idx).copied().unwrap_or(0) as usize;
            let start = start.min(mid_cols);
            let end = end.min(mid_cols);
            if start > cursor {
                dropped_range_rows = dropped_range_rows.saturating_add(1);
                dropped_mid_values = dropped_mid_values.saturating_add(start - cursor);
            }
            if end > cursor {
                cursor = end;
            }
        }
        if cursor < mid_cols {
            dropped_range_rows = dropped_range_rows.saturating_add(1);
            dropped_mid_values = dropped_mid_values.saturating_add(mid_cols - cursor);
        }
    }
    (dropped_range_rows, dropped_mid_values)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_bounded_non_overlapping_ranges() {
        let receipt =
            validate_phase_c_virtual_ffn_ranges(2, 16, 8, 16, &[0, 2, 3], &[1, 8, 4], &[4, 12, 10])
                .unwrap();
        assert_eq!(receipt.range_count, 3);
        assert_eq!(receipt.selected_mid_values, 13);
        assert_eq!(receipt.maximum_selected_columns_per_row, 7);
        assert_eq!(receipt.output_values, 16);
    }

    #[test]
    fn permits_rows_with_no_selected_ranges() {
        let receipt =
            validate_phase_c_virtual_ffn_ranges(2, 16, 8, 16, &[0, 0, 1], &[4], &[10]).unwrap();
        assert_eq!(receipt.selected_mid_values, 6);
        assert_eq!(receipt.maximum_selected_columns_per_row, 6);
    }

    #[test]
    fn rejects_overlap_and_geometry_drift() {
        let overlap = validate_phase_c_virtual_ffn_ranges(1, 16, 8, 16, &[0, 2], &[1, 4], &[6, 8]);
        assert!(matches!(
            overlap,
            Err(PhaseCVirtualFfnContractError::OverlappingOrUnsortedRange { .. })
        ));

        let mismatch = validate_phase_c_virtual_ffn_ranges(1, 16, 8, 15, &[0, 1], &[1], &[4]);
        assert!(matches!(
            mismatch,
            Err(PhaseCVirtualFfnContractError::DownInputMismatch { .. })
        ));
    }

    #[test]
    fn metadata_identity_is_deterministic_and_block_sensitive() {
        let first = phase_c_virtual_ffn_mid_mask_meta_key(2, 16, &[0, 1, 2], &[2, 2], &[8, 8], 7);
        let repeat = phase_c_virtual_ffn_mid_mask_meta_key(2, 16, &[0, 1, 2], &[2, 2], &[8, 8], 7);
        let next_block =
            phase_c_virtual_ffn_mid_mask_meta_key(2, 16, &[0, 1, 2], &[2, 2], &[8, 8], 8);
        assert_eq!(first, repeat);
        assert_ne!(first, next_block);
    }

    #[test]
    fn uniform_and_grouped_column_geometry_is_backend_owned() {
        let uniform = phase_c_virtual_ffn_uniform_selected_cols(
            2,
            16,
            &[0, 2, 4],
            &[1, 8, 1, 8],
            &[4, 12, 4, 12],
        )
        .unwrap();
        assert_eq!(uniform, vec![1, 2, 3, 8, 9, 10, 11]);

        let grouped = phase_c_virtual_ffn_grouped_selected_cols(
            3,
            16,
            &[0, 1, 2, 3],
            &[1, 1, 8],
            &[4, 4, 12],
            1,
            0.9,
        )
        .unwrap()
        .unwrap();
        assert_eq!(grouped.len(), 2);
        assert_eq!(grouped[0].row_indices, vec![0, 1]);
        assert_eq!(grouped[0].selected_cols, vec![1, 2, 3]);
        assert_eq!(grouped[1].row_indices, vec![2]);
        assert_eq!(grouped[1].selected_cols, vec![8, 9, 10, 11]);
    }

    #[test]
    fn dropped_range_accounting_matches_the_complement() {
        let (range_count, values) = phase_c_virtual_ffn_candidate_dropped_range_rows(
            2,
            16,
            &[0, 2, 3],
            &[1, 8, 4],
            &[4, 12, 10],
        );
        assert_eq!(range_count, 5);
        assert_eq!(values, 19);
    }

    #[test]
    fn rejects_unbounded_range_metadata() {
        let result = validate_phase_c_virtual_ffn_ranges(1, 16, 8, 16, &[0, 1], &[8], &[17]);
        assert!(matches!(
            result,
            Err(PhaseCVirtualFfnContractError::RangeOutOfBounds { .. })
        ));
    }
}
