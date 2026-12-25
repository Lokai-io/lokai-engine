//! Exact Qwen3.6 multimodal prompt composition and MRoPE planning.
//!
//! The plan contains no process-local device addresses. It may be hashed,
//! receipted, and reconstructed before a CUDA or Vulkan backend binds it.

use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fmt;

const PROMPT_PLAN_DOMAIN: &[u8] = b"lokai.qwen36.multimodal-prompt-plan.v1\0";

pub const QWEN36_VOCABULARY_SIZE: u32 = 248_320;
pub const QWEN36_VISION_START_TOKEN_ID: u32 = 248_053;
pub const QWEN36_VISION_END_TOKEN_ID: u32 = 248_054;
pub const QWEN36_IMAGE_TOKEN_ID: u32 = 248_056;
pub const QWEN36_TEXT_HIDDEN_SIZE: usize = 5_120;
pub const QWEN36_TEXT_ROPE_DIM: usize = 64;
pub const QWEN36_TEXT_ROPE_HALF_DIM: usize = QWEN36_TEXT_ROPE_DIM / 2;
pub const QWEN36_TEXT_ROPE_THETA: f32 = 10_000_000.0;
pub const QWEN36_IMAGE_MERGE_SIZE: usize = 2;
pub const QWEN36_IMAGE_ROW_SOURCE_FLAG: u32 = 1 << 31;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Qwen36ImageGrid {
    pub temporal: usize,
    pub height: usize,
    pub width: usize,
}

impl Qwen36ImageGrid {
    pub fn merged_rows(self, merge_size: usize) -> Result<usize, Qwen36PromptPlanError> {
        if self.temporal == 0
            || self.height == 0
            || self.width == 0
            || merge_size == 0
            || self.height % merge_size != 0
            || self.width % merge_size != 0
        {
            return Err(Qwen36PromptPlanError::InvalidImageGrid {
                grid: self,
                merge_size,
            });
        }
        self.temporal
            .checked_mul(self.height / merge_size)
            .and_then(|rows| rows.checked_mul(self.width / merge_size))
            .ok_or(Qwen36PromptPlanError::NumericOverflow("image_rows"))
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Qwen36MultimodalPromptPlan {
    pub token_ids: Vec<u32>,
    pub image_grid: Qwen36ImageGrid,
    pub merge_size: usize,
    pub image_start_row: usize,
    pub image_rows: usize,
    /// Text token IDs in first-use order. Image placeholder rows are omitted.
    pub unique_text_token_ids: Vec<u32>,
    /// Text rows contain an index into `unique_text_token_ids`. Image rows set
    /// the high bit and contain a zero-based merger-output row index.
    pub row_source_map: Vec<u32>,
    /// Axis-major temporal, height, and width positions, each of prompt length.
    pub position_ids: [Vec<u32>; 3],
    /// Physical sequence positions used by the causal mask.
    pub causal_positions: Vec<u32>,
    /// Interleaved MRoPE coefficients, row-major with 32 values per row.
    pub rotary_cos: Vec<f32>,
    pub rotary_sin: Vec<f32>,
    pub rope_delta: i64,
    pub fingerprint_sha256: [u8; 32],
}

impl Qwen36MultimodalPromptPlan {
    pub fn bind_single_image(
        token_ids: &[u32],
        image_grid: Qwen36ImageGrid,
    ) -> Result<Self, Qwen36PromptPlanError> {
        Self::bind_single_image_with_merge(token_ids, image_grid, QWEN36_IMAGE_MERGE_SIZE)
    }

    pub fn bind_single_image_with_merge(
        token_ids: &[u32],
        image_grid: Qwen36ImageGrid,
        merge_size: usize,
    ) -> Result<Self, Qwen36PromptPlanError> {
        if token_ids.is_empty() {
            return Err(Qwen36PromptPlanError::EmptyPrompt);
        }
        if let Some((row, token_id)) = token_ids
            .iter()
            .copied()
            .enumerate()
            .find(|(_, token_id)| *token_id >= QWEN36_VOCABULARY_SIZE)
        {
            return Err(Qwen36PromptPlanError::TokenOutOfRange { row, token_id });
        }
        let expected_image_rows = image_grid.merged_rows(merge_size)?;
        let image_indices = token_ids
            .iter()
            .enumerate()
            .filter_map(|(row, token_id)| (*token_id == QWEN36_IMAGE_TOKEN_ID).then_some(row))
            .collect::<Vec<_>>();
        let image_start_row = *image_indices
            .first()
            .ok_or(Qwen36PromptPlanError::ImagePlaceholderMissing)?;
        if image_indices.len() != expected_image_rows {
            return Err(Qwen36PromptPlanError::ImageRowCountMismatch {
                actual: image_indices.len(),
                expected: expected_image_rows,
            });
        }
        if image_indices
            .iter()
            .copied()
            .enumerate()
            .any(|(offset, row)| row != image_start_row + offset)
        {
            return Err(Qwen36PromptPlanError::ImagePlaceholderNotContiguous);
        }
        let image_end_row = image_start_row
            .checked_add(expected_image_rows)
            .ok_or(Qwen36PromptPlanError::NumericOverflow("image_end_row"))?;
        if image_start_row == 0
            || image_end_row >= token_ids.len()
            || token_ids[image_start_row - 1] != QWEN36_VISION_START_TOKEN_ID
            || token_ids[image_end_row] != QWEN36_VISION_END_TOKEN_ID
        {
            return Err(Qwen36PromptPlanError::ImageBoundaryTokensInvalid);
        }

        let mut unique_text_token_ids = Vec::new();
        let mut unique_index = BTreeMap::new();
        let mut row_source_map = Vec::with_capacity(token_ids.len());
        let mut image_row = 0u32;
        for &token_id in token_ids {
            if token_id == QWEN36_IMAGE_TOKEN_ID {
                row_source_map.push(QWEN36_IMAGE_ROW_SOURCE_FLAG | image_row);
                image_row = image_row
                    .checked_add(1)
                    .ok_or(Qwen36PromptPlanError::NumericOverflow("image_row"))?;
                continue;
            }
            let index = if let Some(index) = unique_index.get(&token_id) {
                *index
            } else {
                let index = u32::try_from(unique_text_token_ids.len())
                    .map_err(|_| Qwen36PromptPlanError::NumericOverflow("unique_text_rows"))?;
                unique_text_token_ids.push(token_id);
                unique_index.insert(token_id, index);
                index
            };
            row_source_map.push(index);
        }

        let (position_ids, rope_delta) =
            multimodal_positions(token_ids.len(), image_start_row, image_grid, merge_size)?;
        let causal_positions = (0..token_ids.len())
            .map(|row| {
                u32::try_from(row)
                    .map_err(|_| Qwen36PromptPlanError::NumericOverflow("causal_position"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let (rotary_cos, rotary_sin) = multimodal_rotary(&position_ids)?;
        let fingerprint_sha256 = prompt_fingerprint(
            token_ids,
            image_grid,
            merge_size,
            image_start_row,
            expected_image_rows,
            &unique_text_token_ids,
            &row_source_map,
            &position_ids,
            &causal_positions,
            &rotary_cos,
            &rotary_sin,
            rope_delta,
        );
        Ok(Self {
            token_ids: token_ids.to_vec(),
            image_grid,
            merge_size,
            image_start_row,
            image_rows: expected_image_rows,
            unique_text_token_ids,
            row_source_map,
            position_ids,
            causal_positions,
            rotary_cos,
            rotary_sin,
            rope_delta,
            fingerprint_sha256,
        })
    }

    pub fn is_image_source(source: u32) -> bool {
        source & QWEN36_IMAGE_ROW_SOURCE_FLAG != 0
    }

    pub fn source_index(source: u32) -> usize {
        (source & !QWEN36_IMAGE_ROW_SOURCE_FLAG) as usize
    }

    pub fn decode_rotary(
        &self,
        physical_cache_rows: u64,
    ) -> Result<(u64, [f32; 32], [f32; 32]), Qwen36PromptPlanError> {
        qwen36_multimodal_decode_rotary(physical_cache_rows, self.rope_delta)
    }
}

pub fn qwen36_multimodal_decode_rotary(
    physical_cache_rows: u64,
    rope_delta: i64,
) -> Result<(u64, [f32; 32], [f32; 32]), Qwen36PromptPlanError> {
    let physical = i64::try_from(physical_cache_rows)
        .map_err(|_| Qwen36PromptPlanError::NumericOverflow("physical_cache_rows"))?;
    let logical =
        physical
            .checked_add(rope_delta)
            .ok_or(Qwen36PromptPlanError::NumericOverflow(
                "decode_logical_position",
            ))?;
    let logical_position = u64::try_from(logical).map_err(|_| {
        Qwen36PromptPlanError::InvalidDecodeLogicalPosition {
            physical_cache_rows,
            rope_delta,
        }
    })?;
    if logical_position >= 32_768 {
        return Err(Qwen36PromptPlanError::InvalidDecodeLogicalPosition {
            physical_cache_rows,
            rope_delta,
        });
    }
    let mut cosine = [0.0f32; QWEN36_TEXT_ROPE_HALF_DIM];
    let mut sine = [0.0f32; QWEN36_TEXT_ROPE_HALF_DIM];
    for frequency_index in 0..QWEN36_TEXT_ROPE_HALF_DIM {
        let exponent = (2 * frequency_index) as f32 / QWEN36_TEXT_ROPE_DIM as f32;
        let inverse_frequency = 1.0f32 / QWEN36_TEXT_ROPE_THETA.powf(exponent);
        let angle = logical_position as f32 * inverse_frequency;
        cosine[frequency_index] = angle.cos();
        sine[frequency_index] = angle.sin();
    }
    Ok((logical_position, cosine, sine))
}

fn multimodal_positions(
    prompt_rows: usize,
    image_start_row: usize,
    image_grid: Qwen36ImageGrid,
    merge_size: usize,
) -> Result<([Vec<u32>; 3], i64), Qwen36PromptPlanError> {
    let merged_height = image_grid.height / merge_size;
    let merged_width = image_grid.width / merge_size;
    let image_rows = image_grid.merged_rows(merge_size)?;
    let image_end_row = image_start_row
        .checked_add(image_rows)
        .ok_or(Qwen36PromptPlanError::NumericOverflow("image_end_row"))?;
    let mut axes = [
        Vec::with_capacity(prompt_rows),
        Vec::with_capacity(prompt_rows),
        Vec::with_capacity(prompt_rows),
    ];
    for row in 0..image_start_row {
        let position = u32::try_from(row)
            .map_err(|_| Qwen36PromptPlanError::NumericOverflow("text_position"))?;
        for axis in &mut axes {
            axis.push(position);
        }
    }
    let image_position_start = u32::try_from(image_start_row)
        .map_err(|_| Qwen36PromptPlanError::NumericOverflow("image_position_start"))?;
    for _temporal in 0..image_grid.temporal {
        for height in 0..merged_height {
            for width in 0..merged_width {
                // Official Qwen image positions keep T fixed at the segment
                // start. Video timestamps use a separate interval contract.
                axes[0].push(image_position_start);
                axes[1].push(
                    image_position_start
                        .checked_add(u32::try_from(height).map_err(|_| {
                            Qwen36PromptPlanError::NumericOverflow("height_position")
                        })?)
                        .ok_or(Qwen36PromptPlanError::NumericOverflow("height_position"))?,
                );
                axes[2].push(
                    image_position_start
                        .checked_add(u32::try_from(width).map_err(|_| {
                            Qwen36PromptPlanError::NumericOverflow("width_position")
                        })?)
                        .ok_or(Qwen36PromptPlanError::NumericOverflow("width_position"))?,
                );
            }
        }
    }
    let image_extent = merged_height.max(merged_width);
    let mut next_position = image_position_start
        .checked_add(
            u32::try_from(image_extent)
                .map_err(|_| Qwen36PromptPlanError::NumericOverflow("image_extent"))?,
        )
        .ok_or(Qwen36PromptPlanError::NumericOverflow(
            "post_image_position",
        ))?;
    for _ in image_end_row..prompt_rows {
        for axis in &mut axes {
            axis.push(next_position);
        }
        next_position =
            next_position
                .checked_add(1)
                .ok_or(Qwen36PromptPlanError::NumericOverflow(
                    "post_image_position",
                ))?;
    }
    if axes.iter().any(|axis| axis.len() != prompt_rows) {
        return Err(Qwen36PromptPlanError::PositionRowCountMismatch);
    }
    let maximum_position = axes
        .iter()
        .flat_map(|axis| axis.iter())
        .copied()
        .max()
        .ok_or(Qwen36PromptPlanError::PositionRowCountMismatch)?;
    let rope_delta = i64::from(maximum_position) + 1
        - i64::try_from(prompt_rows)
            .map_err(|_| Qwen36PromptPlanError::NumericOverflow("rope_delta"))?;
    Ok((axes, rope_delta))
}

fn multimodal_rotary(
    position_ids: &[Vec<u32>; 3],
) -> Result<(Vec<f32>, Vec<f32>), Qwen36PromptPlanError> {
    let rows = position_ids[0].len();
    if position_ids.iter().any(|axis| axis.len() != rows) {
        return Err(Qwen36PromptPlanError::PositionRowCountMismatch);
    }
    let values = rows
        .checked_mul(QWEN36_TEXT_ROPE_HALF_DIM)
        .ok_or(Qwen36PromptPlanError::NumericOverflow("rotary_values"))?;
    let mut cos = Vec::with_capacity(values);
    let mut sin = Vec::with_capacity(values);
    for row in 0..rows {
        for frequency_index in 0..QWEN36_TEXT_ROPE_HALF_DIM {
            // Qwen3.6 interleaves [temporal, height, width] frequency sections.
            let axis = frequency_index % 3;
            let exponent = (2 * frequency_index) as f32 / QWEN36_TEXT_ROPE_DIM as f32;
            let inverse_frequency = 1.0f32 / QWEN36_TEXT_ROPE_THETA.powf(exponent);
            let angle = position_ids[axis][row] as f32 * inverse_frequency;
            cos.push(angle.cos());
            sin.push(angle.sin());
        }
    }
    Ok((cos, sin))
}

#[allow(clippy::too_many_arguments)]
fn prompt_fingerprint(
    token_ids: &[u32],
    image_grid: Qwen36ImageGrid,
    merge_size: usize,
    image_start_row: usize,
    image_rows: usize,
    unique_text_token_ids: &[u32],
    row_source_map: &[u32],
    position_ids: &[Vec<u32>; 3],
    causal_positions: &[u32],
    rotary_cos: &[f32],
    rotary_sin: &[f32],
    rope_delta: i64,
) -> [u8; 32] {
    let mut digest = Sha256::new();
    digest.update(PROMPT_PLAN_DOMAIN);
    for value in [
        image_grid.temporal,
        image_grid.height,
        image_grid.width,
        merge_size,
        image_start_row,
        image_rows,
    ] {
        digest.update((value as u64).to_le_bytes());
    }
    for values in [
        token_ids,
        unique_text_token_ids,
        row_source_map,
        causal_positions,
    ] {
        digest.update((values.len() as u64).to_le_bytes());
        for value in values {
            digest.update(value.to_le_bytes());
        }
    }
    for axis in position_ids {
        digest.update((axis.len() as u64).to_le_bytes());
        for value in axis {
            digest.update(value.to_le_bytes());
        }
    }
    for values in [rotary_cos, rotary_sin] {
        digest.update((values.len() as u64).to_le_bytes());
        for value in values {
            digest.update(value.to_bits().to_le_bytes());
        }
    }
    digest.update(rope_delta.to_le_bytes());
    digest.finalize().into()
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Qwen36PromptPlanError {
    EmptyPrompt,
    TokenOutOfRange {
        row: usize,
        token_id: u32,
    },
    InvalidImageGrid {
        grid: Qwen36ImageGrid,
        merge_size: usize,
    },
    ImagePlaceholderMissing,
    ImageRowCountMismatch {
        actual: usize,
        expected: usize,
    },
    ImagePlaceholderNotContiguous,
    ImageBoundaryTokensInvalid,
    PositionRowCountMismatch,
    NumericOverflow(&'static str),
    InvalidDecodeLogicalPosition {
        physical_cache_rows: u64,
        rope_delta: i64,
    },
}

impl fmt::Display for Qwen36PromptPlanError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyPrompt => write!(formatter, "qwen36_multimodal_prompt_empty"),
            Self::TokenOutOfRange { row, token_id } => write!(
                formatter,
                "qwen36_multimodal_token_out_of_range:row={row}:token={token_id}"
            ),
            Self::InvalidImageGrid { grid, merge_size } => write!(
                formatter,
                "qwen36_multimodal_image_grid_invalid:{}x{}x{}:merge={merge_size}",
                grid.temporal, grid.height, grid.width
            ),
            Self::ImagePlaceholderMissing => {
                write!(formatter, "qwen36_multimodal_image_placeholder_missing")
            }
            Self::ImageRowCountMismatch { actual, expected } => write!(
                formatter,
                "qwen36_multimodal_image_rows:{actual}!={expected}"
            ),
            Self::ImagePlaceholderNotContiguous => write!(
                formatter,
                "qwen36_multimodal_image_placeholders_not_contiguous"
            ),
            Self::ImageBoundaryTokensInvalid => {
                write!(formatter, "qwen36_multimodal_image_boundaries_invalid")
            }
            Self::PositionRowCountMismatch => {
                write!(formatter, "qwen36_multimodal_position_rows_invalid")
            }
            Self::NumericOverflow(field) => {
                write!(formatter, "qwen36_multimodal_numeric_overflow:{field}")
            }
            Self::InvalidDecodeLogicalPosition {
                physical_cache_rows,
                rope_delta,
            } => write!(
                formatter,
                "qwen36_multimodal_decode_position_invalid:physical={physical_cache_rows}:delta={rope_delta}"
            ),
        }
    }
}

impl std::error::Error for Qwen36PromptPlanError {}

#[cfg(test)]
mod tests {
    use super::*;

    fn prompt() -> Vec<u32> {
        vec![
            11,
            QWEN36_VISION_START_TOKEN_ID,
            QWEN36_IMAGE_TOKEN_ID,
            QWEN36_IMAGE_TOKEN_ID,
            QWEN36_IMAGE_TOKEN_ID,
            QWEN36_IMAGE_TOKEN_ID,
            QWEN36_VISION_END_TOKEN_ID,
            12,
            11,
        ]
    }

    #[test]
    fn binds_exact_single_image_positions_and_sources() {
        let plan = Qwen36MultimodalPromptPlan::bind_single_image(
            &prompt(),
            Qwen36ImageGrid {
                temporal: 1,
                height: 4,
                width: 4,
            },
        )
        .unwrap();
        assert_eq!(plan.image_start_row, 2);
        assert_eq!(plan.image_rows, 4);
        assert_eq!(plan.unique_text_token_ids, vec![11, 248_053, 248_054, 12]);
        assert_eq!(plan.row_source_map[0], 0);
        assert_eq!(plan.row_source_map[1], 1);
        assert_eq!(plan.row_source_map[2], QWEN36_IMAGE_ROW_SOURCE_FLAG);
        assert_eq!(plan.row_source_map[5], QWEN36_IMAGE_ROW_SOURCE_FLAG | 3);
        assert_eq!(plan.row_source_map[6..], [2, 3, 0]);
        assert_eq!(plan.position_ids[0], vec![0, 1, 2, 2, 2, 2, 4, 5, 6]);
        assert_eq!(plan.position_ids[1], vec![0, 1, 2, 2, 3, 3, 4, 5, 6]);
        assert_eq!(plan.position_ids[2], vec![0, 1, 2, 3, 2, 3, 4, 5, 6]);
        assert_eq!(plan.causal_positions, (0..9).collect::<Vec<_>>());
        assert_eq!(plan.rope_delta, -2);
        assert_eq!(plan.rotary_cos.len(), 9 * QWEN36_TEXT_ROPE_HALF_DIM);
        assert_eq!(plan.rotary_sin.len(), 9 * QWEN36_TEXT_ROPE_HALF_DIM);
        assert_ne!(plan.fingerprint_sha256, [0; 32]);
        let (logical_position, cosine, sine) = plan.decode_rotary(9).unwrap();
        assert_eq!(logical_position, 7);
        assert_eq!(cosine.len(), 32);
        assert_eq!(sine.len(), 32);
        assert_eq!(cosine[0], 7.0f32.cos());
        assert_eq!(sine[0], 7.0f32.sin());
    }

    #[test]
    fn deduplicates_text_rows_without_collapsing_sequence_rows() {
        let plan = Qwen36MultimodalPromptPlan::bind_single_image(
            &prompt(),
            Qwen36ImageGrid {
                temporal: 1,
                height: 4,
                width: 4,
            },
        )
        .unwrap();
        assert_eq!(plan.token_ids.len(), 9);
        assert_eq!(plan.unique_text_token_ids.len(), 4);
        assert_eq!(plan.row_source_map.len(), 9);
        assert_eq!(plan.row_source_map[0], plan.row_source_map[8]);
    }

    #[test]
    fn rejects_wrong_placeholder_count() {
        let mut tokens = prompt();
        tokens.remove(3);
        assert_eq!(
            Qwen36MultimodalPromptPlan::bind_single_image(
                &tokens,
                Qwen36ImageGrid {
                    temporal: 1,
                    height: 4,
                    width: 4,
                },
            )
            .unwrap_err(),
            Qwen36PromptPlanError::ImageRowCountMismatch {
                actual: 3,
                expected: 4,
            }
        );
    }

    #[test]
    fn rejects_noncontiguous_placeholders_and_missing_boundaries() {
        let mut tokens = prompt();
        tokens[3] = 13;
        tokens.push(QWEN36_IMAGE_TOKEN_ID);
        assert_eq!(
            Qwen36MultimodalPromptPlan::bind_single_image(
                &tokens,
                Qwen36ImageGrid {
                    temporal: 1,
                    height: 4,
                    width: 4,
                },
            )
            .unwrap_err(),
            Qwen36PromptPlanError::ImagePlaceholderNotContiguous
        );

        let mut tokens = prompt();
        tokens[1] = 13;
        assert_eq!(
            Qwen36MultimodalPromptPlan::bind_single_image(
                &tokens,
                Qwen36ImageGrid {
                    temporal: 1,
                    height: 4,
                    width: 4,
                },
            )
            .unwrap_err(),
            Qwen36PromptPlanError::ImageBoundaryTokensInvalid
        );
    }

    #[test]
    fn fingerprint_changes_with_prompt_or_geometry() {
        let base = Qwen36MultimodalPromptPlan::bind_single_image(
            &prompt(),
            Qwen36ImageGrid {
                temporal: 1,
                height: 4,
                width: 4,
            },
        )
        .unwrap();
        let mut changed_prompt = prompt();
        changed_prompt[0] = 14;
        let changed = Qwen36MultimodalPromptPlan::bind_single_image(
            &changed_prompt,
            Qwen36ImageGrid {
                temporal: 1,
                height: 4,
                width: 4,
            },
        )
        .unwrap();
        assert_ne!(base.fingerprint_sha256, changed.fingerprint_sha256);
    }
}
