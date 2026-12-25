use rayon::prelude::*;
use std::fmt;

pub const Q1_BLOCK_VALUES: usize = 128;
pub const Q1_BLOCK_BYTES: usize = 18;

#[cfg(target_arch = "x86_64")]
const fn q1_sign8_table() -> [[f32; 8]; 256] {
    let mut table = [[-1.0; 8]; 256];
    let mut byte = 0usize;
    while byte < 256 {
        let mut bit = 0usize;
        while bit < 8 {
            if byte & (1 << bit) != 0 {
                table[byte][bit] = 1.0;
            }
            bit += 1;
        }
        byte += 1;
    }
    table
}

#[cfg(target_arch = "x86_64")]
const Q1_SIGN8: [[f32; 8]; 256] = q1_sign8_table();

#[cfg(target_arch = "aarch64")]
const fn q1_sign_mask4_table() -> [[u32; 4]; 16] {
    let mut table = [[0x8000_0000; 4]; 16];
    let mut nibble = 0usize;
    while nibble < table.len() {
        let mut bit = 0usize;
        while bit < table[nibble].len() {
            if nibble & (1 << bit) != 0 {
                table[nibble][bit] = 0;
            }
            bit += 1;
        }
        nibble += 1;
    }
    table
}

#[cfg(target_arch = "aarch64")]
const Q1_SIGN_MASK4: [[u32; 4]; 16] = q1_sign_mask4_table();

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HostQ1ProjectionError {
    EmptyShape,
    InputDimensionNotBlockAligned(usize),
    InputLengthMismatch {
        actual: usize,
        expected: usize,
    },
    OutputLengthMismatch {
        actual: usize,
        expected: usize,
    },
    PayloadLengthOverflow,
    PayloadLengthMismatch {
        actual: usize,
        expected: usize,
    },
    ProjectionGroupLengthMismatch {
        payloads: usize,
        outputs: usize,
    },
    FfnScratchLengthMismatch {
        gate: usize,
        up: usize,
        expected: usize,
    },
    Aarch64Fp16Unavailable,
    Avx2Unavailable,
    Avx512Unavailable,
}

impl fmt::Display for HostQ1ProjectionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for HostQ1ProjectionError {}

#[derive(Debug)]
pub struct HostQ1ProjectionGroup {
    values: Vec<f32>,
    offsets: Vec<usize>,
}

impl HostQ1ProjectionGroup {
    fn from_scattered(outputs: Vec<Vec<f32>>) -> Self {
        let mut offsets = Vec::with_capacity(outputs.len() + 1);
        offsets.push(0);
        let total_values = outputs.iter().map(Vec::len).sum();
        let mut values = Vec::with_capacity(total_values);
        for output in outputs {
            values.extend_from_slice(&output);
            offsets.push(values.len());
        }
        Self { values, offsets }
    }

    pub fn projection_count(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    pub fn projection(&self, index: usize) -> Option<&[f32]> {
        let start = *self.offsets.get(index)?;
        let end = *self.offsets.get(index + 1)?;
        self.values.get(start..end)
    }

    pub fn total_values(&self) -> usize {
        self.values.len()
    }
}

pub const fn host_q1_backend_id() -> &'static str {
    if cfg!(target_arch = "aarch64") {
        "rust_cpu_mmap_q1_aarch64_neon_direct_projection_no_torch"
    } else {
        "rust_cpu_mmap_q1_direct_projection_no_torch"
    }
}

/// Decode one or more physical Q1_0 blocks without materializing any adjacent
/// tensor rows. Embedding lookup uses this narrow primitive so a token touches
/// only its packed source row.
pub fn decode_host_q1_0(
    payload: &[u8],
    value_count: usize,
) -> Result<Vec<f32>, HostQ1ProjectionError> {
    if value_count == 0 {
        return Err(HostQ1ProjectionError::EmptyShape);
    }
    if value_count % Q1_BLOCK_VALUES != 0 {
        return Err(HostQ1ProjectionError::InputDimensionNotBlockAligned(
            value_count,
        ));
    }
    let expected_payload = value_count
        .checked_div(Q1_BLOCK_VALUES)
        .and_then(|blocks| blocks.checked_mul(Q1_BLOCK_BYTES))
        .ok_or(HostQ1ProjectionError::PayloadLengthOverflow)?;
    if payload.len() != expected_payload {
        return Err(HostQ1ProjectionError::PayloadLengthMismatch {
            actual: payload.len(),
            expected: expected_payload,
        });
    }
    let mut output = Vec::with_capacity(value_count);
    for block in payload.chunks_exact(Q1_BLOCK_BYTES) {
        let scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        for index in 0..Q1_BLOCK_VALUES {
            let bit = (block[2 + index / 8] >> (index % 8)) & 1;
            output.push(if bit == 0 { -scale } else { scale });
        }
    }
    Ok(output)
}

/// Execute the physical Bonsai/Qwen Q1_0 row layout without materializing a
/// dense weight matrix. Source identity and mmap ownership remain with the
/// caller; this primitive crate owns the exact packed arithmetic.
pub fn project_host_q1_0(
    payload: &[u8],
    input: &[f32],
    rows: usize,
    input_dim: usize,
    output_dim: usize,
) -> Result<Vec<f32>, HostQ1ProjectionError> {
    let output_len =
        rows.checked_mul(output_dim)
            .ok_or(HostQ1ProjectionError::OutputLengthMismatch {
                actual: 0,
                expected: usize::MAX,
            })?;
    let mut output = vec![0.0f32; output_len];
    project_host_q1_0_into(payload, input, &mut output, rows, input_dim, output_dim)?;
    Ok(output)
}

/// Execute directly into a caller-owned result buffer. This is the stable
/// primitive-module path and avoids a second allocation and copy at the ABI
/// boundary.
pub fn project_host_q1_0_into(
    payload: &[u8],
    input: &[f32],
    output: &mut [f32],
    rows: usize,
    input_dim: usize,
    output_dim: usize,
) -> Result<(), HostQ1ProjectionError> {
    validate_projection_shape(payload, input, output, rows, input_dim, output_dim)?;

    #[cfg(not(target_arch = "aarch64"))]
    let input_block_sums = q1_input_block_sums(input);

    project_host_q1_0_into_prepared(
        payload,
        input,
        output,
        input_dim,
        output_dim,
        #[cfg(not(target_arch = "aarch64"))]
        &input_block_sums,
    );
    Ok(())
}

/// Experimental x86 AVX2 projection. This is an explicit canary API because
/// SIMD reduction changes floating-point accumulation order; the scalar route
/// remains authoritative until model-level numerical and quality gates pass.
#[cfg(target_arch = "x86_64")]
pub fn project_host_q1_0_avx2(
    payload: &[u8],
    input: &[f32],
    rows: usize,
    input_dim: usize,
    output_dim: usize,
) -> Result<Vec<f32>, HostQ1ProjectionError> {
    if !std::is_x86_feature_detected!("avx2") {
        return Err(HostQ1ProjectionError::Avx2Unavailable);
    }
    let output_len =
        rows.checked_mul(output_dim)
            .ok_or(HostQ1ProjectionError::OutputLengthMismatch {
                actual: 0,
                expected: usize::MAX,
            })?;
    let mut output = vec![0.0f32; output_len];
    validate_projection_shape(payload, input, &output, rows, input_dim, output_dim)?;
    unsafe {
        project_host_q1_0_into_avx2_unchecked(payload, input, &mut output, input_dim, output_dim);
    }
    Ok(output)
}

/// Experimental x86 AVX-512 projection. Like the AVX2 candidate, this is an
/// explicit API because its reduction order differs from the scalar route.
#[cfg(target_arch = "x86_64")]
pub fn project_host_q1_0_avx512(
    payload: &[u8],
    input: &[f32],
    rows: usize,
    input_dim: usize,
    output_dim: usize,
) -> Result<Vec<f32>, HostQ1ProjectionError> {
    if !std::is_x86_feature_detected!("avx512f") {
        return Err(HostQ1ProjectionError::Avx512Unavailable);
    }
    let output_len =
        rows.checked_mul(output_dim)
            .ok_or(HostQ1ProjectionError::OutputLengthMismatch {
                actual: 0,
                expected: usize::MAX,
            })?;
    let mut output = vec![0.0f32; output_len];
    validate_projection_shape(payload, input, &output, rows, input_dim, output_dim)?;
    unsafe {
        project_host_q1_0_into_avx512_unchecked(payload, input, &mut output, input_dim, output_dim);
    }
    Ok(output)
}

/// AVX-512 projection that evaluates adjacent output rows together so each
/// input-vector load feeds two independent accumulators. Output order and each
/// accumulator's established block/lane reduction order remain unchanged.
#[cfg(target_arch = "x86_64")]
pub fn project_host_q1_0_avx512_row_pair(
    payload: &[u8],
    input: &[f32],
    rows: usize,
    input_dim: usize,
    output_dim: usize,
) -> Result<Vec<f32>, HostQ1ProjectionError> {
    if !std::is_x86_feature_detected!("avx512f") {
        return Err(HostQ1ProjectionError::Avx512Unavailable);
    }
    if output_dim % 2 != 0 {
        return project_host_q1_0_avx512(payload, input, rows, input_dim, output_dim);
    }
    let output_len =
        rows.checked_mul(output_dim)
            .ok_or(HostQ1ProjectionError::OutputLengthMismatch {
                actual: 0,
                expected: usize::MAX,
            })?;
    let mut output = vec![0.0f32; output_len];
    validate_projection_shape(payload, input, &output, rows, input_dim, output_dim)?;
    unsafe {
        project_host_q1_0_into_avx512_row_pair_unchecked(
            payload,
            input,
            &mut output,
            input_dim,
            output_dim,
        );
    }
    Ok(output)
}

/// Row-pair projection with native half-to-single conversion for static Q1
/// block scales. Dot products and ordered f32 accumulation are unchanged.
#[cfg(target_arch = "x86_64")]
pub fn project_host_q1_0_avx512_row_pair_f16c(
    payload: &[u8],
    input: &[f32],
    rows: usize,
    input_dim: usize,
    output_dim: usize,
) -> Result<Vec<f32>, HostQ1ProjectionError> {
    if !std::is_x86_feature_detected!("avx512f") {
        return Err(HostQ1ProjectionError::Avx512Unavailable);
    }
    if !std::is_x86_feature_detected!("f16c") || output_dim % 2 != 0 {
        return project_host_q1_0_avx512_row_pair(payload, input, rows, input_dim, output_dim);
    }
    let output_len =
        rows.checked_mul(output_dim)
            .ok_or(HostQ1ProjectionError::OutputLengthMismatch {
                actual: 0,
                expected: usize::MAX,
            })?;
    let mut output = vec![0.0f32; output_len];
    validate_projection_shape(payload, input, &output, rows, input_dim, output_dim)?;
    unsafe {
        project_host_q1_0_into_avx512_row_pair_f16c_unchecked::<false, true>(
            payload,
            input,
            &mut output,
            input_dim,
            output_dim,
        );
    }
    Ok(output)
}

/// Execute several independent Q1 projections that consume the same input.
/// Input-block preparation is performed exactly once while each projection
/// retains the single-projection accumulation order and caller-owned output.
pub fn project_host_q1_0_group_into(
    payloads: &[&[u8]],
    input: &[f32],
    outputs: &mut [&mut [f32]],
    rows: usize,
    input_dim: usize,
    output_dims: &[usize],
) -> Result<(), HostQ1ProjectionError> {
    if payloads.is_empty() || payloads.len() != outputs.len() || payloads.len() != output_dims.len()
    {
        return Err(HostQ1ProjectionError::ProjectionGroupLengthMismatch {
            payloads: payloads.len(),
            outputs: outputs.len(),
        });
    }
    for ((payload, output), output_dim) in payloads
        .iter()
        .zip(outputs.iter())
        .zip(output_dims.iter().copied())
    {
        validate_projection_shape(payload, input, output, rows, input_dim, output_dim)?;
    }

    #[cfg(not(target_arch = "aarch64"))]
    let input_block_sums = q1_input_block_sums(input);

    for ((payload, output), output_dim) in payloads
        .iter()
        .zip(outputs.iter_mut())
        .zip(output_dims.iter().copied())
    {
        project_host_q1_0_into_prepared(
            payload,
            input,
            output,
            input_dim,
            output_dim,
            #[cfg(not(target_arch = "aarch64"))]
            &input_block_sums,
        );
    }
    Ok(())
}

/// Execute an independent Q1 projection group in one AVX-512 row wave. Each
/// output keeps the single-projection reduction order; only Rayon admission is
/// shared across the group.
#[cfg(target_arch = "x86_64")]
pub fn project_host_q1_0_group_avx512(
    payloads: &[&[u8]],
    input: &[f32],
    rows: usize,
    input_dim: usize,
    output_dims: &[usize],
) -> Result<Vec<Vec<f32>>, HostQ1ProjectionError> {
    if !std::is_x86_feature_detected!("avx512f") {
        return Err(HostQ1ProjectionError::Avx512Unavailable);
    }
    if payloads.is_empty() || payloads.len() != output_dims.len() {
        return Err(HostQ1ProjectionError::ProjectionGroupLengthMismatch {
            payloads: payloads.len(),
            outputs: output_dims.len(),
        });
    }

    let mut outputs = Vec::with_capacity(output_dims.len());
    let mut offsets = Vec::with_capacity(output_dims.len() + 1);
    offsets.push(0usize);
    for (payload, output_dim) in payloads.iter().zip(output_dims.iter().copied()) {
        let output_len =
            rows.checked_mul(output_dim)
                .ok_or(HostQ1ProjectionError::OutputLengthMismatch {
                    actual: 0,
                    expected: usize::MAX,
                })?;
        let output = vec![0.0f32; output_len];
        validate_projection_shape(payload, input, &output, rows, input_dim, output_dim)?;
        let next = offsets
            .last()
            .copied()
            .unwrap_or(0)
            .checked_add(output_len)
            .ok_or(HostQ1ProjectionError::OutputLengthMismatch {
                actual: 0,
                expected: usize::MAX,
            })?;
        offsets.push(next);
        outputs.push(output);
    }

    let mut combined = vec![0.0f32; offsets.last().copied().unwrap_or(0)];
    unsafe {
        project_host_q1_0_group_avx512_unchecked(
            payloads,
            input,
            &mut combined,
            input_dim,
            output_dims,
            &offsets,
        );
    }
    for (index, output) in outputs.iter_mut().enumerate() {
        output.copy_from_slice(&combined[offsets[index]..offsets[index + 1]]);
    }
    Ok(outputs)
}

/// Grouped AVX-512 projection with adjacent output-row pairing inside each
/// projection role. Projection boundaries and result buffers remain distinct;
/// only input loading and Rayon work-item admission are shared by each pair.
#[cfg(target_arch = "x86_64")]
pub fn project_host_q1_0_group_avx512_row_pair(
    payloads: &[&[u8]],
    input: &[f32],
    rows: usize,
    input_dim: usize,
    output_dims: &[usize],
) -> Result<Vec<Vec<f32>>, HostQ1ProjectionError> {
    if !std::is_x86_feature_detected!("avx512f") {
        return Err(HostQ1ProjectionError::Avx512Unavailable);
    }
    if payloads.is_empty() || payloads.len() != output_dims.len() {
        return Err(HostQ1ProjectionError::ProjectionGroupLengthMismatch {
            payloads: payloads.len(),
            outputs: output_dims.len(),
        });
    }
    if output_dims.iter().any(|output_dim| output_dim % 2 != 0) {
        return project_host_q1_0_group_avx512(payloads, input, rows, input_dim, output_dims);
    }

    let mut outputs = Vec::with_capacity(output_dims.len());
    let mut offsets = Vec::with_capacity(output_dims.len() + 1);
    let mut pair_offsets = Vec::with_capacity(output_dims.len() + 1);
    offsets.push(0usize);
    pair_offsets.push(0usize);
    for (payload, output_dim) in payloads.iter().zip(output_dims.iter().copied()) {
        let output_len =
            rows.checked_mul(output_dim)
                .ok_or(HostQ1ProjectionError::OutputLengthMismatch {
                    actual: 0,
                    expected: usize::MAX,
                })?;
        let output = vec![0.0f32; output_len];
        validate_projection_shape(payload, input, &output, rows, input_dim, output_dim)?;
        offsets.push(
            offsets
                .last()
                .copied()
                .unwrap_or(0)
                .checked_add(output_len)
                .ok_or(HostQ1ProjectionError::OutputLengthMismatch {
                    actual: 0,
                    expected: usize::MAX,
                })?,
        );
        pair_offsets.push(
            pair_offsets
                .last()
                .copied()
                .unwrap_or(0)
                .checked_add(output_len / 2)
                .ok_or(HostQ1ProjectionError::OutputLengthMismatch {
                    actual: 0,
                    expected: usize::MAX,
                })?,
        );
        outputs.push(output);
    }

    let mut combined = vec![0.0f32; offsets.last().copied().unwrap_or(0)];
    unsafe {
        project_host_q1_0_group_avx512_row_pair_unchecked(
            payloads,
            input,
            &mut combined,
            input_dim,
            output_dims,
            &pair_offsets,
        );
    }
    for (index, output) in outputs.iter_mut().enumerate() {
        output.copy_from_slice(&combined[offsets[index]..offsets[index + 1]]);
    }
    Ok(outputs)
}

/// Grouped row-pair projection with native half-to-single conversion for Q1
/// scales. Projection boundaries and the shared Rayon admission remain exact.
#[cfg(target_arch = "x86_64")]
pub fn project_host_q1_0_group_avx512_row_pair_f16c(
    payloads: &[&[u8]],
    input: &[f32],
    rows: usize,
    input_dim: usize,
    output_dims: &[usize],
) -> Result<Vec<Vec<f32>>, HostQ1ProjectionError> {
    if !std::is_x86_feature_detected!("avx512f") {
        return Err(HostQ1ProjectionError::Avx512Unavailable);
    }
    if !std::is_x86_feature_detected!("f16c")
        || output_dims.iter().any(|output_dim| output_dim % 2 != 0)
    {
        return project_host_q1_0_group_avx512_row_pair(
            payloads,
            input,
            rows,
            input_dim,
            output_dims,
        );
    }
    if payloads.is_empty() || payloads.len() != output_dims.len() {
        return Err(HostQ1ProjectionError::ProjectionGroupLengthMismatch {
            payloads: payloads.len(),
            outputs: output_dims.len(),
        });
    }

    let mut outputs = Vec::with_capacity(output_dims.len());
    let mut offsets = Vec::with_capacity(output_dims.len() + 1);
    let mut pair_offsets = Vec::with_capacity(output_dims.len() + 1);
    offsets.push(0usize);
    pair_offsets.push(0usize);
    for (payload, output_dim) in payloads.iter().zip(output_dims.iter().copied()) {
        let output_len =
            rows.checked_mul(output_dim)
                .ok_or(HostQ1ProjectionError::OutputLengthMismatch {
                    actual: 0,
                    expected: usize::MAX,
                })?;
        let output = vec![0.0f32; output_len];
        validate_projection_shape(payload, input, &output, rows, input_dim, output_dim)?;
        offsets.push(
            offsets
                .last()
                .copied()
                .unwrap_or(0)
                .checked_add(output_len)
                .ok_or(HostQ1ProjectionError::OutputLengthMismatch {
                    actual: 0,
                    expected: usize::MAX,
                })?,
        );
        pair_offsets.push(
            pair_offsets
                .last()
                .copied()
                .unwrap_or(0)
                .checked_add(output_len / 2)
                .ok_or(HostQ1ProjectionError::OutputLengthMismatch {
                    actual: 0,
                    expected: usize::MAX,
                })?,
        );
        outputs.push(output);
    }

    let mut combined = vec![0.0f32; offsets.last().copied().unwrap_or(0)];
    unsafe {
        project_host_q1_0_group_avx512_row_pair_f16c_unchecked::<true>(
            payloads,
            input,
            &mut combined,
            input_dim,
            output_dims,
            &pair_offsets,
        );
    }
    for (index, output) in outputs.iter_mut().enumerate() {
        output.copy_from_slice(&combined[offsets[index]..offsets[index + 1]]);
    }
    Ok(outputs)
}

/// Prompt-prefill AVX-512 projection that keeps one packed output row hot
/// while evaluating every input row. Each scalar result retains the exact
/// single-row reduction order; only the traversal and final layout scatter
/// differ from the row-major implementation.
#[cfg(target_arch = "x86_64")]
pub fn project_host_q1_0_avx512_output_major_into(
    payload: &[u8],
    input: &[f32],
    output: &mut [f32],
    rows: usize,
    input_dim: usize,
    output_dim: usize,
) -> Result<(), HostQ1ProjectionError> {
    if !std::is_x86_feature_detected!("avx512f") {
        return Err(HostQ1ProjectionError::Avx512Unavailable);
    }
    validate_projection_shape(payload, input, output, rows, input_dim, output_dim)?;
    unsafe {
        project_host_q1_0_into_avx512_output_major_unchecked(
            payload, input, output, rows, input_dim, output_dim,
        );
    }
    Ok(())
}

#[cfg(target_arch = "x86_64")]
pub fn project_host_q1_0_avx512_output_major(
    payload: &[u8],
    input: &[f32],
    rows: usize,
    input_dim: usize,
    output_dim: usize,
) -> Result<Vec<f32>, HostQ1ProjectionError> {
    let output_len =
        rows.checked_mul(output_dim)
            .ok_or(HostQ1ProjectionError::OutputLengthMismatch {
                actual: 0,
                expected: usize::MAX,
            })?;
    let mut output = vec![0.0f32; output_len];
    project_host_q1_0_avx512_output_major_into(
        payload,
        input,
        &mut output,
        rows,
        input_dim,
        output_dim,
    )?;
    Ok(output)
}

/// Grouped form of the output-major prompt projection. A single Rayon wave
/// owns every projected output column across all roles in the group.
#[cfg(target_arch = "x86_64")]
pub fn project_host_q1_0_group_avx512_output_major(
    payloads: &[&[u8]],
    input: &[f32],
    rows: usize,
    input_dim: usize,
    output_dims: &[usize],
) -> Result<Vec<Vec<f32>>, HostQ1ProjectionError> {
    if !std::is_x86_feature_detected!("avx512f") {
        return Err(HostQ1ProjectionError::Avx512Unavailable);
    }
    if payloads.is_empty() || payloads.len() != output_dims.len() {
        return Err(HostQ1ProjectionError::ProjectionGroupLengthMismatch {
            payloads: payloads.len(),
            outputs: output_dims.len(),
        });
    }

    let mut outputs = Vec::with_capacity(output_dims.len());
    let mut column_offsets = Vec::with_capacity(output_dims.len() + 1);
    column_offsets.push(0usize);
    for (payload, output_dim) in payloads.iter().zip(output_dims.iter().copied()) {
        let output_len =
            rows.checked_mul(output_dim)
                .ok_or(HostQ1ProjectionError::OutputLengthMismatch {
                    actual: 0,
                    expected: usize::MAX,
                })?;
        let output = vec![0.0f32; output_len];
        validate_projection_shape(payload, input, &output, rows, input_dim, output_dim)?;
        column_offsets.push(
            column_offsets
                .last()
                .copied()
                .unwrap_or(0)
                .checked_add(output_dim)
                .ok_or(HostQ1ProjectionError::OutputLengthMismatch {
                    actual: 0,
                    expected: usize::MAX,
                })?,
        );
        outputs.push(output);
    }

    let total_columns = column_offsets.last().copied().unwrap_or(0);
    let mut column_major = vec![0.0f32; rows.saturating_mul(total_columns)];
    unsafe {
        project_host_q1_0_group_avx512_output_major_unchecked(
            payloads,
            input,
            &mut column_major,
            rows,
            input_dim,
            output_dims,
            &column_offsets,
        );
    }
    for (projection, output) in outputs.iter_mut().enumerate() {
        let output_dim = output_dims[projection];
        let column_base = column_offsets[projection];
        output
            .par_chunks_mut(output_dim)
            .enumerate()
            .for_each(|(row, row_output)| {
                for (output_row, dst) in row_output.iter_mut().enumerate() {
                    *dst = column_major[(column_base + output_row) * rows + row];
                }
            });
    }
    Ok(outputs)
}

/// Prompt-prefill AArch64 projection that keeps one packed output row hot
/// while it is applied to every prompt row. Each dot product retains the
/// authoritative NEON accumulation order and writes directly to row-major
/// caller storage.
#[cfg(target_arch = "aarch64")]
pub fn project_host_q1_0_aarch64_output_major_into(
    payload: &[u8],
    input: &[f32],
    output: &mut [f32],
    rows: usize,
    input_dim: usize,
    output_dim: usize,
) -> Result<(), HostQ1ProjectionError> {
    validate_projection_shape(payload, input, output, rows, input_dim, output_dim)?;
    project_host_q1_0_into_aarch64_output_major_unchecked::<false>(
        payload, input, output, rows, input_dim, output_dim,
    );
    Ok(())
}

/// AArch64 output-major prompt projection with hardware FP16 conversion for
/// packed block scales. Runtime admission must bind this to an FP16-capable CPU.
#[cfg(target_arch = "aarch64")]
pub fn project_host_q1_0_aarch64_output_major_fp16_into(
    payload: &[u8],
    input: &[f32],
    output: &mut [f32],
    rows: usize,
    input_dim: usize,
    output_dim: usize,
) -> Result<(), HostQ1ProjectionError> {
    if !std::arch::is_aarch64_feature_detected!("fp16") {
        return Err(HostQ1ProjectionError::Aarch64Fp16Unavailable);
    }
    validate_projection_shape(payload, input, output, rows, input_dim, output_dim)?;
    project_host_q1_0_into_aarch64_output_major_unchecked::<true>(
        payload, input, output, rows, input_dim, output_dim,
    );
    Ok(())
}

#[cfg(target_arch = "aarch64")]
pub fn project_host_q1_0_aarch64_output_major(
    payload: &[u8],
    input: &[f32],
    rows: usize,
    input_dim: usize,
    output_dim: usize,
) -> Result<Vec<f32>, HostQ1ProjectionError> {
    let output_len =
        rows.checked_mul(output_dim)
            .ok_or(HostQ1ProjectionError::OutputLengthMismatch {
                actual: 0,
                expected: usize::MAX,
            })?;
    let mut output = vec![0.0f32; output_len];
    project_host_q1_0_aarch64_output_major_into(
        payload,
        input,
        &mut output,
        rows,
        input_dim,
        output_dim,
    )?;
    Ok(output)
}

#[cfg(target_arch = "aarch64")]
pub fn project_host_q1_0_aarch64_output_major_fp16(
    payload: &[u8],
    input: &[f32],
    rows: usize,
    input_dim: usize,
    output_dim: usize,
) -> Result<Vec<f32>, HostQ1ProjectionError> {
    let output_len =
        rows.checked_mul(output_dim)
            .ok_or(HostQ1ProjectionError::OutputLengthMismatch {
                actual: 0,
                expected: usize::MAX,
            })?;
    let mut output = vec![0.0f32; output_len];
    project_host_q1_0_aarch64_output_major_fp16_into(
        payload,
        input,
        &mut output,
        rows,
        input_dim,
        output_dim,
    )?;
    Ok(output)
}

/// AArch64 prompt projection that evaluates two output columns and two input
/// rows per inner body while preserving each result's Q1 block reduction order.
#[cfg(target_arch = "aarch64")]
pub fn project_host_q1_0_aarch64_output_pair_input_pair_fp16(
    payload: &[u8],
    input: &[f32],
    rows: usize,
    input_dim: usize,
    output_dim: usize,
) -> Result<Vec<f32>, HostQ1ProjectionError> {
    if !std::arch::is_aarch64_feature_detected!("fp16") {
        return Err(HostQ1ProjectionError::Aarch64Fp16Unavailable);
    }
    let output_len =
        rows.checked_mul(output_dim)
            .ok_or(HostQ1ProjectionError::OutputLengthMismatch {
                actual: 0,
                expected: usize::MAX,
            })?;
    let mut output = vec![0.0f32; output_len];
    validate_projection_shape(payload, input, &output, rows, input_dim, output_dim)?;
    project_host_q1_0_into_aarch64_output_pair_input_pair_unchecked::<true>(
        payload,
        input,
        &mut output,
        rows,
        input_dim,
        output_dim,
    );
    Ok(output)
}

/// Grouped AArch64 prompt projection. Rayon owns disjoint output columns
/// across all roles while every column reuses its packed weights across rows.
#[cfg(target_arch = "aarch64")]
pub fn project_host_q1_0_group_aarch64_output_major(
    payloads: &[&[u8]],
    input: &[f32],
    rows: usize,
    input_dim: usize,
    output_dims: &[usize],
) -> Result<Vec<Vec<f32>>, HostQ1ProjectionError> {
    if payloads.is_empty() || payloads.len() != output_dims.len() {
        return Err(HostQ1ProjectionError::ProjectionGroupLengthMismatch {
            payloads: payloads.len(),
            outputs: output_dims.len(),
        });
    }

    let mut outputs = Vec::with_capacity(output_dims.len());
    let mut column_offsets = Vec::with_capacity(output_dims.len() + 1);
    column_offsets.push(0usize);
    for (payload, output_dim) in payloads.iter().zip(output_dims.iter().copied()) {
        let output_len =
            rows.checked_mul(output_dim)
                .ok_or(HostQ1ProjectionError::OutputLengthMismatch {
                    actual: 0,
                    expected: usize::MAX,
                })?;
        let output = vec![0.0f32; output_len];
        validate_projection_shape(payload, input, &output, rows, input_dim, output_dim)?;
        column_offsets.push(
            column_offsets
                .last()
                .copied()
                .unwrap_or(0)
                .checked_add(output_dim)
                .ok_or(HostQ1ProjectionError::OutputLengthMismatch {
                    actual: 0,
                    expected: usize::MAX,
                })?,
        );
        outputs.push(output);
    }

    let output_addresses = outputs
        .iter_mut()
        .map(|output| output.as_mut_ptr() as usize)
        .collect::<Vec<_>>();
    project_host_q1_0_group_aarch64_output_major_unchecked::<false, 1>(
        payloads,
        input,
        &output_addresses,
        rows,
        input_dim,
        output_dims,
        &column_offsets,
    );
    Ok(outputs)
}

/// Grouped AArch64 output-major prompt projection with hardware FP16 scale
/// conversion. All grouped outputs preserve their established accumulation order.
#[cfg(target_arch = "aarch64")]
pub fn project_host_q1_0_group_aarch64_output_major_fp16(
    payloads: &[&[u8]],
    input: &[f32],
    rows: usize,
    input_dim: usize,
    output_dims: &[usize],
) -> Result<Vec<Vec<f32>>, HostQ1ProjectionError> {
    if !std::arch::is_aarch64_feature_detected!("fp16") {
        return Err(HostQ1ProjectionError::Aarch64Fp16Unavailable);
    }
    if payloads.is_empty() || payloads.len() != output_dims.len() {
        return Err(HostQ1ProjectionError::ProjectionGroupLengthMismatch {
            payloads: payloads.len(),
            outputs: output_dims.len(),
        });
    }

    let mut outputs = Vec::with_capacity(output_dims.len());
    let mut column_offsets = Vec::with_capacity(output_dims.len() + 1);
    column_offsets.push(0usize);
    for (payload, output_dim) in payloads.iter().zip(output_dims.iter().copied()) {
        let output_len =
            rows.checked_mul(output_dim)
                .ok_or(HostQ1ProjectionError::OutputLengthMismatch {
                    actual: 0,
                    expected: usize::MAX,
                })?;
        let output = vec![0.0f32; output_len];
        validate_projection_shape(payload, input, &output, rows, input_dim, output_dim)?;
        column_offsets.push(
            column_offsets
                .last()
                .copied()
                .unwrap_or(0)
                .checked_add(output_dim)
                .ok_or(HostQ1ProjectionError::OutputLengthMismatch {
                    actual: 0,
                    expected: usize::MAX,
                })?,
        );
        outputs.push(output);
    }

    let output_addresses = outputs
        .iter_mut()
        .map(|output| output.as_mut_ptr() as usize)
        .collect::<Vec<_>>();
    project_host_q1_0_group_aarch64_output_major_unchecked::<true, 1>(
        payloads,
        input,
        &output_addresses,
        rows,
        input_dim,
        output_dims,
        &column_offsets,
    );
    Ok(outputs)
}

/// Grouped AArch64 output-major prompt projection that shares each packed Q1
/// block across two input rows. Every row retains its established reduction
/// order and an odd final row uses the qualified single-row body.
#[cfg(target_arch = "aarch64")]
pub fn project_host_q1_0_group_aarch64_output_major_fp16_input_pair(
    payloads: &[&[u8]],
    input: &[f32],
    rows: usize,
    input_dim: usize,
    output_dims: &[usize],
) -> Result<Vec<Vec<f32>>, HostQ1ProjectionError> {
    if !std::arch::is_aarch64_feature_detected!("fp16") {
        return Err(HostQ1ProjectionError::Aarch64Fp16Unavailable);
    }
    if payloads.is_empty() || payloads.len() != output_dims.len() {
        return Err(HostQ1ProjectionError::ProjectionGroupLengthMismatch {
            payloads: payloads.len(),
            outputs: output_dims.len(),
        });
    }

    let mut outputs = Vec::with_capacity(output_dims.len());
    let mut column_offsets = Vec::with_capacity(output_dims.len() + 1);
    column_offsets.push(0usize);
    for (payload, output_dim) in payloads.iter().zip(output_dims.iter().copied()) {
        let output_len =
            rows.checked_mul(output_dim)
                .ok_or(HostQ1ProjectionError::OutputLengthMismatch {
                    actual: 0,
                    expected: usize::MAX,
                })?;
        let output = vec![0.0f32; output_len];
        validate_projection_shape(payload, input, &output, rows, input_dim, output_dim)?;
        column_offsets.push(
            column_offsets
                .last()
                .copied()
                .unwrap_or(0)
                .checked_add(output_dim)
                .ok_or(HostQ1ProjectionError::OutputLengthMismatch {
                    actual: 0,
                    expected: usize::MAX,
                })?,
        );
        outputs.push(output);
    }

    let output_addresses = outputs
        .iter_mut()
        .map(|output| output.as_mut_ptr() as usize)
        .collect::<Vec<_>>();
    project_host_q1_0_group_aarch64_output_major_unchecked::<true, 2>(
        payloads,
        input,
        &output_addresses,
        rows,
        input_dim,
        output_dims,
        &column_offsets,
    );
    Ok(outputs)
}

/// Execute a complete Q1 SwiGLU FFN while retaining gate/up intermediates in
/// caller-owned scratch. A persistent runtime context can therefore reuse the
/// same allocations across blocks and tokens.
#[allow(clippy::too_many_arguments)]
pub fn project_host_q1_0_swiglu_ffn_into(
    gate_payload: &[u8],
    up_payload: &[u8],
    down_payload: &[u8],
    input: &[f32],
    output: &mut [f32],
    gate_scratch: &mut [f32],
    up_scratch: &mut [f32],
    rows: usize,
    hidden_dim: usize,
    ffn_dim: usize,
) -> Result<(), HostQ1ProjectionError> {
    let scratch_len =
        rows.checked_mul(ffn_dim)
            .ok_or(HostQ1ProjectionError::FfnScratchLengthMismatch {
                gate: gate_scratch.len(),
                up: up_scratch.len(),
                expected: usize::MAX,
            })?;
    if gate_scratch.len() != scratch_len || up_scratch.len() != scratch_len {
        return Err(HostQ1ProjectionError::FfnScratchLengthMismatch {
            gate: gate_scratch.len(),
            up: up_scratch.len(),
            expected: scratch_len,
        });
    }
    validate_projection_shape(gate_payload, input, gate_scratch, rows, hidden_dim, ffn_dim)?;
    validate_projection_shape(up_payload, input, up_scratch, rows, hidden_dim, ffn_dim)?;

    {
        let payloads = [gate_payload, up_payload];
        let output_dims = [ffn_dim, ffn_dim];
        let mut outputs = [&mut *gate_scratch, &mut *up_scratch];
        project_host_q1_0_group_into(
            &payloads,
            input,
            &mut outputs,
            rows,
            hidden_dim,
            &output_dims,
        )?;
    }
    gate_scratch
        .par_iter_mut()
        .zip(up_scratch.par_iter())
        .for_each(|(gate, up)| *gate = silu(*gate) * *up);
    project_host_q1_0_into(
        down_payload,
        gate_scratch,
        output,
        rows,
        ffn_dim,
        hidden_dim,
    )
}

/// AArch64 prompt-prefill SwiGLU that reuses each packed gate/up/down row
/// across the prompt while preserving the established NEON reduction order.
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
pub fn project_host_q1_0_swiglu_ffn_aarch64_prompt_output_major_into(
    gate_payload: &[u8],
    up_payload: &[u8],
    down_payload: &[u8],
    input: &[f32],
    output: &mut [f32],
    gate_scratch: &mut [f32],
    up_scratch: &mut [f32],
    rows: usize,
    hidden_dim: usize,
    ffn_dim: usize,
) -> Result<(), HostQ1ProjectionError> {
    project_host_q1_0_swiglu_ffn_aarch64_prompt_output_major_impl::<false, 1, 1>(
        gate_payload,
        up_payload,
        down_payload,
        input,
        output,
        gate_scratch,
        up_scratch,
        rows,
        hidden_dim,
        ffn_dim,
    )
}

/// AArch64 prompt-prefill SwiGLU with hardware FP16 conversion for packed
/// block scales. Runtime admission must still bind this to an FP16-capable CPU.
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
pub fn project_host_q1_0_swiglu_ffn_aarch64_prompt_output_major_fp16_into(
    gate_payload: &[u8],
    up_payload: &[u8],
    down_payload: &[u8],
    input: &[f32],
    output: &mut [f32],
    gate_scratch: &mut [f32],
    up_scratch: &mut [f32],
    rows: usize,
    hidden_dim: usize,
    ffn_dim: usize,
) -> Result<(), HostQ1ProjectionError> {
    if !std::arch::is_aarch64_feature_detected!("fp16") {
        return Err(HostQ1ProjectionError::Aarch64Fp16Unavailable);
    }
    project_host_q1_0_swiglu_ffn_aarch64_prompt_output_major_impl::<true, 1, 1>(
        gate_payload,
        up_payload,
        down_payload,
        input,
        output,
        gate_scratch,
        up_scratch,
        rows,
        hidden_dim,
        ffn_dim,
    )
}

/// AArch64 prompt-prefill SwiGLU with hardware FP16 scale conversion and a
/// paired down projection. Each activated input block is shared by two output
/// rows while each row preserves its established reduction order.
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
pub fn project_host_q1_0_swiglu_ffn_aarch64_prompt_output_major_fp16_down_pair_into(
    gate_payload: &[u8],
    up_payload: &[u8],
    down_payload: &[u8],
    input: &[f32],
    output: &mut [f32],
    gate_scratch: &mut [f32],
    up_scratch: &mut [f32],
    rows: usize,
    hidden_dim: usize,
    ffn_dim: usize,
) -> Result<(), HostQ1ProjectionError> {
    if !std::arch::is_aarch64_feature_detected!("fp16") {
        return Err(HostQ1ProjectionError::Aarch64Fp16Unavailable);
    }
    project_host_q1_0_swiglu_ffn_aarch64_prompt_output_major_impl::<true, 2, 1>(
        gate_payload,
        up_payload,
        down_payload,
        input,
        output,
        gate_scratch,
        up_scratch,
        rows,
        hidden_dim,
        ffn_dim,
    )
}

/// AArch64 prompt-prefill SwiGLU that additionally shares each packed Q1
/// block across two prompt rows. Each row retains its independent block
/// accumulation order; an odd final row uses the established paired-output
/// body.
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
pub fn project_host_q1_0_swiglu_ffn_aarch64_prompt_output_major_fp16_down_pair_input_pair_into(
    gate_payload: &[u8],
    up_payload: &[u8],
    down_payload: &[u8],
    input: &[f32],
    output: &mut [f32],
    gate_scratch: &mut [f32],
    up_scratch: &mut [f32],
    rows: usize,
    hidden_dim: usize,
    ffn_dim: usize,
) -> Result<(), HostQ1ProjectionError> {
    if !std::arch::is_aarch64_feature_detected!("fp16") {
        return Err(HostQ1ProjectionError::Aarch64Fp16Unavailable);
    }
    project_host_q1_0_swiglu_ffn_aarch64_prompt_output_major_impl::<true, 2, 2>(
        gate_payload,
        up_payload,
        down_payload,
        input,
        output,
        gate_scratch,
        up_scratch,
        rows,
        hidden_dim,
        ffn_dim,
    )
}

/// AArch64 prompt-prefill SwiGLU with hardware FP16 scale conversion and a
/// four-output down projection. Each activated input block is shared by four
/// outputs while every output preserves its established reduction order.
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
pub fn project_host_q1_0_swiglu_ffn_aarch64_prompt_output_major_fp16_down_quad_into(
    gate_payload: &[u8],
    up_payload: &[u8],
    down_payload: &[u8],
    input: &[f32],
    output: &mut [f32],
    gate_scratch: &mut [f32],
    up_scratch: &mut [f32],
    rows: usize,
    hidden_dim: usize,
    ffn_dim: usize,
) -> Result<(), HostQ1ProjectionError> {
    if !std::arch::is_aarch64_feature_detected!("fp16") {
        return Err(HostQ1ProjectionError::Aarch64Fp16Unavailable);
    }
    project_host_q1_0_swiglu_ffn_aarch64_prompt_output_major_impl::<true, 4, 1>(
        gate_payload,
        up_payload,
        down_payload,
        input,
        output,
        gate_scratch,
        up_scratch,
        rows,
        hidden_dim,
        ffn_dim,
    )
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
fn project_host_q1_0_swiglu_ffn_aarch64_prompt_output_major_impl<
    const HARDWARE_FP16: bool,
    const DOWN_OUTPUT_TILE: usize,
    const INPUT_ROW_TILE: usize,
>(
    gate_payload: &[u8],
    up_payload: &[u8],
    down_payload: &[u8],
    input: &[f32],
    output: &mut [f32],
    gate_scratch: &mut [f32],
    up_scratch: &mut [f32],
    rows: usize,
    hidden_dim: usize,
    ffn_dim: usize,
) -> Result<(), HostQ1ProjectionError> {
    let scratch_len =
        rows.checked_mul(ffn_dim)
            .ok_or(HostQ1ProjectionError::FfnScratchLengthMismatch {
                gate: gate_scratch.len(),
                up: up_scratch.len(),
                expected: usize::MAX,
            })?;
    if gate_scratch.len() != scratch_len || up_scratch.len() != scratch_len {
        return Err(HostQ1ProjectionError::FfnScratchLengthMismatch {
            gate: gate_scratch.len(),
            up: up_scratch.len(),
            expected: scratch_len,
        });
    }
    validate_projection_shape(gate_payload, input, gate_scratch, rows, hidden_dim, ffn_dim)?;
    validate_projection_shape(up_payload, input, up_scratch, rows, hidden_dim, ffn_dim)?;
    validate_projection_shape(
        down_payload,
        gate_scratch,
        output,
        rows,
        ffn_dim,
        hidden_dim,
    )?;

    if INPUT_ROW_TILE == 2 {
        project_host_q1_0_swiglu_gate_up_aarch64_prompt_output_major_input_pair_unchecked::<
            HARDWARE_FP16,
        >(
            gate_payload,
            up_payload,
            input,
            gate_scratch,
            up_scratch,
            rows,
            hidden_dim,
            ffn_dim,
        );
    } else {
        project_host_q1_0_swiglu_gate_up_aarch64_prompt_output_major_unchecked::<HARDWARE_FP16>(
            gate_payload,
            up_payload,
            input,
            gate_scratch,
            up_scratch,
            rows,
            hidden_dim,
            ffn_dim,
        );
    }
    gate_scratch
        .par_iter_mut()
        .zip(up_scratch.par_iter())
        .for_each(|(gate, up)| *gate = silu(*gate) * *up);
    if DOWN_OUTPUT_TILE == 4 {
        project_host_q1_0_into_aarch64_output_quad_unchecked::<HARDWARE_FP16>(
            down_payload,
            gate_scratch,
            output,
            rows,
            ffn_dim,
            hidden_dim,
        );
    } else if DOWN_OUTPUT_TILE == 2 {
        if INPUT_ROW_TILE == 2 {
            project_host_q1_0_into_aarch64_output_pair_input_pair_unchecked::<HARDWARE_FP16>(
                down_payload,
                gate_scratch,
                output,
                rows,
                ffn_dim,
                hidden_dim,
            );
        } else {
            project_host_q1_0_into_aarch64_output_pair_unchecked::<HARDWARE_FP16>(
                down_payload,
                gate_scratch,
                output,
                rows,
                ffn_dim,
                hidden_dim,
            );
        }
    } else {
        project_host_q1_0_into_aarch64_output_major_unchecked::<HARDWARE_FP16>(
            down_payload,
            gate_scratch,
            output,
            rows,
            ffn_dim,
            hidden_dim,
        );
    }
    Ok(())
}

/// Execute the complete Q1 SwiGLU FFN with an AVX-512 gate/up pair. The pair
/// shares each hidden-state load, retains the independent projection reduction
/// order, and writes only the activated intermediate consumed by down.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
pub fn project_host_q1_0_swiglu_ffn_avx512_into(
    gate_payload: &[u8],
    up_payload: &[u8],
    down_payload: &[u8],
    input: &[f32],
    output: &mut [f32],
    activated_scratch: &mut [f32],
    rows: usize,
    hidden_dim: usize,
    ffn_dim: usize,
) -> Result<(), HostQ1ProjectionError> {
    if !std::is_x86_feature_detected!("avx512f") {
        return Err(HostQ1ProjectionError::Avx512Unavailable);
    }
    validate_projection_shape(
        gate_payload,
        input,
        activated_scratch,
        rows,
        hidden_dim,
        ffn_dim,
    )?;
    validate_projection_shape(
        up_payload,
        input,
        activated_scratch,
        rows,
        hidden_dim,
        ffn_dim,
    )?;
    validate_projection_shape(
        down_payload,
        activated_scratch,
        output,
        rows,
        ffn_dim,
        hidden_dim,
    )?;
    unsafe {
        project_host_q1_0_swiglu_gate_up_avx512_unchecked(
            gate_payload,
            up_payload,
            input,
            activated_scratch,
            hidden_dim,
            ffn_dim,
        );
        project_host_q1_0_into_avx512_unchecked(
            down_payload,
            activated_scratch,
            output,
            ffn_dim,
            hidden_dim,
        );
    }
    Ok(())
}

/// Prompt-prefill AVX-512 SwiGLU FFN that keeps each packed weight row hot
/// across all prompt rows. Gate/up and down remain separate waves because the
/// activated intermediate is a real data dependency. Each scalar dot product
/// preserves the existing AVX-512 reduction order and writes directly into the
/// caller-owned row-major buffers.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
pub fn project_host_q1_0_swiglu_ffn_avx512_prompt_output_major_into(
    gate_payload: &[u8],
    up_payload: &[u8],
    down_payload: &[u8],
    input: &[f32],
    output: &mut [f32],
    activated_scratch: &mut [f32],
    rows: usize,
    hidden_dim: usize,
    ffn_dim: usize,
) -> Result<(), HostQ1ProjectionError> {
    if !std::is_x86_feature_detected!("avx512f") {
        return Err(HostQ1ProjectionError::Avx512Unavailable);
    }
    validate_projection_shape(
        gate_payload,
        input,
        activated_scratch,
        rows,
        hidden_dim,
        ffn_dim,
    )?;
    validate_projection_shape(
        up_payload,
        input,
        activated_scratch,
        rows,
        hidden_dim,
        ffn_dim,
    )?;
    validate_projection_shape(
        down_payload,
        activated_scratch,
        output,
        rows,
        ffn_dim,
        hidden_dim,
    )?;
    unsafe {
        project_host_q1_0_swiglu_gate_up_avx512_prompt_output_major_unchecked(
            gate_payload,
            up_payload,
            input,
            activated_scratch,
            rows,
            hidden_dim,
            ffn_dim,
        );
        project_host_q1_0_into_avx512_prompt_output_major_direct_unchecked(
            down_payload,
            activated_scratch,
            output,
            rows,
            ffn_dim,
            hidden_dim,
        );
    }
    Ok(())
}

/// Prompt-prefill AVX-512 SwiGLU FFN with bounded two-dimensional tiles. Each
/// tile owns disjoint row/output coordinates, retains a small input-row working
/// set, and reuses each packed weight row across only that bounded row group.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
pub fn project_host_q1_0_swiglu_ffn_avx512_prompt_tiled_into(
    gate_payload: &[u8],
    up_payload: &[u8],
    down_payload: &[u8],
    input: &[f32],
    output: &mut [f32],
    activated_scratch: &mut [f32],
    rows: usize,
    hidden_dim: usize,
    ffn_dim: usize,
    row_tile: usize,
    output_tile: usize,
) -> Result<(), HostQ1ProjectionError> {
    if !std::is_x86_feature_detected!("avx512f") {
        return Err(HostQ1ProjectionError::Avx512Unavailable);
    }
    if row_tile == 0 || output_tile == 0 {
        return Err(HostQ1ProjectionError::EmptyShape);
    }
    validate_projection_shape(
        gate_payload,
        input,
        activated_scratch,
        rows,
        hidden_dim,
        ffn_dim,
    )?;
    validate_projection_shape(
        up_payload,
        input,
        activated_scratch,
        rows,
        hidden_dim,
        ffn_dim,
    )?;
    validate_projection_shape(
        down_payload,
        activated_scratch,
        output,
        rows,
        ffn_dim,
        hidden_dim,
    )?;
    unsafe {
        project_host_q1_0_swiglu_gate_up_avx512_prompt_tiled_unchecked(
            gate_payload,
            up_payload,
            input,
            activated_scratch,
            rows,
            hidden_dim,
            ffn_dim,
            row_tile,
            output_tile,
        );
        project_host_q1_0_into_avx512_prompt_tiled_unchecked(
            down_payload,
            activated_scratch,
            output,
            rows,
            ffn_dim,
            hidden_dim,
            row_tile,
            output_tile,
        );
    }
    Ok(())
}

/// AVX-512 SwiGLU FFN that evaluates adjacent packed output rows together so
/// one input-vector load feeds two independent down outputs or four independent
/// gate/up accumulators. Each output retains the established block and lane
/// reduction order.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
pub fn project_host_q1_0_swiglu_ffn_avx512_row_pair_into(
    gate_payload: &[u8],
    up_payload: &[u8],
    down_payload: &[u8],
    input: &[f32],
    output: &mut [f32],
    activated_scratch: &mut [f32],
    rows: usize,
    hidden_dim: usize,
    ffn_dim: usize,
) -> Result<(), HostQ1ProjectionError> {
    if !std::is_x86_feature_detected!("avx512f") {
        return Err(HostQ1ProjectionError::Avx512Unavailable);
    }
    validate_projection_shape(
        gate_payload,
        input,
        activated_scratch,
        rows,
        hidden_dim,
        ffn_dim,
    )?;
    validate_projection_shape(
        up_payload,
        input,
        activated_scratch,
        rows,
        hidden_dim,
        ffn_dim,
    )?;
    validate_projection_shape(
        down_payload,
        activated_scratch,
        output,
        rows,
        ffn_dim,
        hidden_dim,
    )?;
    if hidden_dim % 2 != 0 || ffn_dim % 2 != 0 {
        return project_host_q1_0_swiglu_ffn_avx512_into(
            gate_payload,
            up_payload,
            down_payload,
            input,
            output,
            activated_scratch,
            rows,
            hidden_dim,
            ffn_dim,
        );
    }
    unsafe {
        project_host_q1_0_swiglu_gate_up_avx512_row_pair_unchecked(
            gate_payload,
            up_payload,
            input,
            activated_scratch,
            hidden_dim,
            ffn_dim,
        );
        project_host_q1_0_into_avx512_row_pair_unchecked(
            down_payload,
            activated_scratch,
            output,
            ffn_dim,
            hidden_dim,
        );
    }
    Ok(())
}

/// Qualified row-pair FFN with hardware half-to-single conversion for static
/// Q1 block scales. All signed dot products and accumulation order are
/// unchanged; callers must gate this path on both AVX-512F and F16C.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
pub fn project_host_q1_0_swiglu_ffn_avx512_row_pair_f16c_into(
    gate_payload: &[u8],
    up_payload: &[u8],
    down_payload: &[u8],
    input: &[f32],
    output: &mut [f32],
    activated_scratch: &mut [f32],
    rows: usize,
    hidden_dim: usize,
    ffn_dim: usize,
) -> Result<(), HostQ1ProjectionError> {
    if !std::is_x86_feature_detected!("avx512f") {
        return Err(HostQ1ProjectionError::Avx512Unavailable);
    }
    if !std::is_x86_feature_detected!("f16c") {
        return project_host_q1_0_swiglu_ffn_avx512_row_pair_into(
            gate_payload,
            up_payload,
            down_payload,
            input,
            output,
            activated_scratch,
            rows,
            hidden_dim,
            ffn_dim,
        );
    }
    validate_projection_shape(
        gate_payload,
        input,
        activated_scratch,
        rows,
        hidden_dim,
        ffn_dim,
    )?;
    validate_projection_shape(
        up_payload,
        input,
        activated_scratch,
        rows,
        hidden_dim,
        ffn_dim,
    )?;
    validate_projection_shape(
        down_payload,
        activated_scratch,
        output,
        rows,
        ffn_dim,
        hidden_dim,
    )?;
    if hidden_dim % 2 != 0 || ffn_dim % 2 != 0 {
        return project_host_q1_0_swiglu_ffn_avx512_row_pair_into(
            gate_payload,
            up_payload,
            down_payload,
            input,
            output,
            activated_scratch,
            rows,
            hidden_dim,
            ffn_dim,
        );
    }
    unsafe {
        project_host_q1_0_swiglu_gate_up_avx512_row_pair_f16c_unchecked::<false>(
            gate_payload,
            up_payload,
            input,
            activated_scratch,
            hidden_dim,
            ffn_dim,
        );
        project_host_q1_0_into_avx512_row_pair_f16c_unchecked::<false, false>(
            down_payload,
            activated_scratch,
            output,
            ffn_dim,
            hidden_dim,
        );
    }
    Ok(())
}

/// Experimental F16C FFN that fills every converted half lane per instruction.
/// The packed weights, f32 accumulation order, and row-pair scheduler are
/// identical to the qualified single-scale F16C route.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
pub fn project_host_q1_0_swiglu_ffn_avx512_row_pair_f16c_packed_into(
    gate_payload: &[u8],
    up_payload: &[u8],
    down_payload: &[u8],
    input: &[f32],
    output: &mut [f32],
    activated_scratch: &mut [f32],
    rows: usize,
    hidden_dim: usize,
    ffn_dim: usize,
) -> Result<(), HostQ1ProjectionError> {
    if !std::is_x86_feature_detected!("avx512f") {
        return Err(HostQ1ProjectionError::Avx512Unavailable);
    }
    if !std::is_x86_feature_detected!("f16c") {
        return project_host_q1_0_swiglu_ffn_avx512_row_pair_into(
            gate_payload,
            up_payload,
            down_payload,
            input,
            output,
            activated_scratch,
            rows,
            hidden_dim,
            ffn_dim,
        );
    }
    validate_projection_shape(
        gate_payload,
        input,
        activated_scratch,
        rows,
        hidden_dim,
        ffn_dim,
    )?;
    validate_projection_shape(
        up_payload,
        input,
        activated_scratch,
        rows,
        hidden_dim,
        ffn_dim,
    )?;
    validate_projection_shape(
        down_payload,
        activated_scratch,
        output,
        rows,
        ffn_dim,
        hidden_dim,
    )?;
    if hidden_dim % 2 != 0 || ffn_dim % 2 != 0 {
        return project_host_q1_0_swiglu_ffn_avx512_row_pair_f16c_into(
            gate_payload,
            up_payload,
            down_payload,
            input,
            output,
            activated_scratch,
            rows,
            hidden_dim,
            ffn_dim,
        );
    }
    unsafe {
        project_host_q1_0_swiglu_gate_up_avx512_row_pair_f16c_unchecked::<true>(
            gate_payload,
            up_payload,
            input,
            activated_scratch,
            hidden_dim,
            ffn_dim,
        );
        project_host_q1_0_into_avx512_row_pair_f16c_unchecked::<true, false>(
            down_payload,
            activated_scratch,
            output,
            ffn_dim,
            hidden_dim,
        );
    }
    Ok(())
}

/// Experimental exact FFN that applies packed Q1 gate/up signs with integer
/// sign-bit XOR and groups four adjacent down-projection outputs over one input
/// traversal. Both stages preserve the qualified f32 reduction order.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
pub fn project_host_q1_0_swiglu_ffn_avx512_row_pair_f16c_packed_down_quad_into(
    gate_payload: &[u8],
    up_payload: &[u8],
    down_payload: &[u8],
    input: &[f32],
    output: &mut [f32],
    activated_scratch: &mut [f32],
    rows: usize,
    hidden_dim: usize,
    ffn_dim: usize,
) -> Result<(), HostQ1ProjectionError> {
    if !std::is_x86_feature_detected!("avx512f") {
        return Err(HostQ1ProjectionError::Avx512Unavailable);
    }
    if !std::is_x86_feature_detected!("f16c") {
        return project_host_q1_0_swiglu_ffn_avx512_row_pair_into(
            gate_payload,
            up_payload,
            down_payload,
            input,
            output,
            activated_scratch,
            rows,
            hidden_dim,
            ffn_dim,
        );
    }
    validate_projection_shape(
        gate_payload,
        input,
        activated_scratch,
        rows,
        hidden_dim,
        ffn_dim,
    )?;
    validate_projection_shape(
        up_payload,
        input,
        activated_scratch,
        rows,
        hidden_dim,
        ffn_dim,
    )?;
    validate_projection_shape(
        down_payload,
        activated_scratch,
        output,
        rows,
        ffn_dim,
        hidden_dim,
    )?;
    if hidden_dim % 4 != 0 || ffn_dim % 2 != 0 {
        return project_host_q1_0_swiglu_ffn_avx512_row_pair_f16c_packed_into(
            gate_payload,
            up_payload,
            down_payload,
            input,
            output,
            activated_scratch,
            rows,
            hidden_dim,
            ffn_dim,
        );
    }
    unsafe {
        project_host_q1_0_swiglu_gate_up_avx512_row_pair_f16c_packed_sign_xor_unchecked(
            gate_payload,
            up_payload,
            input,
            activated_scratch,
            hidden_dim,
            ffn_dim,
        );
        project_host_q1_0_into_avx512_output_quad_f16c_packed_unchecked(
            down_payload,
            activated_scratch,
            output,
            ffn_dim,
            hidden_dim,
        );
    }
    Ok(())
}

#[inline]
fn silu(value: f32) -> f32 {
    value / (1.0 + (-value).exp())
}

fn validate_projection_shape(
    payload: &[u8],
    input: &[f32],
    output: &[f32],
    rows: usize,
    input_dim: usize,
    output_dim: usize,
) -> Result<(), HostQ1ProjectionError> {
    if rows == 0 || input_dim == 0 || output_dim == 0 {
        return Err(HostQ1ProjectionError::EmptyShape);
    }
    if input_dim % Q1_BLOCK_VALUES != 0 {
        return Err(HostQ1ProjectionError::InputDimensionNotBlockAligned(
            input_dim,
        ));
    }
    let expected_input =
        rows.checked_mul(input_dim)
            .ok_or(HostQ1ProjectionError::InputLengthMismatch {
                actual: input.len(),
                expected: usize::MAX,
            })?;
    if input.len() != expected_input {
        return Err(HostQ1ProjectionError::InputLengthMismatch {
            actual: input.len(),
            expected: expected_input,
        });
    }
    let expected_output =
        rows.checked_mul(output_dim)
            .ok_or(HostQ1ProjectionError::OutputLengthMismatch {
                actual: output.len(),
                expected: usize::MAX,
            })?;
    if output.len() != expected_output {
        return Err(HostQ1ProjectionError::OutputLengthMismatch {
            actual: output.len(),
            expected: expected_output,
        });
    }

    let blocks_per_output = input_dim / Q1_BLOCK_VALUES;
    let packed_output_bytes = blocks_per_output
        .checked_mul(Q1_BLOCK_BYTES)
        .ok_or(HostQ1ProjectionError::PayloadLengthOverflow)?;
    let expected_payload = packed_output_bytes
        .checked_mul(output_dim)
        .ok_or(HostQ1ProjectionError::PayloadLengthOverflow)?;
    if payload.len() != expected_payload {
        return Err(HostQ1ProjectionError::PayloadLengthMismatch {
            actual: payload.len(),
            expected: expected_payload,
        });
    }

    Ok(())
}

#[cfg(not(target_arch = "aarch64"))]
fn q1_input_block_sums(input: &[f32]) -> Vec<f32> {
    input
        .par_chunks(Q1_BLOCK_VALUES)
        .map(|block| block.iter().copied().sum::<f32>())
        .collect::<Vec<_>>()
}

#[allow(clippy::too_many_arguments)]
fn project_host_q1_0_into_prepared(
    payload: &[u8],
    input: &[f32],
    output: &mut [f32],
    input_dim: usize,
    output_dim: usize,
    #[cfg(not(target_arch = "aarch64"))] input_block_sums: &[f32],
) {
    let blocks_per_output = input_dim / Q1_BLOCK_VALUES;
    let packed_output_bytes = blocks_per_output * Q1_BLOCK_BYTES;
    output.par_iter_mut().enumerate().for_each(|(index, dst)| {
        let input_row = index / output_dim;
        let output_row = index % output_dim;
        let input_base = input_row * input_dim;
        let weight_base = output_row * packed_output_bytes;
        let mut dot = 0.0f32;
        for block in 0..blocks_per_output {
            let packed_base = weight_base + block * Q1_BLOCK_BYTES;
            let scale = f16_to_f32(u16::from_le_bytes([
                payload[packed_base],
                payload[packed_base + 1],
            ]));
            #[cfg(target_arch = "aarch64")]
            {
                let input_start = input_base + block * Q1_BLOCK_VALUES;
                dot += scale
                    * q1_dot_block_aarch64(
                        &input[input_start..input_start + Q1_BLOCK_VALUES],
                        &payload[packed_base + 2..packed_base + Q1_BLOCK_BYTES],
                    );
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                let sum_base = input_row * blocks_per_output;
                let mut positive = 0.0f32;
                let mut low = u64::from_le_bytes(
                    payload[packed_base + 2..packed_base + 10]
                        .try_into()
                        .expect("fixed Q1 low sign bytes"),
                );
                while low != 0 {
                    let bit = low.trailing_zeros() as usize;
                    positive += input[input_base + block * Q1_BLOCK_VALUES + bit];
                    low &= low - 1;
                }
                let mut high = u64::from_le_bytes(
                    payload[packed_base + 10..packed_base + Q1_BLOCK_BYTES]
                        .try_into()
                        .expect("fixed Q1 high sign bytes"),
                );
                while high != 0 {
                    let bit = high.trailing_zeros() as usize;
                    positive += input[input_base + block * Q1_BLOCK_VALUES + 64 + bit];
                    high &= high - 1;
                }
                dot += scale * (2.0 * positive - input_block_sums[sum_base + block]);
            }
        }
        *dst = dot;
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn project_host_q1_0_into_avx2_unchecked(
    payload: &[u8],
    input: &[f32],
    output: &mut [f32],
    input_dim: usize,
    output_dim: usize,
) {
    let blocks_per_output = input_dim / Q1_BLOCK_VALUES;
    let packed_output_bytes = blocks_per_output * Q1_BLOCK_BYTES;
    output.par_iter_mut().enumerate().for_each(|(index, dst)| {
        let input_row = index / output_dim;
        let output_row = index % output_dim;
        let input_base = input_row * input_dim;
        let weight_base = output_row * packed_output_bytes;
        let mut dot = 0.0f32;
        for block in 0..blocks_per_output {
            let packed_base = weight_base + block * Q1_BLOCK_BYTES;
            let scale = f16_to_f32(u16::from_le_bytes([
                payload[packed_base],
                payload[packed_base + 1],
            ]));
            let input_start = input_base + block * Q1_BLOCK_VALUES;
            dot += scale
                * unsafe {
                    q1_dot_block_x86_avx2(
                        input.as_ptr().add(input_start),
                        payload.as_ptr().add(packed_base + 2),
                    )
                };
        }
        *dst = dot;
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn q1_dot_block_x86_avx2(input: *const f32, signs: *const u8) -> f32 {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_castps256_ps128, _mm256_extractf128_ps, _mm256_loadu_ps,
        _mm256_mul_ps, _mm256_setzero_ps, _mm_add_ps, _mm_add_ss, _mm_cvtss_f32, _mm_movehdup_ps,
        _mm_movehl_ps,
    };

    let mut sum = _mm256_setzero_ps();
    for byte_index in 0..16 {
        let packed = unsafe { *signs.add(byte_index) } as usize;
        let values = unsafe { _mm256_loadu_ps(input.add(byte_index * 8)) };
        let weights = unsafe { _mm256_loadu_ps(Q1_SIGN8[packed].as_ptr()) };
        sum = _mm256_add_ps(sum, _mm256_mul_ps(values, weights));
    }
    let low = _mm256_castps256_ps128(sum);
    let high = _mm256_extractf128_ps(sum, 1);
    let pair = _mm_add_ps(low, high);
    let shuffled = _mm_movehdup_ps(pair);
    let pair = _mm_add_ps(pair, shuffled);
    let shuffled = _mm_movehl_ps(shuffled, pair);
    _mm_cvtss_f32(_mm_add_ss(pair, shuffled))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn project_host_q1_0_into_avx512_unchecked(
    payload: &[u8],
    input: &[f32],
    output: &mut [f32],
    input_dim: usize,
    output_dim: usize,
) {
    let blocks_per_output = input_dim / Q1_BLOCK_VALUES;
    let packed_output_bytes = blocks_per_output * Q1_BLOCK_BYTES;
    output.par_iter_mut().enumerate().for_each(|(index, dst)| {
        let input_row = index / output_dim;
        let output_row = index % output_dim;
        let input_base = input_row * input_dim;
        let weight_base = output_row * packed_output_bytes;
        let mut dot = 0.0f32;
        for block in 0..blocks_per_output {
            let packed_base = weight_base + block * Q1_BLOCK_BYTES;
            let scale = f16_to_f32(u16::from_le_bytes([
                payload[packed_base],
                payload[packed_base + 1],
            ]));
            let input_start = input_base + block * Q1_BLOCK_VALUES;
            dot += scale
                * unsafe {
                    q1_dot_block_x86_avx512(
                        input.as_ptr().add(input_start),
                        payload.as_ptr().add(packed_base + 2),
                    )
                };
        }
        *dst = dot;
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn project_host_q1_0_group_avx512_unchecked(
    payloads: &[&[u8]],
    input: &[f32],
    output: &mut [f32],
    input_dim: usize,
    output_dims: &[usize],
    offsets: &[usize],
) {
    let blocks_per_output = input_dim / Q1_BLOCK_VALUES;
    let packed_output_bytes = blocks_per_output * Q1_BLOCK_BYTES;
    output.par_iter_mut().enumerate().for_each(|(index, dst)| {
        let mut projection = 0usize;
        while projection + 1 < offsets.len() && index >= offsets[projection + 1] {
            projection += 1;
        }
        let local_index = index - offsets[projection];
        let output_dim = output_dims[projection];
        let input_row = local_index / output_dim;
        let output_row = local_index % output_dim;
        let input_base = input_row * input_dim;
        let weight_base = output_row * packed_output_bytes;
        let payload = payloads[projection];
        let mut dot = 0.0f32;
        for block in 0..blocks_per_output {
            let packed_base = weight_base + block * Q1_BLOCK_BYTES;
            let scale = f16_to_f32(u16::from_le_bytes([
                payload[packed_base],
                payload[packed_base + 1],
            ]));
            let input_start = input_base + block * Q1_BLOCK_VALUES;
            dot += scale
                * unsafe {
                    q1_dot_block_x86_avx512(
                        input.as_ptr().add(input_start),
                        payload.as_ptr().add(packed_base + 2),
                    )
                };
        }
        *dst = dot;
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn project_host_q1_0_group_avx512_row_pair_unchecked(
    payloads: &[&[u8]],
    input: &[f32],
    output: &mut [f32],
    input_dim: usize,
    output_dims: &[usize],
    pair_offsets: &[usize],
) {
    let blocks_per_output = input_dim / Q1_BLOCK_VALUES;
    let packed_output_bytes = blocks_per_output * Q1_BLOCK_BYTES;
    output
        .par_chunks_mut(2)
        .enumerate()
        .for_each(|(pair_index, dst)| {
            let mut projection = 0usize;
            while projection + 1 < pair_offsets.len() && pair_index >= pair_offsets[projection + 1]
            {
                projection += 1;
            }
            let local_index = (pair_index - pair_offsets[projection]) * 2;
            let output_dim = output_dims[projection];
            let input_row = local_index / output_dim;
            let output_row = local_index % output_dim;
            let input_base = input_row * input_dim;
            let first_weight_base = output_row * packed_output_bytes;
            let second_weight_base = (output_row + 1) * packed_output_bytes;
            let payload = payloads[projection];
            let mut first_dot = 0.0f32;
            let mut second_dot = 0.0f32;
            for block in 0..blocks_per_output {
                let first_packed = first_weight_base + block * Q1_BLOCK_BYTES;
                let second_packed = second_weight_base + block * Q1_BLOCK_BYTES;
                let first_scale = f16_to_f32(u16::from_le_bytes([
                    payload[first_packed],
                    payload[first_packed + 1],
                ]));
                let second_scale = f16_to_f32(u16::from_le_bytes([
                    payload[second_packed],
                    payload[second_packed + 1],
                ]));
                let input_start = input_base + block * Q1_BLOCK_VALUES;
                let (first_block, second_block) = unsafe {
                    q1_dot_block_output_pair_x86_avx512(
                        input.as_ptr().add(input_start),
                        payload.as_ptr().add(first_packed + 2),
                        payload.as_ptr().add(second_packed + 2),
                    )
                };
                first_dot += first_scale * first_block;
                second_dot += second_scale * second_block;
            }
            dst[0] = first_dot;
            dst[1] = second_dot;
        });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,f16c")]
unsafe fn project_host_q1_0_group_avx512_row_pair_f16c_unchecked<const SIGN_XOR: bool>(
    payloads: &[&[u8]],
    input: &[f32],
    output: &mut [f32],
    input_dim: usize,
    output_dims: &[usize],
    pair_offsets: &[usize],
) {
    use std::arch::x86_64::{_mm_cvtph_ps, _mm_cvtsi32_si128, _mm_cvtss_f32};

    let blocks_per_output = input_dim / Q1_BLOCK_VALUES;
    let packed_output_bytes = blocks_per_output * Q1_BLOCK_BYTES;
    let decode_scale = |bits: u16| _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits as i32)));
    output
        .par_chunks_mut(2)
        .enumerate()
        .for_each(|(pair_index, dst)| {
            let mut projection = 0usize;
            while projection + 1 < pair_offsets.len() && pair_index >= pair_offsets[projection + 1]
            {
                projection += 1;
            }
            let local_index = (pair_index - pair_offsets[projection]) * 2;
            let output_dim = output_dims[projection];
            let input_row = local_index / output_dim;
            let output_row = local_index % output_dim;
            let input_base = input_row * input_dim;
            let first_weight_base = output_row * packed_output_bytes;
            let second_weight_base = (output_row + 1) * packed_output_bytes;
            let payload = payloads[projection];
            let mut first_dot = 0.0f32;
            let mut second_dot = 0.0f32;
            for block in 0..blocks_per_output {
                let first_packed = first_weight_base + block * Q1_BLOCK_BYTES;
                let second_packed = second_weight_base + block * Q1_BLOCK_BYTES;
                let first_scale = decode_scale(u16::from_le_bytes([
                    payload[first_packed],
                    payload[first_packed + 1],
                ]));
                let second_scale = decode_scale(u16::from_le_bytes([
                    payload[second_packed],
                    payload[second_packed + 1],
                ]));
                let input_start = input_base + block * Q1_BLOCK_VALUES;
                let (first_block, second_block) = unsafe {
                    if SIGN_XOR {
                        q1_dot_block_output_pair_sign_xor_x86_avx512(
                            input.as_ptr().add(input_start),
                            payload.as_ptr().add(first_packed + 2),
                            payload.as_ptr().add(second_packed + 2),
                        )
                    } else {
                        q1_dot_block_output_pair_x86_avx512(
                            input.as_ptr().add(input_start),
                            payload.as_ptr().add(first_packed + 2),
                            payload.as_ptr().add(second_packed + 2),
                        )
                    }
                };
                first_dot += first_scale * first_block;
                second_dot += second_scale * second_block;
            }
            dst[0] = first_dot;
            dst[1] = second_dot;
        });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn project_host_q1_0_into_avx512_output_major_unchecked(
    payload: &[u8],
    input: &[f32],
    output: &mut [f32],
    rows: usize,
    input_dim: usize,
    output_dim: usize,
) {
    let mut column_major = vec![0.0f32; rows.saturating_mul(output_dim)];
    let blocks_per_output = input_dim / Q1_BLOCK_VALUES;
    let packed_output_bytes = blocks_per_output * Q1_BLOCK_BYTES;
    column_major
        .par_chunks_mut(rows)
        .enumerate()
        .for_each(|(output_row, column)| {
            let weight_base = output_row * packed_output_bytes;
            for (input_row, dst) in column.iter_mut().enumerate() {
                let input_base = input_row * input_dim;
                let mut dot = 0.0f32;
                for block in 0..blocks_per_output {
                    let packed_base = weight_base + block * Q1_BLOCK_BYTES;
                    let scale = f16_to_f32(u16::from_le_bytes([
                        payload[packed_base],
                        payload[packed_base + 1],
                    ]));
                    let input_start = input_base + block * Q1_BLOCK_VALUES;
                    dot += scale
                        * unsafe {
                            q1_dot_block_x86_avx512(
                                input.as_ptr().add(input_start),
                                payload.as_ptr().add(packed_base + 2),
                            )
                        };
                }
                *dst = dot;
            }
        });
    output
        .par_chunks_mut(output_dim)
        .enumerate()
        .for_each(|(input_row, row_output)| {
            for (output_row, dst) in row_output.iter_mut().enumerate() {
                *dst = column_major[output_row * rows + input_row];
            }
        });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn project_host_q1_0_group_avx512_output_major_unchecked(
    payloads: &[&[u8]],
    input: &[f32],
    column_major: &mut [f32],
    rows: usize,
    input_dim: usize,
    output_dims: &[usize],
    column_offsets: &[usize],
) {
    let blocks_per_output = input_dim / Q1_BLOCK_VALUES;
    let packed_output_bytes = blocks_per_output * Q1_BLOCK_BYTES;
    column_major
        .par_chunks_mut(rows)
        .enumerate()
        .for_each(|(global_output_row, column)| {
            let mut projection = 0usize;
            while projection + 1 < column_offsets.len()
                && global_output_row >= column_offsets[projection + 1]
            {
                projection += 1;
            }
            let output_row = global_output_row - column_offsets[projection];
            debug_assert!(output_row < output_dims[projection]);
            let payload = payloads[projection];
            let weight_base = output_row * packed_output_bytes;
            for (input_row, dst) in column.iter_mut().enumerate() {
                let input_base = input_row * input_dim;
                let mut dot = 0.0f32;
                for block in 0..blocks_per_output {
                    let packed_base = weight_base + block * Q1_BLOCK_BYTES;
                    let scale = f16_to_f32(u16::from_le_bytes([
                        payload[packed_base],
                        payload[packed_base + 1],
                    ]));
                    let input_start = input_base + block * Q1_BLOCK_VALUES;
                    dot += scale
                        * unsafe {
                            q1_dot_block_x86_avx512(
                                input.as_ptr().add(input_start),
                                payload.as_ptr().add(packed_base + 2),
                            )
                        };
                }
                *dst = dot;
            }
        });
}

#[cfg(target_arch = "aarch64")]
fn project_host_q1_0_into_aarch64_output_major_unchecked<const HARDWARE_FP16: bool>(
    payload: &[u8],
    input: &[f32],
    output: &mut [f32],
    rows: usize,
    input_dim: usize,
    output_dim: usize,
) {
    let blocks_per_output = input_dim / Q1_BLOCK_VALUES;
    let packed_output_bytes = blocks_per_output * Q1_BLOCK_BYTES;
    let output_address = output.as_mut_ptr() as usize;
    (0..output_dim).into_par_iter().for_each(|output_row| {
        let weight_base = output_row * packed_output_bytes;
        for input_row in 0..rows {
            let input_base = input_row * input_dim;
            let mut dot = 0.0f32;
            for block in 0..blocks_per_output {
                let packed_base = weight_base + block * Q1_BLOCK_BYTES;
                let scale = aarch64_f16_to_f32::<HARDWARE_FP16>(u16::from_le_bytes([
                    payload[packed_base],
                    payload[packed_base + 1],
                ]));
                let input_start = input_base + block * Q1_BLOCK_VALUES;
                dot += scale
                    * q1_dot_block_aarch64(
                        &input[input_start..input_start + Q1_BLOCK_VALUES],
                        &payload[packed_base + 2..packed_base + Q1_BLOCK_BYTES],
                    );
            }
            unsafe {
                *((output_address as *mut f32).add(input_row * output_dim + output_row)) = dot;
            }
        }
    });
}

#[cfg(target_arch = "aarch64")]
fn project_host_q1_0_into_aarch64_output_quad_unchecked<const HARDWARE_FP16: bool>(
    payload: &[u8],
    input: &[f32],
    output: &mut [f32],
    rows: usize,
    input_dim: usize,
    output_dim: usize,
) {
    let blocks_per_output = input_dim / Q1_BLOCK_VALUES;
    let packed_output_bytes = blocks_per_output * Q1_BLOCK_BYTES;
    let output_address = output.as_mut_ptr() as usize;
    let output_quads = output_dim.div_ceil(4);
    (0..output_quads).into_par_iter().for_each(|quad| {
        let first_output_row = quad * 4;
        let remaining = output_dim - first_output_row;
        if remaining < 4 {
            for input_row in 0..rows {
                for tail in 0..remaining {
                    let output_row = first_output_row + tail;
                    let weight_base = output_row * packed_output_bytes;
                    let input_base = input_row * input_dim;
                    let mut dot = 0.0f32;
                    for block in 0..blocks_per_output {
                        let packed_base = weight_base + block * Q1_BLOCK_BYTES;
                        let scale = aarch64_f16_to_f32::<HARDWARE_FP16>(u16::from_le_bytes([
                            payload[packed_base],
                            payload[packed_base + 1],
                        ]));
                        let input_start = input_base + block * Q1_BLOCK_VALUES;
                        dot += scale
                            * q1_dot_block_aarch64(
                                &input[input_start..input_start + Q1_BLOCK_VALUES],
                                &payload[packed_base + 2..packed_base + Q1_BLOCK_BYTES],
                            );
                    }
                    unsafe {
                        *((output_address as *mut f32).add(input_row * output_dim + output_row)) =
                            dot;
                    }
                }
            }
            return;
        }

        let weight_bases = [
            first_output_row * packed_output_bytes,
            (first_output_row + 1) * packed_output_bytes,
            (first_output_row + 2) * packed_output_bytes,
            (first_output_row + 3) * packed_output_bytes,
        ];
        for input_row in 0..rows {
            let input_base = input_row * input_dim;
            let mut dots = [0.0f32; 4];
            for block in 0..blocks_per_output {
                let packed_bases = weight_bases.map(|base| base + block * Q1_BLOCK_BYTES);
                let scales = aarch64_f16_quad_to_f32::<HARDWARE_FP16>([
                    u16::from_le_bytes([payload[packed_bases[0]], payload[packed_bases[0] + 1]]),
                    u16::from_le_bytes([payload[packed_bases[1]], payload[packed_bases[1] + 1]]),
                    u16::from_le_bytes([payload[packed_bases[2]], payload[packed_bases[2] + 1]]),
                    u16::from_le_bytes([payload[packed_bases[3]], payload[packed_bases[3] + 1]]),
                ]);
                let input_start = input_base + block * Q1_BLOCK_VALUES;
                let blocks = q1_dot_block_quad_aarch64(
                    &input[input_start..input_start + Q1_BLOCK_VALUES],
                    &payload[packed_bases[0] + 2..packed_bases[0] + Q1_BLOCK_BYTES],
                    &payload[packed_bases[1] + 2..packed_bases[1] + Q1_BLOCK_BYTES],
                    &payload[packed_bases[2] + 2..packed_bases[2] + Q1_BLOCK_BYTES],
                    &payload[packed_bases[3] + 2..packed_bases[3] + Q1_BLOCK_BYTES],
                );
                for index in 0..4 {
                    dots[index] += scales[index] * blocks[index];
                }
            }
            for index in 0..4 {
                unsafe {
                    *((output_address as *mut f32)
                        .add(input_row * output_dim + first_output_row + index)) = dots[index];
                }
            }
        }
    });
}

#[cfg(target_arch = "aarch64")]
fn project_host_q1_0_into_aarch64_output_pair_unchecked<const HARDWARE_FP16: bool>(
    payload: &[u8],
    input: &[f32],
    output: &mut [f32],
    rows: usize,
    input_dim: usize,
    output_dim: usize,
) {
    let blocks_per_output = input_dim / Q1_BLOCK_VALUES;
    let packed_output_bytes = blocks_per_output * Q1_BLOCK_BYTES;
    let output_address = output.as_mut_ptr() as usize;
    let output_pairs = output_dim.div_ceil(2);
    (0..output_pairs).into_par_iter().for_each(|pair| {
        let first_output_row = pair * 2;
        let second_output_row = first_output_row + 1;
        let first_weight_base = first_output_row * packed_output_bytes;
        if second_output_row >= output_dim {
            for input_row in 0..rows {
                let input_base = input_row * input_dim;
                let mut dot = 0.0f32;
                for block in 0..blocks_per_output {
                    let packed_base = first_weight_base + block * Q1_BLOCK_BYTES;
                    let scale = aarch64_f16_to_f32::<HARDWARE_FP16>(u16::from_le_bytes([
                        payload[packed_base],
                        payload[packed_base + 1],
                    ]));
                    let input_start = input_base + block * Q1_BLOCK_VALUES;
                    dot += scale
                        * q1_dot_block_aarch64(
                            &input[input_start..input_start + Q1_BLOCK_VALUES],
                            &payload[packed_base + 2..packed_base + Q1_BLOCK_BYTES],
                        );
                }
                unsafe {
                    *((output_address as *mut f32)
                        .add(input_row * output_dim + first_output_row)) = dot;
                }
            }
            return;
        }

        let second_weight_base = second_output_row * packed_output_bytes;
        for input_row in 0..rows {
            let input_base = input_row * input_dim;
            let mut first_dot = 0.0f32;
            let mut second_dot = 0.0f32;
            for block in 0..blocks_per_output {
                let first_packed_base = first_weight_base + block * Q1_BLOCK_BYTES;
                let second_packed_base = second_weight_base + block * Q1_BLOCK_BYTES;
                let first_scale_bits = u16::from_le_bytes([
                    payload[first_packed_base],
                    payload[first_packed_base + 1],
                ]);
                let second_scale_bits = u16::from_le_bytes([
                    payload[second_packed_base],
                    payload[second_packed_base + 1],
                ]);
                let (first_scale, second_scale) =
                    aarch64_f16_pair_to_f32::<HARDWARE_FP16>(first_scale_bits, second_scale_bits);
                let input_start = input_base + block * Q1_BLOCK_VALUES;
                let (first_block, second_block) = q1_dot_block_pair_aarch64(
                    &input[input_start..input_start + Q1_BLOCK_VALUES],
                    &payload[first_packed_base + 2..first_packed_base + Q1_BLOCK_BYTES],
                    &payload[second_packed_base + 2..second_packed_base + Q1_BLOCK_BYTES],
                );
                first_dot += first_scale * first_block;
                second_dot += second_scale * second_block;
            }
            unsafe {
                *((output_address as *mut f32).add(input_row * output_dim + first_output_row)) =
                    first_dot;
                *((output_address as *mut f32).add(input_row * output_dim + second_output_row)) =
                    second_dot;
            }
        }
    });
}

#[cfg(target_arch = "aarch64")]
fn project_host_q1_0_into_aarch64_output_pair_input_pair_unchecked<const HARDWARE_FP16: bool>(
    payload: &[u8],
    input: &[f32],
    output: &mut [f32],
    rows: usize,
    input_dim: usize,
    output_dim: usize,
) {
    let blocks_per_output = input_dim / Q1_BLOCK_VALUES;
    let packed_output_bytes = blocks_per_output * Q1_BLOCK_BYTES;
    let output_address = output.as_mut_ptr() as usize;
    let output_pairs = output_dim.div_ceil(2);
    (0..output_pairs).into_par_iter().for_each(|pair| {
        let first_output_row = pair * 2;
        let second_output_row = first_output_row + 1;
        let first_weight_base = first_output_row * packed_output_bytes;
        if second_output_row >= output_dim {
            let mut input_row = 0usize;
            while input_row + 1 < rows {
                let mut dots = [0.0f32; 2];
                for block in 0..blocks_per_output {
                    let packed_base = first_weight_base + block * Q1_BLOCK_BYTES;
                    let scale = aarch64_f16_to_f32::<HARDWARE_FP16>(u16::from_le_bytes([
                        payload[packed_base],
                        payload[packed_base + 1],
                    ]));
                    let first_input = input_row * input_dim + block * Q1_BLOCK_VALUES;
                    let second_input = first_input + input_dim;
                    let block_dots = q1_dot_block_input_pair_aarch64(
                        &input[first_input..first_input + Q1_BLOCK_VALUES],
                        &input[second_input..second_input + Q1_BLOCK_VALUES],
                        &payload[packed_base + 2..packed_base + Q1_BLOCK_BYTES],
                    );
                    dots[0] += scale * block_dots.0;
                    dots[1] += scale * block_dots.1;
                }
                unsafe {
                    *((output_address as *mut f32)
                        .add(input_row * output_dim + first_output_row)) = dots[0];
                    *((output_address as *mut f32)
                        .add((input_row + 1) * output_dim + first_output_row)) = dots[1];
                }
                input_row += 2;
            }
            if input_row < rows {
                let input_base = input_row * input_dim;
                let mut dot = 0.0f32;
                for block in 0..blocks_per_output {
                    let packed_base = first_weight_base + block * Q1_BLOCK_BYTES;
                    let scale = aarch64_f16_to_f32::<HARDWARE_FP16>(u16::from_le_bytes([
                        payload[packed_base],
                        payload[packed_base + 1],
                    ]));
                    let input_start = input_base + block * Q1_BLOCK_VALUES;
                    dot += scale
                        * q1_dot_block_aarch64(
                            &input[input_start..input_start + Q1_BLOCK_VALUES],
                            &payload[packed_base + 2..packed_base + Q1_BLOCK_BYTES],
                        );
                }
                unsafe {
                    *((output_address as *mut f32)
                        .add(input_row * output_dim + first_output_row)) = dot;
                }
            }
            return;
        }

        let second_weight_base = second_output_row * packed_output_bytes;
        let mut input_row = 0usize;
        while input_row + 1 < rows {
            let mut dots = [0.0f32; 4];
            for block in 0..blocks_per_output {
                let first_packed_base = first_weight_base + block * Q1_BLOCK_BYTES;
                let second_packed_base = second_weight_base + block * Q1_BLOCK_BYTES;
                let scales = aarch64_f16_pair_to_f32::<HARDWARE_FP16>(
                    u16::from_le_bytes([
                        payload[first_packed_base],
                        payload[first_packed_base + 1],
                    ]),
                    u16::from_le_bytes([
                        payload[second_packed_base],
                        payload[second_packed_base + 1],
                    ]),
                );
                let first_input = input_row * input_dim + block * Q1_BLOCK_VALUES;
                let second_input = first_input + input_dim;
                let block_dots = q1_dot_block_2x2_aarch64(
                    &input[first_input..first_input + Q1_BLOCK_VALUES],
                    &input[second_input..second_input + Q1_BLOCK_VALUES],
                    &payload[first_packed_base + 2..first_packed_base + Q1_BLOCK_BYTES],
                    &payload[second_packed_base + 2..second_packed_base + Q1_BLOCK_BYTES],
                );
                dots[0] += scales.0 * block_dots[0];
                dots[1] += scales.1 * block_dots[1];
                dots[2] += scales.0 * block_dots[2];
                dots[3] += scales.1 * block_dots[3];
            }
            unsafe {
                *((output_address as *mut f32).add(input_row * output_dim + first_output_row)) =
                    dots[0];
                *((output_address as *mut f32).add(input_row * output_dim + second_output_row)) =
                    dots[1];
                *((output_address as *mut f32)
                    .add((input_row + 1) * output_dim + first_output_row)) = dots[2];
                *((output_address as *mut f32)
                    .add((input_row + 1) * output_dim + second_output_row)) = dots[3];
            }
            input_row += 2;
        }
        if input_row < rows {
            let input_base = input_row * input_dim;
            let mut first_dot = 0.0f32;
            let mut second_dot = 0.0f32;
            for block in 0..blocks_per_output {
                let first_packed_base = first_weight_base + block * Q1_BLOCK_BYTES;
                let second_packed_base = second_weight_base + block * Q1_BLOCK_BYTES;
                let scales = aarch64_f16_pair_to_f32::<HARDWARE_FP16>(
                    u16::from_le_bytes([
                        payload[first_packed_base],
                        payload[first_packed_base + 1],
                    ]),
                    u16::from_le_bytes([
                        payload[second_packed_base],
                        payload[second_packed_base + 1],
                    ]),
                );
                let input_start = input_base + block * Q1_BLOCK_VALUES;
                let block_dots = q1_dot_block_pair_aarch64(
                    &input[input_start..input_start + Q1_BLOCK_VALUES],
                    &payload[first_packed_base + 2..first_packed_base + Q1_BLOCK_BYTES],
                    &payload[second_packed_base + 2..second_packed_base + Q1_BLOCK_BYTES],
                );
                first_dot += scales.0 * block_dots.0;
                second_dot += scales.1 * block_dots.1;
            }
            unsafe {
                *((output_address as *mut f32).add(input_row * output_dim + first_output_row)) =
                    first_dot;
                *((output_address as *mut f32).add(input_row * output_dim + second_output_row)) =
                    second_dot;
            }
        }
    });
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
fn project_host_q1_0_group_aarch64_output_major_unchecked<
    const HARDWARE_FP16: bool,
    const INPUT_ROW_TILE: usize,
>(
    payloads: &[&[u8]],
    input: &[f32],
    output_addresses: &[usize],
    rows: usize,
    input_dim: usize,
    output_dims: &[usize],
    column_offsets: &[usize],
) {
    let blocks_per_output = input_dim / Q1_BLOCK_VALUES;
    let packed_output_bytes = blocks_per_output * Q1_BLOCK_BYTES;
    let total_columns = column_offsets.last().copied().unwrap_or(0);
    (0..total_columns)
        .into_par_iter()
        .for_each(|global_output_row| {
            let mut projection = 0usize;
            while projection + 1 < column_offsets.len()
                && global_output_row >= column_offsets[projection + 1]
            {
                projection += 1;
            }
            let output_row = global_output_row - column_offsets[projection];
            debug_assert!(output_row < output_dims[projection]);
            let payload = payloads[projection];
            let weight_base = output_row * packed_output_bytes;
            let mut input_row = 0usize;
            if INPUT_ROW_TILE == 2 {
                while input_row + 1 < rows {
                    let mut dots = [0.0f32; 2];
                    for block in 0..blocks_per_output {
                        let packed_base = weight_base + block * Q1_BLOCK_BYTES;
                        let scale = aarch64_f16_to_f32::<HARDWARE_FP16>(u16::from_le_bytes([
                            payload[packed_base],
                            payload[packed_base + 1],
                        ]));
                        let first_input = input_row * input_dim + block * Q1_BLOCK_VALUES;
                        let second_input = first_input + input_dim;
                        let block_dots = q1_dot_block_input_pair_aarch64(
                            &input[first_input..first_input + Q1_BLOCK_VALUES],
                            &input[second_input..second_input + Q1_BLOCK_VALUES],
                            &payload[packed_base + 2..packed_base + Q1_BLOCK_BYTES],
                        );
                        dots[0] += scale * block_dots.0;
                        dots[1] += scale * block_dots.1;
                    }
                    unsafe {
                        *((output_addresses[projection] as *mut f32)
                            .add(input_row * output_dims[projection] + output_row)) = dots[0];
                        *((output_addresses[projection] as *mut f32)
                            .add((input_row + 1) * output_dims[projection] + output_row)) = dots[1];
                    }
                    input_row += 2;
                }
            }
            while input_row < rows {
                let input_base = input_row * input_dim;
                let mut dot = 0.0f32;
                for block in 0..blocks_per_output {
                    let packed_base = weight_base + block * Q1_BLOCK_BYTES;
                    let scale = aarch64_f16_to_f32::<HARDWARE_FP16>(u16::from_le_bytes([
                        payload[packed_base],
                        payload[packed_base + 1],
                    ]));
                    let input_start = input_base + block * Q1_BLOCK_VALUES;
                    dot += scale
                        * q1_dot_block_aarch64(
                            &input[input_start..input_start + Q1_BLOCK_VALUES],
                            &payload[packed_base + 2..packed_base + Q1_BLOCK_BYTES],
                        );
                }
                unsafe {
                    *((output_addresses[projection] as *mut f32)
                        .add(input_row * output_dims[projection] + output_row)) = dot;
                }
                input_row += 1;
            }
        });
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
fn project_host_q1_0_swiglu_gate_up_aarch64_prompt_output_major_unchecked<
    const HARDWARE_FP16: bool,
>(
    gate_payload: &[u8],
    up_payload: &[u8],
    input: &[f32],
    gate: &mut [f32],
    up: &mut [f32],
    rows: usize,
    input_dim: usize,
    output_dim: usize,
) {
    let blocks_per_output = input_dim / Q1_BLOCK_VALUES;
    let packed_output_bytes = blocks_per_output * Q1_BLOCK_BYTES;
    let gate_address = gate.as_mut_ptr() as usize;
    let up_address = up.as_mut_ptr() as usize;
    (0..output_dim).into_par_iter().for_each(|output_row| {
        let weight_base = output_row * packed_output_bytes;
        for input_row in 0..rows {
            let input_base = input_row * input_dim;
            let mut gate_dot = 0.0f32;
            let mut up_dot = 0.0f32;
            for block in 0..blocks_per_output {
                let packed_base = weight_base + block * Q1_BLOCK_BYTES;
                let gate_scale_bits =
                    u16::from_le_bytes([gate_payload[packed_base], gate_payload[packed_base + 1]]);
                let up_scale_bits =
                    u16::from_le_bytes([up_payload[packed_base], up_payload[packed_base + 1]]);
                let (gate_scale, up_scale) =
                    aarch64_f16_pair_to_f32::<HARDWARE_FP16>(gate_scale_bits, up_scale_bits);
                let input_start = input_base + block * Q1_BLOCK_VALUES;
                let (gate_block, up_block) = q1_dot_block_pair_aarch64(
                    &input[input_start..input_start + Q1_BLOCK_VALUES],
                    &gate_payload[packed_base + 2..packed_base + Q1_BLOCK_BYTES],
                    &up_payload[packed_base + 2..packed_base + Q1_BLOCK_BYTES],
                );
                gate_dot += gate_scale * gate_block;
                up_dot += up_scale * up_block;
            }
            let index = input_row * output_dim + output_row;
            unsafe {
                *((gate_address as *mut f32).add(index)) = gate_dot;
                *((up_address as *mut f32).add(index)) = up_dot;
            }
        }
    });
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
fn project_host_q1_0_swiglu_gate_up_aarch64_prompt_output_major_input_pair_unchecked<
    const HARDWARE_FP16: bool,
>(
    gate_payload: &[u8],
    up_payload: &[u8],
    input: &[f32],
    gate: &mut [f32],
    up: &mut [f32],
    rows: usize,
    input_dim: usize,
    output_dim: usize,
) {
    let blocks_per_output = input_dim / Q1_BLOCK_VALUES;
    let packed_output_bytes = blocks_per_output * Q1_BLOCK_BYTES;
    let gate_address = gate.as_mut_ptr() as usize;
    let up_address = up.as_mut_ptr() as usize;
    (0..output_dim).into_par_iter().for_each(|output_row| {
        let weight_base = output_row * packed_output_bytes;
        let mut input_row = 0usize;
        while input_row + 1 < rows {
            let mut dots = [0.0f32; 4];
            for block in 0..blocks_per_output {
                let packed_base = weight_base + block * Q1_BLOCK_BYTES;
                let scales = aarch64_f16_pair_to_f32::<HARDWARE_FP16>(
                    u16::from_le_bytes([gate_payload[packed_base], gate_payload[packed_base + 1]]),
                    u16::from_le_bytes([up_payload[packed_base], up_payload[packed_base + 1]]),
                );
                let first_input = input_row * input_dim + block * Q1_BLOCK_VALUES;
                let second_input = first_input + input_dim;
                let block_dots = q1_dot_block_2x2_aarch64(
                    &input[first_input..first_input + Q1_BLOCK_VALUES],
                    &input[second_input..second_input + Q1_BLOCK_VALUES],
                    &gate_payload[packed_base + 2..packed_base + Q1_BLOCK_BYTES],
                    &up_payload[packed_base + 2..packed_base + Q1_BLOCK_BYTES],
                );
                dots[0] += scales.0 * block_dots[0];
                dots[1] += scales.1 * block_dots[1];
                dots[2] += scales.0 * block_dots[2];
                dots[3] += scales.1 * block_dots[3];
            }
            let first_index = input_row * output_dim + output_row;
            let second_index = (input_row + 1) * output_dim + output_row;
            unsafe {
                *((gate_address as *mut f32).add(first_index)) = dots[0];
                *((up_address as *mut f32).add(first_index)) = dots[1];
                *((gate_address as *mut f32).add(second_index)) = dots[2];
                *((up_address as *mut f32).add(second_index)) = dots[3];
            }
            input_row += 2;
        }
        if input_row < rows {
            let input_base = input_row * input_dim;
            let mut gate_dot = 0.0f32;
            let mut up_dot = 0.0f32;
            for block in 0..blocks_per_output {
                let packed_base = weight_base + block * Q1_BLOCK_BYTES;
                let scales = aarch64_f16_pair_to_f32::<HARDWARE_FP16>(
                    u16::from_le_bytes([gate_payload[packed_base], gate_payload[packed_base + 1]]),
                    u16::from_le_bytes([up_payload[packed_base], up_payload[packed_base + 1]]),
                );
                let input_start = input_base + block * Q1_BLOCK_VALUES;
                let block_dots = q1_dot_block_pair_aarch64(
                    &input[input_start..input_start + Q1_BLOCK_VALUES],
                    &gate_payload[packed_base + 2..packed_base + Q1_BLOCK_BYTES],
                    &up_payload[packed_base + 2..packed_base + Q1_BLOCK_BYTES],
                );
                gate_dot += scales.0 * block_dots.0;
                up_dot += scales.1 * block_dots.1;
            }
            let index = input_row * output_dim + output_row;
            unsafe {
                *((gate_address as *mut f32).add(index)) = gate_dot;
                *((up_address as *mut f32).add(index)) = up_dot;
            }
        }
    });
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn aarch64_f16_to_f32<const HARDWARE_FP16: bool>(bits: u16) -> f32 {
    if HARDWARE_FP16 {
        unsafe { aarch64_f16_to_f32_hardware(bits) }
    } else {
        f16_to_f32(bits)
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn aarch64_f16_pair_to_f32<const HARDWARE_FP16: bool>(first: u16, second: u16) -> (f32, f32) {
    if HARDWARE_FP16 {
        unsafe { aarch64_f16_pair_to_f32_hardware(first, second) }
    } else {
        (f16_to_f32(first), f16_to_f32(second))
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn aarch64_f16_quad_to_f32<const HARDWARE_FP16: bool>(bits: [u16; 4]) -> [f32; 4] {
    let first = aarch64_f16_pair_to_f32::<HARDWARE_FP16>(bits[0], bits[1]);
    let second = aarch64_f16_pair_to_f32::<HARDWARE_FP16>(bits[2], bits[3]);
    [first.0, first.1, second.0, second.1]
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
unsafe fn aarch64_f16_to_f32_hardware(bits: u16) -> f32 {
    use std::arch::aarch64::{vcvt_f32_f16, vdup_n_u16, vgetq_lane_f32, vreinterpret_f16_u16};

    let half = vreinterpret_f16_u16(vdup_n_u16(bits));
    vgetq_lane_f32(vcvt_f32_f16(half), 0)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
unsafe fn aarch64_f16_pair_to_f32_hardware(first: u16, second: u16) -> (f32, f32) {
    use std::arch::aarch64::{vcvt_f32_f16, vgetq_lane_f32, vld1_u16, vreinterpret_f16_u16};

    let bits = [first, second, 0, 0];
    let half = vreinterpret_f16_u16(vld1_u16(bits.as_ptr()));
    let values = vcvt_f32_f16(half);
    (vgetq_lane_f32(values, 0), vgetq_lane_f32(values, 1))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn project_host_q1_0_swiglu_gate_up_avx512_unchecked(
    gate_payload: &[u8],
    up_payload: &[u8],
    input: &[f32],
    activated: &mut [f32],
    input_dim: usize,
    output_dim: usize,
) {
    let blocks_per_output = input_dim / Q1_BLOCK_VALUES;
    let packed_output_bytes = blocks_per_output * Q1_BLOCK_BYTES;
    activated
        .par_iter_mut()
        .enumerate()
        .for_each(|(index, dst)| {
            let input_row = index / output_dim;
            let output_row = index % output_dim;
            let input_base = input_row * input_dim;
            let weight_base = output_row * packed_output_bytes;
            let mut gate_dot = 0.0f32;
            let mut up_dot = 0.0f32;
            for block in 0..blocks_per_output {
                let packed_base = weight_base + block * Q1_BLOCK_BYTES;
                let gate_scale = f16_to_f32(u16::from_le_bytes([
                    gate_payload[packed_base],
                    gate_payload[packed_base + 1],
                ]));
                let up_scale = f16_to_f32(u16::from_le_bytes([
                    up_payload[packed_base],
                    up_payload[packed_base + 1],
                ]));
                let input_start = input_base + block * Q1_BLOCK_VALUES;
                let (gate_block, up_block) = unsafe {
                    q1_dot_block_pair_x86_avx512(
                        input.as_ptr().add(input_start),
                        gate_payload.as_ptr().add(packed_base + 2),
                        up_payload.as_ptr().add(packed_base + 2),
                    )
                };
                gate_dot += gate_scale * gate_block;
                up_dot += up_scale * up_block;
            }
            *dst = silu(gate_dot) * up_dot;
        });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn project_host_q1_0_swiglu_gate_up_avx512_row_pair_unchecked(
    gate_payload: &[u8],
    up_payload: &[u8],
    input: &[f32],
    activated: &mut [f32],
    input_dim: usize,
    output_dim: usize,
) {
    let blocks_per_output = input_dim / Q1_BLOCK_VALUES;
    let packed_output_bytes = blocks_per_output * Q1_BLOCK_BYTES;
    activated
        .par_chunks_mut(2)
        .enumerate()
        .for_each(|(pair_index, dst)| {
            let index = pair_index * 2;
            let input_row = index / output_dim;
            let output_row = index % output_dim;
            let input_base = input_row * input_dim;
            let first_weight_base = output_row * packed_output_bytes;
            let second_weight_base = (output_row + 1) * packed_output_bytes;
            let mut first_gate_dot = 0.0f32;
            let mut first_up_dot = 0.0f32;
            let mut second_gate_dot = 0.0f32;
            let mut second_up_dot = 0.0f32;
            for block in 0..blocks_per_output {
                let first_packed = first_weight_base + block * Q1_BLOCK_BYTES;
                let second_packed = second_weight_base + block * Q1_BLOCK_BYTES;
                let first_gate_scale = f16_to_f32(u16::from_le_bytes([
                    gate_payload[first_packed],
                    gate_payload[first_packed + 1],
                ]));
                let first_up_scale = f16_to_f32(u16::from_le_bytes([
                    up_payload[first_packed],
                    up_payload[first_packed + 1],
                ]));
                let second_gate_scale = f16_to_f32(u16::from_le_bytes([
                    gate_payload[second_packed],
                    gate_payload[second_packed + 1],
                ]));
                let second_up_scale = f16_to_f32(u16::from_le_bytes([
                    up_payload[second_packed],
                    up_payload[second_packed + 1],
                ]));
                let input_start = input_base + block * Q1_BLOCK_VALUES;
                let (first_gate, first_up, second_gate, second_up) = unsafe {
                    q1_dot_block_quad_x86_avx512(
                        input.as_ptr().add(input_start),
                        gate_payload.as_ptr().add(first_packed + 2),
                        up_payload.as_ptr().add(first_packed + 2),
                        gate_payload.as_ptr().add(second_packed + 2),
                        up_payload.as_ptr().add(second_packed + 2),
                    )
                };
                first_gate_dot += first_gate_scale * first_gate;
                first_up_dot += first_up_scale * first_up;
                second_gate_dot += second_gate_scale * second_gate;
                second_up_dot += second_up_scale * second_up;
            }
            dst[0] = silu(first_gate_dot) * first_up_dot;
            dst[1] = silu(second_gate_dot) * second_up_dot;
        });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn project_host_q1_0_into_avx512_row_pair_unchecked(
    payload: &[u8],
    input: &[f32],
    output: &mut [f32],
    input_dim: usize,
    output_dim: usize,
) {
    let blocks_per_output = input_dim / Q1_BLOCK_VALUES;
    let packed_output_bytes = blocks_per_output * Q1_BLOCK_BYTES;
    output
        .par_chunks_mut(2)
        .enumerate()
        .for_each(|(pair_index, dst)| {
            let index = pair_index * 2;
            let input_row = index / output_dim;
            let output_row = index % output_dim;
            let input_base = input_row * input_dim;
            let first_weight_base = output_row * packed_output_bytes;
            let second_weight_base = (output_row + 1) * packed_output_bytes;
            let mut first_dot = 0.0f32;
            let mut second_dot = 0.0f32;
            for block in 0..blocks_per_output {
                let first_packed = first_weight_base + block * Q1_BLOCK_BYTES;
                let second_packed = second_weight_base + block * Q1_BLOCK_BYTES;
                let first_scale = f16_to_f32(u16::from_le_bytes([
                    payload[first_packed],
                    payload[first_packed + 1],
                ]));
                let second_scale = f16_to_f32(u16::from_le_bytes([
                    payload[second_packed],
                    payload[second_packed + 1],
                ]));
                let input_start = input_base + block * Q1_BLOCK_VALUES;
                let (first_block, second_block) = unsafe {
                    q1_dot_block_output_pair_x86_avx512(
                        input.as_ptr().add(input_start),
                        payload.as_ptr().add(first_packed + 2),
                        payload.as_ptr().add(second_packed + 2),
                    )
                };
                first_dot += first_scale * first_block;
                second_dot += second_scale * second_block;
            }
            dst[0] = first_dot;
            dst[1] = second_dot;
        });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,f16c")]
unsafe fn project_host_q1_0_swiglu_gate_up_avx512_row_pair_f16c_unchecked<
    const PACKED_SCALES: bool,
>(
    gate_payload: &[u8],
    up_payload: &[u8],
    input: &[f32],
    activated: &mut [f32],
    input_dim: usize,
    output_dim: usize,
) {
    let blocks_per_output = input_dim / Q1_BLOCK_VALUES;
    let packed_output_bytes = blocks_per_output * Q1_BLOCK_BYTES;
    activated
        .par_chunks_mut(2)
        .enumerate()
        .for_each(|(pair_index, dst)| {
            let index = pair_index * 2;
            let input_row = index / output_dim;
            let output_row = index % output_dim;
            let input_base = input_row * input_dim;
            let first_weight_base = output_row * packed_output_bytes;
            let second_weight_base = (output_row + 1) * packed_output_bytes;
            let mut first_gate_dot = 0.0f32;
            let mut first_up_dot = 0.0f32;
            let mut second_gate_dot = 0.0f32;
            let mut second_up_dot = 0.0f32;
            for block in 0..blocks_per_output {
                let first_packed = first_weight_base + block * Q1_BLOCK_BYTES;
                let second_packed = second_weight_base + block * Q1_BLOCK_BYTES;
                let [first_gate_scale, first_up_scale, second_gate_scale, second_up_scale] =
                    if PACKED_SCALES {
                        unsafe {
                            decode_f16c_quad(
                                u16::from_le_bytes([
                                    gate_payload[first_packed],
                                    gate_payload[first_packed + 1],
                                ]),
                                u16::from_le_bytes([
                                    up_payload[first_packed],
                                    up_payload[first_packed + 1],
                                ]),
                                u16::from_le_bytes([
                                    gate_payload[second_packed],
                                    gate_payload[second_packed + 1],
                                ]),
                                u16::from_le_bytes([
                                    up_payload[second_packed],
                                    up_payload[second_packed + 1],
                                ]),
                            )
                        }
                    } else {
                        unsafe {
                            [
                                decode_f16c_single(u16::from_le_bytes([
                                    gate_payload[first_packed],
                                    gate_payload[first_packed + 1],
                                ])),
                                decode_f16c_single(u16::from_le_bytes([
                                    up_payload[first_packed],
                                    up_payload[first_packed + 1],
                                ])),
                                decode_f16c_single(u16::from_le_bytes([
                                    gate_payload[second_packed],
                                    gate_payload[second_packed + 1],
                                ])),
                                decode_f16c_single(u16::from_le_bytes([
                                    up_payload[second_packed],
                                    up_payload[second_packed + 1],
                                ])),
                            ]
                        }
                    };
                let input_start = input_base + block * Q1_BLOCK_VALUES;
                let (first_gate, first_up, second_gate, second_up) = unsafe {
                    q1_dot_block_quad_x86_avx512(
                        input.as_ptr().add(input_start),
                        gate_payload.as_ptr().add(first_packed + 2),
                        up_payload.as_ptr().add(first_packed + 2),
                        gate_payload.as_ptr().add(second_packed + 2),
                        up_payload.as_ptr().add(second_packed + 2),
                    )
                };
                first_gate_dot += first_gate_scale * first_gate;
                first_up_dot += first_up_scale * first_up;
                second_gate_dot += second_gate_scale * second_gate;
                second_up_dot += second_up_scale * second_up;
            }
            dst[0] = silu(first_gate_dot) * first_up_dot;
            dst[1] = silu(second_gate_dot) * second_up_dot;
        });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,f16c")]
unsafe fn project_host_q1_0_swiglu_gate_up_avx512_row_pair_f16c_packed_sign_xor_unchecked(
    gate_payload: &[u8],
    up_payload: &[u8],
    input: &[f32],
    activated: &mut [f32],
    input_dim: usize,
    output_dim: usize,
) {
    let blocks_per_output = input_dim / Q1_BLOCK_VALUES;
    let packed_output_bytes = blocks_per_output * Q1_BLOCK_BYTES;
    activated
        .par_chunks_mut(2)
        .enumerate()
        .for_each(|(pair_index, dst)| {
            let index = pair_index * 2;
            let input_row = index / output_dim;
            let output_row = index % output_dim;
            let input_base = input_row * input_dim;
            let first_weight_base = output_row * packed_output_bytes;
            let second_weight_base = (output_row + 1) * packed_output_bytes;
            let mut first_gate_dot = 0.0f32;
            let mut first_up_dot = 0.0f32;
            let mut second_gate_dot = 0.0f32;
            let mut second_up_dot = 0.0f32;
            for block in 0..blocks_per_output {
                let first_packed = first_weight_base + block * Q1_BLOCK_BYTES;
                let second_packed = second_weight_base + block * Q1_BLOCK_BYTES;
                let [first_gate_scale, first_up_scale, second_gate_scale, second_up_scale] =
                    unsafe {
                        decode_f16c_quad(
                            u16::from_le_bytes([
                                gate_payload[first_packed],
                                gate_payload[first_packed + 1],
                            ]),
                            u16::from_le_bytes([
                                up_payload[first_packed],
                                up_payload[first_packed + 1],
                            ]),
                            u16::from_le_bytes([
                                gate_payload[second_packed],
                                gate_payload[second_packed + 1],
                            ]),
                            u16::from_le_bytes([
                                up_payload[second_packed],
                                up_payload[second_packed + 1],
                            ]),
                        )
                    };
                let input_start = input_base + block * Q1_BLOCK_VALUES;
                let (first_gate, first_up, second_gate, second_up) = unsafe {
                    q1_dot_block_quad_sign_xor_x86_avx512(
                        input.as_ptr().add(input_start),
                        gate_payload.as_ptr().add(first_packed + 2),
                        up_payload.as_ptr().add(first_packed + 2),
                        gate_payload.as_ptr().add(second_packed + 2),
                        up_payload.as_ptr().add(second_packed + 2),
                    )
                };
                first_gate_dot += first_gate_scale * first_gate;
                first_up_dot += first_up_scale * first_up;
                second_gate_dot += second_gate_scale * second_gate;
                second_up_dot += second_up_scale * second_up;
            }
            dst[0] = silu(first_gate_dot) * first_up_dot;
            dst[1] = silu(second_gate_dot) * second_up_dot;
        });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,f16c")]
unsafe fn project_host_q1_0_into_avx512_row_pair_f16c_unchecked<
    const PACKED_SCALES: bool,
    const SIGN_XOR: bool,
>(
    payload: &[u8],
    input: &[f32],
    output: &mut [f32],
    input_dim: usize,
    output_dim: usize,
) {
    let blocks_per_output = input_dim / Q1_BLOCK_VALUES;
    let packed_output_bytes = blocks_per_output * Q1_BLOCK_BYTES;
    output
        .par_chunks_mut(2)
        .enumerate()
        .for_each(|(pair_index, dst)| {
            let index = pair_index * 2;
            let input_row = index / output_dim;
            let output_row = index % output_dim;
            let input_base = input_row * input_dim;
            let first_weight_base = output_row * packed_output_bytes;
            let second_weight_base = (output_row + 1) * packed_output_bytes;
            let mut first_dot = 0.0f32;
            let mut second_dot = 0.0f32;
            for block in 0..blocks_per_output {
                let first_packed = first_weight_base + block * Q1_BLOCK_BYTES;
                let second_packed = second_weight_base + block * Q1_BLOCK_BYTES;
                let [first_scale, second_scale] = if PACKED_SCALES {
                    unsafe {
                        decode_f16c_pair(
                            u16::from_le_bytes([payload[first_packed], payload[first_packed + 1]]),
                            u16::from_le_bytes([
                                payload[second_packed],
                                payload[second_packed + 1],
                            ]),
                        )
                    }
                } else {
                    unsafe {
                        [
                            decode_f16c_single(u16::from_le_bytes([
                                payload[first_packed],
                                payload[first_packed + 1],
                            ])),
                            decode_f16c_single(u16::from_le_bytes([
                                payload[second_packed],
                                payload[second_packed + 1],
                            ])),
                        ]
                    }
                };
                let input_start = input_base + block * Q1_BLOCK_VALUES;
                let (first_block, second_block) = unsafe {
                    if SIGN_XOR {
                        q1_dot_block_output_pair_sign_xor_x86_avx512(
                            input.as_ptr().add(input_start),
                            payload.as_ptr().add(first_packed + 2),
                            payload.as_ptr().add(second_packed + 2),
                        )
                    } else {
                        q1_dot_block_output_pair_x86_avx512(
                            input.as_ptr().add(input_start),
                            payload.as_ptr().add(first_packed + 2),
                            payload.as_ptr().add(second_packed + 2),
                        )
                    }
                };
                first_dot += first_scale * first_block;
                second_dot += second_scale * second_block;
            }
            dst[0] = first_dot;
            dst[1] = second_dot;
        });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,f16c")]
unsafe fn project_host_q1_0_into_avx512_output_quad_f16c_packed_unchecked(
    payload: &[u8],
    input: &[f32],
    output: &mut [f32],
    input_dim: usize,
    output_dim: usize,
) {
    let blocks_per_output = input_dim / Q1_BLOCK_VALUES;
    let packed_output_bytes = blocks_per_output * Q1_BLOCK_BYTES;
    output
        .par_chunks_mut(4)
        .enumerate()
        .for_each(|(quad_index, dst)| {
            let index = quad_index * 4;
            let input_row = index / output_dim;
            let output_row = index % output_dim;
            let input_base = input_row * input_dim;
            let weight_bases = [
                output_row * packed_output_bytes,
                (output_row + 1) * packed_output_bytes,
                (output_row + 2) * packed_output_bytes,
                (output_row + 3) * packed_output_bytes,
            ];
            let mut dots = [0.0f32; 4];
            for block in 0..blocks_per_output {
                let packed = weight_bases.map(|base| base + block * Q1_BLOCK_BYTES);
                let scales = unsafe {
                    decode_f16c_quad(
                        u16::from_le_bytes([payload[packed[0]], payload[packed[0] + 1]]),
                        u16::from_le_bytes([payload[packed[1]], payload[packed[1] + 1]]),
                        u16::from_le_bytes([payload[packed[2]], payload[packed[2] + 1]]),
                        u16::from_le_bytes([payload[packed[3]], payload[packed[3] + 1]]),
                    )
                };
                let input_start = input_base + block * Q1_BLOCK_VALUES;
                let block_dots = unsafe {
                    q1_dot_block_quad_x86_avx512(
                        input.as_ptr().add(input_start),
                        payload.as_ptr().add(packed[0] + 2),
                        payload.as_ptr().add(packed[1] + 2),
                        payload.as_ptr().add(packed[2] + 2),
                        payload.as_ptr().add(packed[3] + 2),
                    )
                };
                dots[0] += scales[0] * block_dots.0;
                dots[1] += scales[1] * block_dots.1;
                dots[2] += scales[2] * block_dots.2;
                dots[3] += scales[3] * block_dots.3;
            }
            dst.copy_from_slice(&dots);
        });
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "f16c")]
unsafe fn decode_f16c_single(bits: u16) -> f32 {
    use std::arch::x86_64::{_mm_cvtph_ps, _mm_cvtsi32_si128, _mm_cvtss_f32};

    _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits as i32)))
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "f16c")]
unsafe fn decode_f16c_pair(first: u16, second: u16) -> [f32; 2] {
    use std::arch::x86_64::{_mm_cvtph_ps, _mm_cvtsi32_si128, _mm_storeu_ps};

    let packed = u32::from(first) | (u32::from(second) << 16);
    let converted = _mm_cvtph_ps(_mm_cvtsi32_si128(packed as i32));
    let mut lanes = [0.0f32; 4];
    unsafe { _mm_storeu_ps(lanes.as_mut_ptr(), converted) };
    [lanes[0], lanes[1]]
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "f16c")]
unsafe fn decode_f16c_quad(first: u16, second: u16, third: u16, fourth: u16) -> [f32; 4] {
    use std::arch::x86_64::{_mm_cvtph_ps, _mm_cvtsi64_si128, _mm_storeu_ps};

    let packed = u64::from(first)
        | (u64::from(second) << 16)
        | (u64::from(third) << 32)
        | (u64::from(fourth) << 48);
    let converted = _mm_cvtph_ps(_mm_cvtsi64_si128(packed as i64));
    let mut lanes = [0.0f32; 4];
    unsafe { _mm_storeu_ps(lanes.as_mut_ptr(), converted) };
    lanes
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn project_host_q1_0_swiglu_gate_up_avx512_prompt_output_major_unchecked(
    gate_payload: &[u8],
    up_payload: &[u8],
    input: &[f32],
    activated: &mut [f32],
    rows: usize,
    input_dim: usize,
    output_dim: usize,
) {
    let blocks_per_output = input_dim / Q1_BLOCK_VALUES;
    let packed_output_bytes = blocks_per_output * Q1_BLOCK_BYTES;
    let activated_address = activated.as_mut_ptr() as usize;
    (0..output_dim).into_par_iter().for_each(|output_row| {
        let weight_base = output_row * packed_output_bytes;
        for input_row in 0..rows {
            let input_base = input_row * input_dim;
            let mut gate_dot = 0.0f32;
            let mut up_dot = 0.0f32;
            for block in 0..blocks_per_output {
                let packed_base = weight_base + block * Q1_BLOCK_BYTES;
                let gate_scale = f16_to_f32(u16::from_le_bytes([
                    gate_payload[packed_base],
                    gate_payload[packed_base + 1],
                ]));
                let up_scale = f16_to_f32(u16::from_le_bytes([
                    up_payload[packed_base],
                    up_payload[packed_base + 1],
                ]));
                let input_start = input_base + block * Q1_BLOCK_VALUES;
                let (gate_block, up_block) = unsafe {
                    q1_dot_block_pair_x86_avx512(
                        input.as_ptr().add(input_start),
                        gate_payload.as_ptr().add(packed_base + 2),
                        up_payload.as_ptr().add(packed_base + 2),
                    )
                };
                gate_dot += gate_scale * gate_block;
                up_dot += up_scale * up_block;
            }
            unsafe {
                *((activated_address as *mut f32).add(input_row * output_dim + output_row)) =
                    silu(gate_dot) * up_dot;
            }
        }
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn project_host_q1_0_into_avx512_prompt_output_major_direct_unchecked(
    payload: &[u8],
    input: &[f32],
    output: &mut [f32],
    rows: usize,
    input_dim: usize,
    output_dim: usize,
) {
    let blocks_per_output = input_dim / Q1_BLOCK_VALUES;
    let packed_output_bytes = blocks_per_output * Q1_BLOCK_BYTES;
    let output_address = output.as_mut_ptr() as usize;
    (0..output_dim).into_par_iter().for_each(|output_row| {
        let weight_base = output_row * packed_output_bytes;
        for input_row in 0..rows {
            let input_base = input_row * input_dim;
            let mut dot = 0.0f32;
            for block in 0..blocks_per_output {
                let packed_base = weight_base + block * Q1_BLOCK_BYTES;
                let scale = f16_to_f32(u16::from_le_bytes([
                    payload[packed_base],
                    payload[packed_base + 1],
                ]));
                let input_start = input_base + block * Q1_BLOCK_VALUES;
                dot += scale
                    * unsafe {
                        q1_dot_block_x86_avx512(
                            input.as_ptr().add(input_start),
                            payload.as_ptr().add(packed_base + 2),
                        )
                    };
            }
            unsafe {
                *((output_address as *mut f32).add(input_row * output_dim + output_row)) = dot;
            }
        }
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn project_host_q1_0_swiglu_gate_up_avx512_prompt_tiled_unchecked(
    gate_payload: &[u8],
    up_payload: &[u8],
    input: &[f32],
    activated: &mut [f32],
    rows: usize,
    input_dim: usize,
    output_dim: usize,
    row_tile: usize,
    output_tile: usize,
) {
    let blocks_per_output = input_dim / Q1_BLOCK_VALUES;
    let packed_output_bytes = blocks_per_output * Q1_BLOCK_BYTES;
    let row_tiles = rows.div_ceil(row_tile);
    let output_tiles = output_dim.div_ceil(output_tile);
    let activated_address = activated.as_mut_ptr() as usize;
    (0..row_tiles.saturating_mul(output_tiles))
        .into_par_iter()
        .for_each(|tile_index| {
            let row_start = (tile_index / output_tiles) * row_tile;
            let row_end = (row_start + row_tile).min(rows);
            let output_start = (tile_index % output_tiles) * output_tile;
            let output_end = (output_start + output_tile).min(output_dim);
            for output_row in output_start..output_end {
                let weight_base = output_row * packed_output_bytes;
                for input_row in row_start..row_end {
                    let input_base = input_row * input_dim;
                    let mut gate_dot = 0.0f32;
                    let mut up_dot = 0.0f32;
                    for block in 0..blocks_per_output {
                        let packed_base = weight_base + block * Q1_BLOCK_BYTES;
                        let gate_scale = f16_to_f32(u16::from_le_bytes([
                            gate_payload[packed_base],
                            gate_payload[packed_base + 1],
                        ]));
                        let up_scale = f16_to_f32(u16::from_le_bytes([
                            up_payload[packed_base],
                            up_payload[packed_base + 1],
                        ]));
                        let input_start = input_base + block * Q1_BLOCK_VALUES;
                        let (gate_block, up_block) = unsafe {
                            q1_dot_block_pair_x86_avx512(
                                input.as_ptr().add(input_start),
                                gate_payload.as_ptr().add(packed_base + 2),
                                up_payload.as_ptr().add(packed_base + 2),
                            )
                        };
                        gate_dot += gate_scale * gate_block;
                        up_dot += up_scale * up_block;
                    }
                    unsafe {
                        *((activated_address as *mut f32)
                            .add(input_row * output_dim + output_row)) = silu(gate_dot) * up_dot;
                    }
                }
            }
        });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn project_host_q1_0_into_avx512_prompt_tiled_unchecked(
    payload: &[u8],
    input: &[f32],
    output: &mut [f32],
    rows: usize,
    input_dim: usize,
    output_dim: usize,
    row_tile: usize,
    output_tile: usize,
) {
    let blocks_per_output = input_dim / Q1_BLOCK_VALUES;
    let packed_output_bytes = blocks_per_output * Q1_BLOCK_BYTES;
    let row_tiles = rows.div_ceil(row_tile);
    let output_tiles = output_dim.div_ceil(output_tile);
    let output_address = output.as_mut_ptr() as usize;
    (0..row_tiles.saturating_mul(output_tiles))
        .into_par_iter()
        .for_each(|tile_index| {
            let row_start = (tile_index / output_tiles) * row_tile;
            let row_end = (row_start + row_tile).min(rows);
            let output_start = (tile_index % output_tiles) * output_tile;
            let output_end = (output_start + output_tile).min(output_dim);
            for output_row in output_start..output_end {
                let weight_base = output_row * packed_output_bytes;
                for input_row in row_start..row_end {
                    let input_base = input_row * input_dim;
                    let mut dot = 0.0f32;
                    for block in 0..blocks_per_output {
                        let packed_base = weight_base + block * Q1_BLOCK_BYTES;
                        let scale = f16_to_f32(u16::from_le_bytes([
                            payload[packed_base],
                            payload[packed_base + 1],
                        ]));
                        let input_start = input_base + block * Q1_BLOCK_VALUES;
                        dot += scale
                            * unsafe {
                                q1_dot_block_x86_avx512(
                                    input.as_ptr().add(input_start),
                                    payload.as_ptr().add(packed_base + 2),
                                )
                            };
                    }
                    unsafe {
                        *((output_address as *mut f32).add(input_row * output_dim + output_row)) =
                            dot;
                    }
                }
            }
        });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn q1_dot_block_x86_avx512(input: *const f32, signs: *const u8) -> f32 {
    use std::arch::x86_64::{
        __mmask16, _mm512_add_ps, _mm512_loadu_ps, _mm512_mask_blend_ps, _mm512_reduce_add_ps,
        _mm512_setzero_ps, _mm512_sub_ps,
    };

    let zero = _mm512_setzero_ps();
    let mut sum = zero;
    for pair_index in 0..8 {
        let packed = u16::from_le_bytes([unsafe { *signs.add(pair_index * 2) }, unsafe {
            *signs.add(pair_index * 2 + 1)
        }]);
        let values = unsafe { _mm512_loadu_ps(input.add(pair_index * 16)) };
        let negative = _mm512_sub_ps(zero, values);
        let signed = _mm512_mask_blend_ps(packed as __mmask16, negative, values);
        sum = _mm512_add_ps(sum, signed);
    }
    _mm512_reduce_add_ps(sum)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn q1_dot_block_pair_x86_avx512(
    input: *const f32,
    gate_signs: *const u8,
    up_signs: *const u8,
) -> (f32, f32) {
    use std::arch::x86_64::{
        __mmask16, _mm512_add_ps, _mm512_loadu_ps, _mm512_mask_blend_ps, _mm512_reduce_add_ps,
        _mm512_setzero_ps, _mm512_sub_ps,
    };

    let zero = _mm512_setzero_ps();
    let mut gate_sum = zero;
    let mut up_sum = zero;
    for pair_index in 0..8 {
        let gate_packed =
            u16::from_le_bytes([unsafe { *gate_signs.add(pair_index * 2) }, unsafe {
                *gate_signs.add(pair_index * 2 + 1)
            }]);
        let up_packed = u16::from_le_bytes([unsafe { *up_signs.add(pair_index * 2) }, unsafe {
            *up_signs.add(pair_index * 2 + 1)
        }]);
        let values = unsafe { _mm512_loadu_ps(input.add(pair_index * 16)) };
        let negative = _mm512_sub_ps(zero, values);
        let gate_signed = _mm512_mask_blend_ps(gate_packed as __mmask16, negative, values);
        let up_signed = _mm512_mask_blend_ps(up_packed as __mmask16, negative, values);
        gate_sum = _mm512_add_ps(gate_sum, gate_signed);
        up_sum = _mm512_add_ps(up_sum, up_signed);
    }
    (_mm512_reduce_add_ps(gate_sum), _mm512_reduce_add_ps(up_sum))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn q1_dot_block_output_pair_x86_avx512(
    input: *const f32,
    first_signs: *const u8,
    second_signs: *const u8,
) -> (f32, f32) {
    use std::arch::x86_64::{
        __mmask16, _mm512_add_ps, _mm512_loadu_ps, _mm512_mask_blend_ps, _mm512_reduce_add_ps,
        _mm512_setzero_ps, _mm512_sub_ps,
    };

    let zero = _mm512_setzero_ps();
    let mut first_sum = zero;
    let mut second_sum = zero;
    for pair_index in 0..8 {
        let first_packed =
            u16::from_le_bytes([unsafe { *first_signs.add(pair_index * 2) }, unsafe {
                *first_signs.add(pair_index * 2 + 1)
            }]);
        let second_packed =
            u16::from_le_bytes([unsafe { *second_signs.add(pair_index * 2) }, unsafe {
                *second_signs.add(pair_index * 2 + 1)
            }]);
        let values = unsafe { _mm512_loadu_ps(input.add(pair_index * 16)) };
        let negative = _mm512_sub_ps(zero, values);
        let first_signed = _mm512_mask_blend_ps(first_packed as __mmask16, negative, values);
        let second_signed = _mm512_mask_blend_ps(second_packed as __mmask16, negative, values);
        first_sum = _mm512_add_ps(first_sum, first_signed);
        second_sum = _mm512_add_ps(second_sum, second_signed);
    }
    (
        _mm512_reduce_add_ps(first_sum),
        _mm512_reduce_add_ps(second_sum),
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn q1_dot_block_output_pair_sign_xor_x86_avx512(
    input: *const f32,
    first_signs: *const u8,
    second_signs: *const u8,
) -> (f32, f32) {
    use std::arch::x86_64::{
        __mmask16, _mm512_add_ps, _mm512_castps_si512, _mm512_castsi512_ps, _mm512_loadu_ps,
        _mm512_mask_xor_epi32, _mm512_reduce_add_ps, _mm512_set1_epi32, _mm512_setzero_ps,
    };

    let sign_bit = _mm512_set1_epi32(i32::MIN);
    let mut first_sum = _mm512_setzero_ps();
    let mut second_sum = _mm512_setzero_ps();
    for pair_index in 0..8 {
        let load_mask = |signs: *const u8| {
            u16::from_le_bytes([unsafe { *signs.add(pair_index * 2) }, unsafe {
                *signs.add(pair_index * 2 + 1)
            }])
        };
        let first_packed = load_mask(first_signs);
        let second_packed = load_mask(second_signs);
        let values = unsafe { _mm512_loadu_ps(input.add(pair_index * 16)) };
        let value_bits = _mm512_castps_si512(values);
        let signed = |mask: u16| {
            _mm512_castsi512_ps(_mm512_mask_xor_epi32(
                value_bits,
                (!mask) as __mmask16,
                value_bits,
                sign_bit,
            ))
        };
        first_sum = _mm512_add_ps(first_sum, signed(first_packed));
        second_sum = _mm512_add_ps(second_sum, signed(second_packed));
    }
    (
        _mm512_reduce_add_ps(first_sum),
        _mm512_reduce_add_ps(second_sum),
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn q1_dot_block_quad_x86_avx512(
    input: *const f32,
    first_gate_signs: *const u8,
    first_up_signs: *const u8,
    second_gate_signs: *const u8,
    second_up_signs: *const u8,
) -> (f32, f32, f32, f32) {
    use std::arch::x86_64::{
        __mmask16, _mm512_add_ps, _mm512_loadu_ps, _mm512_mask_blend_ps, _mm512_reduce_add_ps,
        _mm512_setzero_ps, _mm512_sub_ps,
    };

    let zero = _mm512_setzero_ps();
    let mut first_gate_sum = zero;
    let mut first_up_sum = zero;
    let mut second_gate_sum = zero;
    let mut second_up_sum = zero;
    for pair_index in 0..8 {
        let load_mask = |signs: *const u8| {
            u16::from_le_bytes([unsafe { *signs.add(pair_index * 2) }, unsafe {
                *signs.add(pair_index * 2 + 1)
            }])
        };
        let first_gate_packed = load_mask(first_gate_signs);
        let first_up_packed = load_mask(first_up_signs);
        let second_gate_packed = load_mask(second_gate_signs);
        let second_up_packed = load_mask(second_up_signs);
        let values = unsafe { _mm512_loadu_ps(input.add(pair_index * 16)) };
        let negative = _mm512_sub_ps(zero, values);
        first_gate_sum = _mm512_add_ps(
            first_gate_sum,
            _mm512_mask_blend_ps(first_gate_packed as __mmask16, negative, values),
        );
        first_up_sum = _mm512_add_ps(
            first_up_sum,
            _mm512_mask_blend_ps(first_up_packed as __mmask16, negative, values),
        );
        second_gate_sum = _mm512_add_ps(
            second_gate_sum,
            _mm512_mask_blend_ps(second_gate_packed as __mmask16, negative, values),
        );
        second_up_sum = _mm512_add_ps(
            second_up_sum,
            _mm512_mask_blend_ps(second_up_packed as __mmask16, negative, values),
        );
    }
    (
        _mm512_reduce_add_ps(first_gate_sum),
        _mm512_reduce_add_ps(first_up_sum),
        _mm512_reduce_add_ps(second_gate_sum),
        _mm512_reduce_add_ps(second_up_sum),
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn q1_dot_block_quad_sign_xor_x86_avx512(
    input: *const f32,
    first_gate_signs: *const u8,
    first_up_signs: *const u8,
    second_gate_signs: *const u8,
    second_up_signs: *const u8,
) -> (f32, f32, f32, f32) {
    use std::arch::x86_64::{
        __mmask16, _mm512_add_ps, _mm512_castps_si512, _mm512_castsi512_ps, _mm512_loadu_ps,
        _mm512_mask_xor_epi32, _mm512_reduce_add_ps, _mm512_set1_epi32, _mm512_setzero_ps,
    };

    let sign_bit = _mm512_set1_epi32(i32::MIN);
    let mut first_gate_sum = _mm512_setzero_ps();
    let mut first_up_sum = _mm512_setzero_ps();
    let mut second_gate_sum = _mm512_setzero_ps();
    let mut second_up_sum = _mm512_setzero_ps();
    for pair_index in 0..8 {
        let load_mask = |signs: *const u8| {
            u16::from_le_bytes([unsafe { *signs.add(pair_index * 2) }, unsafe {
                *signs.add(pair_index * 2 + 1)
            }])
        };
        let first_gate_packed = load_mask(first_gate_signs);
        let first_up_packed = load_mask(first_up_signs);
        let second_gate_packed = load_mask(second_gate_signs);
        let second_up_packed = load_mask(second_up_signs);
        let values = unsafe { _mm512_loadu_ps(input.add(pair_index * 16)) };
        let value_bits = _mm512_castps_si512(values);
        let signed = |mask: u16| {
            _mm512_castsi512_ps(_mm512_mask_xor_epi32(
                value_bits,
                (!mask) as __mmask16,
                value_bits,
                sign_bit,
            ))
        };
        first_gate_sum = _mm512_add_ps(first_gate_sum, signed(first_gate_packed));
        first_up_sum = _mm512_add_ps(first_up_sum, signed(first_up_packed));
        second_gate_sum = _mm512_add_ps(second_gate_sum, signed(second_gate_packed));
        second_up_sum = _mm512_add_ps(second_up_sum, signed(second_up_packed));
    }
    (
        _mm512_reduce_add_ps(first_gate_sum),
        _mm512_reduce_add_ps(first_up_sum),
        _mm512_reduce_add_ps(second_gate_sum),
        _mm512_reduce_add_ps(second_up_sum),
    )
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn q1_dot_block_aarch64(input: &[f32], signs: &[u8]) -> f32 {
    use std::arch::aarch64::{
        vaddq_f32, vaddvq_f32, vdupq_n_f32, veorq_u32, vld1q_f32, vld1q_u32, vreinterpretq_f32_u32,
        vreinterpretq_u32_f32,
    };

    debug_assert_eq!(input.len(), Q1_BLOCK_VALUES);
    debug_assert_eq!(signs.len(), 16);
    unsafe {
        let mut sum = vdupq_n_f32(0.0);
        for (byte_index, packed) in signs.iter().copied().enumerate() {
            let input_offset = byte_index * 8;
            let low = vld1q_f32(input.as_ptr().add(input_offset));
            let high = vld1q_f32(input.as_ptr().add(input_offset + 4));
            let low_mask = vld1q_u32(Q1_SIGN_MASK4[(packed & 0x0f) as usize].as_ptr());
            let high_mask = vld1q_u32(Q1_SIGN_MASK4[(packed >> 4) as usize].as_ptr());
            let signed_low = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(low), low_mask));
            let signed_high =
                vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(high), high_mask));
            sum = vaddq_f32(sum, signed_low);
            sum = vaddq_f32(sum, signed_high);
        }
        vaddvq_f32(sum)
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn q1_dot_block_pair_aarch64(input: &[f32], first_signs: &[u8], second_signs: &[u8]) -> (f32, f32) {
    use std::arch::aarch64::{
        vaddq_f32, vaddvq_f32, vdupq_n_f32, veorq_u32, vld1q_f32, vld1q_u32, vreinterpretq_f32_u32,
        vreinterpretq_u32_f32,
    };

    debug_assert_eq!(input.len(), Q1_BLOCK_VALUES);
    debug_assert_eq!(first_signs.len(), 16);
    debug_assert_eq!(second_signs.len(), 16);
    unsafe {
        let mut first_sum = vdupq_n_f32(0.0);
        let mut second_sum = vdupq_n_f32(0.0);
        for byte_index in 0..first_signs.len() {
            let input_offset = byte_index * 8;
            let low = vld1q_f32(input.as_ptr().add(input_offset));
            let high = vld1q_f32(input.as_ptr().add(input_offset + 4));
            let first_packed = first_signs[byte_index];
            let second_packed = second_signs[byte_index];
            let signed = |values, packed: u8, shift: u32| {
                let mask = vld1q_u32(Q1_SIGN_MASK4[((packed >> shift) & 0x0f) as usize].as_ptr());
                vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(values), mask))
            };
            first_sum = vaddq_f32(first_sum, signed(low, first_packed, 0));
            first_sum = vaddq_f32(first_sum, signed(high, first_packed, 4));
            second_sum = vaddq_f32(second_sum, signed(low, second_packed, 0));
            second_sum = vaddq_f32(second_sum, signed(high, second_packed, 4));
        }
        (vaddvq_f32(first_sum), vaddvq_f32(second_sum))
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn q1_dot_block_input_pair_aarch64(
    first_input: &[f32],
    second_input: &[f32],
    signs: &[u8],
) -> (f32, f32) {
    use std::arch::aarch64::{
        vaddq_f32, vaddvq_f32, vdupq_n_f32, veorq_u32, vld1q_f32, vld1q_u32, vreinterpretq_f32_u32,
        vreinterpretq_u32_f32,
    };

    debug_assert_eq!(first_input.len(), Q1_BLOCK_VALUES);
    debug_assert_eq!(second_input.len(), Q1_BLOCK_VALUES);
    debug_assert_eq!(signs.len(), 16);
    unsafe {
        let mut first_sum = vdupq_n_f32(0.0);
        let mut second_sum = vdupq_n_f32(0.0);
        for (byte_index, packed) in signs.iter().copied().enumerate() {
            let input_offset = byte_index * 8;
            let low_mask = vld1q_u32(Q1_SIGN_MASK4[(packed & 0x0f) as usize].as_ptr());
            let high_mask = vld1q_u32(Q1_SIGN_MASK4[(packed >> 4) as usize].as_ptr());
            let signed = |input: &[f32], offset: usize, mask| {
                let values = vld1q_f32(input.as_ptr().add(offset));
                vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(values), mask))
            };
            first_sum = vaddq_f32(first_sum, signed(first_input, input_offset, low_mask));
            first_sum = vaddq_f32(first_sum, signed(first_input, input_offset + 4, high_mask));
            second_sum = vaddq_f32(second_sum, signed(second_input, input_offset, low_mask));
            second_sum = vaddq_f32(
                second_sum,
                signed(second_input, input_offset + 4, high_mask),
            );
        }
        (vaddvq_f32(first_sum), vaddvq_f32(second_sum))
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn q1_dot_block_2x2_aarch64(
    first_input: &[f32],
    second_input: &[f32],
    first_signs: &[u8],
    second_signs: &[u8],
) -> [f32; 4] {
    use std::arch::aarch64::{
        vaddq_f32, vaddvq_f32, vdupq_n_f32, veorq_u32, vld1q_f32, vld1q_u32, vreinterpretq_f32_u32,
        vreinterpretq_u32_f32,
    };

    debug_assert_eq!(first_input.len(), Q1_BLOCK_VALUES);
    debug_assert_eq!(second_input.len(), Q1_BLOCK_VALUES);
    debug_assert_eq!(first_signs.len(), 16);
    debug_assert_eq!(second_signs.len(), 16);
    unsafe {
        let mut sums = [vdupq_n_f32(0.0); 4];
        for byte_index in 0..first_signs.len() {
            let input_offset = byte_index * 8;
            let first_low = vld1q_f32(first_input.as_ptr().add(input_offset));
            let first_high = vld1q_f32(first_input.as_ptr().add(input_offset + 4));
            let second_low = vld1q_f32(second_input.as_ptr().add(input_offset));
            let second_high = vld1q_f32(second_input.as_ptr().add(input_offset + 4));
            let first_packed = first_signs[byte_index];
            let second_packed = second_signs[byte_index];
            let first_low_mask = vld1q_u32(Q1_SIGN_MASK4[(first_packed & 0x0f) as usize].as_ptr());
            let first_high_mask = vld1q_u32(Q1_SIGN_MASK4[(first_packed >> 4) as usize].as_ptr());
            let second_low_mask =
                vld1q_u32(Q1_SIGN_MASK4[(second_packed & 0x0f) as usize].as_ptr());
            let second_high_mask = vld1q_u32(Q1_SIGN_MASK4[(second_packed >> 4) as usize].as_ptr());
            let signed = |values, mask| {
                vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(values), mask))
            };
            sums[0] = vaddq_f32(sums[0], signed(first_low, first_low_mask));
            sums[0] = vaddq_f32(sums[0], signed(first_high, first_high_mask));
            sums[1] = vaddq_f32(sums[1], signed(first_low, second_low_mask));
            sums[1] = vaddq_f32(sums[1], signed(first_high, second_high_mask));
            sums[2] = vaddq_f32(sums[2], signed(second_low, first_low_mask));
            sums[2] = vaddq_f32(sums[2], signed(second_high, first_high_mask));
            sums[3] = vaddq_f32(sums[3], signed(second_low, second_low_mask));
            sums[3] = vaddq_f32(sums[3], signed(second_high, second_high_mask));
        }
        [
            vaddvq_f32(sums[0]),
            vaddvq_f32(sums[1]),
            vaddvq_f32(sums[2]),
            vaddvq_f32(sums[3]),
        ]
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn q1_dot_block_quad_aarch64(
    input: &[f32],
    first_signs: &[u8],
    second_signs: &[u8],
    third_signs: &[u8],
    fourth_signs: &[u8],
) -> [f32; 4] {
    use std::arch::aarch64::{
        vaddq_f32, vaddvq_f32, vdupq_n_f32, veorq_u32, vld1q_f32, vld1q_u32, vreinterpretq_f32_u32,
        vreinterpretq_u32_f32,
    };

    debug_assert_eq!(input.len(), Q1_BLOCK_VALUES);
    debug_assert_eq!(first_signs.len(), 16);
    debug_assert_eq!(second_signs.len(), 16);
    debug_assert_eq!(third_signs.len(), 16);
    debug_assert_eq!(fourth_signs.len(), 16);
    unsafe {
        let mut sums = [vdupq_n_f32(0.0); 4];
        for byte_index in 0..first_signs.len() {
            let input_offset = byte_index * 8;
            let low = vld1q_f32(input.as_ptr().add(input_offset));
            let high = vld1q_f32(input.as_ptr().add(input_offset + 4));
            let packed = [
                first_signs[byte_index],
                second_signs[byte_index],
                third_signs[byte_index],
                fourth_signs[byte_index],
            ];
            for index in 0..4 {
                let low_mask = vld1q_u32(Q1_SIGN_MASK4[(packed[index] & 0x0f) as usize].as_ptr());
                let high_mask = vld1q_u32(Q1_SIGN_MASK4[(packed[index] >> 4) as usize].as_ptr());
                let signed_low =
                    vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(low), low_mask));
                let signed_high =
                    vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(high), high_mask));
                sums[index] = vaddq_f32(sums[index], signed_low);
                sums[index] = vaddq_f32(sums[index], signed_high);
            }
        }
        [
            vaddvq_f32(sums[0]),
            vaddvq_f32(sums[1]),
            vaddvq_f32(sums[2]),
            vaddvq_f32(sums[3]),
        ]
    }
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 0x1) as u32;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x3ff) as u32;
    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign << 31
        } else {
            let mut exponent = -14i32;
            let mut normalized = mant;
            while normalized & 0x400 == 0 {
                normalized <<= 1;
                exponent -= 1;
            }
            normalized &= 0x3ff;
            (sign << 31) | (((exponent + 127) as u32) << 23) | (normalized << 13)
        }
    } else if exp == 0x1f {
        (sign << 31) | 0x7f800000 | (mant << 13)
    } else {
        (sign << 31) | (((exp as i32 - 15 + 127) as u32) << 23) | (mant << 13)
    };
    f32::from_bits(f32_bits)
}

/// Execute a grouped row-pair projection into one offset-indexed allocation.
/// Consumers borrow each projection directly and avoid the duplicate output
/// allocations and final scatter required by the compatibility Vec<Vec> API.
#[cfg(target_arch = "x86_64")]
pub fn project_host_q1_0_group_avx512_row_pair_f16c_flat(
    payloads: &[&[u8]],
    input: &[f32],
    rows: usize,
    input_dim: usize,
    output_dims: &[usize],
) -> Result<HostQ1ProjectionGroup, HostQ1ProjectionError> {
    if !std::is_x86_feature_detected!("avx512f") {
        return Err(HostQ1ProjectionError::Avx512Unavailable);
    }
    if payloads.is_empty() || payloads.len() != output_dims.len() {
        return Err(HostQ1ProjectionError::ProjectionGroupLengthMismatch {
            payloads: payloads.len(),
            outputs: output_dims.len(),
        });
    }
    if !std::is_x86_feature_detected!("f16c")
        || output_dims.iter().any(|output_dim| output_dim % 2 != 0)
    {
        return project_host_q1_0_group_avx512_row_pair(
            payloads,
            input,
            rows,
            input_dim,
            output_dims,
        )
        .map(HostQ1ProjectionGroup::from_scattered);
    }

    let mut offsets = Vec::with_capacity(output_dims.len() + 1);
    let mut pair_offsets = Vec::with_capacity(output_dims.len() + 1);
    offsets.push(0usize);
    pair_offsets.push(0usize);
    for output_dim in output_dims.iter().copied() {
        let output_len =
            rows.checked_mul(output_dim)
                .ok_or(HostQ1ProjectionError::OutputLengthMismatch {
                    actual: 0,
                    expected: usize::MAX,
                })?;
        let next = offsets
            .last()
            .copied()
            .unwrap_or(0)
            .checked_add(output_len)
            .ok_or(HostQ1ProjectionError::OutputLengthMismatch {
                actual: 0,
                expected: usize::MAX,
            })?;
        offsets.push(next);
        pair_offsets.push(next / 2);
    }

    let mut combined = vec![0.0f32; offsets.last().copied().unwrap_or(0)];
    for (index, (payload, output_dim)) in
        payloads.iter().zip(output_dims.iter().copied()).enumerate()
    {
        validate_projection_shape(
            payload,
            input,
            &combined[offsets[index]..offsets[index + 1]],
            rows,
            input_dim,
            output_dim,
        )?;
    }
    unsafe {
        project_host_q1_0_group_avx512_row_pair_f16c_unchecked::<true>(
            payloads,
            input,
            &mut combined,
            input_dim,
            output_dims,
            &pair_offsets,
        );
    }
    Ok(HostQ1ProjectionGroup {
        values: combined,
        offsets,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q1_row(scale_f16: u16, signs: [u8; 16]) -> Vec<u8> {
        let mut row = Vec::with_capacity(Q1_BLOCK_BYTES);
        row.extend_from_slice(&scale_f16.to_le_bytes());
        row.extend_from_slice(&signs);
        row
    }

    fn q1_payload(input_dim: usize, output_dim: usize, seed: usize) -> Vec<u8> {
        let blocks = input_dim / Q1_BLOCK_VALUES;
        let mut payload = Vec::with_capacity(blocks * output_dim * Q1_BLOCK_BYTES);
        for output in 0..output_dim {
            for block in 0..blocks {
                let sign = ((output * 17 + block * 29 + seed) & 0xff) as u8;
                payload
                    .extend_from_slice(&q1_row(0x3800 + ((output + seed) % 4) as u16, [sign; 16]));
            }
        }
        payload
    }

    #[test]
    fn projects_physical_q1_rows_without_dense_materialization() {
        let input = (1..=Q1_BLOCK_VALUES)
            .map(|value| value as f32 / 128.0)
            .collect::<Vec<_>>();
        let sum = input.iter().copied().sum::<f32>();
        let mut payload = q1_row(0x3c00, [0x00; 16]);
        payload.extend_from_slice(&q1_row(0x3c00, [0xff; 16]));

        let output = project_host_q1_0(&payload, &input, 1, 128, 2).unwrap();
        assert_eq!(output, vec![-sum, sum]);
        assert!(!payload.is_empty());
    }

    #[test]
    fn decodes_only_the_requested_physical_row() {
        let mut payload = q1_row(0x3c00, [0x00; 16]);
        payload.extend_from_slice(&q1_row(0x3800, [0xff; 16]));
        let decoded = decode_host_q1_0(&payload, 256).unwrap();
        assert_eq!(&decoded[..128], &[-1.0; 128]);
        assert_eq!(&decoded[128..], &[0.5; 128]);
    }

    #[test]
    fn preserves_row_major_batch_and_output_order() {
        let first = vec![1.0f32; Q1_BLOCK_VALUES];
        let second = vec![2.0f32; Q1_BLOCK_VALUES];
        let input = [first, second].concat();
        let mut alternating = [0u8; 16];
        for (index, byte) in alternating.iter_mut().enumerate() {
            *byte = if index % 2 == 0 { 0x55 } else { 0xaa };
        }
        let payload = q1_row(0x3800, alternating);
        let output = project_host_q1_0(&payload, &input, 2, 128, 1).unwrap();
        assert_eq!(output.len(), 2);
        assert_eq!(output[1], output[0] * 2.0);
    }

    #[test]
    fn caller_owned_output_is_exact() {
        let input = vec![1.0f32; Q1_BLOCK_VALUES];
        let payload = q1_row(0x3c00, [0xff; 16]);
        let mut output = [0.0f32; 1];
        project_host_q1_0_into(&payload, &input, &mut output, 1, 128, 1).unwrap();
        assert_eq!(output, [128.0]);
        assert_eq!(
            project_host_q1_0_into(&payload, &input, &mut [], 1, 128, 1),
            Err(HostQ1ProjectionError::OutputLengthMismatch {
                actual: 0,
                expected: 1,
            })
        );
    }

    #[test]
    fn rejects_non_physical_shapes_and_payloads() {
        assert_eq!(
            project_host_q1_0(&[], &[0.0; 127], 1, 127, 1),
            Err(HostQ1ProjectionError::InputDimensionNotBlockAligned(127))
        );
        assert_eq!(
            project_host_q1_0(&[0; Q1_BLOCK_BYTES], &[0.0; 64], 1, 128, 1),
            Err(HostQ1ProjectionError::InputLengthMismatch {
                actual: 64,
                expected: 128,
            })
        );
        assert_eq!(
            project_host_q1_0(&[0; 17], &[0.0; 128], 1, 128, 1),
            Err(HostQ1ProjectionError::PayloadLengthMismatch {
                actual: 17,
                expected: Q1_BLOCK_BYTES,
            })
        );
    }

    #[test]
    fn grouped_projection_is_bitwise_identical_to_independent_projection() {
        let input = (0..Q1_BLOCK_VALUES * 2)
            .map(|value| ((value as f32) - 63.0) / 97.0)
            .collect::<Vec<_>>();
        let mut first = Vec::new();
        first.extend_from_slice(&q1_row(0x3c00, [0x55; 16]));
        first.extend_from_slice(&q1_row(0x3800, [0xaa; 16]));
        let mut second = Vec::new();
        second.extend_from_slice(&q1_row(0x3400, [0xf0; 16]));
        second.extend_from_slice(&q1_row(0x3a00, [0x0f; 16]));

        let expected_first = project_host_q1_0(&first, &input, 1, 256, 1).unwrap();
        let expected_second = project_host_q1_0(&second, &input, 1, 256, 1).unwrap();
        let mut actual_first = vec![0.0f32; 1];
        let mut actual_second = vec![0.0f32; 1];
        let mut outputs = [actual_first.as_mut_slice(), actual_second.as_mut_slice()];
        project_host_q1_0_group_into(
            &[first.as_slice(), second.as_slice()],
            &input,
            &mut outputs,
            1,
            256,
            &[1, 1],
        )
        .unwrap();

        assert_eq!(actual_first[0].to_bits(), expected_first[0].to_bits());
        assert_eq!(actual_second[0].to_bits(), expected_second[0].to_bits());
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn aarch64_output_major_projection_group_matches_row_major_bitwise() {
        let rows = 7;
        let input_dim = 512;
        let output_dims = [257, 193, 71];
        let input = (0..rows * input_dim)
            .map(|index| ((index * 31 + 11) % 509) as f32 / 53.0 - 4.0)
            .collect::<Vec<_>>();
        let payloads = output_dims
            .iter()
            .enumerate()
            .map(|(index, output_dim)| q1_payload(input_dim, *output_dim, index * 13 + 3))
            .collect::<Vec<_>>();
        let payload_slices = payloads.iter().map(Vec::as_slice).collect::<Vec<_>>();

        let expected = payloads
            .iter()
            .zip(output_dims)
            .map(|(payload, output_dim)| {
                project_host_q1_0(payload, &input, rows, input_dim, output_dim).unwrap()
            })
            .collect::<Vec<_>>();
        let actual = project_host_q1_0_group_aarch64_output_major(
            &payload_slices,
            &input,
            rows,
            input_dim,
            &output_dims,
        )
        .unwrap();

        for (actual, expected) in actual.iter().zip(expected.iter()) {
            assert_eq!(
                actual
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                expected
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>()
            );
        }

        if std::arch::is_aarch64_feature_detected!("fp16") {
            let actual_fp16 = project_host_q1_0_group_aarch64_output_major_fp16(
                &payload_slices,
                &input,
                rows,
                input_dim,
                &output_dims,
            )
            .unwrap();
            for (actual, expected) in actual_fp16.iter().zip(expected.iter()) {
                assert_eq!(
                    actual
                        .iter()
                        .map(|value| value.to_bits())
                        .collect::<Vec<_>>(),
                    expected
                        .iter()
                        .map(|value| value.to_bits())
                        .collect::<Vec<_>>()
                );
            }

            let actual_input_pair = project_host_q1_0_group_aarch64_output_major_fp16_input_pair(
                &payload_slices,
                &input,
                rows,
                input_dim,
                &output_dims,
            )
            .unwrap();
            for (actual, expected) in actual_input_pair.iter().zip(actual_fp16.iter()) {
                assert_eq!(
                    actual
                        .iter()
                        .map(|value| value.to_bits())
                        .collect::<Vec<_>>(),
                    expected
                        .iter()
                        .map(|value| value.to_bits())
                        .collect::<Vec<_>>()
                );
            }

            let output_payload = payloads.last().unwrap();
            let output_dim = *output_dims.last().unwrap();
            let expected_output = project_host_q1_0_aarch64_output_major_fp16(
                output_payload,
                &input,
                rows,
                input_dim,
                output_dim,
            )
            .unwrap();
            let actual_output = project_host_q1_0_aarch64_output_pair_input_pair_fp16(
                output_payload,
                &input,
                rows,
                input_dim,
                output_dim,
            )
            .unwrap();
            assert_eq!(
                actual_output
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                expected_output
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>()
            );
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_projection_is_finite_and_bounded_against_scalar() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }

        let rows = 1;
        let input_dim = 512;
        let output_dim = 257;
        let input = (0..rows * input_dim)
            .map(|index| ((index * 17 + 3) % 257) as f32 / 37.0 - 3.0)
            .collect::<Vec<_>>();
        let payload = q1_payload(input_dim, output_dim, 23);
        let scalar = project_host_q1_0(&payload, &input, rows, input_dim, output_dim).unwrap();
        let avx2 = project_host_q1_0_avx2(&payload, &input, rows, input_dim, output_dim).unwrap();

        let max_abs = scalar
            .iter()
            .zip(avx2.iter())
            .map(|(reference, candidate)| (*reference - *candidate).abs())
            .fold(0.0f32, f32::max);
        assert!(avx2.iter().all(|value| value.is_finite()));
        assert!(
            max_abs <= 0.001,
            "AVX2 scalar delta {max_abs} exceeded gate"
        );
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx512_projection_is_finite_and_bounded_against_scalar_when_available() {
        if !std::is_x86_feature_detected!("avx512f") {
            return;
        }

        let rows = 1;
        let input_dim = 512;
        let output_dim = 257;
        let input = (0..rows * input_dim)
            .map(|index| ((index * 17 + 3) % 257) as f32 / 37.0 - 3.0)
            .collect::<Vec<_>>();
        let payload = q1_payload(input_dim, output_dim, 29);
        let scalar = project_host_q1_0(&payload, &input, rows, input_dim, output_dim).unwrap();
        let avx512 =
            project_host_q1_0_avx512(&payload, &input, rows, input_dim, output_dim).unwrap();

        let max_abs = scalar
            .iter()
            .zip(avx512.iter())
            .map(|(reference, candidate)| (*reference - *candidate).abs())
            .fold(0.0f32, f32::max);
        assert!(avx512.iter().all(|value| value.is_finite()));
        assert!(
            max_abs <= 0.001,
            "AVX-512 scalar delta {max_abs} exceeded gate"
        );
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx512_multi_row_projection_matches_independent_rows_bitwise_when_available() {
        if !std::is_x86_feature_detected!("avx512f") {
            return;
        }

        let rows = 17;
        let input_dim = 512;
        let output_dim = 257;
        let input = (0..rows * input_dim)
            .map(|index| ((index * 31 + 11) % 509) as f32 / 53.0 - 4.0)
            .collect::<Vec<_>>();
        let payload = q1_payload(input_dim, output_dim, 41);
        let batched =
            project_host_q1_0_avx512(&payload, &input, rows, input_dim, output_dim).unwrap();

        for input_row in 0..rows {
            let start = input_row * input_dim;
            let independent = project_host_q1_0_avx512(
                &payload,
                &input[start..start + input_dim],
                1,
                input_dim,
                output_dim,
            )
            .unwrap();
            for output_row in 0..output_dim {
                assert_eq!(
                    batched[input_row * output_dim + output_row].to_bits(),
                    independent[output_row].to_bits(),
                    "AVX-512 row {input_row} output {output_row} changed"
                );
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn grouped_avx512_projection_matches_independent_projections_bitwise_when_available() {
        if !std::is_x86_feature_detected!("avx512f") {
            return;
        }

        let rows = 3;
        let input_dim = 512;
        let output_dims = [19usize, 7usize, 31usize, 5usize];
        let input = (0..rows * input_dim)
            .map(|index| ((index * 43 + 17) % 607) as f32 / 61.0 - 4.5)
            .collect::<Vec<_>>();
        let payloads = output_dims
            .iter()
            .enumerate()
            .map(|(index, output_dim)| q1_payload(input_dim, *output_dim, 13 + index * 9))
            .collect::<Vec<_>>();
        let payload_slices = payloads.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let expected = payload_slices
            .iter()
            .zip(output_dims.iter().copied())
            .map(|(payload, output_dim)| {
                project_host_q1_0_avx512(payload, &input, rows, input_dim, output_dim).unwrap()
            })
            .collect::<Vec<_>>();
        let actual =
            project_host_q1_0_group_avx512(&payload_slices, &input, rows, input_dim, &output_dims)
                .unwrap();

        assert_eq!(actual, expected);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn row_pair_avx512_projection_matches_current_paths_bitwise_when_available() {
        if !std::is_x86_feature_detected!("avx512f") {
            return;
        }

        let rows = 5;
        let input_dim = 512;
        let output_dims = [20usize, 8usize, 32usize, 6usize];
        let input = (0..rows * input_dim)
            .map(|index| ((index * 47 + 19) % 613) as f32 / 67.0 - 4.0)
            .collect::<Vec<_>>();
        let payloads = output_dims
            .iter()
            .enumerate()
            .map(|(index, output_dim)| q1_payload(input_dim, *output_dim, 29 + index * 7))
            .collect::<Vec<_>>();
        let payload_slices = payloads.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let expected =
            project_host_q1_0_group_avx512(&payload_slices, &input, rows, input_dim, &output_dims)
                .unwrap();
        let actual = project_host_q1_0_group_avx512_row_pair(
            &payload_slices,
            &input,
            rows,
            input_dim,
            &output_dims,
        )
        .unwrap();
        assert_eq!(actual, expected);

        let output_payload = q1_payload(input_dim, 30, 73);
        let expected_output =
            project_host_q1_0_avx512(&output_payload, &input, rows, input_dim, 30).unwrap();
        let actual_output =
            project_host_q1_0_avx512_row_pair(&output_payload, &input, rows, input_dim, 30)
                .unwrap();
        assert_eq!(actual_output, expected_output);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn f16c_row_pair_avx512_projection_matches_software_scale_decode_bitwise_when_available() {
        if !std::is_x86_feature_detected!("avx512f") || !std::is_x86_feature_detected!("f16c") {
            return;
        }
        let rows = 5;
        let input_dim = 512;
        let output_dims = [20usize, 8usize, 32usize, 6usize];
        let input = (0..rows * input_dim)
            .map(|index| ((index * 47 + 19) % 613) as f32 / 67.0 - 4.0)
            .collect::<Vec<_>>();
        let payloads = output_dims
            .iter()
            .enumerate()
            .map(|(index, output_dim)| q1_payload(input_dim, *output_dim, 29 + index * 7))
            .collect::<Vec<_>>();
        let payload_slices = payloads.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let expected = project_host_q1_0_group_avx512_row_pair(
            &payload_slices,
            &input,
            rows,
            input_dim,
            &output_dims,
        )
        .unwrap();
        let actual = project_host_q1_0_group_avx512_row_pair_f16c(
            &payload_slices,
            &input,
            rows,
            input_dim,
            &output_dims,
        )
        .unwrap();
        assert_eq!(actual, expected);
        let output_payload = q1_payload(input_dim, 30, 73);
        let expected_output =
            project_host_q1_0_avx512_row_pair(&output_payload, &input, rows, input_dim, 30)
                .unwrap();
        let actual_output =
            project_host_q1_0_avx512_row_pair_f16c(&output_payload, &input, rows, input_dim, 30)
                .unwrap();
        assert_eq!(actual_output, expected_output);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn output_major_avx512_group_matches_row_major_group_bitwise_when_available() {
        if !std::is_x86_feature_detected!("avx512f") {
            return;
        }

        let rows = 7;
        let input_dim = 512;
        let output_dims = [37usize, 11usize, 29usize, 5usize];
        let input = (0..rows * input_dim)
            .map(|index| ((index * 31 + 23) % 701) as f32 / 73.0 - 4.0)
            .collect::<Vec<_>>();
        let payloads = output_dims
            .iter()
            .enumerate()
            .map(|(index, output_dim)| q1_payload(input_dim, *output_dim, 17 + index * 13))
            .collect::<Vec<_>>();
        let payload_slices = payloads.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let expected =
            project_host_q1_0_group_avx512(&payload_slices, &input, rows, input_dim, &output_dims)
                .unwrap();
        let actual = project_host_q1_0_group_avx512_output_major(
            &payload_slices,
            &input,
            rows,
            input_dim,
            &output_dims,
        )
        .unwrap();

        for (candidate, reference) in actual.iter().zip(expected.iter()) {
            assert_eq!(
                candidate
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                reference
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>()
            );
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    #[ignore = "server AVX-512 prompt-projection timing canary"]
    fn output_major_avx512_prompt_shape_timing_canary() {
        if !std::is_x86_feature_detected!("avx512f") {
            return;
        }

        let rows = 144;
        let input_dim = 5120;
        let output_dims = [10240usize, 6144usize, 48usize, 48usize];
        let input = (0..rows * input_dim)
            .map(|index| ((index * 31 + 23) % 701) as f32 / 73.0 - 4.0)
            .collect::<Vec<_>>();
        let payloads = output_dims
            .iter()
            .enumerate()
            .map(|(index, output_dim)| q1_payload(input_dim, *output_dim, 17 + index * 13))
            .collect::<Vec<_>>();
        let payload_slices = payloads.iter().map(Vec::as_slice).collect::<Vec<_>>();

        let row_major_started = std::time::Instant::now();
        let expected =
            project_host_q1_0_group_avx512(&payload_slices, &input, rows, input_dim, &output_dims)
                .unwrap();
        let row_major_ms = row_major_started.elapsed().as_secs_f64() * 1000.0;
        let output_major_started = std::time::Instant::now();
        let actual = project_host_q1_0_group_avx512_output_major(
            &payload_slices,
            &input,
            rows,
            input_dim,
            &output_dims,
        )
        .unwrap();
        let output_major_ms = output_major_started.elapsed().as_secs_f64() * 1000.0;

        for (candidate, reference) in actual.iter().zip(expected.iter()) {
            assert_eq!(
                candidate
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                reference
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>()
            );
        }
        eprintln!(
            "q1_prompt_projection rows={rows} row_major_ms={row_major_ms:.3} output_major_ms={output_major_ms:.3} speedup={:.3}",
            row_major_ms / output_major_ms
        );
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    #[ignore = "server AVX-512 linear projection row-pair timing canary"]
    fn linear_projection_row_pair_avx512_timing_canary() {
        if !std::is_x86_feature_detected!("avx512f") {
            return;
        }

        let rows = std::env::var("LOKAI_Q1_PROJECTION_TIMING_ROWS")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(207);
        let order = std::env::var("LOKAI_Q1_PROJECTION_TIMING_ORDER")
            .unwrap_or_else(|_| "ab".to_string())
            .to_ascii_lowercase();
        let hidden_dim = 5120;
        let value_dim = 6144;
        let input_dims = [10240usize, value_dim, 48usize, 48usize];
        let hidden = (0..rows * hidden_dim)
            .map(|index| ((index * 31 + 23) % 701) as f32 / 73.0 - 4.0)
            .collect::<Vec<_>>();
        let input_payloads = input_dims
            .iter()
            .enumerate()
            .map(|(index, output_dim)| q1_payload(hidden_dim, *output_dim, 17 + index * 13))
            .collect::<Vec<_>>();
        let input_payload_slices = input_payloads.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let core = (0..rows * value_dim)
            .map(|index| ((index * 37 + 29) % 709) as f32 / 79.0 - 4.0)
            .collect::<Vec<_>>();
        let output_payload = q1_payload(value_dim, hidden_dim, 83);

        let run_current = || {
            let input_started = std::time::Instant::now();
            let inputs = project_host_q1_0_group_avx512(
                &input_payload_slices,
                &hidden,
                rows,
                hidden_dim,
                &input_dims,
            )
            .unwrap();
            let input_ms = input_started.elapsed().as_secs_f64() * 1000.0;
            let output_started = std::time::Instant::now();
            let output =
                project_host_q1_0_avx512(&output_payload, &core, rows, value_dim, hidden_dim)
                    .unwrap();
            let output_ms = output_started.elapsed().as_secs_f64() * 1000.0;
            (inputs, output, input_ms, output_ms)
        };
        let run_pair = || {
            let input_started = std::time::Instant::now();
            let inputs = project_host_q1_0_group_avx512_row_pair(
                &input_payload_slices,
                &hidden,
                rows,
                hidden_dim,
                &input_dims,
            )
            .unwrap();
            let input_ms = input_started.elapsed().as_secs_f64() * 1000.0;
            let output_started = std::time::Instant::now();
            let output = project_host_q1_0_avx512_row_pair(
                &output_payload,
                &core,
                rows,
                value_dim,
                hidden_dim,
            )
            .unwrap();
            let output_ms = output_started.elapsed().as_secs_f64() * 1000.0;
            (inputs, output, input_ms, output_ms)
        };

        let (current, pair) = if order == "ba" {
            let pair = run_pair();
            let current = run_current();
            (current, pair)
        } else {
            let current = run_current();
            let pair = run_pair();
            (current, pair)
        };
        assert_eq!(pair.0, current.0);
        assert_eq!(pair.1, current.1);
        let current_total_ms = current.2 + current.3;
        let pair_total_ms = pair.2 + pair.3;
        eprintln!(
            "q1_linear_projection_row_pair order={order} rows={rows} current_input_ms={:.3} pair_input_ms={:.3} current_output_ms={:.3} pair_output_ms={:.3} current_total_ms={current_total_ms:.3} pair_total_ms={pair_total_ms:.3} speedup={:.3}",
            current.2,
            pair.2,
            current.3,
            pair.3,
            current_total_ms / pair_total_ms
        );
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    #[ignore = "server AVX-512/F16C projection scale timing canary"]
    fn f16c_scale_avx512_projection_row_pair_timing_canary() {
        if !std::is_x86_feature_detected!("avx512f") || !std::is_x86_feature_detected!("f16c") {
            return;
        }
        let rows = std::env::var("LOKAI_Q1_PROJECTION_TIMING_ROWS")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(207);
        let order = std::env::var("LOKAI_Q1_PROJECTION_TIMING_ORDER")
            .unwrap_or_else(|_| "ab".to_string())
            .to_ascii_lowercase();
        let hidden_dim = 5120;
        let value_dim = 6144;
        let input_dims = [10240usize, value_dim, 48usize, 48usize];
        let hidden = (0..rows * hidden_dim)
            .map(|index| ((index * 31 + 23) % 701) as f32 / 73.0 - 4.0)
            .collect::<Vec<_>>();
        let input_payloads = input_dims
            .iter()
            .enumerate()
            .map(|(index, output_dim)| q1_payload(hidden_dim, *output_dim, 17 + index * 13))
            .collect::<Vec<_>>();
        let input_payload_slices = input_payloads.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let core = (0..rows * value_dim)
            .map(|index| ((index * 37 + 29) % 709) as f32 / 79.0 - 4.0)
            .collect::<Vec<_>>();
        let output_payload = q1_payload(value_dim, hidden_dim, 83);
        let run_software = || {
            let input_started = std::time::Instant::now();
            let inputs = project_host_q1_0_group_avx512_row_pair(
                &input_payload_slices,
                &hidden,
                rows,
                hidden_dim,
                &input_dims,
            )
            .unwrap();
            let input_ms = input_started.elapsed().as_secs_f64() * 1000.0;
            let output_started = std::time::Instant::now();
            let output = project_host_q1_0_avx512_row_pair(
                &output_payload,
                &core,
                rows,
                value_dim,
                hidden_dim,
            )
            .unwrap();
            let output_ms = output_started.elapsed().as_secs_f64() * 1000.0;
            (inputs, output, input_ms, output_ms)
        };
        let run_f16c = || {
            let input_started = std::time::Instant::now();
            let inputs = project_host_q1_0_group_avx512_row_pair_f16c(
                &input_payload_slices,
                &hidden,
                rows,
                hidden_dim,
                &input_dims,
            )
            .unwrap();
            let input_ms = input_started.elapsed().as_secs_f64() * 1000.0;
            let output_started = std::time::Instant::now();
            let output = project_host_q1_0_avx512_row_pair_f16c(
                &output_payload,
                &core,
                rows,
                value_dim,
                hidden_dim,
            )
            .unwrap();
            let output_ms = output_started.elapsed().as_secs_f64() * 1000.0;
            (inputs, output, input_ms, output_ms)
        };
        let (software, f16c) = if order == "ba" {
            let f16c = run_f16c();
            let software = run_software();
            (software, f16c)
        } else {
            let software = run_software();
            let f16c = run_f16c();
            (software, f16c)
        };
        assert_eq!(f16c.0, software.0);
        assert_eq!(f16c.1, software.1);
        let software_total_ms = software.2 + software.3;
        let f16c_total_ms = f16c.2 + f16c.3;
        eprintln!(
            "q1_projection_f16c_scale order={order} rows={rows} software_input_ms={:.3} f16c_input_ms={:.3} software_output_ms={:.3} f16c_output_ms={:.3} software_total_ms={software_total_ms:.3} f16c_total_ms={f16c_total_ms:.3} speedup={:.3}",
            software.2,
            f16c.2,
            software.3,
            f16c.3,
            software_total_ms / f16c_total_ms
        );
    }

    #[test]
    fn fused_swiglu_ffn_is_bitwise_identical_to_staged_projection() {
        let rows = 2;
        let hidden_dim = 256;
        let ffn_dim = 128;
        let input = (0..rows * hidden_dim)
            .map(|index| (index as f32 - 173.0) / 53.0)
            .collect::<Vec<_>>();
        let gate = q1_payload(hidden_dim, ffn_dim, 3);
        let up = q1_payload(hidden_dim, ffn_dim, 11);
        let down = q1_payload(ffn_dim, hidden_dim, 19);

        let gate_reference = project_host_q1_0(&gate, &input, rows, hidden_dim, ffn_dim).unwrap();
        let up_reference = project_host_q1_0(&up, &input, rows, hidden_dim, ffn_dim).unwrap();
        let activated = gate_reference
            .iter()
            .zip(up_reference.iter())
            .map(|(gate, up)| silu(*gate) * *up)
            .collect::<Vec<_>>();
        let expected = project_host_q1_0(&down, &activated, rows, ffn_dim, hidden_dim).unwrap();

        let mut output = vec![0.0f32; rows * hidden_dim];
        let mut gate_scratch = vec![0.0f32; rows * ffn_dim];
        let mut up_scratch = vec![0.0f32; rows * ffn_dim];
        project_host_q1_0_swiglu_ffn_into(
            &gate,
            &up,
            &down,
            &input,
            &mut output,
            &mut gate_scratch,
            &mut up_scratch,
            rows,
            hidden_dim,
            ffn_dim,
        )
        .unwrap();

        assert_eq!(
            output
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            expected
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn aarch64_output_major_swiglu_ffn_matches_row_major_bitwise() {
        let rows = 7;
        let hidden_dim = 512;
        let ffn_dim = 384;
        let input = (0..rows * hidden_dim)
            .map(|index| ((index * 31 + 11) % 509) as f32 / 53.0 - 4.0)
            .collect::<Vec<_>>();
        let gate = q1_payload(hidden_dim, ffn_dim, 3);
        let up = q1_payload(hidden_dim, ffn_dim, 11);
        let down = q1_payload(ffn_dim, hidden_dim, 19);

        let mut expected = vec![0.0f32; rows * hidden_dim];
        let mut expected_gate = vec![0.0f32; rows * ffn_dim];
        let mut expected_up = vec![0.0f32; rows * ffn_dim];
        project_host_q1_0_swiglu_ffn_into(
            &gate,
            &up,
            &down,
            &input,
            &mut expected,
            &mut expected_gate,
            &mut expected_up,
            rows,
            hidden_dim,
            ffn_dim,
        )
        .unwrap();

        let mut actual = vec![0.0f32; rows * hidden_dim];
        let mut actual_gate = vec![0.0f32; rows * ffn_dim];
        let mut actual_up = vec![0.0f32; rows * ffn_dim];
        project_host_q1_0_swiglu_ffn_aarch64_prompt_output_major_into(
            &gate,
            &up,
            &down,
            &input,
            &mut actual,
            &mut actual_gate,
            &mut actual_up,
            rows,
            hidden_dim,
            ffn_dim,
        )
        .unwrap();

        assert_eq!(
            actual
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            expected
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );

        let mut actual_fp16 = vec![0.0f32; rows * hidden_dim];
        let mut actual_fp16_gate = vec![0.0f32; rows * ffn_dim];
        let mut actual_fp16_up = vec![0.0f32; rows * ffn_dim];
        project_host_q1_0_swiglu_ffn_aarch64_prompt_output_major_fp16_into(
            &gate,
            &up,
            &down,
            &input,
            &mut actual_fp16,
            &mut actual_fp16_gate,
            &mut actual_fp16_up,
            rows,
            hidden_dim,
            ffn_dim,
        )
        .unwrap();
        assert_eq!(
            actual_fp16
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            actual
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );

        let mut actual_down_pair = vec![0.0f32; rows * hidden_dim];
        let mut actual_down_pair_gate = vec![0.0f32; rows * ffn_dim];
        let mut actual_down_pair_up = vec![0.0f32; rows * ffn_dim];
        project_host_q1_0_swiglu_ffn_aarch64_prompt_output_major_fp16_down_pair_into(
            &gate,
            &up,
            &down,
            &input,
            &mut actual_down_pair,
            &mut actual_down_pair_gate,
            &mut actual_down_pair_up,
            rows,
            hidden_dim,
            ffn_dim,
        )
        .unwrap();
        assert_eq!(
            actual_down_pair
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            actual_fp16
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );

        let mut actual_input_pair = vec![0.0f32; rows * hidden_dim];
        let mut actual_input_pair_gate = vec![0.0f32; rows * ffn_dim];
        let mut actual_input_pair_up = vec![0.0f32; rows * ffn_dim];
        project_host_q1_0_swiglu_ffn_aarch64_prompt_output_major_fp16_down_pair_input_pair_into(
            &gate,
            &up,
            &down,
            &input,
            &mut actual_input_pair,
            &mut actual_input_pair_gate,
            &mut actual_input_pair_up,
            rows,
            hidden_dim,
            ffn_dim,
        )
        .unwrap();
        assert_eq!(
            actual_input_pair
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            actual_down_pair
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );

        let mut actual_down_quad = vec![0.0f32; rows * hidden_dim];
        let mut actual_down_quad_gate = vec![0.0f32; rows * ffn_dim];
        let mut actual_down_quad_up = vec![0.0f32; rows * ffn_dim];
        project_host_q1_0_swiglu_ffn_aarch64_prompt_output_major_fp16_down_quad_into(
            &gate,
            &up,
            &down,
            &input,
            &mut actual_down_quad,
            &mut actual_down_quad_gate,
            &mut actual_down_quad_up,
            rows,
            hidden_dim,
            ffn_dim,
        )
        .unwrap();
        assert_eq!(
            actual_down_quad
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            actual_fp16
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn aarch64_fp16_scale_conversion_matches_all_finite_values_bitwise() {
        if !std::arch::is_aarch64_feature_detected!("fp16") {
            return;
        }
        for bits in 0u16..=u16::MAX {
            let expected = f16_to_f32(bits);
            if expected.is_finite() {
                let actual = unsafe { aarch64_f16_to_f32_hardware(bits) };
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "FP16 bits {bits:#06x}"
                );
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn fused_avx512_swiglu_ffn_matches_staged_avx512_bitwise_when_available() {
        if !std::is_x86_feature_detected!("avx512f") {
            return;
        }

        let rows = 2;
        let hidden_dim = 256;
        let ffn_dim = 128;
        let input = (0..rows * hidden_dim)
            .map(|index| (index as f32 - 173.0) / 53.0)
            .collect::<Vec<_>>();
        let gate = q1_payload(hidden_dim, ffn_dim, 3);
        let up = q1_payload(hidden_dim, ffn_dim, 11);
        let down = q1_payload(ffn_dim, hidden_dim, 19);

        let gate_reference =
            project_host_q1_0_avx512(&gate, &input, rows, hidden_dim, ffn_dim).unwrap();
        let up_reference =
            project_host_q1_0_avx512(&up, &input, rows, hidden_dim, ffn_dim).unwrap();
        let activated = gate_reference
            .iter()
            .zip(up_reference.iter())
            .map(|(gate, up)| silu(*gate) * *up)
            .collect::<Vec<_>>();
        let expected =
            project_host_q1_0_avx512(&down, &activated, rows, ffn_dim, hidden_dim).unwrap();

        let mut output = vec![0.0f32; rows * hidden_dim];
        let mut activated_scratch = vec![0.0f32; rows * ffn_dim];
        project_host_q1_0_swiglu_ffn_avx512_into(
            &gate,
            &up,
            &down,
            &input,
            &mut output,
            &mut activated_scratch,
            rows,
            hidden_dim,
            ffn_dim,
        )
        .unwrap();

        assert_eq!(
            output
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            expected
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn prompt_output_major_avx512_swiglu_ffn_matches_row_major_bitwise_when_available() {
        if !std::is_x86_feature_detected!("avx512f") {
            return;
        }

        let rows = 7;
        let hidden_dim = 512;
        let ffn_dim = 384;
        let input = (0..rows * hidden_dim)
            .map(|index| ((index * 31 + 11) % 509) as f32 / 53.0 - 4.0)
            .collect::<Vec<_>>();
        let gate = q1_payload(hidden_dim, ffn_dim, 3);
        let up = q1_payload(hidden_dim, ffn_dim, 11);
        let down = q1_payload(ffn_dim, hidden_dim, 19);

        let mut expected = vec![0.0f32; rows * hidden_dim];
        let mut expected_scratch = vec![0.0f32; rows * ffn_dim];
        project_host_q1_0_swiglu_ffn_avx512_into(
            &gate,
            &up,
            &down,
            &input,
            &mut expected,
            &mut expected_scratch,
            rows,
            hidden_dim,
            ffn_dim,
        )
        .unwrap();

        let mut actual = vec![0.0f32; rows * hidden_dim];
        let mut actual_scratch = vec![0.0f32; rows * ffn_dim];
        let mut packed = vec![0.0f32; rows * hidden_dim];
        let mut packed_scratch = vec![0.0f32; rows * ffn_dim];
        let mut packed_down_quad = vec![0.0f32; rows * hidden_dim];
        let mut packed_down_quad_scratch = vec![0.0f32; rows * ffn_dim];
        project_host_q1_0_swiglu_ffn_avx512_prompt_output_major_into(
            &gate,
            &up,
            &down,
            &input,
            &mut actual,
            &mut actual_scratch,
            rows,
            hidden_dim,
            ffn_dim,
        )
        .unwrap();
        project_host_q1_0_swiglu_ffn_avx512_row_pair_f16c_packed_into(
            &gate,
            &up,
            &down,
            &input,
            &mut packed,
            &mut packed_scratch,
            rows,
            hidden_dim,
            ffn_dim,
        )
        .unwrap();
        project_host_q1_0_swiglu_ffn_avx512_row_pair_f16c_packed_down_quad_into(
            &gate,
            &up,
            &down,
            &input,
            &mut packed_down_quad,
            &mut packed_down_quad_scratch,
            rows,
            hidden_dim,
            ffn_dim,
        )
        .unwrap();
        assert_eq!(
            actual
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            expected
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            actual_scratch
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            expected_scratch
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            packed
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            actual
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            packed_scratch
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            actual_scratch
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            packed_down_quad
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            packed
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            packed_down_quad_scratch
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            packed_scratch
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
        let mut tiled = vec![0.0f32; rows * hidden_dim];
        let mut tiled_scratch = vec![0.0f32; rows * ffn_dim];
        project_host_q1_0_swiglu_ffn_avx512_prompt_tiled_into(
            &gate,
            &up,
            &down,
            &input,
            &mut tiled,
            &mut tiled_scratch,
            rows,
            hidden_dim,
            ffn_dim,
            3,
            64,
        )
        .unwrap();
        assert_eq!(
            tiled
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            expected
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            tiled_scratch
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            expected_scratch
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );

        let mut row_pair = vec![0.0f32; rows * hidden_dim];
        let mut row_pair_scratch = vec![0.0f32; rows * ffn_dim];
        project_host_q1_0_swiglu_ffn_avx512_row_pair_into(
            &gate,
            &up,
            &down,
            &input,
            &mut row_pair,
            &mut row_pair_scratch,
            rows,
            hidden_dim,
            ffn_dim,
        )
        .unwrap();
        assert_eq!(
            row_pair
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            expected
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            row_pair_scratch
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            expected_scratch
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn f16c_row_pair_avx512_swiglu_ffn_matches_software_scale_decode_bitwise_when_available() {
        if !std::is_x86_feature_detected!("avx512f") || !std::is_x86_feature_detected!("f16c") {
            return;
        }

        let rows = 7;
        let hidden_dim = 512;
        let ffn_dim = 384;
        let input = (0..rows * hidden_dim)
            .map(|index| ((index * 31 + 11) % 509) as f32 / 53.0 - 4.0)
            .collect::<Vec<_>>();
        let gate = q1_payload(hidden_dim, ffn_dim, 3);
        let up = q1_payload(hidden_dim, ffn_dim, 11);
        let down = q1_payload(ffn_dim, hidden_dim, 19);
        let mut expected = vec![0.0f32; rows * hidden_dim];
        let mut expected_scratch = vec![0.0f32; rows * ffn_dim];
        let mut actual = vec![0.0f32; rows * hidden_dim];
        let mut actual_scratch = vec![0.0f32; rows * ffn_dim];

        project_host_q1_0_swiglu_ffn_avx512_row_pair_into(
            &gate,
            &up,
            &down,
            &input,
            &mut expected,
            &mut expected_scratch,
            rows,
            hidden_dim,
            ffn_dim,
        )
        .unwrap();
        project_host_q1_0_swiglu_ffn_avx512_row_pair_f16c_into(
            &gate,
            &up,
            &down,
            &input,
            &mut actual,
            &mut actual_scratch,
            rows,
            hidden_dim,
            ffn_dim,
        )
        .unwrap();

        assert_eq!(
            actual
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            expected
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            actual_scratch
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            expected_scratch
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn sign_xor_avx512_projection_pair_matches_blend_bitwise_when_available() {
        if !std::is_x86_feature_detected!("avx512f") || !std::is_x86_feature_detected!("f16c") {
            return;
        }

        let rows = 7;
        let input_dim = 256;
        let output_dims = [128usize, 64usize, 32usize];
        let input = (0..rows * input_dim)
            .map(|index| ((index * 31 + 11) % 509) as f32 / 53.0 - 4.0)
            .collect::<Vec<_>>();
        let payloads = output_dims
            .iter()
            .enumerate()
            .map(|(index, output_dim)| q1_payload(input_dim, *output_dim, index * 7 + 3))
            .collect::<Vec<_>>();
        let payload_slices = payloads.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let mut pair_offsets = Vec::with_capacity(output_dims.len() + 1);
        pair_offsets.push(0usize);
        for output_dim in output_dims {
            pair_offsets.push(pair_offsets.last().copied().unwrap_or(0) + rows * output_dim / 2);
        }
        let group_len = rows * output_dims.iter().sum::<usize>();
        let mut blend_group = vec![0.0f32; group_len];
        let mut sign_xor_group = vec![0.0f32; group_len];
        unsafe {
            project_host_q1_0_group_avx512_row_pair_f16c_unchecked::<false>(
                &payload_slices,
                &input,
                &mut blend_group,
                input_dim,
                &output_dims,
                &pair_offsets,
            );
            project_host_q1_0_group_avx512_row_pair_f16c_unchecked::<true>(
                &payload_slices,
                &input,
                &mut sign_xor_group,
                input_dim,
                &output_dims,
                &pair_offsets,
            );
        }
        assert_eq!(
            sign_xor_group
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            blend_group
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );

        let output_dim = output_dims[0];
        let mut blend_single = vec![0.0f32; rows * output_dim];
        let mut sign_xor_single = vec![0.0f32; rows * output_dim];
        unsafe {
            project_host_q1_0_into_avx512_row_pair_f16c_unchecked::<false, false>(
                &payloads[0],
                &input,
                &mut blend_single,
                input_dim,
                output_dim,
            );
            project_host_q1_0_into_avx512_row_pair_f16c_unchecked::<false, true>(
                &payloads[0],
                &input,
                &mut sign_xor_single,
                input_dim,
                output_dim,
            );
        }
        assert_eq!(
            sign_xor_single
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            blend_single
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn sign_xor_avx512_gate_up_matches_blend_bitwise_when_available() {
        if !std::is_x86_feature_detected!("avx512f") || !std::is_x86_feature_detected!("f16c") {
            return;
        }

        let rows = 7;
        let hidden_dim = 512;
        let ffn_dim = 384;
        let input = (0..rows * hidden_dim)
            .map(|index| ((index * 31 + 11) % 509) as f32 / 53.0 - 4.0)
            .collect::<Vec<_>>();
        let gate = q1_payload(hidden_dim, ffn_dim, 3);
        let up = q1_payload(hidden_dim, ffn_dim, 11);
        let mut blend = vec![0.0f32; rows * ffn_dim];
        let mut sign_xor = vec![0.0f32; rows * ffn_dim];

        unsafe {
            project_host_q1_0_swiglu_gate_up_avx512_row_pair_f16c_unchecked::<true>(
                &gate, &up, &input, &mut blend, hidden_dim, ffn_dim,
            );
            project_host_q1_0_swiglu_gate_up_avx512_row_pair_f16c_packed_sign_xor_unchecked(
                &gate,
                &up,
                &input,
                &mut sign_xor,
                hidden_dim,
                ffn_dim,
            );
        }

        assert_eq!(
            sign_xor
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            blend
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    #[ignore = "server AVX-512 prompt FFN timing canary"]
    fn prompt_output_major_avx512_swiglu_ffn_timing_canary() {
        if !std::is_x86_feature_detected!("avx512f") {
            return;
        }

        let rows = std::env::var("LOKAI_Q1_FFN_TIMING_ROWS")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(207);
        let hidden_dim = 5120;
        let ffn_dim = 17408;
        let input = (0..rows * hidden_dim)
            .map(|index| ((index * 31 + 11) % 509) as f32 / 53.0 - 4.0)
            .collect::<Vec<_>>();
        let gate = q1_payload(hidden_dim, ffn_dim, 3);
        let up = q1_payload(hidden_dim, ffn_dim, 11);
        let down = q1_payload(ffn_dim, hidden_dim, 19);
        let mut row_major = vec![0.0f32; rows * hidden_dim];
        let mut row_major_scratch = vec![0.0f32; rows * ffn_dim];
        let mut output_major = vec![0.0f32; rows * hidden_dim];
        let mut output_major_scratch = vec![0.0f32; rows * ffn_dim];

        let row_major_started = std::time::Instant::now();
        project_host_q1_0_swiglu_ffn_avx512_into(
            &gate,
            &up,
            &down,
            &input,
            &mut row_major,
            &mut row_major_scratch,
            rows,
            hidden_dim,
            ffn_dim,
        )
        .unwrap();
        let row_major_ms = row_major_started.elapsed().as_secs_f64() * 1000.0;

        let output_major_started = std::time::Instant::now();
        project_host_q1_0_swiglu_ffn_avx512_prompt_output_major_into(
            &gate,
            &up,
            &down,
            &input,
            &mut output_major,
            &mut output_major_scratch,
            rows,
            hidden_dim,
            ffn_dim,
        )
        .unwrap();
        let output_major_ms = output_major_started.elapsed().as_secs_f64() * 1000.0;

        assert_eq!(
            output_major
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            row_major
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            output_major_scratch
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            row_major_scratch
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
        eprintln!(
            "q1_prompt_ffn rows={rows} row_major_ms={row_major_ms:.3} output_major_ms={output_major_ms:.3} speedup={:.3}",
            row_major_ms / output_major_ms
        );
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    #[ignore = "server AVX-512 prompt FFN tiled timing canary"]
    fn prompt_tiled_avx512_swiglu_ffn_timing_canary() {
        if !std::is_x86_feature_detected!("avx512f") {
            return;
        }

        let parse_env = |name: &str, default: usize| {
            std::env::var(name)
                .ok()
                .and_then(|value| value.parse::<usize>().ok())
                .unwrap_or(default)
        };
        let rows = parse_env("LOKAI_Q1_FFN_TIMING_ROWS", 207);
        let row_tile = parse_env("LOKAI_Q1_FFN_ROW_TILE", 4);
        let output_tile = parse_env("LOKAI_Q1_FFN_OUTPUT_TILE", 64);
        let hidden_dim = 5120;
        let ffn_dim = 17408;
        let input = (0..rows * hidden_dim)
            .map(|index| ((index * 31 + 11) % 509) as f32 / 53.0 - 4.0)
            .collect::<Vec<_>>();
        let gate = q1_payload(hidden_dim, ffn_dim, 3);
        let up = q1_payload(hidden_dim, ffn_dim, 11);
        let down = q1_payload(ffn_dim, hidden_dim, 19);
        let mut row_major = vec![0.0f32; rows * hidden_dim];
        let mut row_major_scratch = vec![0.0f32; rows * ffn_dim];
        let mut tiled = vec![0.0f32; rows * hidden_dim];
        let mut tiled_scratch = vec![0.0f32; rows * ffn_dim];
        let order = std::env::var("LOKAI_Q1_FFN_TIMING_ORDER")
            .unwrap_or_else(|_| "ab".to_string())
            .to_ascii_lowercase();

        let (row_major_ms, tiled_ms) = if order == "ba" {
            let tiled_started = std::time::Instant::now();
            project_host_q1_0_swiglu_ffn_avx512_prompt_tiled_into(
                &gate,
                &up,
                &down,
                &input,
                &mut tiled,
                &mut tiled_scratch,
                rows,
                hidden_dim,
                ffn_dim,
                row_tile,
                output_tile,
            )
            .unwrap();
            let tiled_ms = tiled_started.elapsed().as_secs_f64() * 1000.0;
            let row_major_started = std::time::Instant::now();
            project_host_q1_0_swiglu_ffn_avx512_into(
                &gate,
                &up,
                &down,
                &input,
                &mut row_major,
                &mut row_major_scratch,
                rows,
                hidden_dim,
                ffn_dim,
            )
            .unwrap();
            (row_major_started.elapsed().as_secs_f64() * 1000.0, tiled_ms)
        } else {
            let row_major_started = std::time::Instant::now();
            project_host_q1_0_swiglu_ffn_avx512_into(
                &gate,
                &up,
                &down,
                &input,
                &mut row_major,
                &mut row_major_scratch,
                rows,
                hidden_dim,
                ffn_dim,
            )
            .unwrap();
            let row_major_ms = row_major_started.elapsed().as_secs_f64() * 1000.0;
            let tiled_started = std::time::Instant::now();
            project_host_q1_0_swiglu_ffn_avx512_prompt_tiled_into(
                &gate,
                &up,
                &down,
                &input,
                &mut tiled,
                &mut tiled_scratch,
                rows,
                hidden_dim,
                ffn_dim,
                row_tile,
                output_tile,
            )
            .unwrap();
            (row_major_ms, tiled_started.elapsed().as_secs_f64() * 1000.0)
        };

        assert_eq!(
            tiled
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            row_major
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            tiled_scratch
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            row_major_scratch
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
        eprintln!(
            "q1_prompt_ffn_tiled order={order} rows={rows} row_tile={row_tile} output_tile={output_tile} row_major_ms={row_major_ms:.3} tiled_ms={tiled_ms:.3} speedup={:.3}",
            row_major_ms / tiled_ms
        );
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    #[ignore = "server AVX-512 prompt FFN row-pair timing canary"]
    fn row_pair_avx512_swiglu_ffn_timing_canary() {
        if !std::is_x86_feature_detected!("avx512f") {
            return;
        }

        let rows = std::env::var("LOKAI_Q1_FFN_TIMING_ROWS")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(207);
        let order = std::env::var("LOKAI_Q1_FFN_TIMING_ORDER")
            .unwrap_or_else(|_| "ab".to_string())
            .to_ascii_lowercase();
        let hidden_dim = 5120;
        let ffn_dim = 17408;
        let input = (0..rows * hidden_dim)
            .map(|index| ((index * 31 + 11) % 509) as f32 / 53.0 - 4.0)
            .collect::<Vec<_>>();
        let gate = q1_payload(hidden_dim, ffn_dim, 3);
        let up = q1_payload(hidden_dim, ffn_dim, 11);
        let down = q1_payload(ffn_dim, hidden_dim, 19);
        let mut row_major = vec![0.0f32; rows * hidden_dim];
        let mut row_major_scratch = vec![0.0f32; rows * ffn_dim];
        let mut row_pair = vec![0.0f32; rows * hidden_dim];
        let mut row_pair_scratch = vec![0.0f32; rows * ffn_dim];

        let (row_major_ms, row_pair_ms) = if order == "ba" {
            let row_pair_started = std::time::Instant::now();
            project_host_q1_0_swiglu_ffn_avx512_row_pair_into(
                &gate,
                &up,
                &down,
                &input,
                &mut row_pair,
                &mut row_pair_scratch,
                rows,
                hidden_dim,
                ffn_dim,
            )
            .unwrap();
            let row_pair_ms = row_pair_started.elapsed().as_secs_f64() * 1000.0;
            let row_major_started = std::time::Instant::now();
            project_host_q1_0_swiglu_ffn_avx512_into(
                &gate,
                &up,
                &down,
                &input,
                &mut row_major,
                &mut row_major_scratch,
                rows,
                hidden_dim,
                ffn_dim,
            )
            .unwrap();
            (
                row_major_started.elapsed().as_secs_f64() * 1000.0,
                row_pair_ms,
            )
        } else {
            let row_major_started = std::time::Instant::now();
            project_host_q1_0_swiglu_ffn_avx512_into(
                &gate,
                &up,
                &down,
                &input,
                &mut row_major,
                &mut row_major_scratch,
                rows,
                hidden_dim,
                ffn_dim,
            )
            .unwrap();
            let row_major_ms = row_major_started.elapsed().as_secs_f64() * 1000.0;
            let row_pair_started = std::time::Instant::now();
            project_host_q1_0_swiglu_ffn_avx512_row_pair_into(
                &gate,
                &up,
                &down,
                &input,
                &mut row_pair,
                &mut row_pair_scratch,
                rows,
                hidden_dim,
                ffn_dim,
            )
            .unwrap();
            (
                row_major_ms,
                row_pair_started.elapsed().as_secs_f64() * 1000.0,
            )
        };

        assert_eq!(
            row_pair
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            row_major
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            row_pair_scratch
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            row_major_scratch
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
        eprintln!(
            "q1_prompt_ffn_row_pair order={order} rows={rows} row_major_ms={row_major_ms:.3} row_pair_ms={row_pair_ms:.3} speedup={:.3}",
            row_major_ms / row_pair_ms
        );
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    #[ignore = "server AVX-512 prompt FFN F16C scale timing canary"]
    fn f16c_scale_avx512_swiglu_ffn_timing_canary() {
        if !std::is_x86_feature_detected!("avx512f") || !std::is_x86_feature_detected!("f16c") {
            return;
        }

        let rows = std::env::var("LOKAI_Q1_FFN_TIMING_ROWS")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(207);
        let order = std::env::var("LOKAI_Q1_FFN_TIMING_ORDER")
            .unwrap_or_else(|_| "ab".to_string())
            .to_ascii_lowercase();
        let hidden_dim = 5120;
        let ffn_dim = 17408;
        let input = (0..rows * hidden_dim)
            .map(|index| ((index * 31 + 11) % 509) as f32 / 53.0 - 4.0)
            .collect::<Vec<_>>();
        let gate = q1_payload(hidden_dim, ffn_dim, 3);
        let up = q1_payload(hidden_dim, ffn_dim, 11);
        let down = q1_payload(ffn_dim, hidden_dim, 19);
        let mut software = vec![0.0f32; rows * hidden_dim];
        let mut software_scratch = vec![0.0f32; rows * ffn_dim];
        let mut f16c = vec![0.0f32; rows * hidden_dim];
        let mut f16c_scratch = vec![0.0f32; rows * ffn_dim];

        let (software_ms, f16c_ms) = if order == "ba" {
            let f16c_started = std::time::Instant::now();
            project_host_q1_0_swiglu_ffn_avx512_row_pair_f16c_into(
                &gate,
                &up,
                &down,
                &input,
                &mut f16c,
                &mut f16c_scratch,
                rows,
                hidden_dim,
                ffn_dim,
            )
            .unwrap();
            let f16c_ms = f16c_started.elapsed().as_secs_f64() * 1000.0;
            let software_started = std::time::Instant::now();
            project_host_q1_0_swiglu_ffn_avx512_row_pair_into(
                &gate,
                &up,
                &down,
                &input,
                &mut software,
                &mut software_scratch,
                rows,
                hidden_dim,
                ffn_dim,
            )
            .unwrap();
            (software_started.elapsed().as_secs_f64() * 1000.0, f16c_ms)
        } else {
            let software_started = std::time::Instant::now();
            project_host_q1_0_swiglu_ffn_avx512_row_pair_into(
                &gate,
                &up,
                &down,
                &input,
                &mut software,
                &mut software_scratch,
                rows,
                hidden_dim,
                ffn_dim,
            )
            .unwrap();
            let software_ms = software_started.elapsed().as_secs_f64() * 1000.0;
            let f16c_started = std::time::Instant::now();
            project_host_q1_0_swiglu_ffn_avx512_row_pair_f16c_into(
                &gate,
                &up,
                &down,
                &input,
                &mut f16c,
                &mut f16c_scratch,
                rows,
                hidden_dim,
                ffn_dim,
            )
            .unwrap();
            (software_ms, f16c_started.elapsed().as_secs_f64() * 1000.0)
        };

        assert_eq!(
            f16c.iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
            software
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            f16c_scratch
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            software_scratch
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
        eprintln!(
            "q1_prompt_ffn_f16c_scale order={order} rows={rows} software_ms={software_ms:.3} f16c_ms={f16c_ms:.3} speedup={:.3}",
            software_ms / f16c_ms
        );
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    #[ignore = "server AVX-512 prompt FFN packed F16C timing canary"]
    fn packed_f16c_scale_avx512_swiglu_ffn_timing_canary() {
        if !std::is_x86_feature_detected!("avx512f") || !std::is_x86_feature_detected!("f16c") {
            return;
        }

        let rows = std::env::var("LOKAI_Q1_FFN_TIMING_ROWS")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(207);
        let order = std::env::var("LOKAI_Q1_FFN_TIMING_ORDER")
            .unwrap_or_else(|_| "ab".to_string())
            .to_ascii_lowercase();
        let hidden_dim = 5120;
        let ffn_dim = 17408;
        let input = (0..rows * hidden_dim)
            .map(|index| ((index * 31 + 11) % 509) as f32 / 53.0 - 4.0)
            .collect::<Vec<_>>();
        let gate = q1_payload(hidden_dim, ffn_dim, 3);
        let up = q1_payload(hidden_dim, ffn_dim, 11);
        let down = q1_payload(ffn_dim, hidden_dim, 19);
        let mut scalar = vec![0.0f32; rows * hidden_dim];
        let mut scalar_scratch = vec![0.0f32; rows * ffn_dim];
        let mut packed = vec![0.0f32; rows * hidden_dim];
        let mut packed_scratch = vec![0.0f32; rows * ffn_dim];

        let (scalar_ms, packed_ms) = if order == "ba" {
            let packed_started = std::time::Instant::now();
            project_host_q1_0_swiglu_ffn_avx512_row_pair_f16c_packed_into(
                &gate,
                &up,
                &down,
                &input,
                &mut packed,
                &mut packed_scratch,
                rows,
                hidden_dim,
                ffn_dim,
            )
            .unwrap();
            let packed_ms = packed_started.elapsed().as_secs_f64() * 1000.0;
            let scalar_started = std::time::Instant::now();
            project_host_q1_0_swiglu_ffn_avx512_row_pair_f16c_into(
                &gate,
                &up,
                &down,
                &input,
                &mut scalar,
                &mut scalar_scratch,
                rows,
                hidden_dim,
                ffn_dim,
            )
            .unwrap();
            (scalar_started.elapsed().as_secs_f64() * 1000.0, packed_ms)
        } else {
            let scalar_started = std::time::Instant::now();
            project_host_q1_0_swiglu_ffn_avx512_row_pair_f16c_into(
                &gate,
                &up,
                &down,
                &input,
                &mut scalar,
                &mut scalar_scratch,
                rows,
                hidden_dim,
                ffn_dim,
            )
            .unwrap();
            let scalar_ms = scalar_started.elapsed().as_secs_f64() * 1000.0;
            let packed_started = std::time::Instant::now();
            project_host_q1_0_swiglu_ffn_avx512_row_pair_f16c_packed_into(
                &gate,
                &up,
                &down,
                &input,
                &mut packed,
                &mut packed_scratch,
                rows,
                hidden_dim,
                ffn_dim,
            )
            .unwrap();
            (scalar_ms, packed_started.elapsed().as_secs_f64() * 1000.0)
        };

        assert_eq!(
            packed
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            scalar
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            packed_scratch
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            scalar_scratch
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
        eprintln!(
            "q1_prompt_ffn_f16c_packed order={order} rows={rows} scalar_f16c_ms={scalar_ms:.3} packed_f16c_ms={packed_ms:.3} speedup={:.3}",
            scalar_ms / packed_ms
        );
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    #[ignore = "server AVX-512 Q1 projection sign-XOR timing canary"]
    fn f16c_avx512_projection_sign_xor_timing_canary() {
        if !std::is_x86_feature_detected!("avx512f") || !std::is_x86_feature_detected!("f16c") {
            return;
        }

        let rows = std::env::var("LOKAI_Q1_PROJECTION_TIMING_ROWS")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(207);
        let iterations = std::env::var("LOKAI_Q1_PROJECTION_TIMING_ITERATIONS")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(3)
            .max(1);
        let order = std::env::var("LOKAI_Q1_PROJECTION_TIMING_ORDER")
            .unwrap_or_else(|_| "ab".to_string())
            .to_ascii_lowercase();
        let hidden_dim = 5120usize;
        let value_dim = 6144usize;
        let input_dims = [10240usize, value_dim, 48usize, 48usize];
        let hidden = (0..rows * hidden_dim)
            .map(|index| ((index * 31 + 23) % 701) as f32 / 73.0 - 4.0)
            .collect::<Vec<_>>();
        let input_payloads = input_dims
            .iter()
            .enumerate()
            .map(|(index, output_dim)| q1_payload(hidden_dim, *output_dim, 17 + index * 13))
            .collect::<Vec<_>>();
        let input_payload_slices = input_payloads.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let core = (0..rows * value_dim)
            .map(|index| ((index * 37 + 29) % 709) as f32 / 79.0 - 4.0)
            .collect::<Vec<_>>();
        let output_payload = q1_payload(value_dim, hidden_dim, 83);
        let mut pair_offsets = Vec::with_capacity(input_dims.len() + 1);
        pair_offsets.push(0usize);
        for output_dim in input_dims {
            pair_offsets.push(pair_offsets.last().copied().unwrap_or(0) + rows * output_dim / 2);
        }
        let group_len = rows * input_dims.iter().sum::<usize>();
        let mut blend_group = vec![0.0f32; group_len];
        let mut sign_xor_group = vec![0.0f32; group_len];
        let mut blend_output = vec![0.0f32; rows * hidden_dim];
        let mut sign_xor_output = vec![0.0f32; rows * hidden_dim];

        let run_blend = |group: &mut [f32], output: &mut [f32]| {
            let input_started = std::time::Instant::now();
            unsafe {
                project_host_q1_0_group_avx512_row_pair_f16c_unchecked::<false>(
                    &input_payload_slices,
                    &hidden,
                    group,
                    hidden_dim,
                    &input_dims,
                    &pair_offsets,
                );
            }
            let input_ms = input_started.elapsed().as_secs_f64() * 1000.0;
            let output_started = std::time::Instant::now();
            unsafe {
                project_host_q1_0_into_avx512_row_pair_f16c_unchecked::<false, false>(
                    &output_payload,
                    &core,
                    output,
                    value_dim,
                    hidden_dim,
                );
            }
            (input_ms, output_started.elapsed().as_secs_f64() * 1000.0)
        };
        let run_sign_xor = |group: &mut [f32], output: &mut [f32]| {
            let input_started = std::time::Instant::now();
            unsafe {
                project_host_q1_0_group_avx512_row_pair_f16c_unchecked::<true>(
                    &input_payload_slices,
                    &hidden,
                    group,
                    hidden_dim,
                    &input_dims,
                    &pair_offsets,
                );
            }
            let input_ms = input_started.elapsed().as_secs_f64() * 1000.0;
            let output_started = std::time::Instant::now();
            unsafe {
                project_host_q1_0_into_avx512_row_pair_f16c_unchecked::<false, true>(
                    &output_payload,
                    &core,
                    output,
                    value_dim,
                    hidden_dim,
                );
            }
            (input_ms, output_started.elapsed().as_secs_f64() * 1000.0)
        };

        run_blend(&mut blend_group, &mut blend_output);
        run_sign_xor(&mut sign_xor_group, &mut sign_xor_output);
        assert_eq!(sign_xor_group, blend_group);
        assert_eq!(sign_xor_output, blend_output);

        let mut blend_input_ms = 0.0f64;
        let mut blend_output_ms = 0.0f64;
        let mut sign_xor_input_ms = 0.0f64;
        let mut sign_xor_output_ms = 0.0f64;
        for _ in 0..iterations {
            if order == "ba" {
                let (input_ms, output_ms) = run_sign_xor(&mut sign_xor_group, &mut sign_xor_output);
                sign_xor_input_ms += input_ms;
                sign_xor_output_ms += output_ms;
                let (input_ms, output_ms) = run_blend(&mut blend_group, &mut blend_output);
                blend_input_ms += input_ms;
                blend_output_ms += output_ms;
            } else {
                let (input_ms, output_ms) = run_blend(&mut blend_group, &mut blend_output);
                blend_input_ms += input_ms;
                blend_output_ms += output_ms;
                let (input_ms, output_ms) = run_sign_xor(&mut sign_xor_group, &mut sign_xor_output);
                sign_xor_input_ms += input_ms;
                sign_xor_output_ms += output_ms;
            }
        }
        blend_input_ms /= iterations as f64;
        blend_output_ms /= iterations as f64;
        sign_xor_input_ms /= iterations as f64;
        sign_xor_output_ms /= iterations as f64;
        assert_eq!(sign_xor_group, blend_group);
        assert_eq!(sign_xor_output, blend_output);
        let blend_total_ms = blend_input_ms + blend_output_ms;
        let sign_xor_total_ms = sign_xor_input_ms + sign_xor_output_ms;
        eprintln!(
            "q1_projection_sign_xor order={order} rows={rows} iterations={iterations} blend_input_ms={blend_input_ms:.3} sign_xor_input_ms={sign_xor_input_ms:.3} input_speedup={:.3} blend_output_ms={blend_output_ms:.3} sign_xor_output_ms={sign_xor_output_ms:.3} output_speedup={:.3} blend_total_ms={blend_total_ms:.3} sign_xor_total_ms={sign_xor_total_ms:.3} total_speedup={:.3}",
            blend_input_ms / sign_xor_input_ms,
            blend_output_ms / sign_xor_output_ms,
            blend_total_ms / sign_xor_total_ms,
        );
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    #[ignore = "server AVX-512 packed Q1 gate/up sign-XOR timing canary"]
    fn packed_f16c_avx512_gate_up_sign_xor_timing_canary() {
        if !std::is_x86_feature_detected!("avx512f") || !std::is_x86_feature_detected!("f16c") {
            return;
        }

        let rows = std::env::var("LOKAI_Q1_FFN_TIMING_ROWS")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(207);
        let order = std::env::var("LOKAI_Q1_FFN_TIMING_ORDER")
            .unwrap_or_else(|_| "ab".to_string())
            .to_ascii_lowercase();
        let iterations = std::env::var("LOKAI_Q1_FFN_TIMING_ITERATIONS")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(5)
            .max(1);
        let hidden_dim = 5120;
        let ffn_dim = 17408;
        let input = (0..rows * hidden_dim)
            .map(|index| ((index * 31 + 11) % 509) as f32 / 53.0 - 4.0)
            .collect::<Vec<_>>();
        let gate = q1_payload(hidden_dim, ffn_dim, 3);
        let up = q1_payload(hidden_dim, ffn_dim, 11);
        let down = q1_payload(ffn_dim, hidden_dim, 19);
        let mut blend_scratch = vec![0.0f32; rows * ffn_dim];
        let mut sign_xor_scratch = vec![0.0f32; rows * ffn_dim];
        let mut blend_output = vec![0.0f32; rows * hidden_dim];
        let mut sign_xor_output = vec![0.0f32; rows * hidden_dim];

        let run_blend = |scratch: &mut [f32], output: &mut [f32], full: bool| {
            let started = std::time::Instant::now();
            unsafe {
                project_host_q1_0_swiglu_gate_up_avx512_row_pair_f16c_unchecked::<true>(
                    &gate, &up, &input, scratch, hidden_dim, ffn_dim,
                );
                if full {
                    project_host_q1_0_into_avx512_output_quad_f16c_packed_unchecked(
                        &down, scratch, output, ffn_dim, hidden_dim,
                    );
                }
            }
            started.elapsed().as_secs_f64() * 1000.0
        };
        let run_sign_xor = |scratch: &mut [f32], output: &mut [f32], full: bool| {
            let started = std::time::Instant::now();
            unsafe {
                project_host_q1_0_swiglu_gate_up_avx512_row_pair_f16c_packed_sign_xor_unchecked(
                    &gate, &up, &input, scratch, hidden_dim, ffn_dim,
                );
                if full {
                    project_host_q1_0_into_avx512_output_quad_f16c_packed_unchecked(
                        &down, scratch, output, ffn_dim, hidden_dim,
                    );
                }
            }
            started.elapsed().as_secs_f64() * 1000.0
        };

        run_blend(&mut blend_scratch, &mut blend_output, true);
        run_sign_xor(&mut sign_xor_scratch, &mut sign_xor_output, true);
        assert_eq!(sign_xor_scratch, blend_scratch);
        assert_eq!(sign_xor_output, blend_output);

        let mut blend_gate_up_ms = 0.0f64;
        let mut sign_xor_gate_up_ms = 0.0f64;
        let mut blend_full_ms = 0.0f64;
        let mut sign_xor_full_ms = 0.0f64;
        for _ in 0..iterations {
            if order == "ba" {
                sign_xor_gate_up_ms +=
                    run_sign_xor(&mut sign_xor_scratch, &mut sign_xor_output, false);
                blend_gate_up_ms += run_blend(&mut blend_scratch, &mut blend_output, false);
                sign_xor_full_ms += run_sign_xor(&mut sign_xor_scratch, &mut sign_xor_output, true);
                blend_full_ms += run_blend(&mut blend_scratch, &mut blend_output, true);
            } else {
                blend_gate_up_ms += run_blend(&mut blend_scratch, &mut blend_output, false);
                sign_xor_gate_up_ms +=
                    run_sign_xor(&mut sign_xor_scratch, &mut sign_xor_output, false);
                blend_full_ms += run_blend(&mut blend_scratch, &mut blend_output, true);
                sign_xor_full_ms += run_sign_xor(&mut sign_xor_scratch, &mut sign_xor_output, true);
            }
        }
        blend_gate_up_ms /= iterations as f64;
        sign_xor_gate_up_ms /= iterations as f64;
        blend_full_ms /= iterations as f64;
        sign_xor_full_ms /= iterations as f64;

        assert_eq!(sign_xor_scratch, blend_scratch);
        assert_eq!(sign_xor_output, blend_output);
        eprintln!(
            "q1_prompt_ffn_gate_up_sign_xor order={order} rows={rows} iterations={iterations} blend_gate_up_ms={blend_gate_up_ms:.3} sign_xor_gate_up_ms={sign_xor_gate_up_ms:.3} gate_up_speedup={:.3} blend_full_ms={blend_full_ms:.3} sign_xor_full_ms={sign_xor_full_ms:.3} full_speedup={:.3}",
            blend_gate_up_ms / sign_xor_gate_up_ms,
            blend_full_ms / sign_xor_full_ms
        );
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    #[ignore = "server AVX-512 packed Q1 down-projection output-quad timing canary"]
    fn packed_f16c_avx512_down_output_quad_timing_canary() {
        if !std::is_x86_feature_detected!("avx512f") || !std::is_x86_feature_detected!("f16c") {
            return;
        }

        let rows = std::env::var("LOKAI_Q1_FFN_TIMING_ROWS")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(207);
        let order = std::env::var("LOKAI_Q1_FFN_TIMING_ORDER")
            .unwrap_or_else(|_| "ab".to_string())
            .to_ascii_lowercase();
        let iterations = std::env::var("LOKAI_Q1_FFN_TIMING_ITERATIONS")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(5)
            .max(1);
        let hidden_dim = 5120;
        let ffn_dim = 17408;
        let input = (0..rows * hidden_dim)
            .map(|index| ((index * 31 + 11) % 509) as f32 / 53.0 - 4.0)
            .collect::<Vec<_>>();
        let gate = q1_payload(hidden_dim, ffn_dim, 3);
        let up = q1_payload(hidden_dim, ffn_dim, 11);
        let down = q1_payload(ffn_dim, hidden_dim, 19);
        let mut activated = vec![0.0f32; rows * ffn_dim];
        let mut row_pair = vec![0.0f32; rows * hidden_dim];
        let mut output_quad = vec![0.0f32; rows * hidden_dim];
        unsafe {
            project_host_q1_0_swiglu_gate_up_avx512_row_pair_f16c_unchecked::<true>(
                &gate,
                &up,
                &input,
                &mut activated,
                hidden_dim,
                ffn_dim,
            );
            project_host_q1_0_into_avx512_row_pair_f16c_unchecked::<true, false>(
                &down,
                &activated,
                &mut row_pair,
                ffn_dim,
                hidden_dim,
            );
            project_host_q1_0_into_avx512_output_quad_f16c_packed_unchecked(
                &down,
                &activated,
                &mut output_quad,
                ffn_dim,
                hidden_dim,
            );
        }

        let mut row_pair_ms = 0.0f64;
        let mut output_quad_ms = 0.0f64;
        for _ in 0..iterations {
            unsafe {
                if order == "ba" {
                    let started = std::time::Instant::now();
                    project_host_q1_0_into_avx512_output_quad_f16c_packed_unchecked(
                        &down,
                        &activated,
                        &mut output_quad,
                        ffn_dim,
                        hidden_dim,
                    );
                    output_quad_ms += started.elapsed().as_secs_f64() * 1000.0;
                    let started = std::time::Instant::now();
                    project_host_q1_0_into_avx512_row_pair_f16c_unchecked::<true, false>(
                        &down,
                        &activated,
                        &mut row_pair,
                        ffn_dim,
                        hidden_dim,
                    );
                    row_pair_ms += started.elapsed().as_secs_f64() * 1000.0;
                } else {
                    let started = std::time::Instant::now();
                    project_host_q1_0_into_avx512_row_pair_f16c_unchecked::<true, false>(
                        &down,
                        &activated,
                        &mut row_pair,
                        ffn_dim,
                        hidden_dim,
                    );
                    row_pair_ms += started.elapsed().as_secs_f64() * 1000.0;
                    let started = std::time::Instant::now();
                    project_host_q1_0_into_avx512_output_quad_f16c_packed_unchecked(
                        &down,
                        &activated,
                        &mut output_quad,
                        ffn_dim,
                        hidden_dim,
                    );
                    output_quad_ms += started.elapsed().as_secs_f64() * 1000.0;
                }
            }
        }
        row_pair_ms /= iterations as f64;
        output_quad_ms /= iterations as f64;

        assert_eq!(output_quad, row_pair);
        eprintln!(
            "q1_prompt_ffn_down_output_quad order={order} rows={rows} iterations={iterations} row_pair_ms={row_pair_ms:.3} output_quad_ms={output_quad_ms:.3} speedup={:.3}",
            row_pair_ms / output_quad_ms
        );
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    #[ignore = "server AVX-512 packed Q1 full FFN down-output-quad timing canary"]
    fn packed_f16c_avx512_down_output_quad_full_ffn_timing_canary() {
        if !std::is_x86_feature_detected!("avx512f") || !std::is_x86_feature_detected!("f16c") {
            return;
        }

        let rows = std::env::var("LOKAI_Q1_FFN_TIMING_ROWS")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(207);
        let order = std::env::var("LOKAI_Q1_FFN_TIMING_ORDER")
            .unwrap_or_else(|_| "ab".to_string())
            .to_ascii_lowercase();
        let iterations = std::env::var("LOKAI_Q1_FFN_TIMING_ITERATIONS")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(5)
            .max(1);
        let hidden_dim = 5120;
        let ffn_dim = 17408;
        let input = (0..rows * hidden_dim)
            .map(|index| ((index * 31 + 11) % 509) as f32 / 53.0 - 4.0)
            .collect::<Vec<_>>();
        let gate = q1_payload(hidden_dim, ffn_dim, 3);
        let up = q1_payload(hidden_dim, ffn_dim, 11);
        let down = q1_payload(ffn_dim, hidden_dim, 19);
        let mut row_pair = vec![0.0f32; rows * hidden_dim];
        let mut row_pair_scratch = vec![0.0f32; rows * ffn_dim];
        let mut down_quad = vec![0.0f32; rows * hidden_dim];
        let mut down_quad_scratch = vec![0.0f32; rows * ffn_dim];

        project_host_q1_0_swiglu_ffn_avx512_row_pair_f16c_packed_into(
            &gate,
            &up,
            &down,
            &input,
            &mut row_pair,
            &mut row_pair_scratch,
            rows,
            hidden_dim,
            ffn_dim,
        )
        .unwrap();
        project_host_q1_0_swiglu_ffn_avx512_row_pair_f16c_packed_down_quad_into(
            &gate,
            &up,
            &down,
            &input,
            &mut down_quad,
            &mut down_quad_scratch,
            rows,
            hidden_dim,
            ffn_dim,
        )
        .unwrap();

        let mut row_pair_ms = 0.0f64;
        let mut down_quad_ms = 0.0f64;
        for _ in 0..iterations {
            if order == "ba" {
                let started = std::time::Instant::now();
                project_host_q1_0_swiglu_ffn_avx512_row_pair_f16c_packed_down_quad_into(
                    &gate,
                    &up,
                    &down,
                    &input,
                    &mut down_quad,
                    &mut down_quad_scratch,
                    rows,
                    hidden_dim,
                    ffn_dim,
                )
                .unwrap();
                down_quad_ms += started.elapsed().as_secs_f64() * 1000.0;
                let started = std::time::Instant::now();
                project_host_q1_0_swiglu_ffn_avx512_row_pair_f16c_packed_into(
                    &gate,
                    &up,
                    &down,
                    &input,
                    &mut row_pair,
                    &mut row_pair_scratch,
                    rows,
                    hidden_dim,
                    ffn_dim,
                )
                .unwrap();
                row_pair_ms += started.elapsed().as_secs_f64() * 1000.0;
            } else {
                let started = std::time::Instant::now();
                project_host_q1_0_swiglu_ffn_avx512_row_pair_f16c_packed_into(
                    &gate,
                    &up,
                    &down,
                    &input,
                    &mut row_pair,
                    &mut row_pair_scratch,
                    rows,
                    hidden_dim,
                    ffn_dim,
                )
                .unwrap();
                row_pair_ms += started.elapsed().as_secs_f64() * 1000.0;
                let started = std::time::Instant::now();
                project_host_q1_0_swiglu_ffn_avx512_row_pair_f16c_packed_down_quad_into(
                    &gate,
                    &up,
                    &down,
                    &input,
                    &mut down_quad,
                    &mut down_quad_scratch,
                    rows,
                    hidden_dim,
                    ffn_dim,
                )
                .unwrap();
                down_quad_ms += started.elapsed().as_secs_f64() * 1000.0;
            }
        }
        row_pair_ms /= iterations as f64;
        down_quad_ms /= iterations as f64;

        assert_eq!(down_quad, row_pair);
        assert_eq!(down_quad_scratch, row_pair_scratch);
        eprintln!(
            "q1_prompt_ffn_down_output_quad_full order={order} rows={rows} iterations={iterations} row_pair_ms={row_pair_ms:.3} down_quad_ms={down_quad_ms:.3} speedup={:.3}",
            row_pair_ms / down_quad_ms
        );
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    #[ignore = "server qualified Q1 FFN stage and buffer-preparation profiler"]
    fn packed_f16c_avx512_swiglu_ffn_stage_profile_canary() {
        if !std::is_x86_feature_detected!("avx512f") || !std::is_x86_feature_detected!("f16c") {
            return;
        }

        let rows = std::env::var("LOKAI_Q1_FFN_TIMING_ROWS")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(207);
        let iterations = std::env::var("LOKAI_Q1_FFN_TIMING_ITERATIONS")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(3)
            .max(1);
        let hidden_dim = 5120;
        let ffn_dim = 17408;
        let input = (0..rows * hidden_dim)
            .map(|index| ((index * 31 + 11) % 509) as f32 / 53.0 - 4.0)
            .collect::<Vec<_>>();
        let gate = q1_payload(hidden_dim, ffn_dim, 3);
        let up = q1_payload(hidden_dim, ffn_dim, 11);
        let down = q1_payload(ffn_dim, hidden_dim, 19);
        let activated_len = rows * ffn_dim;
        let output_len = rows * hidden_dim;
        let mut activated = vec![0.0f32; activated_len];
        let mut output = vec![0.0f32; output_len];
        let mut expected_activated = vec![0.0f32; activated_len];
        let mut expected_output = vec![0.0f32; output_len];

        project_host_q1_0_swiglu_ffn_avx512_row_pair_f16c_packed_into(
            &gate,
            &up,
            &down,
            &input,
            &mut expected_output,
            &mut expected_activated,
            rows,
            hidden_dim,
            ffn_dim,
        )
        .unwrap();
        unsafe {
            project_host_q1_0_swiglu_gate_up_avx512_row_pair_f16c_unchecked::<true>(
                &gate,
                &up,
                &input,
                &mut activated,
                hidden_dim,
                ffn_dim,
            );
            project_host_q1_0_into_avx512_row_pair_f16c_unchecked::<true, false>(
                &down,
                &activated,
                &mut output,
                ffn_dim,
                hidden_dim,
            );
        }

        let mut gate_up_ms = 0.0f64;
        let mut down_ms = 0.0f64;
        for _ in 0..iterations {
            let gate_up_started = std::time::Instant::now();
            unsafe {
                project_host_q1_0_swiglu_gate_up_avx512_row_pair_f16c_unchecked::<true>(
                    &gate,
                    &up,
                    &input,
                    &mut activated,
                    hidden_dim,
                    ffn_dim,
                );
            }
            gate_up_ms += gate_up_started.elapsed().as_secs_f64() * 1000.0;
            let down_started = std::time::Instant::now();
            unsafe {
                project_host_q1_0_into_avx512_row_pair_f16c_unchecked::<true, false>(
                    &down,
                    &activated,
                    &mut output,
                    ffn_dim,
                    hidden_dim,
                );
            }
            down_ms += down_started.elapsed().as_secs_f64() * 1000.0;
        }
        gate_up_ms /= iterations as f64;
        down_ms /= iterations as f64;

        let activated_alloc_started = std::time::Instant::now();
        let mut allocated_activated = vec![0.0f32; activated_len];
        std::hint::black_box(&mut allocated_activated);
        let activated_alloc_ms = activated_alloc_started.elapsed().as_secs_f64() * 1000.0;
        let output_alloc_started = std::time::Instant::now();
        let mut allocated_output = vec![0.0f32; output_len];
        std::hint::black_box(&mut allocated_output);
        let output_alloc_ms = output_alloc_started.elapsed().as_secs_f64() * 1000.0;

        assert_eq!(activated, expected_activated);
        assert_eq!(output, expected_output);
        eprintln!(
            "q1_prompt_ffn_stage_profile rows={rows} iterations={iterations} activated_bytes={} output_bytes={} activated_alloc_ms={activated_alloc_ms:.3} output_alloc_ms={output_alloc_ms:.3} gate_up_ms={gate_up_ms:.3} down_ms={down_ms:.3} total_body_ms={:.3} gate_up_pct={:.2} down_pct={:.2}",
            activated_len * std::mem::size_of::<f32>(),
            output_len * std::mem::size_of::<f32>(),
            gate_up_ms + down_ms,
            gate_up_ms * 100.0 / (gate_up_ms + down_ms),
            down_ms * 100.0 / (gate_up_ms + down_ms),
        );
    }

    #[test]
    #[ignore = "server qualified prompt-shape scalar SwiGLU activation profiler"]
    fn scalar_swiglu_activation_stage_profile_canary() {
        let rows = std::env::var("LOKAI_Q1_FFN_TIMING_ROWS")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(207);
        let iterations = std::env::var("LOKAI_Q1_FFN_TIMING_ITERATIONS")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(5)
            .max(1);
        let ffn_dim = 17408;
        let values = rows * ffn_dim;
        let gate = (0..values)
            .map(|index| ((index * 31 + 11) % 509) as f32 / 53.0 - 4.0)
            .collect::<Vec<_>>();
        let up = (0..values)
            .map(|index| ((index * 17 + 7) % 503) as f32 / 47.0 - 4.5)
            .collect::<Vec<_>>();
        let mut activated = vec![0.0f32; values];

        activated
            .par_iter_mut()
            .zip(gate.par_iter())
            .zip(up.par_iter())
            .for_each(|((dst, gate), up)| *dst = silu(*gate) * *up);
        let mut wall_ms = 0.0f64;
        for _ in 0..iterations {
            let started = std::time::Instant::now();
            activated
                .par_iter_mut()
                .zip(gate.par_iter())
                .zip(up.par_iter())
                .for_each(|((dst, gate), up)| *dst = silu(*gate) * *up);
            wall_ms += started.elapsed().as_secs_f64() * 1000.0;
        }
        wall_ms /= iterations as f64;

        assert!(activated.iter().all(|value| value.is_finite()));
        eprintln!(
            "q1_prompt_scalar_swiglu_profile rows={rows} values={values} iterations={iterations} wall_ms={wall_ms:.3}"
        );
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn flat_group_avx512_projection_matches_scattered_group_bitwise_when_available() {
        if !std::is_x86_feature_detected!("avx512f") || !std::is_x86_feature_detected!("f16c") {
            return;
        }

        let rows = 3;
        let input_dim = 256;
        let output_dims = [128, 64, 32, 16];
        let input = (0..rows * input_dim)
            .map(|index| ((index * 31 + 11) % 509) as f32 / 53.0 - 4.0)
            .collect::<Vec<_>>();
        let payloads = output_dims
            .iter()
            .enumerate()
            .map(|(index, output_dim)| q1_payload(input_dim, *output_dim, index * 7 + 3))
            .collect::<Vec<_>>();
        let payload_slices = payloads.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let reference = project_host_q1_0_group_avx512_row_pair_f16c(
            &payload_slices,
            &input,
            rows,
            input_dim,
            &output_dims,
        )
        .unwrap();
        let candidate = project_host_q1_0_group_avx512_row_pair_f16c_flat(
            &payload_slices,
            &input,
            rows,
            input_dim,
            &output_dims,
        )
        .unwrap();
        for (index, expected) in reference.iter().enumerate() {
            assert_eq!(
                candidate
                    .projection(index)
                    .unwrap()
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                expected
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>()
            );
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    #[ignore = "server AVX-512 flat grouped-projection timing canary"]
    fn flat_group_avx512_projection_timing_canary() {
        if !std::is_x86_feature_detected!("avx512f") || !std::is_x86_feature_detected!("f16c") {
            return;
        }

        let rows = std::env::var("LOKAI_Q1_PROJECTION_TIMING_ROWS")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(207);
        let order = std::env::var("LOKAI_Q1_PROJECTION_TIMING_ORDER")
            .unwrap_or_else(|_| "ab".to_string())
            .to_ascii_lowercase();
        let input_dim = 5120;
        let output_dims = [10240, 6144, 48, 48];
        let input = (0..rows * input_dim)
            .map(|index| ((index * 31 + 11) % 509) as f32 / 53.0 - 4.0)
            .collect::<Vec<_>>();
        let payloads = output_dims
            .iter()
            .enumerate()
            .map(|(index, output_dim)| q1_payload(input_dim, *output_dim, index * 7 + 3))
            .collect::<Vec<_>>();
        let payload_slices = payloads.iter().map(Vec::as_slice).collect::<Vec<_>>();

        let warm_reference = project_host_q1_0_group_avx512_row_pair_f16c(
            &payload_slices,
            &input[..input_dim],
            1,
            input_dim,
            &output_dims,
        )
        .unwrap();
        let warm_candidate = project_host_q1_0_group_avx512_row_pair_f16c_flat(
            &payload_slices,
            &input[..input_dim],
            1,
            input_dim,
            &output_dims,
        )
        .unwrap();
        for (index, expected) in warm_reference.iter().enumerate() {
            assert_eq!(
                warm_candidate
                    .projection(index)
                    .unwrap()
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                expected
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>()
            );
        }

        let (reference_ms, reference, candidate_ms, candidate) = if order == "ba" {
            let candidate_started = std::time::Instant::now();
            let candidate = project_host_q1_0_group_avx512_row_pair_f16c_flat(
                &payload_slices,
                &input,
                rows,
                input_dim,
                &output_dims,
            )
            .unwrap();
            let candidate_ms = candidate_started.elapsed().as_secs_f64() * 1000.0;
            let reference_started = std::time::Instant::now();
            let reference = project_host_q1_0_group_avx512_row_pair_f16c(
                &payload_slices,
                &input,
                rows,
                input_dim,
                &output_dims,
            )
            .unwrap();
            (
                reference_started.elapsed().as_secs_f64() * 1000.0,
                reference,
                candidate_ms,
                candidate,
            )
        } else {
            let reference_started = std::time::Instant::now();
            let reference = project_host_q1_0_group_avx512_row_pair_f16c(
                &payload_slices,
                &input,
                rows,
                input_dim,
                &output_dims,
            )
            .unwrap();
            let reference_ms = reference_started.elapsed().as_secs_f64() * 1000.0;
            let candidate_started = std::time::Instant::now();
            let candidate = project_host_q1_0_group_avx512_row_pair_f16c_flat(
                &payload_slices,
                &input,
                rows,
                input_dim,
                &output_dims,
            )
            .unwrap();
            (
                reference_ms,
                reference,
                candidate_started.elapsed().as_secs_f64() * 1000.0,
                candidate,
            )
        };
        for (index, expected) in reference.iter().enumerate() {
            assert_eq!(
                candidate
                    .projection(index)
                    .unwrap()
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                expected
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>()
            );
        }
        eprintln!(
            "q1_flat_group_projection order={order} rows={rows} reference_ms={reference_ms:.3} candidate_ms={candidate_ms:.3} speedup={:.3} avoided_copy_bytes={}",
            reference_ms / candidate_ms,
            candidate.total_values() * std::mem::size_of::<f32>()
        );
    }
}
