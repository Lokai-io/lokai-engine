//! Backend-free cached linear-attention row math for Qwen3.5-compatible models.

#[derive(Clone, Copy, Debug)]
pub struct Qwen36LinearRowCoreInputs<'a> {
    pub projected_qkv: &'a [f32],
    pub projected_z: &'a [f32],
    pub projected_a: &'a [f32],
    pub projected_b: &'a [f32],
    pub conv1d: &'a [f32],
    pub a_log: &'a [f32],
    pub dt_bias: &'a [f32],
    pub linear_norm: &'a [f32],
    pub num_k_heads: usize,
    pub num_v_heads: usize,
    pub head_k_dim: usize,
    pub head_v_dim: usize,
    pub conv_kernel: usize,
    pub epsilon: f32,
}

#[derive(Debug)]
pub struct Qwen36LinearRowCoreState<'a> {
    pub conv_tail: &'a mut [f32],
    pub recurrent_state: &'a mut [f32],
    pub cache_rows: &'a mut usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Qwen36LinearRowCoreGeometry {
    pub key_dim: usize,
    pub value_dim: usize,
    pub qkv_dim: usize,
    pub kv_ratio: usize,
}

pub fn qwen36_linear_row_core_geometry(
    inputs: &Qwen36LinearRowCoreInputs<'_>,
) -> Result<Qwen36LinearRowCoreGeometry, String> {
    if inputs.num_k_heads == 0
        || inputs.num_v_heads == 0
        || inputs.num_v_heads % inputs.num_k_heads != 0
        || inputs.head_k_dim == 0
        || inputs.head_v_dim == 0
        || inputs.conv_kernel == 0
        || !inputs.epsilon.is_finite()
        || inputs.epsilon <= 0.0
    {
        return Err("qwen36_linear_row_core_geometry_invalid".into());
    }
    let key_dim = inputs
        .num_k_heads
        .checked_mul(inputs.head_k_dim)
        .ok_or_else(|| "qwen36_linear_row_core_key_dim_overflow".to_string())?;
    let value_dim = inputs
        .num_v_heads
        .checked_mul(inputs.head_v_dim)
        .ok_or_else(|| "qwen36_linear_row_core_value_dim_overflow".to_string())?;
    let qkv_dim = key_dim
        .checked_mul(2)
        .and_then(|value| value.checked_add(value_dim))
        .ok_or_else(|| "qwen36_linear_row_core_qkv_dim_overflow".to_string())?;
    Ok(Qwen36LinearRowCoreGeometry {
        key_dim,
        value_dim,
        qkv_dim,
        kv_ratio: inputs.num_v_heads / inputs.num_k_heads,
    })
}

fn validate_buffers(
    inputs: &Qwen36LinearRowCoreInputs<'_>,
    state: &Qwen36LinearRowCoreState<'_>,
    output: &[f32],
    geometry: Qwen36LinearRowCoreGeometry,
) -> Result<(), String> {
    let expected_state = inputs
        .num_v_heads
        .checked_mul(inputs.head_k_dim)
        .and_then(|value| value.checked_mul(inputs.head_v_dim))
        .ok_or_else(|| "qwen36_linear_row_core_state_len_overflow".to_string())?;
    let expected_conv = geometry
        .qkv_dim
        .checked_mul(inputs.conv_kernel)
        .ok_or_else(|| "qwen36_linear_row_core_conv_len_overflow".to_string())?;
    if inputs.projected_qkv.len() != geometry.qkv_dim
        || inputs.projected_z.len() != geometry.value_dim
        || inputs.projected_a.len() != inputs.num_v_heads
        || inputs.projected_b.len() != inputs.num_v_heads
        || inputs.conv1d.len() != expected_conv
        || inputs.a_log.len() != inputs.num_v_heads
        || inputs.dt_bias.len() != inputs.num_v_heads
        || inputs.linear_norm.len() != inputs.head_v_dim
        || state.recurrent_state.len() != expected_state
        || state.conv_tail.len() % geometry.qkv_dim != 0
        || state.conv_tail.len()
            > geometry
                .qkv_dim
                .saturating_mul(inputs.conv_kernel.saturating_sub(1))
        || output.len() != geometry.value_dim
    {
        return Err("qwen36_linear_row_core_buffer_shape_mismatch".into());
    }
    Ok(())
}

#[inline]
fn silu(value: f32) -> f32 {
    value / (1.0 + (-value).exp())
}

#[inline]
fn sigmoid(value: f32) -> f32 {
    1.0 / (1.0 + (-value.clamp(-60.0, 60.0)).exp())
}

#[inline]
fn softplus(value: f32) -> f32 {
    value.clamp(-60.0, 60.0).exp().ln_1p()
}

fn l2_normalize_inplace(values: &mut [f32]) {
    let mut sum = 0.0f32;
    for value in values.iter() {
        sum += *value * *value;
    }
    let inv = 1.0f32 / (sum + 1.0e-6f32).sqrt();
    for value in values.iter_mut() {
        *value *= inv;
    }
}

/// Execute one cached linear-attention row without owning backend resources.
///
/// The arithmetic order mirrors the qualified compatibility implementation.
/// Projected rows and mutable cache buffers remain caller-owned so this can be
/// exposed through a small stable module ABI without copying model state.
pub fn execute_qwen36_linear_row_core(
    inputs: Qwen36LinearRowCoreInputs<'_>,
    state: Qwen36LinearRowCoreState<'_>,
    output: &mut [f32],
) -> Result<Qwen36LinearRowCoreGeometry, String> {
    let geometry = qwen36_linear_row_core_geometry(&inputs)?;
    validate_buffers(&inputs, &state, output, geometry)?;

    let tail_rows = state.conv_tail.len() / geometry.qkv_dim;
    let mut history = Vec::with_capacity((tail_rows + 1).saturating_mul(geometry.qkv_dim));
    history.extend_from_slice(state.conv_tail);
    history.extend_from_slice(inputs.projected_qkv);
    let history_rows = tail_rows + 1;
    let history_position = history_rows - 1;
    let mut convolution = vec![0.0f32; geometry.qkv_dim];
    for channel in 0..geometry.qkv_dim {
        let mut sum = 0.0f32;
        for kernel in 0..inputs.conv_kernel {
            let offset =
                history_position as isize + kernel as isize - (inputs.conv_kernel as isize - 1);
            if offset < 0 {
                continue;
            }
            let source_position = offset as usize;
            if source_position >= history_rows {
                continue;
            }
            sum += history[source_position * geometry.qkv_dim + channel]
                * inputs.conv1d[channel * inputs.conv_kernel + kernel];
        }
        convolution[channel] = silu(sum);
    }
    let retained_rows = inputs.conv_kernel.saturating_sub(1).min(history_rows);
    let retained_start = history_rows
        .saturating_sub(retained_rows)
        .saturating_mul(geometry.qkv_dim);
    let retained = &history[retained_start..];
    if retained.len() != state.conv_tail.len() {
        return Err("qwen36_linear_row_core_conv_tail_resize_required".into());
    }
    state.conv_tail.copy_from_slice(retained);

    let mut query = convolution[0..geometry.key_dim].to_vec();
    let mut key = convolution[geometry.key_dim..2 * geometry.key_dim].to_vec();
    let value = &convolution[2 * geometry.key_dim..geometry.qkv_dim];
    for key_head in 0..inputs.num_k_heads {
        let start = key_head * inputs.head_k_dim;
        l2_normalize_inplace(&mut query[start..start + inputs.head_k_dim]);
        l2_normalize_inplace(&mut key[start..start + inputs.head_k_dim]);
        let scale = 1.0f32 / (inputs.head_k_dim as f32).sqrt();
        for item in &mut query[start..start + inputs.head_k_dim] {
            *item *= scale;
        }
    }

    let mut recurrent = vec![0.0f32; geometry.value_dim];
    for value_head in 0..inputs.num_v_heads {
        let key_head = value_head / geometry.kv_ratio;
        let q_base = key_head * inputs.head_k_dim;
        let k_base = key_head * inputs.head_k_dim;
        let v_base = value_head * inputs.head_v_dim;
        let state_base = value_head * inputs.head_k_dim * inputs.head_v_dim;
        let beta = sigmoid(inputs.projected_b[value_head]);
        let a_signed = -inputs.a_log[value_head].clamp(-60.0, 60.0).exp();
        let gate = (a_signed
            * softplus(inputs.projected_a[value_head] + inputs.dt_bias[value_head]))
        .exp();
        for item in &mut state.recurrent_state
            [state_base..state_base + inputs.head_k_dim * inputs.head_v_dim]
        {
            *item *= gate;
        }
        let mut kv_memory = vec![0.0f32; inputs.head_v_dim];
        for key_dimension in 0..inputs.head_k_dim {
            let key_value = key[k_base + key_dimension];
            let state_row = state_base + key_dimension * inputs.head_v_dim;
            for head_dimension in 0..inputs.head_v_dim {
                kv_memory[head_dimension] +=
                    state.recurrent_state[state_row + head_dimension] * key_value;
            }
        }
        for key_dimension in 0..inputs.head_k_dim {
            let key_value = key[k_base + key_dimension];
            let state_row = state_base + key_dimension * inputs.head_v_dim;
            for head_dimension in 0..inputs.head_v_dim {
                let delta = (value[v_base + head_dimension] - kv_memory[head_dimension]) * beta;
                state.recurrent_state[state_row + head_dimension] += key_value * delta;
            }
        }
        let output_base = value_head * inputs.head_v_dim;
        for head_dimension in 0..inputs.head_v_dim {
            let mut sum = 0.0f32;
            for key_dimension in 0..inputs.head_k_dim {
                sum += state.recurrent_state
                    [state_base + key_dimension * inputs.head_v_dim + head_dimension]
                    * query[q_base + key_dimension];
            }
            recurrent[output_base + head_dimension] = sum;
        }
    }

    for value_head in 0..inputs.num_v_heads {
        let base = value_head * inputs.head_v_dim;
        let mut sum = 0.0f32;
        for head_dimension in 0..inputs.head_v_dim {
            let value = recurrent[base + head_dimension];
            sum += value * value;
        }
        let inverse = 1.0f32 / (sum / inputs.head_v_dim as f32 + inputs.epsilon).sqrt();
        for head_dimension in 0..inputs.head_v_dim {
            output[base + head_dimension] = recurrent[base + head_dimension]
                * inverse
                * inputs.linear_norm[head_dimension]
                * silu(inputs.projected_z[base + head_dimension]);
        }
    }
    *state.cache_rows = state.cache_rows.saturating_add(1);
    Ok(geometry)
}

/// Preserve the qualified hardware policy while moving its decision below the
/// compatibility host. A nonzero explicit value wins; auto remains bounded by
/// model width and the caller's hardware-aware ceiling.
pub fn select_qwen36_linear_row_core_threads(
    configured_threads: usize,
    engine_threads: usize,
    max_auto_threads: usize,
    row_count: usize,
) -> usize {
    let selected = if configured_threads > 0 {
        configured_threads
    } else {
        engine_threads.min(max_auto_threads.max(1))
    };
    selected.max(1).min(row_count.max(1))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture<'a>(
        qkv: &'a [f32],
        z: &'a [f32],
        a: &'a [f32],
        b: &'a [f32],
        conv: &'a [f32],
        a_log: &'a [f32],
        dt_bias: &'a [f32],
        norm: &'a [f32],
    ) -> Qwen36LinearRowCoreInputs<'a> {
        Qwen36LinearRowCoreInputs {
            projected_qkv: qkv,
            projected_z: z,
            projected_a: a,
            projected_b: b,
            conv1d: conv,
            a_log,
            dt_bias,
            linear_norm: norm,
            num_k_heads: 1,
            num_v_heads: 2,
            head_k_dim: 2,
            head_v_dim: 2,
            conv_kernel: 2,
            epsilon: 1.0e-6,
        }
    }

    #[test]
    fn cached_row_is_deterministic_and_mutates_only_caller_state() {
        let qkv = [0.1, -0.2, 0.3, 0.4, -0.5, 0.6, 0.7, -0.8];
        let z = [0.2, 0.3, -0.4, 0.5];
        let a = [0.1, -0.2];
        let b = [0.3, -0.4];
        let conv = [
            0.5, 0.25, -0.2, 0.3, 0.1, 0.4, -0.3, 0.2, 0.6, -0.1, 0.2, 0.7, -0.4, 0.8, 0.9, -0.5,
        ];
        let a_log = [0.2, -0.1];
        let dt_bias = [0.05, -0.03];
        let norm = [1.0, 0.9];
        let mut tail_a = vec![0.01; 8];
        let mut state_a = vec![0.02; 8];
        let mut rows_a = 3usize;
        let mut output_a = vec![0.0; 4];
        execute_qwen36_linear_row_core(
            fixture(&qkv, &z, &a, &b, &conv, &a_log, &dt_bias, &norm),
            Qwen36LinearRowCoreState {
                conv_tail: &mut tail_a,
                recurrent_state: &mut state_a,
                cache_rows: &mut rows_a,
            },
            &mut output_a,
        )
        .unwrap();

        let mut tail_b = vec![0.01; 8];
        let mut state_b = vec![0.02; 8];
        let mut rows_b = 3usize;
        let mut output_b = vec![0.0; 4];
        execute_qwen36_linear_row_core(
            fixture(&qkv, &z, &a, &b, &conv, &a_log, &dt_bias, &norm),
            Qwen36LinearRowCoreState {
                conv_tail: &mut tail_b,
                recurrent_state: &mut state_b,
                cache_rows: &mut rows_b,
            },
            &mut output_b,
        )
        .unwrap();
        assert_eq!(output_a, output_b);
        assert_eq!(tail_a, tail_b);
        assert_eq!(state_a, state_b);
        assert_eq!(rows_a, 4);
        assert!(output_a.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn malformed_state_fails_closed() {
        let qkv = [0.0; 8];
        let z = [0.0; 4];
        let a = [0.0; 2];
        let b = [0.0; 2];
        let conv = [0.0; 16];
        let a_log = [0.0; 2];
        let dt_bias = [0.0; 2];
        let norm = [1.0; 2];
        let mut tail = vec![0.0; 7];
        let mut state = vec![0.0; 8];
        let mut rows = 0usize;
        let mut output = vec![0.0; 4];
        let error = execute_qwen36_linear_row_core(
            fixture(&qkv, &z, &a, &b, &conv, &a_log, &dt_bias, &norm),
            Qwen36LinearRowCoreState {
                conv_tail: &mut tail,
                recurrent_state: &mut state,
                cache_rows: &mut rows,
            },
            &mut output,
        )
        .unwrap_err();
        assert_eq!(error, "qwen36_linear_row_core_buffer_shape_mismatch");
    }

    #[test]
    fn thread_selection_preserves_explicit_and_auto_bounds() {
        assert_eq!(select_qwen36_linear_row_core_threads(0, 72, 48, 64), 48);
        assert_eq!(select_qwen36_linear_row_core_threads(0, 72, 48, 32), 32);
        assert_eq!(select_qwen36_linear_row_core_threads(12, 72, 48, 64), 12);
        assert_eq!(select_qwen36_linear_row_core_threads(0, 0, 0, 0), 1);
    }
}
