#[cfg(target_arch = "x86_64")]
use rayon::prelude::*;
use std::fmt;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LinearRecurrentStepError {
    EmptyGeometry,
    HeadCountMismatch,
    QueryLengthMismatch { actual: usize, expected: usize },
    KeyLengthMismatch { actual: usize, expected: usize },
    ValueLengthMismatch { actual: usize, expected: usize },
    GateLengthMismatch { actual: usize, expected: usize },
    BetaLengthMismatch { actual: usize, expected: usize },
    StateLengthMismatch { actual: usize, expected: usize },
    OutputLengthMismatch { actual: usize, expected: usize },
    ScratchLengthMismatch { actual: usize, expected: usize },
    Avx512Unavailable,
}

impl fmt::Display for LinearRecurrentStepError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for LinearRecurrentStepError {}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
pub fn linear_recurrent_step_avx512_into(
    state: &mut [f32],
    query: &[f32],
    key: &[f32],
    value: &[f32],
    state_gates: &[f32],
    betas: &[f32],
    output: &mut [f32],
    kv_scratch: &mut [f32],
    num_k_heads: usize,
    num_v_heads: usize,
    head_k_dim: usize,
    head_v_dim: usize,
    kv_head_modulo_mapping: bool,
) -> Result<(), LinearRecurrentStepError> {
    if num_k_heads == 0 || num_v_heads == 0 || head_k_dim == 0 || head_v_dim == 0 {
        return Err(LinearRecurrentStepError::EmptyGeometry);
    }
    if num_v_heads % num_k_heads != 0 {
        return Err(LinearRecurrentStepError::HeadCountMismatch);
    }
    let key_values = num_k_heads.saturating_mul(head_k_dim);
    let value_values = num_v_heads.saturating_mul(head_v_dim);
    let state_stride = head_k_dim.saturating_mul(head_v_dim);
    let state_values = num_v_heads.saturating_mul(state_stride);
    validate_len(query.len(), key_values, |actual, expected| {
        LinearRecurrentStepError::QueryLengthMismatch { actual, expected }
    })?;
    validate_len(key.len(), key_values, |actual, expected| {
        LinearRecurrentStepError::KeyLengthMismatch { actual, expected }
    })?;
    validate_len(value.len(), value_values, |actual, expected| {
        LinearRecurrentStepError::ValueLengthMismatch { actual, expected }
    })?;
    validate_len(state_gates.len(), num_v_heads, |actual, expected| {
        LinearRecurrentStepError::GateLengthMismatch { actual, expected }
    })?;
    validate_len(betas.len(), num_v_heads, |actual, expected| {
        LinearRecurrentStepError::BetaLengthMismatch { actual, expected }
    })?;
    validate_len(state.len(), state_values, |actual, expected| {
        LinearRecurrentStepError::StateLengthMismatch { actual, expected }
    })?;
    validate_len(output.len(), value_values, |actual, expected| {
        LinearRecurrentStepError::OutputLengthMismatch { actual, expected }
    })?;
    validate_len(kv_scratch.len(), value_values, |actual, expected| {
        LinearRecurrentStepError::ScratchLengthMismatch { actual, expected }
    })?;
    if !std::is_x86_feature_detected!("avx512f") {
        return Err(LinearRecurrentStepError::Avx512Unavailable);
    }

    state
        .par_chunks_mut(state_stride)
        .zip(output.par_chunks_mut(head_v_dim))
        .zip(kv_scratch.par_chunks_mut(head_v_dim))
        .enumerate()
        .for_each(|(value_head, ((head_state, head_output), head_scratch))| {
            let key_head = if kv_head_modulo_mapping {
                value_head % num_k_heads
            } else {
                value_head / (num_v_heads / num_k_heads)
            };
            let key_start = key_head * head_k_dim;
            let value_start = value_head * head_v_dim;
            head_output.fill(0.0);
            head_scratch.fill(0.0);
            unsafe {
                linear_recurrent_head_avx512(
                    head_state,
                    &query[key_start..key_start + head_k_dim],
                    &key[key_start..key_start + head_k_dim],
                    &value[value_start..value_start + head_v_dim],
                    state_gates[value_head],
                    betas[value_head],
                    head_output,
                    head_scratch,
                    head_k_dim,
                    head_v_dim,
                );
            }
        });
    Ok(())
}

fn validate_len<E, F>(actual: usize, expected: usize, error: F) -> Result<(), E>
where
    F: FnOnce(usize, usize) -> E,
{
    if actual != expected {
        return Err(error(actual, expected));
    }
    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn linear_recurrent_head_avx512(
    state: &mut [f32],
    query: &[f32],
    key: &[f32],
    value: &[f32],
    state_gate: f32,
    beta: f32,
    output: &mut [f32],
    kv_scratch: &mut [f32],
    head_k_dim: usize,
    head_v_dim: usize,
) {
    use std::arch::x86_64::{
        _mm512_add_ps, _mm512_loadu_ps, _mm512_mul_ps, _mm512_set1_ps, _mm512_storeu_ps,
        _mm512_sub_ps,
    };

    let vector_values = head_v_dim / 16 * 16;
    let gate_vec = _mm512_set1_ps(state_gate);
    let beta_vec = _mm512_set1_ps(beta);

    for state_row in state.chunks_exact_mut(head_v_dim) {
        let mut hd = 0usize;
        while hd < vector_values {
            let values = _mm512_loadu_ps(state_row.as_ptr().add(hd));
            _mm512_storeu_ps(
                state_row.as_mut_ptr().add(hd),
                _mm512_mul_ps(values, gate_vec),
            );
            hd += 16;
        }
        for value in &mut state_row[vector_values..] {
            *value *= state_gate;
        }
    }

    for kd in 0..head_k_dim {
        let state_row = &state[kd * head_v_dim..(kd + 1) * head_v_dim];
        let key_vec = _mm512_set1_ps(key[kd]);
        let mut hd = 0usize;
        while hd < vector_values {
            let accumulated = _mm512_loadu_ps(kv_scratch.as_ptr().add(hd));
            let state_values = _mm512_loadu_ps(state_row.as_ptr().add(hd));
            _mm512_storeu_ps(
                kv_scratch.as_mut_ptr().add(hd),
                _mm512_add_ps(accumulated, _mm512_mul_ps(state_values, key_vec)),
            );
            hd += 16;
        }
        for hd in vector_values..head_v_dim {
            kv_scratch[hd] += state_row[hd] * key[kd];
        }
    }

    for kd in 0..head_k_dim {
        let state_row = &mut state[kd * head_v_dim..(kd + 1) * head_v_dim];
        let key_vec = _mm512_set1_ps(key[kd]);
        let mut hd = 0usize;
        while hd < vector_values {
            let state_values = _mm512_loadu_ps(state_row.as_ptr().add(hd));
            let values = _mm512_loadu_ps(value.as_ptr().add(hd));
            let memory = _mm512_loadu_ps(kv_scratch.as_ptr().add(hd));
            let delta = _mm512_mul_ps(_mm512_sub_ps(values, memory), beta_vec);
            _mm512_storeu_ps(
                state_row.as_mut_ptr().add(hd),
                _mm512_add_ps(state_values, _mm512_mul_ps(key_vec, delta)),
            );
            hd += 16;
        }
        for hd in vector_values..head_v_dim {
            let delta = (value[hd] - kv_scratch[hd]) * beta;
            state_row[hd] += key[kd] * delta;
        }
    }

    for kd in 0..head_k_dim {
        let state_row = &state[kd * head_v_dim..(kd + 1) * head_v_dim];
        let query_vec = _mm512_set1_ps(query[kd]);
        let mut hd = 0usize;
        while hd < vector_values {
            let accumulated = _mm512_loadu_ps(output.as_ptr().add(hd));
            let state_values = _mm512_loadu_ps(state_row.as_ptr().add(hd));
            _mm512_storeu_ps(
                output.as_mut_ptr().add(hd),
                _mm512_add_ps(accumulated, _mm512_mul_ps(state_values, query_vec)),
            );
            hd += 16;
        }
        for hd in vector_values..head_v_dim {
            output[hd] += state_row[hd] * query[kd];
        }
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;

    #[test]
    fn avx512_recurrent_step_matches_scalar_bitwise() {
        if !std::is_x86_feature_detected!("avx512f") {
            return;
        }
        let (num_k_heads, num_v_heads, head_k_dim, head_v_dim) = (2, 6, 16, 32);
        let state_len = num_v_heads * head_k_dim * head_v_dim;
        let value_len = num_v_heads * head_v_dim;
        let mut scalar_state = values(state_len, 0.003, -0.4);
        let mut vector_state = scalar_state.clone();
        let query = values(num_k_heads * head_k_dim, 0.007, -0.2);
        let key = values(num_k_heads * head_k_dim, -0.005, 0.3);
        let value = values(value_len, 0.004, -0.1);
        let gates = values(num_v_heads, 0.01, 0.85);
        let betas = values(num_v_heads, 0.02, 0.1);
        let mut scalar_output = vec![0.0; value_len];
        let mut vector_output = vec![0.0; value_len];
        let mut scratch = vec![0.0; value_len];

        scalar_step(
            &mut scalar_state,
            &query,
            &key,
            &value,
            &gates,
            &betas,
            &mut scalar_output,
            num_k_heads,
            num_v_heads,
            head_k_dim,
            head_v_dim,
        );
        linear_recurrent_step_avx512_into(
            &mut vector_state,
            &query,
            &key,
            &value,
            &gates,
            &betas,
            &mut vector_output,
            &mut scratch,
            num_k_heads,
            num_v_heads,
            head_k_dim,
            head_v_dim,
            true,
        )
        .unwrap();

        assert_eq!(scalar_state, vector_state);
        assert_eq!(scalar_output, vector_output);
    }

    fn values(len: usize, scale: f32, offset: f32) -> Vec<f32> {
        (0..len)
            .map(|index| ((index * 17 % 101) as f32 - 50.0) * scale + offset)
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn scalar_step(
        state: &mut [f32],
        query: &[f32],
        key: &[f32],
        value: &[f32],
        gates: &[f32],
        betas: &[f32],
        output: &mut [f32],
        num_k_heads: usize,
        num_v_heads: usize,
        head_k_dim: usize,
        head_v_dim: usize,
    ) {
        for vh in 0..num_v_heads {
            let kh = vh % num_k_heads;
            let q_base = kh * head_k_dim;
            let v_base = vh * head_v_dim;
            let state_base = vh * head_k_dim * head_v_dim;
            for item in &mut state[state_base..state_base + head_k_dim * head_v_dim] {
                *item *= gates[vh];
            }
            let mut memory = vec![0.0f32; head_v_dim];
            for kd in 0..head_k_dim {
                let kval = key[q_base + kd];
                let state_row = state_base + kd * head_v_dim;
                for hd in 0..head_v_dim {
                    memory[hd] += state[state_row + hd] * kval;
                }
            }
            for kd in 0..head_k_dim {
                let kval = key[q_base + kd];
                let state_row = state_base + kd * head_v_dim;
                for hd in 0..head_v_dim {
                    let delta = (value[v_base + hd] - memory[hd]) * betas[vh];
                    state[state_row + hd] += kval * delta;
                }
            }
            for hd in 0..head_v_dim {
                let mut sum = 0.0f32;
                for kd in 0..head_k_dim {
                    sum += state[state_base + kd * head_v_dim + hd] * query[q_base + kd];
                }
                output[v_base + hd] = sum;
            }
        }
    }
}
