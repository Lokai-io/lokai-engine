use lokai_model_qwen36::linear_recurrent_step_avx512_into;
use serde_json::json;
use std::hint::black_box;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = std::env::args().collect::<Vec<_>>();
    let iterations = args
        .get(1)
        .map(|value| value.parse::<usize>())
        .transpose()?
        .unwrap_or(20);
    let out = args.get(2);
    let (num_k_heads, num_v_heads, head_k_dim, head_v_dim) = (16, 48, 128, 128);
    let state_values = num_v_heads * head_k_dim * head_v_dim;
    let key_values = num_k_heads * head_k_dim;
    let value_values = num_v_heads * head_v_dim;
    let initial_state = values(state_values, 0.0007, -0.04);
    let query = values(key_values, 0.0011, -0.03);
    let key = values(key_values, -0.0009, 0.02);
    let value = values(value_values, 0.0013, -0.01);
    let gates = values(num_v_heads, 0.0004, 0.94);
    let betas = values(num_v_heads, 0.0006, 0.45);

    let mut scalar_state = initial_state.clone();
    let mut scalar_output = vec![0.0f32; value_values];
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
    let mut vector_state = initial_state.clone();
    let mut vector_output = vec![0.0f32; value_values];
    let mut scratch = vec![0.0f32; value_values];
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
    )?;
    let exact_state = scalar_state == vector_state;
    let exact_output = scalar_output == vector_output;

    let mut scalar_state = initial_state.clone();
    let scalar_started = Instant::now();
    for _ in 0..iterations {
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
        black_box(&scalar_output);
    }
    let scalar_ms = scalar_started.elapsed().as_secs_f64() * 1000.0;

    let mut vector_state = initial_state;
    let vector_started = Instant::now();
    for _ in 0..iterations {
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
        )?;
        black_box(&vector_output);
    }
    let vector_ms = vector_started.elapsed().as_secs_f64() * 1000.0;
    let final_exact_state = scalar_state == vector_state;
    let final_exact_output = scalar_output == vector_output;
    let receipt = json!({
        "schema_version": "lokai.qwen36.linear_recurrent_avx512_audit.v1",
        "ok": exact_state && exact_output && final_exact_state && final_exact_output,
        "geometry": {
            "num_k_heads": num_k_heads,
            "num_v_heads": num_v_heads,
            "head_k_dim": head_k_dim,
            "head_v_dim": head_v_dim,
            "state_values": state_values,
            "state_bytes": state_values * std::mem::size_of::<f32>(),
        },
        "iterations": iterations,
        "exact": {
            "first_state": exact_state,
            "first_output": exact_output,
            "final_state": final_exact_state,
            "final_output": final_exact_output,
        },
        "timing_ms": {
            "scalar_total": scalar_ms,
            "scalar_mean": scalar_ms / iterations as f64,
            "avx512_total": vector_ms,
            "avx512_mean": vector_ms / iterations as f64,
            "speedup": scalar_ms / vector_ms,
        },
    });
    let encoded = serde_json::to_string_pretty(&receipt)?;
    if let Some(path) = out {
        std::fs::write(path, format!("{encoded}\n"))?;
    }
    println!("{encoded}");
    if !receipt["ok"].as_bool().unwrap_or(false) {
        std::process::exit(1);
    }
    Ok(())
}

fn values(len: usize, scale: f32, offset: f32) -> Vec<f32> {
    (0..len)
        .map(|index| ((index * 29 % 211) as f32 - 105.0) * scale + offset)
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
