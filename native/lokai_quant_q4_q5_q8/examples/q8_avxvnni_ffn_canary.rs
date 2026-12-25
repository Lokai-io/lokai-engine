use lokai_quant_q4_q5_q8::{
    project_batch_q8_activations_avxvnni, project_batch_q8_avx2, quantize_activations_q8,
    Q8_0_BLOCK_BYTES,
};
use std::error::Error;
use std::hint::black_box;
use std::time::Instant;

const HIDDEN: usize = 2560;
const INTERMEDIATE: usize = 9728;
const BLOCK_VALUES: usize = 32;

fn make_matrix(input_dim: usize, output_dim: usize, seed: u64) -> Vec<u8> {
    let mut state = seed;
    let mut payload = vec![0u8; output_dim * (input_dim / BLOCK_VALUES) * Q8_0_BLOCK_BYTES];
    for block in payload.chunks_exact_mut(Q8_0_BLOCK_BYTES) {
        block[..2].copy_from_slice(&0x2000u16.to_le_bytes());
        for value in &mut block[2..] {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            *value = (((state >> 32) % 63) as i16 - 31) as i8 as u8;
        }
    }
    payload
}

fn make_input() -> Vec<f32> {
    (0..HIDDEN)
        .map(|index| {
            let coarse = ((index * 73 + 19) % 257) as f32 - 128.0;
            let fine = ((index * 29 + 7) % 31) as f32 / 31.0;
            coarse / 96.0 + fine / 8.0
        })
        .collect()
}

fn swiglu(gate: &mut [f32], up: &[f32]) {
    for (gate_value, up_value) in gate.iter_mut().zip(up.iter().copied()) {
        let silu = *gate_value / (1.0 + (-*gate_value).exp());
        *gate_value = silu * up_value;
    }
}

fn avx2_ffn(gate: &[u8], up: &[u8], down: &[u8], input: &[f32]) -> Vec<f32> {
    let mut activated = project_batch_q8_avx2(gate, input, 1, HIDDEN, INTERMEDIATE).unwrap();
    let up_values = project_batch_q8_avx2(up, input, 1, HIDDEN, INTERMEDIATE).unwrap();
    swiglu(&mut activated, &up_values);
    project_batch_q8_avx2(down, &activated, 1, INTERMEDIATE, HIDDEN).unwrap()
}

fn avxvnni_ffn(gate: &[u8], up: &[u8], down: &[u8], input: &[f32]) -> Vec<f32> {
    let prepared_input = quantize_activations_q8(input, 1, HIDDEN).unwrap();
    let mut activated =
        project_batch_q8_activations_avxvnni(gate, &prepared_input, INTERMEDIATE).unwrap();
    let up_values =
        project_batch_q8_activations_avxvnni(up, &prepared_input, INTERMEDIATE).unwrap();
    swiglu(&mut activated, &up_values);
    let prepared_activated = quantize_activations_q8(&activated, 1, INTERMEDIATE).unwrap();
    project_batch_q8_activations_avxvnni(down, &prepared_activated, HIDDEN).unwrap()
}

fn elapsed_ms<F>(run: F) -> (f64, Vec<f32>)
where
    F: FnOnce() -> Vec<f32>,
{
    let started = Instant::now();
    let output = black_box(run());
    (started.elapsed().as_secs_f64() * 1000.0, output)
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

fn main() -> Result<(), Box<dyn Error>> {
    if !std::is_x86_feature_detected!("avx2") || !std::is_x86_feature_detected!("avxvnni") {
        return Err("q8_avxvnni_ffn_canary requires AVX2 and AVX-VNNI".into());
    }
    let gate = make_matrix(HIDDEN, INTERMEDIATE, 0x1234_5678_9abc_def0);
    let up = make_matrix(HIDDEN, INTERMEDIATE, 0x0fed_cba9_8765_4321);
    let down = make_matrix(INTERMEDIATE, HIDDEN, 0x55aa_33cc_77ee_11ff);
    let input = make_input();

    let control = avx2_ffn(&gate, &up, &down, &input);
    let candidate = avxvnni_ffn(&gate, &up, &down, &input);
    let maximum_absolute_error = control
        .iter()
        .zip(&candidate)
        .map(|(left, right)| (left - right).abs())
        .fold(0.0f32, f32::max);
    let squared_error = control
        .iter()
        .zip(&candidate)
        .map(|(left, right)| {
            let delta = f64::from(*left) - f64::from(*right);
            delta * delta
        })
        .sum::<f64>();
    let squared_control = control
        .iter()
        .map(|value| f64::from(*value) * f64::from(*value))
        .sum::<f64>();
    let normalized_rms = (squared_error / squared_control.max(f64::MIN_POSITIVE)).sqrt();
    let dot = control
        .iter()
        .zip(&candidate)
        .map(|(left, right)| f64::from(*left) * f64::from(*right))
        .sum::<f64>();
    let candidate_square = candidate
        .iter()
        .map(|value| f64::from(*value) * f64::from(*value))
        .sum::<f64>();
    let cosine = dot / (squared_control * candidate_square).sqrt();

    let mut control_ms = Vec::new();
    let mut candidate_ms = Vec::new();
    for cycle in 0..4 {
        let (first_ms, _) = elapsed_ms(|| avx2_ffn(&gate, &up, &down, &input));
        let (second_ms, _) = elapsed_ms(|| avxvnni_ffn(&gate, &up, &down, &input));
        let (third_ms, _) = elapsed_ms(|| avxvnni_ffn(&gate, &up, &down, &input));
        let (fourth_ms, _) = elapsed_ms(|| avx2_ffn(&gate, &up, &down, &input));
        control_ms.extend([first_ms, fourth_ms]);
        candidate_ms.extend([second_ms, third_ms]);
        eprintln!(
            "cycle={cycle} control_ms={first_ms:.3},{fourth_ms:.3} candidate_ms={second_ms:.3},{third_ms:.3}"
        );
    }
    let control_mean = mean(&control_ms);
    let candidate_mean = mean(&candidate_ms);
    println!(
        "{{\"schema_version\":\"lokai.q8-avxvnni-ffn-canary.v1\",\"hardware\":{{\"avx2\":true,\"avxvnni\":true}},\"shape\":{{\"rows\":1,\"hidden\":{HIDDEN},\"intermediate\":{INTERMEDIATE}}},\"control\":{{\"path\":\"q8_weight_f32_activation_avx2\",\"mean_ms\":{control_mean:.6}}},\"candidate\":{{\"path\":\"q8_weight_q8_activation_avxvnni\",\"mean_ms\":{candidate_mean:.6},\"speedup\":{:.6}}},\"quality\":{{\"maximum_absolute_error\":{maximum_absolute_error:.9},\"normalized_rms\":{normalized_rms:.9},\"cosine\":{cosine:.12}}},\"activation_quantization_in_candidate_wall\":true,\"input_quantization_shared_by_gate_up\":true}}",
        control_mean / candidate_mean
    );
    Ok(())
}
