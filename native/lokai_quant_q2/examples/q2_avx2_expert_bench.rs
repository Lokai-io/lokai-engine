use lokai_quant_q2::{project_q2_0_pb1_avx2, project_q2_0_swiglu_pb1_avx2};
use std::hint::black_box;
use std::time::Instant;

const HIDDEN: usize = 2560;
const INTERMEDIATE: usize = 640;
const BLOCK_VALUES: usize = 64;
const BLOCK_BYTES: usize = 18;

fn packed_matrix(input_dim: usize, output_dim: usize, mut state: u64) -> Vec<u8> {
    let blocks = input_dim / BLOCK_VALUES;
    let mut payload = vec![0u8; output_dim * blocks * BLOCK_BYTES];
    for block in payload.chunks_exact_mut(BLOCK_BYTES) {
        block[..2].copy_from_slice(&0x2400u16.to_le_bytes());
        for byte in &mut block[2..] {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            *byte = state as u8;
        }
    }
    payload
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let repeats = std::env::args()
        .nth(1)
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(20)
        .max(1);
    let gate = packed_matrix(HIDDEN, INTERMEDIATE, 0x1234_5678_9abc_def0);
    let up = packed_matrix(HIDDEN, INTERMEDIATE, 0x0fed_cba9_8765_4321);
    let down = packed_matrix(INTERMEDIATE, HIDDEN, 0x55aa_aa55_33cc_cc33);
    let input = (0..HIDDEN)
        .map(|index| (index as f32 * 0.00390625).sin())
        .collect::<Vec<_>>();

    let warm = project_q2_0_swiglu_pb1_avx2(&gate, &up, &input, HIDDEN, INTERMEDIATE)?;
    let _ = project_q2_0_pb1_avx2(&down, &warm, INTERMEDIATE, HIDDEN)?;

    let mut elapsed_ms = Vec::with_capacity(repeats);
    let mut checksum = 0.0f64;
    for _ in 0..repeats {
        let started = Instant::now();
        let activated = project_q2_0_swiglu_pb1_avx2(
            black_box(&gate),
            black_box(&up),
            black_box(&input),
            HIDDEN,
            INTERMEDIATE,
        )?;
        let output = project_q2_0_pb1_avx2(
            black_box(&down),
            black_box(&activated),
            INTERMEDIATE,
            HIDDEN,
        )?;
        elapsed_ms.push(started.elapsed().as_secs_f64() * 1000.0);
        checksum += output
            .iter()
            .take(32)
            .map(|value| f64::from(*value))
            .sum::<f64>();
    }
    elapsed_ms.sort_by(f64::total_cmp);
    let mean = elapsed_ms.iter().sum::<f64>() / elapsed_ms.len() as f64;
    let median = elapsed_ms[elapsed_ms.len() / 2];
    println!(
        "threads={} repeats={} mean_ms={mean:.4} median_ms={median:.4} experts_per_second={:.2} checksum={checksum:.6}",
        std::env::var("RAYON_NUM_THREADS").unwrap_or_else(|_| "auto".into()),
        repeats,
        1000.0 / median,
    );
    Ok(())
}
