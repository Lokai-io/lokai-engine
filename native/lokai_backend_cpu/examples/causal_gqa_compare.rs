use lokai_backend_cpu::{causal_gqa_visible_rows, CpuAttentionSchedule, GqaGeometry};
use std::hint::black_box;
use std::time::Instant;

fn main() {
    let mut args = std::env::args().skip(1);
    let threads: usize = args.next().expect("threads").parse().expect("threads integer");
    let repeats: usize = args.next().expect("repeats").parse().expect("repeats integer");
    let rows: Vec<usize> = args.map(|arg| arg.parse().expect("context rows integer")).collect();
    assert!(threads > 0 && repeats > 0 && !rows.is_empty());
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
    let geometry = GqaGeometry { query_heads: 32, key_value_heads: 8, head_dim: 128 };
    let query: Vec<f32> = (0..4096).map(|i| (i % 71) as f32 / 71.0 - 0.5).collect();
    for rows in rows {
        let keys: Vec<f32> = (0..rows * 1024).map(|i| (i % 97) as f32 / 97.0 - 0.5).collect();
        let values: Vec<f32> = (0..keys.len()).map(|i| (i % 59) as f32 / 59.0 - 0.5).collect();
        let serial = causal_gqa_visible_rows(geometry, &query, &keys, &values, rows, rows, CpuAttentionSchedule::Serial).unwrap();
        let parallel = pool.install(|| causal_gqa_visible_rows(geometry, &query, &keys, &values, rows, rows, CpuAttentionSchedule::ParallelHeads)).unwrap();
        assert!(serial.iter().zip(&parallel).all(|(a, b)| a.to_bits() == b.to_bits()));
        let mut times = [0u128; 2];
        // Alternate order to avoid giving one schedule all of the warm runs.
        for round in 0..repeats {
            for index in if round % 2 == 0 { [0, 1] } else { [1, 0] } {
                let schedule = [CpuAttentionSchedule::Serial, CpuAttentionSchedule::ParallelHeads][index];
                let started = Instant::now();
                let result = pool.install(|| causal_gqa_visible_rows(geometry, &query, &keys, &values, rows, rows, schedule)).unwrap();
                black_box(result);
                times[index] += started.elapsed().as_nanos();
            }
        }
        println!("rows={rows} threads={threads} repeats={repeats} exact=true serial_mean_us={:.3} parallel_mean_us={:.3} component_only=true", times[0] as f64 / repeats as f64 / 1000.0, times[1] as f64 / repeats as f64 / 1000.0);
    }
}
