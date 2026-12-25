#[cfg(target_os = "linux")]
use lokai_backend_cuda::cuda_session_stream::{synchronize_cuda_device, CudaSessionWorkspace};
#[cfg(target_os = "linux")]
use lokai_backend_cuda::qwen4exp_sparse_indexed_bf16_gemm_runtime::{
    Qwen4ExpSparseIndexedBf16GemmRowsRequest, Qwen4ExpSparseIndexedBf16GemmSession,
};

#[cfg(target_os = "linux")]
fn upload<T: Copy>(values: &[T]) -> Result<CudaSessionWorkspace, String> {
    let result =
        CudaSessionWorkspace::allocate(std::mem::size_of_val(values), "indexed_wmma_probe")?;
    result.copy_from_host(values)?;
    Ok(result)
}

#[cfg(target_os = "linux")]
fn run() -> Result<(), String> {
    let mut results = Vec::new();
    for (rows, heads, kv_heads, selection, history) in [
        (1usize, 2usize, 2usize, 17usize, 64usize),
        (3, 24, 2, 65, 128),
        (33, 32, 2, 257, 512),
        (33, 48, 2, 257, 512),
        (512, 24, 2, 2051, 32768),
    ] {
        let pattern = |count, salt| {
            (0..count)
                .map(|i| (((i * 17 + salt) % 127) as f32 - 63.0) / 64.0)
                .collect::<Vec<_>>()
        };
        let query = upload(&pattern(rows * heads * 256, 3))?;
        let gate = upload(&pattern(rows * heads * 256, 7))?;
        let key = upload(&pattern(history * kv_heads * 256, 13))?;
        let value = upload(&pattern(history * kv_heads * 256, 19))?;
        let counts = (0..rows)
            .map(|row| {
                if rows > 1 && row + 1 == rows {
                    0
                } else {
                    (selection - row % 7) as u32
                }
            })
            .collect::<Vec<_>>();
        let selected = (0..rows * selection)
            .map(|i| {
                let row = i / selection;
                ((i % selection + row * 3) % history) as u32
            })
            .collect::<Vec<_>>();
        let counts = upload(&counts)?;
        let selected = upload(&selected)?;
        let output = upload(&vec![0.0f32; rows * heads * 256])?;
        let request = Qwen4ExpSparseIndexedBf16GemmRowsRequest {
            query_f32_device_address: query.address(),
            gate_f32_device_address: gate.address(),
            key_cache_f32_device_address: key.address(),
            value_cache_f32_device_address: value.address(),
            host_key_cache_device_address: key.address(),
            host_value_cache_device_address: value.address(),
            host_key_cache_host_address: 0,
            host_value_cache_host_address: 0,
            logical_cache_rows_after: history,
            host_prefix_revision: 0,
            host_prefix_unchanged_rows: 0,
            physical_page_generations_u64_device_address: 0,
            physical_page_rows: 0,
            gpu_hot_start_row: 0,
            selected_ids_u32_device_address: selected.address(),
            selected_count_u32_device_address: counts.address(),
            output_f32_device_address: output.address(),
            rows,
            heads,
            kv_heads,
            head_dim: 256,
            selection_capacity: selection,
            gpu_cache_capacity_rows: history,
            logical_cache_capacity_rows: history,
            host_tail_union_staging: true,
        };
        std::env::set_var("LOKAI_QWEN4EXP_CUDA_QSA_INDEXED_WMMA_ROWS_CANARY", "0");
        std::env::set_var("LOKAI_QWEN4EXP_CUDA_QSA_TILED_UNION_GATHER_CANARY", "1");
        let mut control = Qwen4ExpSparseIndexedBf16GemmSession::bind("compute_86", 0)?;
        let control_receipt = control.execute_rows(request)?;
        synchronize_cuda_device("indexed_wmma_control")?;
        let mut reference = vec![0.0f32; rows * heads * 256];
        output.copy_to_host(&mut reference)?;
        let mut control_us = Vec::new();
        for _ in 0..5 {
            let start = std::time::Instant::now();
            control.execute_rows(request)?;
            synchronize_cuda_device("indexed_wmma_control_timing")?;
            control_us.push(start.elapsed().as_micros() as u64);
        }
        drop(control);
        std::env::set_var("LOKAI_QWEN4EXP_CUDA_QSA_INDEXED_WMMA_ROWS_CANARY", "1");
        let mut candidate = Qwen4ExpSparseIndexedBf16GemmSession::bind("compute_86", 0)?;
        let candidate_receipt = candidate.execute_rows(request)?;
        synchronize_cuda_device("indexed_wmma_candidate")?;
        let mut actual = vec![0.0f32; rows * heads * 256];
        output.copy_to_host(&mut actual)?;
        let mut candidate_us = Vec::new();
        for _ in 0..5 {
            let start = std::time::Instant::now();
            candidate.execute_rows(request)?;
            synchronize_cuda_device("indexed_wmma_candidate_timing")?;
            candidate_us.push(start.elapsed().as_micros() as u64);
        }
        let max_abs = reference
            .iter()
            .zip(&actual)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let non_finite = actual.iter().filter(|value| !value.is_finite()).count();
        if max_abs > 0.005 || non_finite != 0 || !candidate_receipt.indexed_wmma {
            return Err(format!("indexed_wmma_mismatch:rows={rows}:heads={heads}:max={max_abs}:non_finite={non_finite}"));
        }
        control_us.sort_unstable();
        candidate_us.sort_unstable();
        results.push(serde_json::json!({
            "rows": rows, "heads": heads, "kv_heads": kv_heads, "selection_capacity": selection,
            "max_absolute_error": max_abs, "non_finite": non_finite,
            "control_median_us": control_us[2], "candidate_median_us": candidate_us[2],
            "control_workspace_bytes": control_receipt.workspace_bytes,
            "candidate_workspace_bytes": candidate_receipt.workspace_bytes,
            "production_admission": false,
        }));
    }
    println!(
        "{}",
        serde_json::json!({"schema":"lokai.qsa-indexed-wmma-fixture.v1", "results":results})
    );
    Ok(())
}

fn main() {
    #[cfg(target_os = "linux")]
    if let Err(error) = run() {
        eprintln!("{error}");
        std::process::exit(1);
    }
}
