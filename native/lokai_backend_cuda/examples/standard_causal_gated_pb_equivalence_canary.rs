#[cfg(target_os = "linux")]
fn main() -> Result<(), String> {
    use lokai_backend_cuda::cuda_session_stream::{
        ensure_cuda_runtime_context, CudaSessionStream, CudaSessionWorkspace,
    };
    use lokai_backend_cuda::standard_causal_attention_runtime::{
        StandardCausalAttentionGeometry, StandardCausalAttentionSession,
        StandardCausalGqaGatedRowsRequest,
    };
    use serde_json::json;

    fn upload<T: Copy>(label: &str, values: &[T]) -> Result<CudaSessionWorkspace, String> {
        let buffer = CudaSessionWorkspace::allocate(std::mem::size_of_val(values), label)?;
        buffer.copy_from_host(values)?;
        Ok(buffer)
    }

    fn signal(count: usize, seed: usize) -> Vec<f32> {
        (0..count)
            .map(|index| {
                let mixed = index.wrapping_mul(73).wrapping_add(seed.wrapping_mul(137)) % 1013;
                (mixed as f32 - 506.0) / 257.0
            })
            .collect()
    }

    fn exact_stats(expected: &[f32], actual: &[f32]) -> (usize, f64, f32, Option<usize>) {
        expected.iter().zip(actual).enumerate().fold(
            (0usize, 0.0f64, 0.0f32, None),
            |(mismatches, error_sum, max_error, first), (index, (expected, actual))| {
                let mismatch = expected.to_bits() != actual.to_bits();
                let error = (*expected - *actual).abs();
                (
                    mismatches + usize::from(mismatch),
                    error_sum + f64::from(error),
                    max_error.max(error),
                    first.or(mismatch.then_some(index)),
                )
            },
        )
    }

    let receipt_path = std::env::args()
        .nth(1)
        .ok_or_else(|| "receipt_path_required".to_string())?;
    ensure_cuda_runtime_context(0)?;
    let stream = CudaSessionStream::create("standard_causal_gated_pb_equivalence")?;
    let session = StandardCausalAttentionSession::create(
        "compute_86",
        stream.address(),
        "standard_causal_gated_pb_equivalence",
    )?;

    let rows = 2usize;
    let heads = 24usize;
    let kv_heads = 2usize;
    let head_dim = 256usize;
    let rope_dim = 64usize;
    let geometry = StandardCausalAttentionGeometry {
        heads,
        kv_heads,
        head_dim,
        rope_dim,
    };
    let query_row_values = heads * head_dim;
    let kv_row_values = kv_heads * head_dim;
    let q = upload("pb_equivalence.q", &signal(rows * query_row_values, 1))?;
    let gate = upload("pb_equivalence.gate", &signal(rows * query_row_values, 2))?;
    let k = upload("pb_equivalence.k", &signal(rows * kv_row_values, 3))?;
    let v = upload("pb_equivalence.v", &signal(rows * kv_row_values, 4))?;
    let q_norm = upload("pb_equivalence.q_norm", &signal(head_dim, 5))?;
    let k_norm = upload("pb_equivalence.k_norm", &signal(head_dim, 6))?;

    let f32_bytes = std::mem::size_of::<f32>() as u64;
    let query_row_bytes = query_row_values as u64 * f32_bytes;
    let kv_row_bytes = kv_row_values as u64 * f32_bytes;
    let mut panels = Vec::new();
    let mut all_exact = true;

    for prefix_rows in [0usize, 2, 31, 63] {
        for device_position in [false, true] {
            let capacity_rows = prefix_rows + rows;
            let cache_values = capacity_rows * kv_row_values;
            let mut initial_k_cache = vec![0.0f32; cache_values];
            let mut initial_v_cache = vec![0.0f32; cache_values];
            initial_k_cache[..prefix_rows * kv_row_values]
                .copy_from_slice(&signal(prefix_rows * kv_row_values, 7));
            initial_v_cache[..prefix_rows * kv_row_values]
                .copy_from_slice(&signal(prefix_rows * kv_row_values, 8));

            let batch_k_cache = upload("pb_equivalence.batch_k_cache", &initial_k_cache)?;
            let batch_v_cache = upload("pb_equivalence.batch_v_cache", &initial_v_cache)?;
            let sequential_k_cache = upload("pb_equivalence.sequential_k_cache", &initial_k_cache)?;
            let sequential_v_cache = upload("pb_equivalence.sequential_v_cache", &initial_v_cache)?;
            let batch_output = upload(
                "pb_equivalence.batch_output",
                &vec![0.0f32; rows * query_row_values],
            )?;
            let sequential_output = upload(
                "pb_equivalence.sequential_output",
                &vec![0.0f32; rows * query_row_values],
            )?;
            let batch_position = device_position
                .then(|| upload("pb_equivalence.batch_position", &[prefix_rows as u64]))
                .transpose()?;
            let sequential_position = device_position
                .then(|| upload("pb_equivalence.sequential_position", &[prefix_rows as u64]))
                .transpose()?;

            let batch_request = StandardCausalGqaGatedRowsRequest {
                projected_q_f32_device_address: q.address(),
                projected_gate_f32_device_address: gate.address(),
                projected_k_f32_device_address: k.address(),
                projected_v_f32_device_address: v.address(),
                q_norm_f32_device_address: q_norm.address(),
                k_norm_f32_device_address: k_norm.address(),
                k_cache_f32_device_address: batch_k_cache.address(),
                v_cache_f32_device_address: batch_v_cache.address(),
                output_f32_device_address: batch_output.address(),
                cache_rows_before: prefix_rows,
                cache_rows_before_device_address: batch_position
                    .as_ref()
                    .map(CudaSessionWorkspace::address),
                cache_capacity_rows: capacity_rows,
                rows,
                geometry,
                rope_theta: 10_000_000.0,
                epsilon: 0.000001,
            };
            session.enqueue_causal_gqa_gated_rows_source_tiled(batch_request)?;
            stream.synchronize("pb_equivalence.batch")?;

            for row in 0..rows {
                if let Some(position) = sequential_position.as_ref() {
                    position.copy_from_host(&[(prefix_rows + row) as u64])?;
                }
                let request = StandardCausalGqaGatedRowsRequest {
                    projected_q_f32_device_address: q.address() + row as u64 * query_row_bytes,
                    projected_gate_f32_device_address: gate.address()
                        + row as u64 * query_row_bytes,
                    projected_k_f32_device_address: k.address() + row as u64 * kv_row_bytes,
                    projected_v_f32_device_address: v.address() + row as u64 * kv_row_bytes,
                    q_norm_f32_device_address: q_norm.address(),
                    k_norm_f32_device_address: k_norm.address(),
                    k_cache_f32_device_address: sequential_k_cache.address(),
                    v_cache_f32_device_address: sequential_v_cache.address(),
                    output_f32_device_address: sequential_output.address()
                        + row as u64 * query_row_bytes,
                    cache_rows_before: prefix_rows + row,
                    cache_rows_before_device_address: sequential_position
                        .as_ref()
                        .map(CudaSessionWorkspace::address),
                    cache_capacity_rows: capacity_rows,
                    rows: 1,
                    geometry,
                    rope_theta: 10_000_000.0,
                    epsilon: 0.000001,
                };
                session.enqueue_causal_gqa_gated_rows_source_tiled(request)?;
                stream.synchronize("pb_equivalence.sequential_row")?;
            }

            let mut batch_values = vec![0.0f32; rows * query_row_values];
            let mut sequential_values = vec![0.0f32; rows * query_row_values];
            let mut batch_k_values = vec![0.0f32; cache_values];
            let mut sequential_k_values = vec![0.0f32; cache_values];
            let mut batch_v_values = vec![0.0f32; cache_values];
            let mut sequential_v_values = vec![0.0f32; cache_values];
            batch_output.copy_to_host(&mut batch_values)?;
            sequential_output.copy_to_host(&mut sequential_values)?;
            batch_k_cache.copy_to_host(&mut batch_k_values)?;
            sequential_k_cache.copy_to_host(&mut sequential_k_values)?;
            batch_v_cache.copy_to_host(&mut batch_v_values)?;
            sequential_v_cache.copy_to_host(&mut sequential_v_values)?;

            let (output_mismatches, output_error_sum, output_max_error, first_output_mismatch) =
                exact_stats(&sequential_values, &batch_values);
            let (k_mismatches, _, k_max_error, first_k_mismatch) =
                exact_stats(&sequential_k_values, &batch_k_values);
            let (v_mismatches, _, v_max_error, first_v_mismatch) =
                exact_stats(&sequential_v_values, &batch_v_values);
            let exact = output_mismatches == 0 && k_mismatches == 0 && v_mismatches == 0;
            all_exact &= exact;
            panels.push(json!({
                "prefix_rows": prefix_rows,
                "rows": rows,
                "device_position": device_position,
                "exact": exact,
                "output_values": batch_values.len(),
                "output_mismatches": output_mismatches,
                "output_mean_absolute_error": output_error_sum / batch_values.len() as f64,
                "output_max_absolute_error": output_max_error,
                "first_output_mismatch": first_output_mismatch,
                "k_cache_mismatches": k_mismatches,
                "k_cache_max_absolute_error": k_max_error,
                "first_k_cache_mismatch": first_k_mismatch,
                "v_cache_mismatches": v_mismatches,
                "v_cache_max_absolute_error": v_max_error,
                "first_v_cache_mismatch": first_v_mismatch,
            }));
        }
    }

    let receipt = json!({
        "schema_version": "lokai.standard_causal_gated_pb_equivalence_canary.v1",
        "ok": all_exact,
        "comparison": "one_pb2_launch_vs_two_sequential_pb1_launches",
        "geometry": {
            "heads": heads,
            "kv_heads": kv_heads,
            "head_dim": head_dim,
            "rope_dim": rope_dim,
            "rope_theta": 10_000_000.0,
        },
        "panels": panels,
        "kernel_source_sha256": session
            .identity()
            .source_sha256
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>(),
        "scope": "backend_attention_equivalence_not_model_qualification",
    });
    std::fs::write(
        receipt_path,
        serde_json::to_vec_pretty(&receipt).map_err(|error| error.to_string())?,
    )
    .map_err(|error| error.to_string())?;
    println!(
        "ok={all_exact} panels={}",
        receipt["panels"].as_array().map_or(0, Vec::len)
    );
    if all_exact {
        Ok(())
    } else {
        Err("standard_causal_gated_pb_equivalence_failed".into())
    }
}

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("requires Linux CUDA");
    std::process::exit(2);
}
