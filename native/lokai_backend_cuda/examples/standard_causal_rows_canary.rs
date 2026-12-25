#[cfg(target_os = "linux")]
fn main() -> Result<(), String> {
    use lokai_backend_cuda::cuda_session_stream::{
        ensure_cuda_runtime_context, CudaSessionStream, CudaSessionWorkspace,
    };
    use lokai_backend_cuda::standard_causal_attention_runtime::{
        StandardCausalAttentionGeometry, StandardCausalAttentionSession,
        StandardCausalGqaRowsRequest,
    };
    use serde_json::json;
    use std::time::Instant;

    let receipt_path = std::env::args().nth(1).ok_or("receipt_path_required")?;
    let mode = std::env::args()
        .nth(2)
        .unwrap_or_else(|| "source_tiled".into());
    let parallel_softmax = match mode.as_str() {
        "source_tiled" | "bf16_gemm" => false,
        "parallel_softmax" | "source_split" => true,
        _ => return Err("unknown_attention_candidate".into()),
    };
    ensure_cuda_runtime_context(0)?;
    let stream = CudaSessionStream::create("standard_causal_rows_canary")?;
    let session =
        StandardCausalAttentionSession::create("compute_86", stream.address(), "row_canary")?;
    let mut gemm = if mode == "bf16_gemm" {
        Some(lokai_backend_cuda::qwen35_tiled_bf16_gemm_attention_runtime::Qwen35TiledBf16GemmAttentionSession::bind(
            "compute_86", stream.address())?)
    } else {
        None
    };
    fn upload<T: Copy>(label: &str, values: &[T]) -> Result<CudaSessionWorkspace, String> {
        let buffer = CudaSessionWorkspace::allocate(std::mem::size_of_val(values), label)?;
        buffer.copy_from_host(values)?;
        Ok(buffer)
    }
    fn signal(count: usize, seed: usize) -> Vec<f32> {
        (0..count)
            .map(|i| (((i * 73 + seed * 137) % 1013) as f32 - 506.0) / 257.0)
            .collect()
    }
    let mut panels = Vec::new();
    let mut all_exact = true;
    for head_dim in [32, 64, 128, 256] {
        for rope_dim in [head_dim / 2, head_dim] {
            for (rows, prefix) in [
                (1, 0),
                (1, 4_096),
                (3, 7),
                (63, 0),
                (65, 7),
                (129, 65),
                (256, 7),
                (1024, 0),
            ] {
                let heads = 8;
                let kv_heads = 2;
                let cache_values = (rows + prefix) * kv_heads * head_dim;
                let q = upload("q", &signal(rows * heads * head_dim, 1))?;
                let k = upload("k", &signal(rows * kv_heads * head_dim, 2))?;
                let v = upload("v", &signal(rows * kv_heads * head_dim, 3))?;
                let norm = upload("norm", &vec![0x3f80u16; head_dim])?;
                let cache_k = upload("cache_k", &signal(cache_values, 4))?;
                let cache_v = upload("cache_v", &signal(cache_values, 5))?;
                let values = rows * heads * head_dim;
                let output = upload("output", &vec![0u16; values])?;
                let request = StandardCausalGqaRowsRequest {
                    projected_q_f32_device_address: q.address(),
                    projected_k_f32_device_address: k.address(),
                    projected_v_f32_device_address: v.address(),
                    q_norm_bf16_device_address: norm.address(),
                    k_norm_bf16_device_address: norm.address(),
                    k_cache_f32_device_address: cache_k.address(),
                    v_cache_f32_device_address: cache_v.address(),
                    output_bf16_device_address: output.address(),
                    cache_rows_before: prefix,
                    cache_capacity_rows: rows + prefix,
                    rows,
                    geometry: StandardCausalAttentionGeometry {
                        heads,
                        kv_heads,
                        head_dim,
                        rope_dim,
                    },
                    rope_theta: 1_000_000.0,
                    epsilon: 0.000001,
                };
                session.enqueue_causal_gqa_rows(request)?;
                stream.synchronize("warm_control")?;
                let mut candidate_attention = || -> Result<(), String> {
                    if let Some(gemm) = gemm.as_mut() {
                        session.enqueue_causal_gqa_rows_append_only(request)?;
                        gemm.execute_standard(request)?;
                    } else if mode == "source_split" && request.rows == 1 {
                        session.enqueue_causal_gqa_rows_source_split(request)?;
                    } else if parallel_softmax {
                        session.enqueue_causal_gqa_rows_parallel_softmax(request)?;
                    } else {
                        session.enqueue_causal_gqa_rows_source_tiled(request)?;
                    }
                    Ok(())
                };
                candidate_attention()?;
                stream.synchronize("warm_candidate")?;
                let started = Instant::now();
                for _ in 0..3 {
                    session.enqueue_causal_gqa_rows(request)?;
                }
                stream.synchronize("control_measurement")?;
                let control_us = started.elapsed().as_secs_f64() * 1_000_000.0 / 3.0;
                let mut control = vec![0u16; values];
                output.copy_to_host(&mut control)?;
                let mut expected_k = vec![0f32; cache_values];
                let mut expected_v = vec![0f32; cache_values];
                cache_k.copy_to_host(&mut expected_k)?;
                cache_v.copy_to_host(&mut expected_v)?;
                let started = Instant::now();
                for _ in 0..3 {
                    candidate_attention()?;
                }
                stream.synchronize("candidate_measurement")?;
                let candidate_us = started.elapsed().as_secs_f64() * 1_000_000.0 / 3.0;
                let mut candidate = vec![0u16; values];
                output.copy_to_host(&mut candidate)?;
                let mut actual_k = vec![0f32; cache_values];
                let mut actual_v = vec![0f32; cache_values];
                cache_k.copy_to_host(&mut actual_k)?;
                cache_v.copy_to_host(&mut actual_v)?;
                let mismatches = control
                    .iter()
                    .zip(&candidate)
                    .filter(|(a, b)| a != b)
                    .count();
                let nonfinite = candidate.iter().filter(|v| **v & 0x7f80 == 0x7f80).count();
                let max_absolute_error =
                    control.iter().zip(&candidate).fold(0f32, |error, (a, b)| {
                        let a = f32::from_bits(u32::from(*a) << 16);
                        let b = f32::from_bits(u32::from(*b) << 16);
                        error.max((a - b).abs())
                    });
                let cache_exact = expected_k
                    .iter()
                    .zip(&actual_k)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
                    && expected_v
                        .iter()
                        .zip(&actual_v)
                        .all(|(a, b)| a.to_bits() == b.to_bits());
                let tolerance = if mode == "bf16_gemm" {
                    0.03125
                } else if parallel_softmax {
                    0.015625
                } else {
                    0.0
                };
                let output_valid = if parallel_softmax || mode == "bf16_gemm" {
                    max_absolute_error <= tolerance
                } else {
                    mismatches == 0
                };
                all_exact &= output_valid && nonfinite == 0 && cache_exact;
                panels.push(json!({
                    "rows": rows, "prefix_rows": prefix, "heads": heads, "kv_heads": kv_heads,
                    "head_dim": head_dim, "rope_dim": rope_dim,
                    "output_elements": values, "bf16_mismatches": mismatches,
                    "nonfinite_count": nonfinite, "cache_bit_exact": cache_exact,
                    "max_absolute_error": max_absolute_error,
                    "control_wall_us": control_us, "candidate_wall_us": candidate_us,
                    "speedup": control_us / candidate_us,
                }));
            }
        }
    }
    let receipt = json!({
        "schema_version": "lokai.standard_causal_rows_source_tiled_canary.v1",
        "ok": all_exact, "panels": panels,
        "math": if mode == "bf16_gemm" {
            "qk_pv_bf16_gemm_f32_accumulation_bf16_probabilities"
        } else if parallel_softmax { "tile_parallel_online_softmax_reordered_reduction" }
            else { "source_order_online_softmax_original_binary_reduction_tree" },
        "gemm_kernel_source_sha256": gemm.as_ref().map(|session| session.identity()
            .source_sha256.iter().map(|byte| format!("{byte:02x}")).collect::<String>()),
        "candidate": mode,
        "output_tolerance": if mode == "bf16_gemm" { 0.03125 } else if parallel_softmax { 0.015625 } else { 0.0 },
        "scope": "synthetic_causal_gqa_geometry_not_multimodal_model_qualification",
        "measurement": "synchronized_three_repeat_wall_including_append",
        "kernel_source_sha256": session.identity().source_sha256.iter().map(|b| format!("{b:02x}")).collect::<String>(),
    });
    std::fs::write(
        receipt_path,
        serde_json::to_vec_pretty(&receipt).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    println!("ok={all_exact} panels={}", panels.len());
    if all_exact {
        Ok(())
    } else {
        Err("source_tiled_exactness_failed".into())
    }
}

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("requires Linux CUDA");
    std::process::exit(2);
}
