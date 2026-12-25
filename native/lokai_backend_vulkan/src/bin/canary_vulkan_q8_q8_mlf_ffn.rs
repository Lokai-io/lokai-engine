use lokai_backend_vulkan::q8_q8_ffn_compute::{
    q8_projection_payload_bytes, q8_q8_ffn_required_bytes, Q8Q8FfnExecutionReceipt, Q8Q8FfnRowTile,
    Q8Q8FfnSession,
    Q8Q8FfnProjectionVariant,
};
#[cfg(feature = "q8-vnni-canary")]
use lokai_quant_q4_q5_q8::project_batch_q8_activations_avxvnni;
use lokai_quant_q4_q5_q8::{
    project_batch_q8_activations_reference, project_batch_q8_avx2, quantize_activations_q8,
};
use lokai_runtime_core::parse_mlf_header_bytes;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Debug)]
struct Args {
    gate_path: PathBuf,
    up_path: PathBuf,
    down_path: PathBuf,
    rows: usize,
    repeat: usize,
    topk: usize,
    row_tile: Q8Q8FfnRowTile,
    hybrid: bool,
    cooperative: bool,
    native_half: bool,
    out: Option<PathBuf>,
}

#[derive(Debug)]
struct LoadedTensor {
    path: PathBuf,
    tensor_name: String,
    source_sha256: String,
    payload_sha256: String,
    payload: Vec<u8>,
    input_dim: usize,
    output_dim: usize,
}

fn parse_args() -> Result<Args, String> {
    let mut raw = env::args().skip(1);
    let gate_path = raw
        .next()
        .map(PathBuf::from)
        .ok_or_else(|| "gate MLF path required".to_string())?;
    let up_path = raw
        .next()
        .map(PathBuf::from)
        .ok_or_else(|| "up MLF path required".to_string())?;
    let down_path = raw
        .next()
        .map(PathBuf::from)
        .ok_or_else(|| "down MLF path required".to_string())?;
    let mut rows = 1usize;
    let mut repeat = 4usize;
    let mut topk = 16usize;
    let mut row_tile = Q8Q8FfnRowTile::Rows1;
    let mut hybrid = false;
    let mut cooperative = false;
    let mut native_half = false;
    let mut out = None;
    while let Some(flag) = raw.next() {
        match flag.as_str() {
            "--rows" => {
                rows = raw
                    .next()
                    .ok_or_else(|| "--rows value missing".to_string())?
                    .parse()
                    .map_err(|_| "invalid --rows".to_string())?;
            }
            "--repeat" => {
                repeat = raw
                    .next()
                    .ok_or_else(|| "--repeat value missing".to_string())?
                    .parse()
                    .map_err(|_| "invalid --repeat".to_string())?;
            }
            "--topk" => {
                topk = raw
                    .next()
                    .ok_or_else(|| "--topk value missing".to_string())?
                    .parse()
                    .map_err(|_| "invalid --topk".to_string())?;
            }
            "--row-tile" => {
                row_tile = match raw
                    .next()
                    .ok_or_else(|| "--row-tile value missing".to_string())?
                    .as_str()
                {
                    "1" => Q8Q8FfnRowTile::Rows1,
                    "4" => Q8Q8FfnRowTile::Rows4,
                    "8" => Q8Q8FfnRowTile::Rows8,
                    "16" => Q8Q8FfnRowTile::Rows16,
                    _ => return Err("--row-tile must be 1, 4, 8, or 16".into()),
                };
            }
            "--hybrid" => hybrid = true,
            "--cooperative" => cooperative = true,
            "--native-half" => native_half = true,
            "--out" => {
                out = Some(PathBuf::from(
                    raw.next()
                        .ok_or_else(|| "--out value missing".to_string())?,
                ));
            }
            _ => return Err(format!("unknown argument: {flag}")),
        }
    }
    if rows == 0 || rows > 256 || repeat < 2 || repeat > 64 || topk == 0 || topk > 256 {
        return Err("rows/repeat/topk outside bounded contract".into());
    }
    Ok(Args {
        gate_path,
        up_path,
        down_path,
        rows,
        repeat,
        topk,
        row_tile,
        hybrid,
        cooperative,
        native_half,
        out,
    })
}

fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn load_tensor(path: &Path) -> Result<LoadedTensor, Box<dyn std::error::Error>> {
    let file_bytes = fs::read(path)?;
    let source_sha256 = sha256_hex(&file_bytes);
    let (header, payload_offset) = parse_mlf_header_bytes(&file_bytes)?;
    if header.shape.len() != 2 {
        return Err(format!("{} is not rank two", header.tensor_name).into());
    }
    // MLF preserves the source matrix shape as [output, input], while the
    // packed projection contract names dimensions in execution order.
    let output_dim = usize::try_from(header.shape[0])?;
    let input_dim = usize::try_from(header.shape[1])?;
    let payload_offset = usize::try_from(payload_offset)?;
    let payload_end = payload_offset
        .checked_add(usize::try_from(header.payload_bytes)?)
        .ok_or("payload range overflow")?;
    let payload = file_bytes
        .get(payload_offset..payload_end)
        .ok_or("MLF payload out of bounds")?
        .to_vec();
    let expected = q8_projection_payload_bytes(input_dim, output_dim)?;
    if payload.len() != expected {
        return Err(format!(
            "{} Q8 payload mismatch: {} != {expected}",
            header.tensor_name,
            payload.len()
        )
        .into());
    }
    Ok(LoadedTensor {
        path: path.to_path_buf(),
        tensor_name: header.tensor_name,
        source_sha256,
        payload_sha256: sha256_hex(&payload),
        payload,
        input_dim,
        output_dim,
    })
}

fn silu_multiply(gate: &mut [f32], up: &[f32]) {
    gate.iter_mut().zip(up).for_each(|(gate_value, up_value)| {
        *gate_value = (*gate_value / (1.0 + (-*gate_value).exp())) * *up_value;
    });
}

#[cfg(feature = "q8-vnni-canary")]
fn cpu_q8_ffn_vnni(
    gate: &[u8],
    up: &[u8],
    down: &[u8],
    input: &[f32],
    rows: usize,
    hidden_dim: usize,
    ffn_dim: usize,
) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
    let prepared = quantize_activations_q8(input, rows, hidden_dim)?;
    let mut gate_output = project_batch_q8_activations_avxvnni(gate, &prepared, ffn_dim)?;
    let up_output = project_batch_q8_activations_avxvnni(up, &prepared, ffn_dim)?;
    silu_multiply(&mut gate_output, &up_output);
    let activated = quantize_activations_q8(&gate_output, rows, ffn_dim)?;
    Ok(project_batch_q8_activations_avxvnni(
        down, &activated, hidden_dim,
    )?)
}

#[cfg(not(feature = "q8-vnni-canary"))]
fn cpu_q8_ffn_vnni(
    _gate: &[u8],
    _up: &[u8],
    _down: &[u8],
    _input: &[f32],
    _rows: usize,
    _hidden_dim: usize,
    _ffn_dim: usize,
) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
    Err("canary requires --features q8-vnni-canary".into())
}

fn cpu_q8_ffn_reference(
    gate: &[u8],
    up: &[u8],
    down: &[u8],
    input: &[f32],
    rows: usize,
    hidden_dim: usize,
    ffn_dim: usize,
) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
    let prepared = quantize_activations_q8(input, rows, hidden_dim)?;
    let mut gate_output = project_batch_q8_activations_reference(gate, &prepared, ffn_dim)?;
    let up_output = project_batch_q8_activations_reference(up, &prepared, ffn_dim)?;
    silu_multiply(&mut gate_output, &up_output);
    let activated = quantize_activations_q8(&gate_output, rows, ffn_dim)?;
    Ok(project_batch_q8_activations_reference(
        down, &activated, hidden_dim,
    )?)
}

fn cpu_f32_ffn_avx2(
    gate: &[u8],
    up: &[u8],
    down: &[u8],
    input: &[f32],
    rows: usize,
    hidden_dim: usize,
    ffn_dim: usize,
) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
    let mut gate_output = project_batch_q8_avx2(gate, input, rows, hidden_dim, ffn_dim)?;
    let up_output = project_batch_q8_avx2(up, input, rows, hidden_dim, ffn_dim)?;
    silu_multiply(&mut gate_output, &up_output);
    Ok(project_batch_q8_avx2(
        down,
        &gate_output,
        rows,
        ffn_dim,
        hidden_dim,
    )?)
}

fn ordered_topk(values: &[f32], width: usize) -> Vec<usize> {
    let mut indices = (0..values.len()).collect::<Vec<_>>();
    indices.sort_unstable_by(|left, right| {
        values[*right]
            .total_cmp(&values[*left])
            .then_with(|| left.cmp(right))
    });
    indices.truncate(width.min(indices.len()));
    indices
}

fn normalized_rms(reference: &[f32], candidate: &[f32]) -> (f64, f32) {
    let mut squared_error = 0.0f64;
    let mut squared_reference = 0.0f64;
    let mut maximum = 0.0f32;
    for (expected, actual) in reference.iter().zip(candidate) {
        let delta = *actual - *expected;
        maximum = maximum.max(delta.abs());
        squared_error += f64::from(delta) * f64::from(delta);
        squared_reference += f64::from(*expected) * f64::from(*expected);
    }
    let rms = if squared_reference > 0.0 {
        (squared_error / squared_reference).sqrt()
    } else {
        squared_error.sqrt()
    };
    (rms, maximum)
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

fn timing_json(timing: &Q8Q8FfnExecutionReceipt) -> Value {
    json!({
        "source_upload_performed": timing.source_upload_performed,
        "source_upload_ms": timing.source_upload_ms,
        "host_quantize_ms": timing.host_quantize_ms,
        "input_write_ms": timing.input_write_ms,
        "queue_submit_ms": timing.queue_submit_ms,
        "completion_wait_ms": timing.completion_wait_ms,
        "output_read_ms": timing.output_read_ms,
        "total_execution_ms": timing.total_execution_ms,
    })
}

fn tensor_json(tensor: &LoadedTensor) -> Value {
    json!({
        "path_basename": tensor.path.file_name().and_then(|value| value.to_str()),
        "tensor_name": tensor.tensor_name,
        "source_sha256": tensor.source_sha256,
        "payload_sha256": tensor.payload_sha256,
        "payload_bytes": tensor.payload.len(),
        "input_dim": tensor.input_dim,
        "output_dim": tensor.output_dim,
    })
}

fn run() -> Result<(Value, bool), Box<dyn std::error::Error>> {
    let args = parse_args()?;
    if !cfg!(feature = "q8-vnni-canary") {
        return Err("canary requires --features q8-vnni-canary".into());
    }
    #[cfg(target_arch = "x86_64")]
    if !std::is_x86_feature_detected!("avxvnni") {
        return Err("AVX-VNNI CPU control is unavailable".into());
    }

    let gate = load_tensor(&args.gate_path)?;
    let up = load_tensor(&args.up_path)?;
    let down = load_tensor(&args.down_path)?;
    if gate.input_dim != up.input_dim || gate.output_dim != up.output_dim {
        return Err("gate/up shapes differ".into());
    }
    let hidden_dim = gate.input_dim;
    let ffn_dim = gate.output_dim;
    if down.input_dim != ffn_dim || down.output_dim != hidden_dim {
        return Err("down projection is not the inverse FFN shape".into());
    }

    let input = (0..args.rows * hidden_dim)
        .map(|index| {
            let row = index / hidden_dim;
            let column = index % hidden_dim;
            (((column * 17 + row * 29 + 3) % 257) as f32 / 83.0 - 1.5) * (1.0 + row as f32 / 64.0)
        })
        .collect::<Vec<_>>();

    let required = q8_q8_ffn_required_bytes(hidden_dim, ffn_dim, args.rows)?;
    if args.cooperative && args.native_half { return Err("choose one projection variant".into()); }
    let variant = if args.native_half { Q8Q8FfnProjectionVariant::NativeHalfDecode }
        else if args.cooperative { Q8Q8FfnProjectionVariant::CooperativeOutputRows }
        else { Q8Q8FfnProjectionVariant::PackedOutputRows };
    let admitted = required.saturating_add(64 * 1024 * 1024);
    let mut session = Q8Q8FfnSession::new_with_projection_variant(
        hidden_dim, ffn_dim, args.rows, admitted, args.row_tile, variant)?;
    let inventory = session.inventory().clone();
    let create = session.create_receipt().clone();

    let cpu_warm = cpu_q8_ffn_vnni(
        &gate.payload,
        &up.payload,
        &down.payload,
        &input,
        args.rows,
        hidden_dim,
        ffn_dim,
    )?;
    let (candidate_warm, upload_timing) =
        session.execute(&gate.payload, &up.payload, &down.payload, &input)?;
    let _avx2_warm = cpu_f32_ffn_avx2(
        &gate.payload,
        &up.payload,
        &down.payload,
        &input,
        args.rows,
        hidden_dim,
        ffn_dim,
    )?;

    let mut cpu_q8_ms = Vec::with_capacity(args.repeat);
    let mut cpu_avx2_ms = Vec::with_capacity(args.repeat);
    let mut vulkan_timings = Vec::with_capacity(args.repeat);
    let mut cpu_output = cpu_warm;
    let mut candidate_output = candidate_warm;
    for iteration in 0..args.repeat {
        let mut run_cpu = || -> Result<(), Box<dyn std::error::Error>> {
            let started = Instant::now();
            cpu_output = cpu_q8_ffn_vnni(
                &gate.payload,
                &up.payload,
                &down.payload,
                &input,
                args.rows,
                hidden_dim,
                ffn_dim,
            )?;
            cpu_q8_ms.push(started.elapsed().as_secs_f64() * 1000.0);
            Ok(())
        };
        let mut run_vulkan = || -> Result<(), Box<dyn std::error::Error>> {
            let (output, timing) = session.execute_reusing_loaded_sources(&input)?;
            candidate_output = output;
            vulkan_timings.push(timing);
            Ok(())
        };
        if iteration % 2 == 0 {
            run_cpu()?;
            run_vulkan()?;
        } else {
            run_vulkan()?;
            run_cpu()?;
        }

        let started = Instant::now();
        let _ = cpu_f32_ffn_avx2(
            &gate.payload,
            &up.payload,
            &down.payload,
            &input,
            args.rows,
            hidden_dim,
            ffn_dim,
        )?;
        cpu_avx2_ms.push(started.elapsed().as_secs_f64() * 1000.0);
    }
    session.finish()?;

    // One PB1 scalar contract check isolates shader correctness from VNNI.
    let scalar_reference = if args.rows == 1 {
        Some(cpu_q8_ffn_reference(
            &gate.payload,
            &up.payload,
            &down.payload,
            &input,
            args.rows,
            hidden_dim,
            ffn_dim,
        )?)
    } else {
        None
    };
    let finite = candidate_output.iter().all(|value| value.is_finite());
    let (candidate_vs_cpu_rms, candidate_vs_cpu_max) =
        normalized_rms(&cpu_output, &candidate_output);
    let scalar_metrics = scalar_reference.as_ref().map(|reference| {
        let (rms, maximum) = normalized_rms(reference, &candidate_output);
        json!({"normalized_rms": rms, "maximum_absolute_error": maximum})
    });
    let mut all_topk_exact = true;
    let mut row_checks = Vec::with_capacity(args.rows);
    for row in 0..args.rows {
        let start = row * hidden_dim;
        let end = start + hidden_dim;
        let expected = ordered_topk(&cpu_output[start..end], args.topk);
        let actual = ordered_topk(&candidate_output[start..end], args.topk);
        let exact = expected == actual;
        all_topk_exact &= exact;
        row_checks.push(json!({
            "row": row,
            "ordered_topk_exact": exact,
            "cpu_ids": expected,
            "vulkan_ids": actual,
        }));
    }
    let rms_threshold = 1.0e-4f64;
    let base_passed = finite && all_topk_exact && candidate_vs_cpu_rms <= rms_threshold;
    let cpu_q8_mean_ms = mean(&cpu_q8_ms);
    let cpu_avx2_mean_ms = mean(&cpu_avx2_ms);
    let vulkan_ms = vulkan_timings
        .iter()
        .map(|timing| timing.total_execution_ms)
        .collect::<Vec<_>>();
    let vulkan_mean_ms = mean(&vulkan_ms);
    let hybrid = if args.hybrid {
        if args.rows < 2 {
            return Err("hybrid split requires at least two rows".into());
        }
        let gpu_rows = args.rows / 2;
        let cpu_rows = args.rows - gpu_rows;
        let hybrid_tile = if gpu_rows >= 16 {
            Q8Q8FfnRowTile::Rows16
        } else if gpu_rows >= 8 {
            Q8Q8FfnRowTile::Rows8
        } else if gpu_rows >= 4 {
            Q8Q8FfnRowTile::Rows4
        } else {
            Q8Q8FfnRowTile::Rows1
        };
        let hybrid_required = q8_q8_ffn_required_bytes(hidden_dim, ffn_dim, gpu_rows)?;
        let mut hybrid_session = Q8Q8FfnSession::new_with_projection_variant(
            hidden_dim,
            ffn_dim,
            gpu_rows,
            hybrid_required.saturating_add(64 * 1024 * 1024),
            hybrid_tile,
            variant,
        )?;
        let gpu_input_end = gpu_rows * hidden_dim;
        let gpu_input = &input[..gpu_input_end];
        let cpu_input = &input[gpu_input_end..];
        let (_, hybrid_upload) =
            hybrid_session.execute(&gate.payload, &up.payload, &down.payload, gpu_input)?;
        let mut hybrid_wall_ms = Vec::with_capacity(args.repeat);
        let mut hybrid_cpu_ms = Vec::with_capacity(args.repeat);
        let mut hybrid_gpu_timings = Vec::with_capacity(args.repeat);
        let mut hybrid_output = Vec::new();
        for _ in 0..args.repeat {
            let wall_started = Instant::now();
            let (gpu_output, cpu_result, gpu_timing) = std::thread::scope(|scope| {
                let cpu_handle = scope.spawn(|| {
                    let started = Instant::now();
                    cpu_q8_ffn_vnni(
                        &gate.payload,
                        &up.payload,
                        &down.payload,
                        cpu_input,
                        cpu_rows,
                        hidden_dim,
                        ffn_dim,
                    )
                    .map(|output| (output, started.elapsed().as_secs_f64() * 1000.0))
                    .map_err(|error| error.to_string())
                });
                let gpu_result = hybrid_session.execute_reusing_loaded_sources(gpu_input);
                let cpu_result = cpu_handle
                    .join()
                    .map_err(|_| "hybrid CPU worker panicked".to_string())?;
                let (gpu_output, gpu_timing) = gpu_result.map_err(|error| error.to_string())?;
                Ok::<_, String>((gpu_output, cpu_result?, gpu_timing))
            })
            .map_err(|error| format!("hybrid execution failed: {error}"))?;
            let (cpu_output_rows, cpu_ms) = cpu_result;
            hybrid_output = gpu_output;
            hybrid_output.extend_from_slice(&cpu_output_rows);
            hybrid_wall_ms.push(wall_started.elapsed().as_secs_f64() * 1000.0);
            hybrid_cpu_ms.push(cpu_ms);
            hybrid_gpu_timings.push(gpu_timing);
        }
        hybrid_session.finish()?;

        let hybrid_finite = hybrid_output.iter().all(|value| value.is_finite());
        let (hybrid_rms, hybrid_maximum) = normalized_rms(&cpu_output, &hybrid_output);
        let mut hybrid_topk_exact = true;
        for row in 0..args.rows {
            let start = row * hidden_dim;
            let end = start + hidden_dim;
            hybrid_topk_exact &= ordered_topk(&cpu_output[start..end], args.topk)
                == ordered_topk(&hybrid_output[start..end], args.topk);
        }
        let hybrid_mean_ms = mean(&hybrid_wall_ms);
        Some(json!({
            "status": if hybrid_finite && hybrid_topk_exact && hybrid_rms <= rms_threshold {
                "passed"
            } else {
                "failed"
            },
            "gpu_rows": gpu_rows,
            "cpu_rows": cpu_rows,
            "gpu_projection_row_tile": hybrid_tile.size(),
            "source_upload_warmup": timing_json(&hybrid_upload),
            "wall_ms": hybrid_wall_ms,
            "wall_mean_ms": hybrid_mean_ms,
            "cpu_worker_ms": hybrid_cpu_ms,
            "gpu_worker": hybrid_gpu_timings.iter().map(timing_json).collect::<Vec<_>>(),
            "hybrid_vs_cpu_avxvnni_ratio": hybrid_mean_ms / cpu_q8_mean_ms,
            "hybrid_vs_vulkan_ratio": hybrid_mean_ms / vulkan_mean_ms,
            "finite_output": hybrid_finite,
            "all_ordered_topk_exact": hybrid_topk_exact,
            "candidate_vs_avxvnni_normalized_rms": hybrid_rms,
            "candidate_vs_avxvnni_maximum_absolute_error": hybrid_maximum,
        }))
    } else {
        None
    };
    let hybrid_passed = hybrid
        .as_ref()
        .and_then(|value| value.get("status"))
        .and_then(Value::as_str)
        .map_or(true, |status| status == "passed");
    let passed = base_passed && hybrid_passed;
    let receipt = json!({
        "schema": "lokai.vulkan.q8_q8.mlf_ffn_canary.v1",
        "status": if passed { "passed" } else { "failed" },
        "backend": "vulkan",
        "execution_scope": "real_mlf_persistent_dense_q8_swiglu_ffn_island",
        "numeric_contract": "q8_0_weights_q8_block32_activations_f32_block_accumulation",
        "candidate_policy": "private_explicit_canary_only",
        "production_admission": false,
        "model_execution_claimed": false,
        "hidden_fallback_count": 0,
        "sources": [tensor_json(&gate), tensor_json(&up), tensor_json(&down)],
        "shape": {
            "rows": args.rows,
            "hidden_dim": hidden_dim,
            "ffn_dim": ffn_dim,
            "projection_row_tile": args.row_tile.size(),
        },
        "checks": {
            "finite_output": finite,
            "ordered_topk_width_per_row": args.topk,
            "all_ordered_topk_exact": all_topk_exact,
            "candidate_vs_avxvnni_normalized_rms": candidate_vs_cpu_rms,
            "candidate_vs_avxvnni_maximum_absolute_error": candidate_vs_cpu_max,
            "normalized_rms_threshold": rms_threshold,
            "scalar_reference": scalar_metrics,
            "rows": row_checks,
        },
        "timing": {
            "cpu_projection_pool": {
                "library": "rayon",
                "threads": rayon::current_num_threads(),
                "requested_thread_env": std::env::var("RAYON_NUM_THREADS").ok(),
                "activation_quantization": "serial",
                "silu": "serial",
            },
            "measurement_order": "alternating_avxvnni_vulkan_then_vulkan_avxvnni; avx2_after_pair",
            "iterations": args.repeat,
            "source_upload_warmup": timing_json(&upload_timing),
            "cpu_avxvnni_q8_activation_ms": cpu_q8_ms,
            "cpu_avxvnni_q8_activation_mean_ms": cpu_q8_mean_ms,
            "cpu_avx2_f32_activation_ms": cpu_avx2_ms,
            "cpu_avx2_f32_activation_mean_ms": cpu_avx2_mean_ms,
            "vulkan_warm_executions": vulkan_timings.iter().map(timing_json).collect::<Vec<_>>(),
            "vulkan_warm_mean_ms": vulkan_mean_ms,
            "vulkan_vs_avxvnni_ratio": vulkan_mean_ms / cpu_q8_mean_ms,
            "vulkan_vs_avx2_ratio": vulkan_mean_ms / cpu_avx2_mean_ms,
            "hybrid_cpu_vulkan_split": hybrid,
            "create": {
                "projection_row_tile": create.projection_row_tile,
                "cooperative_output_rows": create.cooperative_output_rows,
                "native_half_decode": create.native_half_decode,
                "resource_create_ms": create.resource_create_ms,
                "pipeline_create_ms": create.pipeline_create_ms,
                "program_record_ms": create.program_record_ms,
                "required_logical_bytes": create.required_logical_bytes,
                "peak_owned_vulkan_bytes": create.peak_owned_vulkan_bytes,
                "admitted_owned_memory_bytes": admitted,
            },
        },
        "inventory": inventory,
    });
    if let Some(path) = args.out {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(path, serde_json::to_string_pretty(&receipt)? + "\n")?;
    }
    Ok((receipt, passed))
}

fn main() {
    match run() {
        Ok((receipt, passed)) => {
            println!("{}", serde_json::to_string_pretty(&receipt).unwrap());
            if !passed {
                std::process::exit(2);
            }
        }
        Err(error) => {
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "schema": "lokai.vulkan.q8_q8.mlf_ffn_canary.v1",
                    "status": "error",
                    "error": error.to_string(),
                }))
                .unwrap()
            );
            std::process::exit(1);
        }
    }
}
