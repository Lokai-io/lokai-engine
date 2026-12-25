use lokai_backend_vulkan::q1_compute::q1_projection_payload_bytes;
use lokai_backend_vulkan::q1_q8_compute::{
    dequantize_q8_1, q1_q8_required_bytes, quantize_q8_1, Q1Q8ProjectionSession,
    Q1Q8ProjectionVariant,
};
use lokai_quant_q1::project_host_q1_0;
use lokai_runtime_core::parse_mlf_header_bytes;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Debug)]
struct Args {
    mlf_paths: Vec<PathBuf>,
    repeat: usize,
    topk: usize,
    out: Option<PathBuf>,
    cooperative_row: bool,
    packed_word_loads: bool,
}

#[derive(Debug)]
struct LoadedTensor {
    tensor_name: String,
    source_sha256: String,
    payload_sha256: String,
    payload: Vec<u8>,
    input_dim: usize,
    output_dim: usize,
}

fn parse_args() -> Result<Args, String> {
    let mut raw = env::args().skip(1).peekable();
    let mut mlf_paths = Vec::new();
    while raw.peek().is_some_and(|value| !value.starts_with("--")) {
        mlf_paths.push(PathBuf::from(raw.next().expect("peeked value")));
    }
    let mut repeat = 4usize;
    let mut topk = 16usize;
    let mut out = None;
    let mut cooperative_row = false;
    let mut packed_word_loads = false;
    while let Some(flag) = raw.next() {
        match flag.as_str() {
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
            "--out" => {
                out = Some(PathBuf::from(
                    raw.next()
                        .ok_or_else(|| "--out value missing".to_string())?,
                ));
            }
            "--cooperative-row" => cooperative_row = true,
            "--packed-word-loads" => packed_word_loads = true,
            _ => return Err(format!("unknown argument: {flag}")),
        }
    }
    if !(2..=4).contains(&mlf_paths.len()) {
        return Err("two to four MLF tensor paths are required".to_string());
    }
    if repeat == 0 || repeat > 128 || topk == 0 || topk > 256 {
        return Err("repeat/topk outside bounded contract".to_string());
    }
    if cooperative_row && packed_word_loads {
        return Err("cooperative and packed-word variants are mutually exclusive".to_string());
    }
    Ok(Args {
        mlf_paths,
        repeat,
        topk,
        out,
        cooperative_row,
        packed_word_loads,
    })
}

fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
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

fn normalized_rms(reference: &[f32], actual: &[f32]) -> (f64, f32) {
    let mut squared_error = 0.0f64;
    let mut squared_reference = 0.0f64;
    let mut maximum = 0.0f32;
    for (expected, observed) in reference.iter().zip(actual.iter()) {
        let delta = *observed - *expected;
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

fn load_tensor(path: &Path) -> Result<LoadedTensor, Box<dyn std::error::Error>> {
    let file_bytes = fs::read(path)?;
    let source_sha256 = sha256_hex(&file_bytes);
    let (header, payload_offset) = parse_mlf_header_bytes(&file_bytes)?;
    if header.shape.len() != 2 {
        return Err(format!("{} is not rank two", header.tensor_name).into());
    }
    let input_dim = usize::try_from(header.shape[0])?;
    let output_dim = usize::try_from(header.shape[1])?;
    let payload_offset = usize::try_from(payload_offset)?;
    let payload_end = payload_offset
        .checked_add(usize::try_from(header.payload_bytes)?)
        .ok_or("payload range overflow")?;
    let payload = file_bytes
        .get(payload_offset..payload_end)
        .ok_or("MLF payload out of bounds")?
        .to_vec();
    let expected = q1_projection_payload_bytes(input_dim, output_dim)?;
    if payload.len() != expected {
        return Err(format!(
            "{} payload mismatch: {} != {expected}",
            header.tensor_name,
            payload.len()
        )
        .into());
    }
    Ok(LoadedTensor {
        tensor_name: header.tensor_name,
        source_sha256,
        payload_sha256: sha256_hex(&payload),
        payload,
        input_dim,
        output_dim,
    })
}

fn run() -> Result<(serde_json::Value, bool), Box<dyn std::error::Error>> {
    let args = parse_args()?;
    let tensors = args
        .mlf_paths
        .iter()
        .map(|path| load_tensor(path))
        .collect::<Result<Vec<_>, _>>()?;
    let input_dim = tensors[0].input_dim;
    if tensors.iter().any(|tensor| tensor.input_dim != input_dim) {
        return Err("grouped projections do not share one input dimension".into());
    }
    let total_output_dim = tensors.iter().try_fold(0usize, |total, tensor| {
        total
            .checked_add(tensor.output_dim)
            .ok_or("grouped output overflow")
    })?;
    let input = (0..input_dim)
        .map(|index| ((index * 17 + 3) % 257) as f32 / 37.0 - 3.0)
        .collect::<Vec<_>>();
    let (packed_q8, q8_scales) = quantize_q8_1(&input)?;
    let q8_input = dequantize_q8_1(&packed_q8, &q8_scales)?;

    let cpu_started = Instant::now();
    let mut f32_reference = Vec::with_capacity(total_output_dim);
    let mut q8_reference = Vec::with_capacity(total_output_dim);
    for tensor in &tensors {
        f32_reference.extend(project_host_q1_0(
            &tensor.payload,
            &input,
            1,
            input_dim,
            tensor.output_dim,
        )?);
        q8_reference.extend(project_host_q1_0(
            &tensor.payload,
            &q8_input,
            1,
            input_dim,
            tensor.output_dim,
        )?);
    }
    let cpu_reference_ms = cpu_started.elapsed().as_secs_f64() * 1000.0;

    let admitted_padding = 64 * 1024 * 1024u64;
    let variant = if args.cooperative_row {
        Q1Q8ProjectionVariant::CooperativeBlock
    } else if args.packed_word_loads {
        Q1Q8ProjectionVariant::PackedWord
    } else {
        Q1Q8ProjectionVariant::OutputRow
    };
    let mut separate_sessions = tensors
        .iter()
        .map(|tensor| {
            let required = q1_q8_required_bytes(&tensor.payload, input_dim, tensor.output_dim)?;
            Q1Q8ProjectionSession::new_with_variant(
                &tensor.payload,
                input_dim,
                tensor.output_dim,
                required.saturating_add(admitted_padding),
                variant,
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut separate_execution_ms = Vec::with_capacity(args.repeat);
    for _ in 0..args.repeat {
        let mut total_ms = 0.0;
        for session in &mut separate_sessions {
            let (_, timing) = session.execute(&input)?;
            total_ms += timing.total_execution_ms;
        }
        separate_execution_ms.push(total_ms);
    }
    for session in separate_sessions {
        session.finish()?;
    }

    let mut flattened_payload = Vec::new();
    for tensor in &tensors {
        flattened_payload.extend_from_slice(&tensor.payload);
    }
    let grouped_required = q1_q8_required_bytes(&flattened_payload, input_dim, total_output_dim)?;
    let mut grouped = Q1Q8ProjectionSession::new_with_variant(
        &flattened_payload,
        input_dim,
        total_output_dim,
        grouped_required.saturating_add(admitted_padding),
        variant,
    )?;
    let inventory = grouped.inventory().clone();
    let create = grouped.create_receipt().clone();
    let mut grouped_timings = Vec::with_capacity(args.repeat);
    let mut grouped_output = Vec::new();
    for _ in 0..args.repeat {
        let (output, timing) = grouped.execute(&input)?;
        grouped_output = output;
        grouped_timings.push(timing);
    }
    grouped.finish()?;

    let (candidate_vs_q8_rms, candidate_vs_q8_max) = normalized_rms(&q8_reference, &grouped_output);
    let (candidate_vs_f32_rms, candidate_vs_f32_max) =
        normalized_rms(&f32_reference, &grouped_output);
    let mut ranges = Vec::new();
    let mut offset = 0usize;
    let mut all_f32_topk_exact = true;
    let mut all_q8_topk_exact = true;
    for tensor in &tensors {
        let end = offset + tensor.output_dim;
        let f32_ids = ordered_topk(&f32_reference[offset..end], args.topk);
        let q8_ids = ordered_topk(&q8_reference[offset..end], args.topk);
        let candidate_ids = ordered_topk(&grouped_output[offset..end], args.topk);
        let f32_exact = f32_ids == candidate_ids;
        let q8_exact = q8_ids == candidate_ids;
        all_f32_topk_exact &= f32_exact;
        all_q8_topk_exact &= q8_exact;
        ranges.push(json!({
            "tensor_name": tensor.tensor_name,
            "offset": offset,
            "length": tensor.output_dim,
            "f32_topk_exact": f32_exact,
            "q8_topk_exact": q8_exact,
            "f32_ids": f32_ids,
            "q8_ids": q8_ids,
            "vulkan_ids": candidate_ids,
        }));
        offset = end;
    }
    let finite = grouped_output.iter().all(|value| value.is_finite());
    let q8_threshold = 1.0e-4f64;
    let passed =
        finite && all_f32_topk_exact && all_q8_topk_exact && candidate_vs_q8_rms <= q8_threshold;
    let best_grouped_ms = grouped_timings
        .iter()
        .skip(1)
        .map(|row| row.total_execution_ms)
        .reduce(f64::min);
    let best_separate_ms = separate_execution_ms
        .iter()
        .skip(1)
        .copied()
        .reduce(f64::min);
    let source_rows = tensors
        .iter()
        .zip(args.mlf_paths.iter())
        .map(|(tensor, path)| {
            json!({
                "path_basename": path.file_name().and_then(|value| value.to_str()),
                "tensor_name": tensor.tensor_name,
                "source_sha256": tensor.source_sha256,
                "payload_sha256": tensor.payload_sha256,
                "payload_bytes": tensor.payload.len(),
                "input_dim": tensor.input_dim,
                "output_dim": tensor.output_dim,
            })
        })
        .collect::<Vec<_>>();
    let timing_rows = grouped_timings
        .iter()
        .map(|row| {
            json!({
                "host_quantize_ms": row.host_quantize_ms,
                "input_write_ms": row.input_write_ms,
                "queue_submit_ms": row.queue_submit_ms,
                "completion_wait_ms": row.completion_wait_ms,
                "output_read_ms": row.output_read_ms,
                "total_execution_ms": row.total_execution_ms,
            })
        })
        .collect::<Vec<_>>();
    let receipt = json!({
        "schema": "lokai.vulkan_q1_q8_mlf_group_canary.v1",
        "status": if passed { "passed" } else { "failed" },
        "backend": "vulkan",
        "execution_scope": "real_mlf_q1_q8_disjoint_projection_group_primitive_only",
        "numeric_contract": "q1_weights_q8_block32_activations_f32_accumulation",
        "approximate_output": true,
        "warden_required_for_model_admission": true,
        "software_fallback_allowed": false,
        "hidden_fallback_count": 0,
        "model_execution_claimed": false,
        "performance_promotion_claimed": false,
        "primitive_hotpath_executions": args.repeat,
        "execution_variant": create.execution_variant.as_str(),
        "model_hotpath_executions": 0,
        "sources": source_rows,
        "shape": {
            "rows": 1,
            "input_dim": input_dim,
            "output_dims": tensors.iter().map(|tensor| tensor.output_dim).collect::<Vec<_>>(),
            "total_output_dim": total_output_dim,
            "projection_count": tensors.len(),
        },
        "checks": {
            "finite_output": finite,
            "ordered_topk_width_per_projection": args.topk,
            "all_f32_topk_exact": all_f32_topk_exact,
            "all_q8_topk_exact": all_q8_topk_exact,
            "candidate_vs_q8_normalized_rms": candidate_vs_q8_rms,
            "candidate_vs_q8_max_abs_diff": candidate_vs_q8_max,
            "candidate_vs_q8_normalized_rms_threshold": q8_threshold,
            "candidate_vs_f32_normalized_rms": candidate_vs_f32_rms,
            "candidate_vs_f32_max_abs_diff": candidate_vs_f32_max,
            "projection_ranges": ranges,
        },
        "timing": {
            "cpu_reference_pair_ms": cpu_reference_ms,
            "separate_vulkan_execution_ms": separate_execution_ms,
            "grouped_vulkan_executions": timing_rows,
            "best_warm_separate_vulkan_ms": best_separate_ms,
            "best_warm_grouped_vulkan_ms": best_grouped_ms,
            "grouped_vs_separate_ratio": match (best_grouped_ms, best_separate_ms) {
                (Some(grouped), Some(separate)) if separate > 0.0 => Some(grouped / separate),
                _ => None,
            },
            "create": {
                "execution_variant": create.execution_variant.as_str(),
                "payload_upload_ms": create.payload_upload_ms,
                "resource_create_ms": create.resource_create_ms,
                "pipeline_create_ms": create.pipeline_create_ms,
                "program_record_ms": create.program_record_ms,
                "required_logical_bytes": create.required_logical_bytes,
                "peak_owned_vulkan_bytes": create.peak_owned_vulkan_bytes,
            },
        },
        "iterations": args.repeat,
        "inventory": inventory,
    });
    if let Some(path) = args.out {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(&path, serde_json::to_string_pretty(&receipt)? + "\n")?;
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
                    "schema": "lokai.vulkan_q1_q8_mlf_group_canary.v1",
                    "status": "error",
                    "error": error.to_string(),
                }))
                .unwrap()
            );
            std::process::exit(1);
        }
    }
}
