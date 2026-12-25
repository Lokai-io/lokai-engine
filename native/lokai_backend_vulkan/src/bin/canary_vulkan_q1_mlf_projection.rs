use lokai_backend_vulkan::q1_compute::{q1_projection_payload_bytes, Q1ProjectionSession};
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
    mlf_path: PathBuf,
    repeat: usize,
    topk: usize,
    out: Option<PathBuf>,
}

fn parse_args() -> Result<Args, String> {
    let mut raw = env::args().skip(1);
    let mlf_path = raw
        .next()
        .map(PathBuf::from)
        .ok_or_else(|| "MLF tensor path required".to_string())?;
    let mut repeat = 4usize;
    let mut topk = 64usize;
    let mut out = None;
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
            _ => return Err(format!("unknown argument: {flag}")),
        }
    }
    if repeat == 0 || repeat > 128 {
        return Err("--repeat must be between 1 and 128".to_string());
    }
    if topk == 0 || topk > 256 {
        return Err("--topk must be between 1 and 256".to_string());
    }
    Ok(Args {
        mlf_path,
        repeat,
        topk,
        out,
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

fn infer_q1_shape(shape: &[u64], payload_bytes: usize) -> Result<(usize, usize), String> {
    if shape.len() != 2 {
        return Err(format!("expected rank-2 Q1 tensor, got shape {shape:?}"));
    }
    let input_dim = usize::try_from(shape[0]).map_err(|_| "input dimension overflow")?;
    let output_dim = usize::try_from(shape[1]).map_err(|_| "output dimension overflow")?;
    let expected =
        q1_projection_payload_bytes(input_dim, output_dim).map_err(|error| error.to_string())?;
    if expected != payload_bytes {
        return Err(format!(
            "GGUF-swapped Q1 shape does not match payload: shape={shape:?} expected={expected} actual={payload_bytes}"
        ));
    }
    Ok((input_dim, output_dim))
}

fn write_receipt(path: &Path, encoded: &str) -> Result<(), Box<dyn std::error::Error>> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(path, encoded.as_bytes())?;
    Ok(())
}

fn run() -> Result<(serde_json::Value, bool), Box<dyn std::error::Error>> {
    let args = parse_args()?;
    let file_bytes = fs::read(&args.mlf_path)?;
    let source_sha256 = sha256_hex(&file_bytes);
    let (header, payload_offset) = parse_mlf_header_bytes(&file_bytes)?;
    let payload_offset = usize::try_from(payload_offset)?;
    let payload_end = payload_offset
        .checked_add(usize::try_from(header.payload_bytes)?)
        .ok_or("payload range overflow")?;
    let payload = file_bytes
        .get(payload_offset..payload_end)
        .ok_or("MLF payload out of bounds")?;
    let (input_dim, output_dim) = infer_q1_shape(&header.shape, payload.len())?;
    let input = (0..input_dim)
        .map(|index| ((index * 17 + 3) % 257) as f32 / 37.0 - 3.0)
        .collect::<Vec<_>>();

    let cpu_started = Instant::now();
    let cpu = project_host_q1_0(payload, &input, 1, input_dim, output_dim)?;
    let cpu_wall_ms = cpu_started.elapsed().as_secs_f64() * 1000.0;
    let cpu_topk = ordered_topk(&cpu, args.topk);

    let logical_bytes = payload
        .len()
        .saturating_add(input_dim.saturating_mul(4))
        .saturating_add(output_dim.saturating_mul(4))
        .saturating_add(20);
    let admitted_owned_memory_bytes =
        u64::try_from(logical_bytes)?.saturating_add(64 * 1024 * 1024);
    let mut session =
        Q1ProjectionSession::new(payload, input_dim, output_dim, admitted_owned_memory_bytes)?;
    let inventory = session.inventory().clone();
    let create = session.create_receipt().clone();
    let mut executions = Vec::with_capacity(args.repeat);
    let mut final_output = Vec::new();
    for _ in 0..args.repeat {
        let (output, timing) = session.execute(&input)?;
        final_output = output;
        executions.push(timing);
    }
    session.finish()?;

    let mut squared_error = 0.0f64;
    let mut squared_reference = 0.0f64;
    let mut max_abs_diff = 0.0f32;
    let mut bitwise_equal_values = 0usize;
    for (reference, actual) in cpu.iter().zip(final_output.iter()) {
        let delta = *actual - *reference;
        max_abs_diff = max_abs_diff.max(delta.abs());
        squared_error += f64::from(delta) * f64::from(delta);
        squared_reference += f64::from(*reference) * f64::from(*reference);
        if reference.to_bits() == actual.to_bits() {
            bitwise_equal_values += 1;
        }
    }
    let normalized_rms = if squared_reference > 0.0 {
        (squared_error / squared_reference).sqrt()
    } else {
        squared_error.sqrt()
    };
    let vulkan_topk = ordered_topk(&final_output, args.topk);
    let ordered_topk_exact = cpu_topk == vulkan_topk;
    let finite = final_output.iter().all(|value| value.is_finite());
    let threshold = 1.0e-4f64;
    let passed = finite && ordered_topk_exact && normalized_rms <= threshold;
    let execution_rows = executions
        .iter()
        .map(|row| {
            json!({
                "input_write_ms": row.input_write_ms,
                "queue_submit_ms": row.queue_submit_ms,
                "completion_wait_ms": row.completion_wait_ms,
                "output_read_ms": row.output_read_ms,
                "total_execution_ms": row.total_execution_ms,
            })
        })
        .collect::<Vec<_>>();
    let warm_ms = executions
        .iter()
        .skip(1)
        .map(|row| row.total_execution_ms)
        .collect::<Vec<_>>();
    let best_warm_ms = warm_ms.iter().copied().reduce(f64::min);
    let receipt = json!({
        "schema": "lokai.vulkan_q1_mlf_projection_canary.v1",
        "status": if passed { "passed" } else { "failed" },
        "backend": "vulkan",
        "execution_scope": "real_mlf_q1_projection_primitive_only",
        "model_execution_claimed": false,
        "performance_promotion_claimed": false,
        "software_fallback_allowed": false,
        "hidden_fallback_count": 0,
        "primitive_hotpath_executions": args.repeat,
        "model_hotpath_executions": 0,
        "source": {
            "path_basename": args.mlf_path.file_name().and_then(|value| value.to_str()),
            "source_sha256": source_sha256,
            "tensor_name": header.tensor_name,
            "dtype": header.dtype,
            "shape": header.shape,
            "payload_bytes": header.payload_bytes,
            "payload_sha256": sha256_hex(payload),
        },
        "shape": {
            "rows": 1,
            "input_dim": input_dim,
            "output_dim": output_dim,
            "q1_block_values": 128,
            "q1_block_bytes": 18,
        },
        "checks": {
            "finite_output": finite,
            "ordered_topk_width": args.topk,
            "ordered_topk_exact": ordered_topk_exact,
            "normalized_rms": normalized_rms,
            "normalized_rms_threshold": threshold,
            "max_abs_diff": max_abs_diff,
            "bitwise_equal_values": bitwise_equal_values,
            "total_values": final_output.len(),
        },
        "topk": {
            "cpu_ids": cpu_topk,
            "vulkan_ids": vulkan_topk,
        },
        "timing": {
            "cpu_reference_ms": cpu_wall_ms,
            "create": {
                "payload_upload_ms": create.payload_upload_ms,
                "resource_create_ms": create.resource_create_ms,
                "pipeline_create_ms": create.pipeline_create_ms,
                "program_record_ms": create.program_record_ms,
                "required_logical_bytes": create.required_logical_bytes,
                "peak_owned_vulkan_bytes": create.peak_owned_vulkan_bytes,
            },
            "executions": execution_rows,
            "best_warm_vulkan_ms": best_warm_ms,
            "best_warm_vs_cpu_ratio": best_warm_ms.map(|value| value / cpu_wall_ms),
        },
        "iterations": args.repeat,
        "inventory": inventory,
    });
    if let Some(path) = args.out {
        write_receipt(&path, &(serde_json::to_string_pretty(&receipt)? + "\n"))?;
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
                    "schema": "lokai.vulkan_q1_mlf_projection_canary.v1",
                    "status": "error",
                    "error": error.to_string(),
                }))
                .unwrap()
            );
            std::process::exit(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gguf_shape_is_swapped_into_runtime_rows_and_columns() {
        let payload = q1_projection_payload_bytes(5120, 17408).unwrap();
        assert_eq!(
            infer_q1_shape(&[5120, 17408], payload).unwrap(),
            (5120, 17408)
        );
    }

    #[test]
    fn malformed_shape_fails_closed() {
        assert!(infer_q1_shape(&[5120], 1).is_err());
        assert!(infer_q1_shape(&[5120, 17408], 1).is_err());
    }
}
