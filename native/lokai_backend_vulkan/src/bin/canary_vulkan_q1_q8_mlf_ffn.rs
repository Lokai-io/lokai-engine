use lokai_backend_vulkan::q1_compute::q1_projection_payload_bytes;
use lokai_backend_vulkan::q1_q8_compute::{dequantize_q8_1, quantize_q8_1};
use lokai_backend_vulkan::q1_q8_ffn_compute::{
    q1_q8_ffn_required_bytes_with_down_variant, Q1Q8FfnDownVariant, Q1Q8FfnGateUpVariant,
    Q1Q8FfnRowTile, Q1Q8FfnSession, Q1Q8FfnWorkgroupWidth,
};
use lokai_quant_q1::{
    project_host_q1_0_group_into, project_host_q1_0_into, project_host_q1_0_swiglu_ffn_into,
};
use lokai_runtime_core::parse_mlf_header_bytes;
use serde_json::json;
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
    q8_down: bool,
    workgroup_width: Q1Q8FfnWorkgroupWidth,
    row_tile: Q1Q8FfnRowTile,
    fused_gate_up_swiglu: bool,
    fused_gate_up_swiglu_shared_activation: bool,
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
    let mut rows = 27usize;
    let mut repeat = 4usize;
    let mut topk = 8usize;
    let mut q8_down = false;
    let mut workgroup_width = Q1Q8FfnWorkgroupWidth::W64;
    let mut row_tile = Q1Q8FfnRowTile::Rows1;
    let mut fused_gate_up_swiglu = false;
    let mut fused_gate_up_swiglu_shared_activation = false;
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
            "--out" => {
                out = Some(PathBuf::from(
                    raw.next()
                        .ok_or_else(|| "--out value missing".to_string())?,
                ));
            }
            "--q8-down" => q8_down = true,
            "--fused-gate-up-swiglu" => fused_gate_up_swiglu = true,
            "--fused-gate-up-swiglu-shared-activation" => {
                fused_gate_up_swiglu_shared_activation = true
            }
            "--workgroup-width" => {
                workgroup_width = match raw
                    .next()
                    .ok_or_else(|| "--workgroup-width value missing".to_string())?
                    .as_str()
                {
                    "32" => Q1Q8FfnWorkgroupWidth::W32,
                    "64" => Q1Q8FfnWorkgroupWidth::W64,
                    "128" => Q1Q8FfnWorkgroupWidth::W128,
                    "256" => Q1Q8FfnWorkgroupWidth::W256,
                    _ => return Err("invalid --workgroup-width".to_string()),
                };
            }
            "--row-tile" => {
                row_tile = match raw
                    .next()
                    .ok_or_else(|| "--row-tile value missing".to_string())?
                    .as_str()
                {
                    "1" => Q1Q8FfnRowTile::Rows1,
                    "2" => Q1Q8FfnRowTile::Rows2,
                    "4" => Q1Q8FfnRowTile::Rows4,
                    "8" => Q1Q8FfnRowTile::Rows8,
                    _ => return Err("invalid --row-tile".to_string()),
                };
            }
            _ => return Err(format!("unknown argument: {flag}")),
        }
    }
    if rows == 0 || rows > 256 || repeat < 2 || repeat > 128 || topk == 0 || topk > 256 {
        return Err("rows/repeat/topk outside bounded contract".to_string());
    }
    if fused_gate_up_swiglu && fused_gate_up_swiglu_shared_activation {
        return Err("fused gate/up variants are mutually exclusive".to_string());
    }
    Ok(Args {
        gate_path,
        up_path,
        down_path,
        rows,
        repeat,
        topk,
        q8_down,
        workgroup_width,
        row_tile,
        fused_gate_up_swiglu,
        fused_gate_up_swiglu_shared_activation,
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
        path: path.to_path_buf(),
        tensor_name: header.tensor_name,
        source_sha256,
        payload_sha256: sha256_hex(&payload),
        payload,
        input_dim,
        output_dim,
    })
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

#[allow(clippy::too_many_arguments)]
fn cpu_ffn(
    gate: &[u8],
    up: &[u8],
    down: &[u8],
    input: &[f32],
    rows: usize,
    hidden_dim: usize,
    ffn_dim: usize,
) -> Result<(Vec<f32>, f64), Box<dyn std::error::Error>> {
    let mut output = vec![0.0f32; rows * hidden_dim];
    let mut gate_scratch = vec![0.0f32; rows * ffn_dim];
    let mut up_scratch = vec![0.0f32; rows * ffn_dim];
    let started = Instant::now();
    project_host_q1_0_swiglu_ffn_into(
        gate,
        up,
        down,
        input,
        &mut output,
        &mut gate_scratch,
        &mut up_scratch,
        rows,
        hidden_dim,
        ffn_dim,
    )?;
    Ok((output, started.elapsed().as_secs_f64() * 1000.0))
}

#[allow(clippy::too_many_arguments)]
fn cpu_ffn_q8_down(
    gate: &[u8],
    up: &[u8],
    down: &[u8],
    input: &[f32],
    rows: usize,
    hidden_dim: usize,
    ffn_dim: usize,
) -> Result<(Vec<f32>, f64), Box<dyn std::error::Error>> {
    let started = Instant::now();
    let mut gate_scratch = vec![0.0f32; rows * ffn_dim];
    let mut up_scratch = vec![0.0f32; rows * ffn_dim];
    {
        let payloads = [gate, up];
        let output_dims = [ffn_dim, ffn_dim];
        let mut outputs = [&mut *gate_scratch, &mut *up_scratch];
        project_host_q1_0_group_into(
            &payloads,
            input,
            &mut outputs,
            rows,
            hidden_dim,
            &output_dims,
        )?;
    }
    gate_scratch
        .iter_mut()
        .zip(up_scratch.iter())
        .for_each(|(gate_value, up_value)| {
            *gate_value = (*gate_value / (1.0 + (-*gate_value).exp())) * *up_value;
        });
    let (packed, scales) = quantize_q8_1(&gate_scratch)?;
    let activated_q8 = dequantize_q8_1(&packed, &scales)?;
    let mut output = vec![0.0f32; rows * hidden_dim];
    project_host_q1_0_into(down, &activated_q8, &mut output, rows, ffn_dim, hidden_dim)?;
    Ok((output, started.elapsed().as_secs_f64() * 1000.0))
}

fn tensor_receipt(tensor: &LoadedTensor) -> serde_json::Value {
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

fn run() -> Result<(serde_json::Value, bool), Box<dyn std::error::Error>> {
    let args = parse_args()?;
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
    let (packed_input, scales) = quantize_q8_1(&input)?;
    let q8_input = dequantize_q8_1(&packed_input, &scales)?;
    let (f32_reference, f32_reference_ms) = cpu_ffn(
        &gate.payload,
        &up.payload,
        &down.payload,
        &input,
        args.rows,
        hidden_dim,
        ffn_dim,
    )?;
    let (q8_reference, q8_reference_ms) = cpu_ffn(
        &gate.payload,
        &up.payload,
        &down.payload,
        &q8_input,
        args.rows,
        hidden_dim,
        ffn_dim,
    )?;

    let down_variant = if args.q8_down {
        Q1Q8FfnDownVariant::Q8
    } else {
        Q1Q8FfnDownVariant::F32
    };
    let (contract_reference, contract_reference_ms) = if args.q8_down {
        cpu_ffn_q8_down(
            &gate.payload,
            &up.payload,
            &down.payload,
            &q8_input,
            args.rows,
            hidden_dim,
            ffn_dim,
        )?
    } else {
        (q8_reference.clone(), q8_reference_ms)
    };

    let required =
        q1_q8_ffn_required_bytes_with_down_variant(hidden_dim, ffn_dim, args.rows, down_variant)?;
    let admitted = required.saturating_add(64 * 1024 * 1024);
    let gate_up_variant = if args.fused_gate_up_swiglu_shared_activation {
        Q1Q8FfnGateUpVariant::FusedSwiGluSharedActivationTile4
    } else if args.fused_gate_up_swiglu {
        Q1Q8FfnGateUpVariant::FusedSwiGluTile4
    } else {
        Q1Q8FfnGateUpVariant::SeparateActivation
    };
    let mut session = Q1Q8FfnSession::new_with_geometry_and_gate_up_variant(
        hidden_dim,
        ffn_dim,
        args.rows,
        admitted,
        down_variant,
        args.workgroup_width,
        args.row_tile,
        gate_up_variant,
    )?;
    let inventory = session.inventory().clone();
    let create = session.create_receipt().clone();
    let mut timings = Vec::with_capacity(args.repeat);
    let mut candidate = Vec::new();
    for _ in 0..args.repeat {
        let (output, timing) =
            session.execute(&gate.payload, &up.payload, &down.payload, &input)?;
        candidate = output;
        timings.push(timing);
    }
    session.finish()?;

    let finite = candidate.iter().all(|value| value.is_finite());
    let (candidate_vs_contract_rms, candidate_vs_contract_max) =
        normalized_rms(&contract_reference, &candidate);
    let (candidate_vs_q8_rms, candidate_vs_q8_max) = normalized_rms(&q8_reference, &candidate);
    let (candidate_vs_f32_rms, candidate_vs_f32_max) = normalized_rms(&f32_reference, &candidate);
    let mut all_q8_topk_exact = true;
    let mut all_contract_topk_exact = true;
    let mut all_f32_topk_exact = true;
    let mut row_checks = Vec::with_capacity(args.rows);
    for row in 0..args.rows {
        let start = row * hidden_dim;
        let end = start + hidden_dim;
        let q8_ids = ordered_topk(&q8_reference[start..end], args.topk);
        let contract_ids = ordered_topk(&contract_reference[start..end], args.topk);
        let f32_ids = ordered_topk(&f32_reference[start..end], args.topk);
        let candidate_ids = ordered_topk(&candidate[start..end], args.topk);
        let q8_exact = q8_ids == candidate_ids;
        let contract_exact = contract_ids == candidate_ids;
        let f32_exact = f32_ids == candidate_ids;
        all_q8_topk_exact &= q8_exact;
        all_contract_topk_exact &= contract_exact;
        all_f32_topk_exact &= f32_exact;
        row_checks.push(json!({
            "row": row,
            "q8_topk_exact": q8_exact,
            "contract_topk_exact": contract_exact,
            "f32_topk_exact": f32_exact,
            "q8_ids": q8_ids,
            "contract_ids": contract_ids,
            "f32_ids": f32_ids,
            "vulkan_ids": candidate_ids,
        }));
    }
    let contract_rms_threshold = 1.0e-4f64;
    let passed =
        finite && all_contract_topk_exact && candidate_vs_contract_rms <= contract_rms_threshold;
    let best_warm_ms = timings
        .iter()
        .skip(1)
        .map(|row| row.total_execution_ms)
        .reduce(f64::min);
    let timing_rows = timings
        .iter()
        .map(|row| {
            json!({
                "source_upload_ms": row.source_upload_ms,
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
        "schema": "lokai.vulkan_q1_q8_mlf_ffn_canary.v1",
        "status": if passed { "passed" } else { "failed" },
        "backend": "vulkan",
        "execution_scope": "real_mlf_low_residency_q1_q8_swiglu_ffn_island",
        "numeric_contract": if args.q8_down {
            "q1_gate_up_q8_block32_input_f32_activation_q8_block32_down_f32_accumulation"
        } else {
            "q1_gate_up_q8_block32_input_f32_activation_q1_down_f32_accumulation"
        },
        "down_input_variant": down_variant.as_str(),
        "projection_workgroup_width": args.workgroup_width.size(),
        "packed_projection_row_tile": args.row_tile.size(),
        "gate_up_variant": gate_up_variant.as_str(),
        "approximate_output": true,
        "warden_required_for_model_admission": true,
        "software_fallback_allowed": false,
        "hidden_fallback_count": 0,
        "model_execution_claimed": false,
        "performance_promotion_claimed": false,
        "sources_reuploaded_each_execution": true,
        "source_residency_claimed": false,
        "sources": [tensor_receipt(&gate), tensor_receipt(&up), tensor_receipt(&down)],
        "shape": {
            "rows": args.rows,
            "hidden_dim": hidden_dim,
            "ffn_dim": ffn_dim,
        },
        "checks": {
            "finite_output": finite,
            "ordered_topk_width_per_row": args.topk,
            "all_contract_topk_exact": all_contract_topk_exact,
            "all_q8_topk_exact": all_q8_topk_exact,
            "all_f32_topk_exact": all_f32_topk_exact,
            "candidate_vs_q8_normalized_rms": candidate_vs_q8_rms,
            "candidate_vs_q8_max_abs_diff": candidate_vs_q8_max,
            "candidate_vs_contract_normalized_rms": candidate_vs_contract_rms,
            "candidate_vs_contract_max_abs_diff": candidate_vs_contract_max,
            "candidate_vs_contract_normalized_rms_threshold": contract_rms_threshold,
            "candidate_vs_f32_normalized_rms": candidate_vs_f32_rms,
            "candidate_vs_f32_max_abs_diff": candidate_vs_f32_max,
            "rows": row_checks,
        },
        "timing": {
            "cpu_f32_reference_ms": f32_reference_ms,
            "cpu_q8_reference_ms": q8_reference_ms,
            "cpu_contract_reference_ms": contract_reference_ms,
            "vulkan_executions": timing_rows,
            "best_warm_vulkan_ms": best_warm_ms,
            "best_warm_vulkan_vs_cpu_contract_ratio": best_warm_ms.map(|value| value / contract_reference_ms),
            "create": {
                "resource_create_ms": create.resource_create_ms,
                "down_input_variant": create.down_input_variant,
                "gate_up_variant": create.gate_up_variant,
                "projection_workgroup_width": create.projection_workgroup_width,
                "packed_projection_row_tile": create.packed_projection_row_tile,
                "pipeline_create_ms": create.pipeline_create_ms,
                "program_record_ms": create.program_record_ms,
                "required_logical_bytes": create.required_logical_bytes,
                "peak_owned_vulkan_bytes": create.peak_owned_vulkan_bytes,
                "admitted_owned_memory_bytes": admitted,
            },
        },
        "iterations": args.repeat,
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
                    "schema": "lokai.vulkan_q1_q8_mlf_ffn_canary.v1",
                    "status": "error",
                    "error": error.to_string(),
                }))
                .unwrap()
            );
            std::process::exit(1);
        }
    }
}
