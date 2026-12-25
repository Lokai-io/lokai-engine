use lokai_runtime_abi::{LokaiAbiHeaderV1, LokaiBytesV1, LokaiSessionOpenV1};
use lokai_runtime_loader::{
    load_owned_primitive_context, HostQ1LinearGroupIslandResult, HostQ1LinearIslandResult,
    OwnedPrimitiveContext, PrimitiveAdmissionPolicy,
};
use sha2::{Digest, Sha256};
use std::env;
use std::path::PathBuf;
use std::time::{Duration, Instant};

const DEFAULT_MODULE_ID: &str = "lokai.model.qwen36.q1_linear.v1";

fn main() -> Result<(), String> {
    let arguments = env::args().skip(1).collect::<Vec<_>>();
    if arguments.len() < 2 || arguments.len() > 7 {
        return Err(
            "usage: q1_group_canary <module> <sha256> [rows] [input_dim] [output_dims_csv] [iterations] [module_id]"
                .into(),
        );
    }
    let module_path = PathBuf::from(&arguments[0]);
    let module_sha256 = arguments[1].clone();
    let rows = parse_usize(arguments.get(2), 1, "rows")?;
    let input_dim = parse_usize(arguments.get(3), 1024, "input_dim")?;
    let output_dims = arguments
        .get(4)
        .map(|value| parse_output_dims(value))
        .transpose()?
        .unwrap_or_else(|| vec![1024, 1024, 256]);
    let iterations = parse_usize(arguments.get(5), 5, "iterations")?;
    let module_id = arguments
        .get(6)
        .map(String::as_str)
        .unwrap_or(DEFAULT_MODULE_ID);
    if rows == 0
        || input_dim == 0
        || input_dim % 128 != 0
        || iterations == 0
        || output_dims.is_empty()
        || output_dims.len() > 4
        || output_dims.iter().any(|value| *value == 0)
    {
        return Err("invalid nonzero Q1 group shape".into());
    }

    let input = deterministic_input(rows.saturating_mul(input_dim));
    let payloads = output_dims
        .iter()
        .enumerate()
        .map(|(index, output_dim)| {
            deterministic_q1_payload(input_dim, *output_dim, index as u64 + 1)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let payload_refs = payloads.iter().map(Vec::as_slice).collect::<Vec<_>>();
    let request = session_request();
    let mut single = load_owned_primitive_context(
        &module_path,
        &module_sha256,
        PrimitiveAdmissionPolicy::host_q1_0_linear(module_id),
        &request,
    )
    .map_err(|error| error.to_string())?;
    let mut grouped = load_owned_primitive_context(
        &module_path,
        &module_sha256,
        PrimitiveAdmissionPolicy::host_q1_0_linear_group(module_id),
        &request,
    )
    .map_err(|error| error.to_string())?;

    let reference = run_single(
        &mut single,
        &payload_refs,
        &input,
        rows,
        input_dim,
        &output_dims,
    )?;
    let candidate = run_grouped(
        &mut grouped,
        &payload_refs,
        &input,
        rows,
        input_dim,
        &output_dims,
    )?;
    require_bitwise_equal(&reference.outputs, &candidate.outputs)?;

    let mut single_wall = Duration::ZERO;
    let mut grouped_wall = Duration::ZERO;
    let mut single_module_ns = 0u64;
    let mut grouped_module_ns = 0u64;
    for iteration in 0..iterations {
        if iteration % 2 == 0 {
            let measured = measure_single(
                &mut single,
                &payload_refs,
                &input,
                rows,
                input_dim,
                &output_dims,
            )?;
            single_wall += measured.0;
            single_module_ns = single_module_ns.saturating_add(measured.1);
            let measured = measure_grouped(
                &mut grouped,
                &payload_refs,
                &input,
                rows,
                input_dim,
                &output_dims,
            )?;
            grouped_wall += measured.0;
            grouped_module_ns = grouped_module_ns.saturating_add(measured.1);
        } else {
            let measured = measure_grouped(
                &mut grouped,
                &payload_refs,
                &input,
                rows,
                input_dim,
                &output_dims,
            )?;
            grouped_wall += measured.0;
            grouped_module_ns = grouped_module_ns.saturating_add(measured.1);
            let measured = measure_single(
                &mut single,
                &payload_refs,
                &input,
                rows,
                input_dim,
                &output_dims,
            )?;
            single_wall += measured.0;
            single_module_ns = single_module_ns.saturating_add(measured.1);
        }
    }

    let single_ms = single_wall.as_secs_f64() * 1000.0;
    let grouped_ms = grouped_wall.as_secs_f64() * 1000.0;
    let speedup = single_ms / grouped_ms;
    println!("status=passed");
    println!("bitwise_exact=true");
    println!("rows={rows}");
    println!("input_dim={input_dim}");
    println!("projection_count={}", output_dims.len());
    println!("output_dims={output_dims:?}");
    println!("iterations={iterations}");
    println!("single_wall_ms={single_ms:.6}");
    println!("grouped_wall_ms={grouped_ms:.6}");
    println!("wall_speedup={speedup:.6}");
    println!(
        "single_module_ms={:.6}",
        single_module_ns as f64 / 1_000_000.0
    );
    println!(
        "grouped_module_ms={:.6}",
        grouped_module_ns as f64 / 1_000_000.0
    );
    println!(
        "module_speedup={:.6}",
        single_module_ns as f64 / grouped_module_ns as f64
    );
    println!("single_module_calls={}", iterations * output_dims.len());
    println!("grouped_module_calls={iterations}");
    Ok(())
}

struct ProjectionOutputs {
    outputs: Vec<Vec<f32>>,
    module_ns: u64,
}

fn run_single(
    context: &mut OwnedPrimitiveContext,
    payloads: &[&[u8]],
    input: &[f32],
    rows: usize,
    input_dim: usize,
    output_dims: &[usize],
) -> Result<ProjectionOutputs, String> {
    let mut outputs = Vec::with_capacity(payloads.len());
    let mut module_ns = 0u64;
    for (payload, output_dim) in payloads.iter().zip(output_dims.iter().copied()) {
        let result: HostQ1LinearIslandResult = context
            .execute_host_q1_0_linear(payload, input, rows, input_dim, output_dim)
            .map_err(|error| error.to_string())?;
        module_ns = module_ns.saturating_add(result.module_elapsed_ns);
        outputs.push(result.output);
    }
    Ok(ProjectionOutputs { outputs, module_ns })
}

fn run_grouped(
    context: &mut OwnedPrimitiveContext,
    payloads: &[&[u8]],
    input: &[f32],
    rows: usize,
    input_dim: usize,
    output_dims: &[usize],
) -> Result<ProjectionOutputs, String> {
    let result: HostQ1LinearGroupIslandResult = context
        .execute_host_q1_0_linear_group(payloads, input, rows, input_dim, output_dims)
        .map_err(|error| error.to_string())?;
    Ok(ProjectionOutputs {
        outputs: result.outputs,
        module_ns: result.module_elapsed_ns,
    })
}

fn measure_single(
    context: &mut OwnedPrimitiveContext,
    payloads: &[&[u8]],
    input: &[f32],
    rows: usize,
    input_dim: usize,
    output_dims: &[usize],
) -> Result<(Duration, u64), String> {
    let started = Instant::now();
    let result = run_single(context, payloads, input, rows, input_dim, output_dims)?;
    Ok((started.elapsed(), result.module_ns))
}

fn measure_grouped(
    context: &mut OwnedPrimitiveContext,
    payloads: &[&[u8]],
    input: &[f32],
    rows: usize,
    input_dim: usize,
    output_dims: &[usize],
) -> Result<(Duration, u64), String> {
    let started = Instant::now();
    let result = run_grouped(context, payloads, input, rows, input_dim, output_dims)?;
    Ok((started.elapsed(), result.module_ns))
}

fn require_bitwise_equal(expected: &[Vec<f32>], actual: &[Vec<f32>]) -> Result<(), String> {
    if expected.len() != actual.len() {
        return Err("output group count mismatch".into());
    }
    for (projection, (left, right)) in expected.iter().zip(actual).enumerate() {
        if left.len() != right.len()
            || left
                .iter()
                .zip(right)
                .any(|(left, right)| left.to_bits() != right.to_bits())
        {
            return Err(format!("projection {projection} is not bitwise exact"));
        }
    }
    Ok(())
}

fn deterministic_input(elements: usize) -> Vec<f32> {
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    (0..elements)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 40) as i32 - 32768) as f32 / 32768.0
        })
        .collect()
}

fn deterministic_q1_payload(
    input_dim: usize,
    output_dim: usize,
    seed: u64,
) -> Result<Vec<u8>, String> {
    let blocks = input_dim
        .checked_div(128)
        .ok_or_else(|| "input block geometry failed".to_string())?;
    let mut payload = Vec::with_capacity(output_dim.saturating_mul(blocks).saturating_mul(18));
    let mut state = seed ^ 0xa076_1d64_78bd_642f;
    for row in 0..output_dim {
        for block in 0..blocks {
            let scale_bits = 0x2c00u16.saturating_add(((row + block) % 0x700) as u16);
            payload.extend_from_slice(&scale_bits.to_le_bytes());
            for _ in 0..16 {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                payload.push((state >> 56) as u8);
            }
        }
    }
    Ok(payload)
}

fn session_request() -> LokaiSessionOpenV1 {
    let request_id = b"q1-group-canary";
    let model_id = b"synthetic-q1";
    let backend_id = b"cpu";
    let payload = b"bounded-native-canary";
    let phase_a = b"q1-group-exactness";
    LokaiSessionOpenV1 {
        header: LokaiAbiHeaderV1::new::<LokaiSessionOpenV1>(),
        request_id: bytes(request_id),
        model_id: bytes(model_id),
        backend_id: bytes(backend_id),
        runtime_payload_handle: bytes(payload),
        sealed_phase_a_contract: bytes(phase_a),
        sealed_phase_a_contract_sha256: Sha256::digest(phase_a).into(),
        phase_a_epoch: 1,
        module_policy_flags: 0,
        reserved: [0; 8],
    }
}

fn bytes(value: &[u8]) -> LokaiBytesV1 {
    LokaiBytesV1 {
        ptr: value.as_ptr(),
        len: value.len() as u64,
    }
}

fn parse_usize(value: Option<&String>, default: usize, label: &str) -> Result<usize, String> {
    value
        .map(|value| {
            value
                .parse::<usize>()
                .map_err(|error| format!("invalid {label}: {error}"))
        })
        .unwrap_or(Ok(default))
}

fn parse_output_dims(value: &str) -> Result<Vec<usize>, String> {
    value
        .split(',')
        .map(|item| {
            item.trim()
                .parse::<usize>()
                .map_err(|error| format!("invalid output dimension: {error}"))
        })
        .collect()
}
