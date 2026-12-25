use lokai_runtime_abi::{LokaiAbiHeaderV1, LokaiBytesV1, LokaiSessionOpenV1};
use lokai_runtime_loader::{
    load_owned_primitive_context, HostQ1LinearGroupIslandResult, HostQ1LinearIslandResult,
    HostQ1SwiGluFfnIslandResult, OwnedPrimitiveContext, PrimitiveAdmissionPolicy,
};
use sha2::{Digest, Sha256};
use std::env;
use std::path::PathBuf;
use std::time::{Duration, Instant};

const MODULE_ID: &str = "lokai.model.qwen36.q1_linear.v1";

fn main() -> Result<(), String> {
    let arguments = env::args().skip(1).collect::<Vec<_>>();
    if arguments.len() < 2 || arguments.len() > 6 {
        return Err(
            "usage: q1_ffn_body_canary <module> <sha256> [rows] [hidden_dim] [ffn_dim] [iterations]"
                .into(),
        );
    }
    let module_path = PathBuf::from(&arguments[0]);
    let module_sha256 = arguments[1].clone();
    let rows = parse_usize(arguments.get(2), 1, "rows")?;
    let hidden_dim = parse_usize(arguments.get(3), 1024, "hidden_dim")?;
    let ffn_dim = parse_usize(arguments.get(4), 3072, "ffn_dim")?;
    let iterations = parse_usize(arguments.get(5), 5, "iterations")?;
    if rows == 0
        || hidden_dim == 0
        || ffn_dim == 0
        || hidden_dim % 128 != 0
        || ffn_dim % 128 != 0
        || iterations == 0
    {
        return Err("invalid nonzero Q1 FFN shape".into());
    }

    let input = deterministic_input(rows.saturating_mul(hidden_dim));
    let gate = deterministic_q1_payload(hidden_dim, ffn_dim, 1)?;
    let up = deterministic_q1_payload(hidden_dim, ffn_dim, 2)?;
    let down = deterministic_q1_payload(ffn_dim, hidden_dim, 3)?;
    let request = session_request();
    let mut grouped = load_owned_primitive_context(
        &module_path,
        &module_sha256,
        PrimitiveAdmissionPolicy::host_q1_0_linear_group(MODULE_ID),
        &request,
    )
    .map_err(|error| error.to_string())?;
    let mut single = load_owned_primitive_context(
        &module_path,
        &module_sha256,
        PrimitiveAdmissionPolicy::host_q1_0_linear(MODULE_ID),
        &request,
    )
    .map_err(|error| error.to_string())?;
    let mut fused = load_owned_primitive_context(
        &module_path,
        &module_sha256,
        PrimitiveAdmissionPolicy::host_q1_0_swiglu_ffn(MODULE_ID),
        &request,
    )
    .map_err(|error| error.to_string())?;

    let reference = run_staged(
        &mut grouped,
        &mut single,
        &gate,
        &up,
        &down,
        &input,
        rows,
        hidden_dim,
        ffn_dim,
    )?;
    let candidate = run_fused(
        &mut fused, &gate, &up, &down, &input, rows, hidden_dim, ffn_dim,
    )?;
    require_bitwise_equal(&reference.output, &candidate.output)?;
    if !candidate.receipt.starts_with(b"LQ1FFN01") {
        return Err("fused FFN receipt magic mismatch".into());
    }

    let mut staged_wall = Duration::ZERO;
    let mut fused_wall = Duration::ZERO;
    let mut staged_module_ns = 0u64;
    let mut fused_module_ns = 0u64;
    for iteration in 0..iterations {
        if iteration % 2 == 0 {
            let measured = measure_staged(
                &mut grouped,
                &mut single,
                &gate,
                &up,
                &down,
                &input,
                rows,
                hidden_dim,
                ffn_dim,
            )?;
            staged_wall += measured.0;
            staged_module_ns = staged_module_ns.saturating_add(measured.1);
            let measured = measure_fused(
                &mut fused, &gate, &up, &down, &input, rows, hidden_dim, ffn_dim,
            )?;
            fused_wall += measured.0;
            fused_module_ns = fused_module_ns.saturating_add(measured.1);
        } else {
            let measured = measure_fused(
                &mut fused, &gate, &up, &down, &input, rows, hidden_dim, ffn_dim,
            )?;
            fused_wall += measured.0;
            fused_module_ns = fused_module_ns.saturating_add(measured.1);
            let measured = measure_staged(
                &mut grouped,
                &mut single,
                &gate,
                &up,
                &down,
                &input,
                rows,
                hidden_dim,
                ffn_dim,
            )?;
            staged_wall += measured.0;
            staged_module_ns = staged_module_ns.saturating_add(measured.1);
        }
    }

    let staged_ms = staged_wall.as_secs_f64() * 1000.0;
    let fused_ms = fused_wall.as_secs_f64() * 1000.0;
    println!("status=passed");
    println!("bitwise_exact=true");
    println!("receipt_magic=LQ1FFN01");
    println!("rows={rows}");
    println!("hidden_dim={hidden_dim}");
    println!("ffn_dim={ffn_dim}");
    println!("iterations={iterations}");
    println!("staged_wall_ms={staged_ms:.6}");
    println!("fused_wall_ms={fused_ms:.6}");
    println!("wall_speedup={:.6}", staged_ms / fused_ms);
    println!(
        "staged_module_ms={:.6}",
        staged_module_ns as f64 / 1_000_000.0
    );
    println!(
        "fused_module_ms={:.6}",
        fused_module_ns as f64 / 1_000_000.0
    );
    println!(
        "module_speedup={:.6}",
        staged_module_ns as f64 / fused_module_ns as f64
    );
    println!("staged_module_calls={}", iterations * 2);
    println!("fused_module_calls={iterations}");
    println!(
        "host_intermediate_bytes_avoided={}",
        rows.saturating_mul(ffn_dim)
            .saturating_mul(std::mem::size_of::<f32>())
            .saturating_mul(3)
    );
    Ok(())
}

struct FfnOutput {
    output: Vec<f32>,
    module_ns: u64,
    receipt: Vec<u8>,
}

#[allow(clippy::too_many_arguments)]
fn run_staged(
    grouped: &mut OwnedPrimitiveContext,
    single: &mut OwnedPrimitiveContext,
    gate: &[u8],
    up: &[u8],
    down: &[u8],
    input: &[f32],
    rows: usize,
    hidden_dim: usize,
    ffn_dim: usize,
) -> Result<FfnOutput, String> {
    let gate_up: HostQ1LinearGroupIslandResult = grouped
        .execute_host_q1_0_linear_group(&[gate, up], input, rows, hidden_dim, &[ffn_dim, ffn_dim])
        .map_err(|error| error.to_string())?;
    let activated = gate_up.outputs[0]
        .iter()
        .zip(gate_up.outputs[1].iter())
        .map(|(gate, up)| silu(*gate) * *up)
        .collect::<Vec<_>>();
    let down_result: HostQ1LinearIslandResult = single
        .execute_host_q1_0_linear(down, &activated, rows, ffn_dim, hidden_dim)
        .map_err(|error| error.to_string())?;
    Ok(FfnOutput {
        output: down_result.output,
        module_ns: gate_up
            .module_elapsed_ns
            .saturating_add(down_result.module_elapsed_ns),
        receipt: Vec::new(),
    })
}

#[allow(clippy::too_many_arguments)]
fn run_fused(
    fused: &mut OwnedPrimitiveContext,
    gate: &[u8],
    up: &[u8],
    down: &[u8],
    input: &[f32],
    rows: usize,
    hidden_dim: usize,
    ffn_dim: usize,
) -> Result<FfnOutput, String> {
    let result: HostQ1SwiGluFfnIslandResult = fused
        .execute_host_q1_0_swiglu_ffn(gate, up, down, input, rows, hidden_dim, ffn_dim)
        .map_err(|error| error.to_string())?;
    Ok(FfnOutput {
        output: result.output,
        module_ns: result.module_elapsed_ns,
        receipt: result.provider_receipt,
    })
}

#[allow(clippy::too_many_arguments)]
fn measure_staged(
    grouped: &mut OwnedPrimitiveContext,
    single: &mut OwnedPrimitiveContext,
    gate: &[u8],
    up: &[u8],
    down: &[u8],
    input: &[f32],
    rows: usize,
    hidden_dim: usize,
    ffn_dim: usize,
) -> Result<(Duration, u64), String> {
    let started = Instant::now();
    let result = run_staged(
        grouped, single, gate, up, down, input, rows, hidden_dim, ffn_dim,
    )?;
    Ok((started.elapsed(), result.module_ns))
}

#[allow(clippy::too_many_arguments)]
fn measure_fused(
    fused: &mut OwnedPrimitiveContext,
    gate: &[u8],
    up: &[u8],
    down: &[u8],
    input: &[f32],
    rows: usize,
    hidden_dim: usize,
    ffn_dim: usize,
) -> Result<(Duration, u64), String> {
    let started = Instant::now();
    let result = run_fused(fused, gate, up, down, input, rows, hidden_dim, ffn_dim)?;
    Ok((started.elapsed(), result.module_ns))
}

fn require_bitwise_equal(expected: &[f32], actual: &[f32]) -> Result<(), String> {
    if expected.len() != actual.len()
        || expected
            .iter()
            .zip(actual)
            .any(|(left, right)| left.to_bits() != right.to_bits())
    {
        return Err("fused FFN output is not bitwise exact".into());
    }
    Ok(())
}

#[inline]
fn silu(value: f32) -> f32 {
    value / (1.0 + (-value).exp())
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
    let request_id = b"q1-ffn-body-canary";
    let model_id = b"synthetic-q1";
    let backend_id = b"cpu";
    let payload = b"bounded-native-canary";
    let phase_a = b"q1-ffn-body-exactness";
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
