use lokai_runtime_abi::*;
use lokai_runtime_loader::{load_primitive_module, LoaderError, PrimitiveAdmissionPolicy};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::ffi::c_void;
use std::fs;
use std::path::{Path, PathBuf};

const MODULE_ID: &str = "lokai.reference.packed_linear.cpu.v1";
const PRIMITIVE_ID: &[u8] = b"lokai.packed.linear.cpu.v1";

struct Case<'a> {
    name: &'a str,
    storage: &'a str,
    input_dim: usize,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let artifact = PathBuf::from(args.next().ok_or("artifact path required")?);
    let expected_sha256 = args
        .next()
        .ok_or("expected artifact sha256 required")?
        .to_string_lossy()
        .into_owned();
    let sample_root = PathBuf::from(args.next().ok_or("sample root required")?);
    if args.next().is_some() {
        return Err("unexpected extra arguments".into());
    }

    let cases = [
        Case {
            name: "q6_k",
            storage: "q6_k",
            input_dim: 2560,
        },
        Case {
            name: "q4_0",
            storage: "q4_0",
            input_dim: 640,
        },
        Case {
            name: "q5_0",
            storage: "q5_0",
            input_dim: 640,
        },
        Case {
            name: "q8_0",
            storage: "q8_0",
            input_dim: 640,
        },
    ];
    let mut rows = Vec::new();
    let mut all_passed = true;
    for case in cases {
        let result = run_case(&artifact, &expected_sha256, &sample_root, &case)?;
        all_passed &= result["passed"].as_bool() == Some(true);
        rows.push(result);
    }
    let receipt = json!({
        "schema": "lokai.packed-quant-provider-host-probe.v1",
        "passed": all_passed,
        "module_id": MODULE_ID,
        "artifact_sha256": expected_sha256,
        "cases": rows,
        "torch_used": false,
        "dense_weight_materialized": false,
        "trust_claimed": false,
        "promotion_allowed": false,
    });
    println!("{}", serde_json::to_string(&receipt)?);
    if !all_passed {
        return Err("packed quant provider qualification failed".into());
    }
    Ok(())
}

fn run_case(
    artifact: &Path,
    expected_sha256: &str,
    sample_root: &Path,
    case: &Case<'_>,
) -> Result<serde_json::Value, Box<dyn std::error::Error>> {
    let policy = PrimitiveAdmissionPolicy {
        module_id: MODULE_ID.into(),
        primitive_id: String::from_utf8(PRIMITIVE_ID.to_vec())?,
        backend_id: "cpu".into(),
        storage_format: "f32".into(),
        role_storage_formats: vec![("weight".into(), case.storage.into())],
        memory_domain: LOKAI_PRIMITIVE_MEMORY_HOST,
    };
    let module = load_primitive_module(artifact, expected_sha256, policy)?;
    let request_id = format!("packed-provider-{}", case.name);
    let model_id = b"qwen38-flash-next-real-weight-sample";
    let backend_id = b"cpu";
    let payload_handle = b"caller-owned-packed-sample";
    let phase_a = b"sealed-packed-provider-canary";
    let open = LokaiSessionOpenV1 {
        header: LokaiAbiHeaderV1::new::<LokaiSessionOpenV1>(),
        request_id: bytes(request_id.as_bytes()),
        model_id: bytes(model_id),
        backend_id: bytes(backend_id),
        runtime_payload_handle: bytes(payload_handle),
        sealed_phase_a_contract: bytes(phase_a),
        sealed_phase_a_contract_sha256: sha256_bytes(phase_a),
        phase_a_epoch: 1,
        module_policy_flags: 0,
        reserved: [0; 8],
    };
    let mut context = module.create_context(&open)?;
    let batch = 3usize;
    let output_dim = 16usize;
    let packed = fs::read(sample_root.join(format!("source_{}.bin", case.name)))?;
    let decoded = read_f32(&sample_root.join(format!("gguf_oracle_{}.f32.bin", case.name)))?;
    let input = deterministic_input(batch, case.input_dim);
    let expected = scalar_projection(&decoded, &input, batch, case.input_dim, output_dim);
    let mut output = vec![0.0f32; batch * output_dim];
    let contract_text = format!(
        "{{\"schema\":\"lokai.primitive_execution_contract.v1\",\"operation\":\"packed_linear\",\"format\":\"{}\",\"authority\":\"sealed_canary\"}}",
        case.storage
    );
    let contract = contract_text.as_bytes();
    let packed_row_bytes = packed.len() / output_dim;
    let weight = tensor_view(
        b"weight",
        case.storage.as_bytes(),
        packed.as_ptr() as *mut c_void,
        packed.len(),
        output_dim * case.input_dim,
        &[output_dim, case.input_dim],
        &[packed_row_bytes, 0],
        LOKAI_PRIMITIVE_ACCESS_READ,
    );
    let input_view = tensor_view(
        b"input",
        b"f32",
        input.as_ptr() as *mut c_void,
        input.len() * 4,
        input.len(),
        &[batch, case.input_dim],
        &[case.input_dim * 4, 4],
        LOKAI_PRIMITIVE_ACCESS_READ,
    );
    let output_view = tensor_view(
        b"output",
        b"f32",
        output.as_mut_ptr().cast(),
        output.len() * 4,
        output.len(),
        &[batch, output_dim],
        &[output_dim * 4, 4],
        LOKAI_PRIMITIVE_ACCESS_WRITE,
    );
    let inputs = [weight, input_view];
    let mut outputs = [output_view];
    let request = primitive_request(
        &inputs,
        &mut outputs,
        contract,
        sha256_bytes(contract),
        LOKAI_EXECUTION_FLAG_CAPTURE_OUTPUT_SHA256,
    );
    let result = context.execute(&request)?;
    let output_hash = sha256_f32(&output);
    let output_hash_exact = result.output_bytes_sha256 == output_hash;
    let (nrmse, cosine, maximum_absolute_error) = metrics(&output, &expected);

    let mut forged_weight = weight;
    forged_weight.storage_format = bytes(b"f32");
    let forged_inputs = [forged_weight, input_view];
    let mut forged_outputs = [output_view];
    let forged_request = primitive_request(
        &forged_inputs,
        &mut forged_outputs,
        contract,
        sha256_bytes(contract),
        0,
    );
    let forged_format_rejected = matches!(
        context.execute(&forged_request),
        Err(LoaderError::PrimitivePolicyRejected(reason)) if reason == "storage_format"
    );

    let tampered_request = primitive_request(&inputs, &mut outputs, contract, [7; 32], 0);
    let tampered_contract_rejected = matches!(
        context.execute(&tampered_request),
        Err(LoaderError::ExecutionContractSha256Mismatch)
    );
    let passed = output_hash_exact
        && nrmse <= 2.0e-6
        && cosine >= 0.999_999_999
        && forged_format_rejected
        && tampered_contract_rejected;
    Ok(json!({
        "format": case.storage,
        "passed": passed,
        "batch": batch,
        "input_dim": case.input_dim,
        "output_dim": output_dim,
        "nrmse": nrmse,
        "cosine_similarity": cosine,
        "maximum_absolute_error": maximum_absolute_error,
        "output_sha256": hex_sha256(&output_hash),
        "provider_output_hash_exact": output_hash_exact,
        "forged_format_rejected": forged_format_rejected,
        "tampered_contract_rejected": tampered_contract_rejected,
        "module_elapsed_ns": result.module_elapsed_ns,
    }))
}

fn primitive_request(
    inputs: &[LokaiPrimitiveTensorViewV1; 2],
    outputs: &mut [LokaiPrimitiveTensorViewV1; 1],
    contract: &[u8],
    contract_sha256: [u8; 32],
    execution_flags: u64,
) -> LokaiPrimitiveExecuteRequestV1 {
    LokaiPrimitiveExecuteRequestV1 {
        header: LokaiAbiHeaderV1::new::<LokaiPrimitiveExecuteRequestV1>(),
        primitive_id: bytes(PRIMITIVE_ID),
        backend_id: bytes(b"cpu"),
        inputs: inputs.as_ptr(),
        input_count: inputs.len() as u32,
        outputs: outputs.as_mut_ptr(),
        output_count: outputs.len() as u32,
        execution_flags,
        execution_contract: bytes(contract),
        execution_contract_sha256: contract_sha256,
        backend_context: LokaiBytesV1::empty(),
        reserved: [0; 8],
    }
}

#[allow(clippy::too_many_arguments)]
fn tensor_view(
    role: &[u8],
    storage: &[u8],
    data: *mut c_void,
    byte_len: usize,
    element_count: usize,
    dims: &[usize],
    strides: &[usize],
    access: u32,
) -> LokaiPrimitiveTensorViewV1 {
    let mut abi_dims = [0u64; 4];
    let mut abi_strides = [0u64; 4];
    for (index, value) in dims.iter().copied().enumerate() {
        abi_dims[index] = value as u64;
        abi_strides[index] = strides[index] as u64;
    }
    LokaiPrimitiveTensorViewV1 {
        header: LokaiAbiHeaderV1::new::<LokaiPrimitiveTensorViewV1>(),
        role: bytes(role),
        storage_format: bytes(storage),
        data,
        byte_len: byte_len as u64,
        element_count: element_count as u64,
        rank: dims.len() as u32,
        memory_domain: LOKAI_PRIMITIVE_MEMORY_HOST,
        access_flags: access,
        device_ordinal: 0,
        dims: abi_dims,
        strides_bytes: abi_strides,
        reserved: [0; 4],
    }
}

fn bytes(value: &[u8]) -> LokaiBytesV1 {
    LokaiBytesV1 {
        ptr: value.as_ptr(),
        len: value.len() as u64,
    }
}

fn read_f32(path: &Path) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
    let payload = fs::read(path)?;
    if payload.len() % 4 != 0 {
        return Err("oracle payload is not F32-aligned".into());
    }
    Ok(payload
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().expect("four-byte chunk")))
        .collect())
}

fn deterministic_input(batch: usize, input_dim: usize) -> Vec<f32> {
    (0..batch * input_dim)
        .map(|index| {
            let index = index as f32;
            (index * 0.013).sin() * 0.125 + (index * 0.007).cos() * 0.03125
        })
        .collect()
}

fn scalar_projection(
    weight: &[f32],
    input: &[f32],
    batch: usize,
    input_dim: usize,
    output_dim: usize,
) -> Vec<f32> {
    let mut output = vec![0.0f32; batch * output_dim];
    for batch_index in 0..batch {
        for output_index in 0..output_dim {
            let mut sum = 0.0f32;
            for input_index in 0..input_dim {
                sum += weight[output_index * input_dim + input_index]
                    * input[batch_index * input_dim + input_index];
            }
            output[batch_index * output_dim + output_index] = sum;
        }
    }
    output
}

fn metrics(actual: &[f32], expected: &[f32]) -> (f64, f64, f64) {
    let mut squared_error = 0.0f64;
    let mut squared_expected = 0.0f64;
    let mut actual_norm = 0.0f64;
    let mut dot = 0.0f64;
    let mut maximum_absolute_error = 0.0f64;
    for (actual, expected) in actual.iter().zip(expected) {
        let actual = f64::from(*actual);
        let expected = f64::from(*expected);
        let delta = actual - expected;
        squared_error += delta * delta;
        squared_expected += expected * expected;
        actual_norm += actual * actual;
        dot += actual * expected;
        maximum_absolute_error = maximum_absolute_error.max(delta.abs());
    }
    let nrmse = (squared_error / actual.len() as f64).sqrt()
        / (squared_expected / expected.len() as f64)
            .sqrt()
            .max(1.0e-30);
    let cosine = dot / (actual_norm.sqrt() * squared_expected.sqrt()).max(1.0e-30);
    (nrmse, cosine, maximum_absolute_error)
}

fn sha256_bytes(value: &[u8]) -> [u8; 32] {
    Sha256::digest(value).into()
}

fn sha256_f32(values: &[f32]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    for value in values {
        hasher.update(value.to_bits().to_le_bytes());
    }
    hasher.finalize().into()
}

fn hex_sha256(value: &[u8; 32]) -> String {
    value.iter().map(|byte| format!("{byte:02x}")).collect()
}
