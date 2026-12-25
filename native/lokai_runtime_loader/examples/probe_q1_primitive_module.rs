use lokai_runtime_abi::*;
use lokai_runtime_loader::{load_primitive_module, LoaderError, PrimitiveAdmissionPolicy};
use sha2::{Digest, Sha256};
use std::ffi::c_void;

const BLOCK_VALUES: usize = 128;
const BLOCK_BYTES: usize = 18;

fn bytes(value: &[u8]) -> LokaiBytesV1 {
    LokaiBytesV1 {
        ptr: value.as_ptr(),
        len: value.len() as u64,
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let artifact = args.next().ok_or("artifact path required")?;
    let expected_sha256 = args.next().ok_or("expected sha256 required")?;
    let module_id = "lokai.model.qwen36.q1_linear.v1";
    let policy = PrimitiveAdmissionPolicy::host_q1_0_linear(module_id);
    let module = load_primitive_module(&artifact, &expected_sha256, policy)?;

    let request_id = b"protected-host-q1-canary";
    let model_id = b"qwen-bonsai-q1-fixture";
    let backend_id = b"cpu";
    let payload_handle = b"caller-owned-q1-fixture";
    let phase_a = b"sealed-q1-canary-authority";
    let open = LokaiSessionOpenV1 {
        header: LokaiAbiHeaderV1::new::<LokaiSessionOpenV1>(),
        request_id: bytes(request_id),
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
    let rows = 2usize;
    let input_dim = 256usize;
    let output_dim = 8usize;
    let payload = deterministic_payload(input_dim, output_dim);
    let input = (0..rows * input_dim)
        .map(|index| ((index * 17 + 3) % 31) as f32 - 15.0)
        .collect::<Vec<_>>();
    let expected = scalar_reference(&payload, &input, rows, input_dim, output_dim);
    let mut output = vec![0.0f32; rows * output_dim];
    let contract = br#"{"schema":"lokai.primitive_execution_contract.v1","operation":"q1_0_linear","authority":"sealed_canary"}"#;
    let weight = tensor_view(
        b"weight",
        b"q1_0",
        payload.as_ptr() as *mut c_void,
        payload.len(),
        output_dim * input_dim,
        &[output_dim, input_dim],
        &[(input_dim / BLOCK_VALUES) * BLOCK_BYTES, 0],
        LOKAI_PRIMITIVE_ACCESS_READ,
    );
    let input_view = tensor_view(
        b"input",
        b"f32",
        input.as_ptr() as *mut c_void,
        input.len() * size_of_f32(),
        input.len(),
        &[rows, input_dim],
        &[input_dim * size_of_f32(), size_of_f32()],
        LOKAI_PRIMITIVE_ACCESS_READ,
    );
    let output_view = tensor_view(
        b"output",
        b"f32",
        output.as_mut_ptr().cast(),
        output.len() * size_of_f32(),
        output.len(),
        &[rows, output_dim],
        &[output_dim * size_of_f32(), size_of_f32()],
        LOKAI_PRIMITIVE_ACCESS_WRITE,
    );
    let inputs = [weight, input_view];
    let mut outputs = [output_view];
    let request = primitive_request(
        &inputs,
        &mut outputs,
        contract,
        LOKAI_EXECUTION_FLAG_CAPTURE_OUTPUT_SHA256,
    );
    let result = context.execute(&request)?;
    let exact_output = output == expected;
    let output_hash = sha256_f32(&output);
    let output_hash_claim_exact = result.output_bytes_sha256 == output_hash;
    let receipt_contract_exact = result.receipt.len() == 64
        && result.receipt.starts_with(b"LQ1RCP01")
        && result.receipt[56..64] == 0x1fu64.to_le_bytes();

    let hotpath_request = primitive_request(&inputs, &mut outputs, contract, 0);
    let hotpath_result = context.execute(&hotpath_request)?;
    let hotpath_output_exact = output == expected;
    let hotpath_hash_skipped = hotpath_result.output_bytes_sha256 == [0; 32];
    let hotpath_receipt_exact = hotpath_result.receipt.len() == 64
        && hotpath_result.receipt.starts_with(b"LQ1RCP01")
        && hotpath_result.receipt[56..64] == 0x0fu64.to_le_bytes();

    let mut forged_weight = weight;
    forged_weight.storage_format = bytes(b"f32");
    let forged_inputs = [forged_weight, input_view];
    let mut forged_outputs = [output_view];
    let forged_request = primitive_request(&forged_inputs, &mut forged_outputs, contract, 0);
    let forged_storage_rejected = matches!(
        context.execute(&forged_request),
        Err(LoaderError::PrimitivePolicyRejected(reason)) if reason == "storage_format"
    );
    let ok = exact_output
        && output_hash_claim_exact
        && receipt_contract_exact
        && hotpath_output_exact
        && hotpath_hash_skipped
        && hotpath_receipt_exact
        && forged_storage_rejected;
    if !ok {
        return Err("Q1 primitive module qualification failed".into());
    }
    let inspection = module.inspection();
    println!(
        concat!(
            "{{\"schema_version\":\"lokai.qwen36_q1_primitive_host_probe.v1\",",
            "\"status\":\"passed_fail_closed\",\"ok\":true,",
            "\"module_id\":\"{}\",\"artifact_sha256\":\"{}\",",
            "\"target_arch\":\"{}\",\"target_os\":\"{}\",",
            "\"rows\":{},\"input_dim\":{},\"output_dim\":{},",
            "\"output_bit_sha256\":\"{}\",\"exact_scalar_parity\":true,",
            "\"output_hash_claim_exact\":true,\"receipt_contract_exact\":true,",
            "\"hotpath_output_exact\":true,\"hotpath_hash_skipped\":true,",
            "\"hotpath_receipt_exact\":true,",
            "\"forged_storage_rejected\":true,\"torch_used\":false,",
            "\"dense_weight_materialized\":false,\"promotion_allowed\":false}}"
        ),
        inspection.module_id,
        inspection.artifact_sha256,
        std::env::consts::ARCH,
        std::env::consts::OS,
        rows,
        input_dim,
        output_dim,
        hex_sha256(&output_hash),
    );
    Ok(())
}

fn primitive_request(
    inputs: &[LokaiPrimitiveTensorViewV1; 2],
    outputs: &mut [LokaiPrimitiveTensorViewV1; 1],
    contract: &[u8],
    execution_flags: u64,
) -> LokaiPrimitiveExecuteRequestV1 {
    LokaiPrimitiveExecuteRequestV1 {
        header: LokaiAbiHeaderV1::new::<LokaiPrimitiveExecuteRequestV1>(),
        primitive_id: bytes(b"lokai.q1_0.linear.v1"),
        backend_id: bytes(b"cpu"),
        inputs: inputs.as_ptr(),
        input_count: inputs.len() as u32,
        outputs: outputs.as_mut_ptr(),
        output_count: outputs.len() as u32,
        execution_flags,
        execution_contract: bytes(contract),
        execution_contract_sha256: sha256_bytes(contract),
        backend_context: LokaiBytesV1::empty(),
        reserved: [0; 8],
    }
}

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

fn deterministic_payload(input_dim: usize, output_dim: usize) -> Vec<u8> {
    let blocks_per_output = input_dim / BLOCK_VALUES;
    let scales = [0x3400u16, 0x3800, 0x3c00, 0x4000];
    let mut payload = Vec::with_capacity(output_dim * blocks_per_output * BLOCK_BYTES);
    for output_row in 0..output_dim {
        for block in 0..blocks_per_output {
            payload.extend_from_slice(&scales[(output_row + block) % scales.len()].to_le_bytes());
            for byte_index in 0..16 {
                payload
                    .push(((output_row * 41 + block * 23 + byte_index * 17 + 0x5a) & 0xff) as u8);
            }
        }
    }
    payload
}

fn scalar_reference(
    payload: &[u8],
    input: &[f32],
    rows: usize,
    input_dim: usize,
    output_dim: usize,
) -> Vec<f32> {
    let blocks_per_output = input_dim / BLOCK_VALUES;
    let packed_output_bytes = blocks_per_output * BLOCK_BYTES;
    let mut output = vec![0.0f32; rows * output_dim];
    for input_row in 0..rows {
        for output_row in 0..output_dim {
            let mut dot = 0.0f32;
            for block in 0..blocks_per_output {
                let packed_base = output_row * packed_output_bytes + block * BLOCK_BYTES;
                let scale = f16_to_f32(u16::from_le_bytes([
                    payload[packed_base],
                    payload[packed_base + 1],
                ]));
                let mut block_dot = 0.0f32;
                for value_index in 0..BLOCK_VALUES {
                    let packed = payload[packed_base + 2 + value_index / 8];
                    let sign = if packed & (1 << (value_index % 8)) != 0 {
                        1.0
                    } else {
                        -1.0
                    };
                    block_dot +=
                        input[input_row * input_dim + block * BLOCK_VALUES + value_index] * sign;
                }
                dot += scale * block_dot;
            }
            output[input_row * output_dim + output_row] = dot;
        }
    }
    output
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

const fn size_of_f32() -> usize {
    std::mem::size_of::<f32>()
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 0x1) as u32;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x3ff) as u32;
    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign << 31
        } else {
            let mut exponent = -14i32;
            let mut normalized = mant;
            while normalized & 0x400 == 0 {
                normalized <<= 1;
                exponent -= 1;
            }
            normalized &= 0x3ff;
            (sign << 31) | (((exponent + 127) as u32) << 23) | (normalized << 13)
        }
    } else if exp == 0x1f {
        (sign << 31) | 0x7f800000 | (mant << 13)
    } else {
        (sign << 31) | (((exp as i32 - 15 + 127) as u32) << 23) | (mant << 13)
    };
    f32::from_bits(f32_bits)
}
