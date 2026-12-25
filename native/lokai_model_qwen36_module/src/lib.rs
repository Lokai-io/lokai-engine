#![recursion_limit = "256"]

use lokai_quant_q1::{
    project_host_q1_0_group_into, project_host_q1_0_into, project_host_q1_0_swiglu_ffn_into,
};
use lokai_runtime_abi::*;
use sha2::{Digest, Sha256};
use std::mem::{align_of, size_of};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::slice;
use std::time::Instant;

include!(concat!(env!("OUT_DIR"), "/module_build_identity.rs"));

#[cfg(target_os = "linux")]
mod tensor_touch;

#[cfg(not(feature = "row-set-runtime"))]
mod runtime;
#[cfg(feature = "row-set-runtime")]
#[path = "runtime_row_set.rs"]
mod runtime;

const MODULE_ID: &[u8] = b"lokai.model.qwen36.q1_linear.v1";
const PRIMITIVE_ID: &[u8] = b"lokai.q1_0.linear.v1";
const GROUP_PRIMITIVE_ID: &[u8] = b"lokai.q1_0.linear_group.v1";
const FFN_PRIMITIVE_ID: &[u8] = b"lokai.q1_0.swiglu_ffn.v1";
const CPU_ID: &[u8] = b"cpu";
const Q1_ID: &[u8] = b"q1_0";
const F32_ID: &[u8] = b"f32";
const WEIGHT_ROLE: &[u8] = b"weight";
const INPUT_ROLE: &[u8] = b"input";
const OUTPUT_ROLE: &[u8] = b"output";
const Q1_BLOCK_VALUES: usize = 128;
const Q1_BLOCK_BYTES: usize = 18;
const RECEIPT_MAGIC: &[u8; 8] = b"LQ1RCP01";
const GROUP_RECEIPT_MAGIC: &[u8; 8] = b"LQ1GRP01";
const FFN_RECEIPT_MAGIC: &[u8; 8] = b"LQ1FFN01";
const MAX_GROUP_PROJECTIONS: usize = 4;
const MODULE_MANIFEST: &[u8] = br#"{"schema":"lokai.primitive_module_abi.v1","abi_version":1,"module_id":"lokai.model.qwen36.q1_linear.v1","purpose":"protected_qwen_q1_projection_candidate","primitives":[{"primitive_id":"lokai.q1_0.linear.v1","backend":"cpu","memory_domain":"host","weight_storage_format":"q1_0","input_storage_format":"f32","output_storage_format":"f32"},{"primitive_id":"lokai.q1_0.linear_group.v1","backend":"cpu","memory_domain":"host","minimum_projections":1,"maximum_projections":4,"weight_storage_format":"q1_0","input_storage_format":"f32","output_storage_format":"f32","shared_input_preparation":true},{"primitive_id":"lokai.q1_0.swiglu_ffn.v1","backend":"cpu","memory_domain":"host","weight_storage_format":"q1_0","input_storage_format":"f32","output_storage_format":"f32","activation":"silu","context_owned_scratch":true,"body_lifecycle":"gate_up_activation_down"}],"qualification":{"trust_claimed":false,"promotion_claimed":false,"performance_claimed":false,"torch_used":false,"dense_weight_materialized":false}}"#;

struct HostQ1Context {
    pool: rayon::ThreadPool,
    invocation_count: u64,
    active_receipt: Option<Box<[u8]>>,
    gate_scratch: Vec<f32>,
    up_scratch: Vec<f32>,
}

impl HostQ1Context {
    fn new() -> Result<Self, rayon::ThreadPoolBuildError> {
        Ok(Self {
            pool: rayon::ThreadPoolBuilder::new()
                .thread_name(|index| format!("lokai-q1-{index}"))
                .build()?,
            invocation_count: 0,
            active_receipt: None,
            gate_scratch: Vec::new(),
            up_scratch: Vec::new(),
        })
    }
}

unsafe fn bytes_equal(value: LokaiBytesV1, expected: &[u8]) -> bool {
    value.len == expected.len() as u64
        && !value.ptr.is_null()
        && unsafe { slice::from_raw_parts(value.ptr, value.len as usize) == expected }
}

unsafe fn bytes_from_abi<'a>(value: LokaiBytesV1) -> Option<&'a [u8]> {
    if !value.is_well_formed() || value.len > usize::MAX as u64 {
        return None;
    }
    if value.len == 0 {
        return Some(&[]);
    }
    Some(unsafe { slice::from_raw_parts(value.ptr, value.len as usize) })
}

unsafe fn validate_view(
    view: &LokaiPrimitiveTensorViewV1,
    role: &[u8],
    storage: &[u8],
    access: u32,
) -> bool {
    view.is_well_formed()
        && unsafe { bytes_equal(view.role, role) }
        && unsafe { bytes_equal(view.storage_format, storage) }
        && view.memory_domain == LOKAI_PRIMITIVE_MEMORY_HOST
        && view.access_flags == access
        && view.device_ordinal == 0
}

unsafe extern "C" fn create_context(
    request: *const LokaiSessionOpenV1,
    context_out: *mut LokaiPrimitiveContextHandleV1,
) -> i32 {
    if request.is_null() || context_out.is_null() || !unsafe { (*request).is_well_formed() } {
        return LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT;
    }
    let context = match catch_unwind(AssertUnwindSafe(HostQ1Context::new)) {
        Ok(Ok(context)) => context,
        _ => return LOKAI_RUNTIME_STATUS_EXECUTION_FAILED,
    };
    unsafe { *context_out = Box::into_raw(Box::new(context)).cast() };
    LOKAI_RUNTIME_STATUS_OK
}

unsafe extern "C" fn execute_primitive(
    context: LokaiPrimitiveContextHandleV1,
    request: *const LokaiPrimitiveExecuteRequestV1,
    result_out: *mut LokaiPrimitiveExecutionResultV1,
) -> i32 {
    if context.is_null() || request.is_null() || result_out.is_null() {
        return LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT;
    }
    match catch_unwind(AssertUnwindSafe(|| unsafe {
        execute_primitive_inner(context, &*request, &mut *result_out)
    })) {
        Ok(Ok(())) => LOKAI_RUNTIME_STATUS_OK,
        Ok(Err(status)) => status,
        Err(_) => LOKAI_RUNTIME_STATUS_EXECUTION_FAILED,
    }
}

unsafe fn execute_primitive_inner(
    context: LokaiPrimitiveContextHandleV1,
    request: &LokaiPrimitiveExecuteRequestV1,
    result_out: &mut LokaiPrimitiveExecutionResultV1,
) -> Result<(), i32> {
    if !request.is_well_formed() || !unsafe { bytes_equal(request.backend_id, CPU_ID) } {
        return Err(LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT);
    }
    let single = unsafe { bytes_equal(request.primitive_id, PRIMITIVE_ID) };
    let grouped = unsafe { bytes_equal(request.primitive_id, GROUP_PRIMITIVE_ID) };
    let ffn = unsafe { bytes_equal(request.primitive_id, FFN_PRIMITIVE_ID) };
    if ffn {
        return unsafe { execute_ffn_primitive_inner(context, request, result_out) };
    }
    let projection_count = request.output_count as usize;
    if (!single && !grouped)
        || (single && (request.input_count != 2 || projection_count != 1))
        || (grouped
            && (projection_count == 0
                || projection_count > MAX_GROUP_PROJECTIONS
                || request.input_count as usize != projection_count + 1))
    {
        return Err(LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT);
    }
    let contract = unsafe { bytes_from_abi(request.execution_contract) }
        .ok_or(LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT)?;
    if sha256_bytes(contract) != request.execution_contract_sha256 {
        return Err(LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED);
    }
    let context = unsafe { &mut *context.cast::<HostQ1Context>() };
    if context.active_receipt.is_some() {
        return Err(LOKAI_RUNTIME_STATUS_EXECUTION_FAILED);
    }

    let inputs = unsafe { slice::from_raw_parts(request.inputs, request.input_count as usize) };
    let outputs =
        unsafe { slice::from_raw_parts_mut(request.outputs, request.output_count as usize) };
    let input = &inputs[projection_count];
    if !unsafe { validate_view(input, INPUT_ROLE, F32_ID, LOKAI_PRIMITIVE_ACCESS_READ) }
        || input.rank != 2
    {
        return Err(LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT);
    }

    let rows = usize::try_from(input.dims[0]).map_err(|_| LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT)?;
    let input_dim =
        usize::try_from(input.dims[1]).map_err(|_| LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT)?;
    if rows == 0 || input_dim == 0 || input_dim % Q1_BLOCK_VALUES != 0 {
        return Err(LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT);
    }
    let packed_row_bytes = input_dim
        .checked_div(Q1_BLOCK_VALUES)
        .and_then(|blocks| blocks.checked_mul(Q1_BLOCK_BYTES))
        .ok_or(LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT)?;
    let input_elements = rows
        .checked_mul(input_dim)
        .ok_or(LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT)?;
    if input.byte_len != input_elements.saturating_mul(size_of::<f32>()) as u64
        || input.strides_bytes[0] != input_dim.saturating_mul(size_of::<f32>()) as u64
        || input.strides_bytes[1] != size_of::<f32>() as u64
        || (input.data as usize) % align_of::<f32>() != 0
    {
        return Err(LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT);
    }

    let input_range = byte_range(input).ok_or(LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT)?;
    let mut output_ranges = Vec::with_capacity(projection_count);
    let mut output_dims = Vec::with_capacity(projection_count);
    let mut payload_bytes = 0usize;
    for (index, (weight, output)) in inputs[..projection_count]
        .iter()
        .zip(outputs.iter())
        .enumerate()
    {
        if !unsafe { validate_view(weight, WEIGHT_ROLE, Q1_ID, LOKAI_PRIMITIVE_ACCESS_READ) }
            || !unsafe { validate_view(output, OUTPUT_ROLE, F32_ID, LOKAI_PRIMITIVE_ACCESS_WRITE) }
            || weight.rank != 2
            || output.rank != 2
        {
            return Err(LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT);
        }
        let output_dim =
            usize::try_from(weight.dims[0]).map_err(|_| LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT)?;
        let projection_payload_bytes = packed_row_bytes
            .checked_mul(output_dim)
            .ok_or(LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT)?;
        let output_elements = rows
            .checked_mul(output_dim)
            .ok_or(LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT)?;
        if output_dim == 0
            || weight.dims[1] != input.dims[1]
            || output.dims[0] != input.dims[0]
            || output.dims[1] != weight.dims[0]
            || weight.byte_len != projection_payload_bytes as u64
            || weight.element_count != output_dim.saturating_mul(input_dim) as u64
            || weight.strides_bytes[0] != packed_row_bytes as u64
            || weight.strides_bytes[1] != 0
            || output.byte_len != output_elements.saturating_mul(size_of::<f32>()) as u64
            || output.strides_bytes[0] != output_dim.saturating_mul(size_of::<f32>()) as u64
            || output.strides_bytes[1] != size_of::<f32>() as u64
            || (output.data as usize) % align_of::<f32>() != 0
        {
            return Err(LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT);
        }
        let output_range = byte_range(output).ok_or(LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT)?;
        if ranges_overlap(input_range, output_range)
            || inputs[..projection_count].iter().any(|candidate| {
                byte_range(candidate).is_some_and(|range| ranges_overlap(range, output_range))
            })
            || output_ranges
                .iter()
                .copied()
                .any(|range| ranges_overlap(range, output_range))
        {
            let _ = index;
            return Err(LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT);
        }
        output_ranges.push(output_range);
        output_dims.push(output_dim);
        payload_bytes = payload_bytes
            .checked_add(projection_payload_bytes)
            .ok_or(LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT)?;
    }

    let input_values = unsafe { slice::from_raw_parts(input.data.cast::<f32>(), input_elements) };
    let payloads = inputs[..projection_count]
        .iter()
        .map(|weight| unsafe {
            slice::from_raw_parts(weight.data.cast::<u8>(), weight.byte_len as usize)
        })
        .collect::<Vec<_>>();
    let mut output_values = outputs
        .iter_mut()
        .map(|output| unsafe {
            slice::from_raw_parts_mut(output.data.cast::<f32>(), output.element_count as usize)
        })
        .collect::<Vec<_>>();
    let started = Instant::now();
    context
        .pool
        .install(|| {
            if single {
                project_host_q1_0_into(
                    payloads[0],
                    input_values,
                    output_values[0],
                    rows,
                    input_dim,
                    output_dims[0],
                )
            } else {
                project_host_q1_0_group_into(
                    &payloads,
                    input_values,
                    &mut output_values,
                    rows,
                    input_dim,
                    &output_dims,
                )
            }
        })
        .map_err(|_| LOKAI_RUNTIME_STATUS_EXECUTION_FAILED)?;
    let elapsed_ns = started.elapsed().as_nanos().min(u64::MAX as u128) as u64;

    context.invocation_count = context.invocation_count.saturating_add(1);
    let capture_output_sha256 =
        request.execution_flags & LOKAI_EXECUTION_FLAG_CAPTURE_OUTPUT_SHA256 != 0;
    let output_sha256 = if capture_output_sha256 {
        sha256_f32_group(&output_values)
    } else {
        [0; 32]
    };
    let receipt = if single {
        binary_receipt(
            context.invocation_count,
            elapsed_ns,
            rows,
            input_dim,
            output_dims[0],
            payload_bytes,
            capture_output_sha256,
        )
    } else {
        binary_group_receipt(
            context.invocation_count,
            elapsed_ns,
            rows,
            input_dim,
            payload_bytes,
            &output_dims,
            &output_values,
            capture_output_sha256,
        )
    };
    let receipt_sha256 = sha256_bytes(&receipt);
    let receipt_view = LokaiBytesV1 {
        ptr: receipt.as_ptr(),
        len: receipt.len() as u64,
    };
    context.active_receipt = Some(receipt);
    *result_out = LokaiPrimitiveExecutionResultV1 {
        header: LokaiAbiHeaderV1::new::<LokaiPrimitiveExecutionResultV1>(),
        status: LOKAI_RUNTIME_STATUS_OK,
        reserved_i32: 0,
        receipt: receipt_view,
        output_bytes_sha256: output_sha256,
        receipt_sha256,
        module_elapsed_ns: elapsed_ns,
        reserved: [0; 8],
    };
    Ok(())
}

unsafe fn execute_ffn_primitive_inner(
    context: LokaiPrimitiveContextHandleV1,
    request: &LokaiPrimitiveExecuteRequestV1,
    result_out: &mut LokaiPrimitiveExecutionResultV1,
) -> Result<(), i32> {
    if request.input_count != 4 || request.output_count != 1 {
        return Err(LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT);
    }
    let contract = unsafe { bytes_from_abi(request.execution_contract) }
        .ok_or(LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT)?;
    if sha256_bytes(contract) != request.execution_contract_sha256 {
        return Err(LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED);
    }
    let context = unsafe { &mut *context.cast::<HostQ1Context>() };
    if context.active_receipt.is_some() {
        return Err(LOKAI_RUNTIME_STATUS_EXECUTION_FAILED);
    }

    let inputs = unsafe { slice::from_raw_parts(request.inputs, request.input_count as usize) };
    let outputs =
        unsafe { slice::from_raw_parts_mut(request.outputs, request.output_count as usize) };
    let gate = &inputs[0];
    let up = &inputs[1];
    let down = &inputs[2];
    let input = &inputs[3];
    let output = &mut outputs[0];
    if !unsafe { validate_view(gate, WEIGHT_ROLE, Q1_ID, LOKAI_PRIMITIVE_ACCESS_READ) }
        || !unsafe { validate_view(up, WEIGHT_ROLE, Q1_ID, LOKAI_PRIMITIVE_ACCESS_READ) }
        || !unsafe { validate_view(down, WEIGHT_ROLE, Q1_ID, LOKAI_PRIMITIVE_ACCESS_READ) }
        || !unsafe { validate_view(input, INPUT_ROLE, F32_ID, LOKAI_PRIMITIVE_ACCESS_READ) }
        || !unsafe { validate_view(output, OUTPUT_ROLE, F32_ID, LOKAI_PRIMITIVE_ACCESS_WRITE) }
        || gate.rank != 2
        || up.rank != 2
        || down.rank != 2
        || input.rank != 2
        || output.rank != 2
    {
        return Err(LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT);
    }

    let rows = usize::try_from(input.dims[0]).map_err(|_| LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT)?;
    let hidden_dim =
        usize::try_from(input.dims[1]).map_err(|_| LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT)?;
    let ffn_dim =
        usize::try_from(gate.dims[0]).map_err(|_| LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT)?;
    if rows == 0
        || hidden_dim == 0
        || ffn_dim == 0
        || hidden_dim % Q1_BLOCK_VALUES != 0
        || ffn_dim % Q1_BLOCK_VALUES != 0
        || gate.dims != [ffn_dim as u64, hidden_dim as u64, 0, 0]
        || up.dims != gate.dims
        || down.dims != [hidden_dim as u64, ffn_dim as u64, 0, 0]
        || output.dims != [rows as u64, hidden_dim as u64, 0, 0]
    {
        return Err(LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT);
    }

    let gate_row_bytes = hidden_dim
        .checked_div(Q1_BLOCK_VALUES)
        .and_then(|blocks| blocks.checked_mul(Q1_BLOCK_BYTES))
        .ok_or(LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT)?;
    let down_row_bytes = ffn_dim
        .checked_div(Q1_BLOCK_VALUES)
        .and_then(|blocks| blocks.checked_mul(Q1_BLOCK_BYTES))
        .ok_or(LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT)?;
    let gate_bytes = gate_row_bytes
        .checked_mul(ffn_dim)
        .ok_or(LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT)?;
    let down_bytes = down_row_bytes
        .checked_mul(hidden_dim)
        .ok_or(LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT)?;
    let input_elements = rows
        .checked_mul(hidden_dim)
        .ok_or(LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT)?;
    let scratch_elements = rows
        .checked_mul(ffn_dim)
        .ok_or(LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT)?;
    let output_elements = input_elements;
    if gate.byte_len != gate_bytes as u64
        || up.byte_len != gate_bytes as u64
        || down.byte_len != down_bytes as u64
        || gate.element_count != ffn_dim.saturating_mul(hidden_dim) as u64
        || up.element_count != gate.element_count
        || down.element_count != hidden_dim.saturating_mul(ffn_dim) as u64
        || gate.strides_bytes[0] != gate_row_bytes as u64
        || up.strides_bytes[0] != gate_row_bytes as u64
        || down.strides_bytes[0] != down_row_bytes as u64
        || gate.strides_bytes[1] != 0
        || up.strides_bytes[1] != 0
        || down.strides_bytes[1] != 0
        || input.byte_len != input_elements.saturating_mul(size_of::<f32>()) as u64
        || output.byte_len != output_elements.saturating_mul(size_of::<f32>()) as u64
        || input.strides_bytes[0] != hidden_dim.saturating_mul(size_of::<f32>()) as u64
        || output.strides_bytes[0] != hidden_dim.saturating_mul(size_of::<f32>()) as u64
        || input.strides_bytes[1] != size_of::<f32>() as u64
        || output.strides_bytes[1] != size_of::<f32>() as u64
        || (input.data as usize) % align_of::<f32>() != 0
        || (output.data as usize) % align_of::<f32>() != 0
    {
        return Err(LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT);
    }

    let input_range = byte_range(input).ok_or(LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT)?;
    let output_range = byte_range(output).ok_or(LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT)?;
    let source_ranges = [gate, up, down]
        .iter()
        .map(|view| byte_range(view).ok_or(LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT))
        .collect::<Result<Vec<_>, _>>()?;
    if ranges_overlap(input_range, output_range)
        || source_ranges.iter().any(|range| {
            ranges_overlap(*range, input_range) || ranges_overlap(*range, output_range)
        })
    {
        return Err(LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT);
    }

    let gate_payload = unsafe { slice::from_raw_parts(gate.data.cast::<u8>(), gate_bytes) };
    let up_payload = unsafe { slice::from_raw_parts(up.data.cast::<u8>(), gate_bytes) };
    let down_payload = unsafe { slice::from_raw_parts(down.data.cast::<u8>(), down_bytes) };
    let input_values = unsafe { slice::from_raw_parts(input.data.cast::<f32>(), input_elements) };
    let output_values =
        unsafe { slice::from_raw_parts_mut(output.data.cast::<f32>(), output_elements) };
    context.gate_scratch.resize(scratch_elements, 0.0);
    context.up_scratch.resize(scratch_elements, 0.0);
    let started = Instant::now();
    {
        let pool = &context.pool;
        let gate_scratch = context.gate_scratch.as_mut_slice();
        let up_scratch = context.up_scratch.as_mut_slice();
        pool.install(|| {
            project_host_q1_0_swiglu_ffn_into(
                gate_payload,
                up_payload,
                down_payload,
                input_values,
                output_values,
                gate_scratch,
                up_scratch,
                rows,
                hidden_dim,
                ffn_dim,
            )
        })
        .map_err(|_| LOKAI_RUNTIME_STATUS_EXECUTION_FAILED)?;
    }
    let elapsed_ns = started.elapsed().as_nanos().min(u64::MAX as u128) as u64;
    context.invocation_count = context.invocation_count.saturating_add(1);
    let capture_output_sha256 =
        request.execution_flags & LOKAI_EXECUTION_FLAG_CAPTURE_OUTPUT_SHA256 != 0;
    let output_sha256 = if capture_output_sha256 {
        sha256_f32(output_values)
    } else {
        [0; 32]
    };
    let receipt = binary_ffn_receipt(
        context.invocation_count,
        elapsed_ns,
        rows,
        hidden_dim,
        ffn_dim,
        gate_bytes.saturating_mul(2).saturating_add(down_bytes),
        scratch_elements
            .saturating_mul(size_of::<f32>())
            .saturating_mul(2),
        capture_output_sha256,
    );
    let receipt_sha256 = sha256_bytes(&receipt);
    let receipt_view = LokaiBytesV1 {
        ptr: receipt.as_ptr(),
        len: receipt.len() as u64,
    };
    context.active_receipt = Some(receipt);
    *result_out = LokaiPrimitiveExecutionResultV1 {
        header: LokaiAbiHeaderV1::new::<LokaiPrimitiveExecutionResultV1>(),
        status: LOKAI_RUNTIME_STATUS_OK,
        reserved_i32: 0,
        receipt: receipt_view,
        output_bytes_sha256: output_sha256,
        receipt_sha256,
        module_elapsed_ns: elapsed_ns,
        reserved: [0; 8],
    };
    Ok(())
}

fn byte_range(view: &LokaiPrimitiveTensorViewV1) -> Option<(usize, usize)> {
    let start = view.data as usize;
    let len = usize::try_from(view.byte_len).ok()?;
    let end = start.checked_add(len)?;
    Some((start, end))
}

fn ranges_overlap(left: (usize, usize), right: (usize, usize)) -> bool {
    left.0 < right.1 && right.0 < left.1
}

fn binary_receipt(
    invocation_count: u64,
    elapsed_ns: u64,
    rows: usize,
    input_dim: usize,
    output_dim: usize,
    payload_bytes: usize,
    capture_output_sha256: bool,
) -> Box<[u8]> {
    let mut receipt = [0u8; 64];
    receipt[0..8].copy_from_slice(RECEIPT_MAGIC);
    receipt[8..16].copy_from_slice(&invocation_count.to_le_bytes());
    receipt[16..24].copy_from_slice(&elapsed_ns.to_le_bytes());
    receipt[24..32].copy_from_slice(&(rows as u64).to_le_bytes());
    receipt[32..40].copy_from_slice(&(input_dim as u64).to_le_bytes());
    receipt[40..48].copy_from_slice(&(output_dim as u64).to_le_bytes());
    receipt[48..56].copy_from_slice(&(payload_bytes as u64).to_le_bytes());
    // Flags: exact packed source, caller-owned output, no Torch, no dense weight,
    // and optionally an audited output digest.
    let flags = 0x0fu64 | if capture_output_sha256 { 0x10 } else { 0 };
    receipt[56..64].copy_from_slice(&flags.to_le_bytes());
    Box::new(receipt)
}

#[allow(clippy::too_many_arguments)]
fn binary_group_receipt(
    invocation_count: u64,
    elapsed_ns: u64,
    rows: usize,
    input_dim: usize,
    payload_bytes: usize,
    output_dims: &[usize],
    outputs: &[&mut [f32]],
    capture_output_sha256: bool,
) -> Box<[u8]> {
    let mut receipt = vec![0u8; 64 + output_dims.len() * 40];
    receipt[0..8].copy_from_slice(GROUP_RECEIPT_MAGIC);
    receipt[8..16].copy_from_slice(&invocation_count.to_le_bytes());
    receipt[16..24].copy_from_slice(&elapsed_ns.to_le_bytes());
    receipt[24..32].copy_from_slice(&(rows as u64).to_le_bytes());
    receipt[32..40].copy_from_slice(&(input_dim as u64).to_le_bytes());
    receipt[40..48].copy_from_slice(&(output_dims.len() as u64).to_le_bytes());
    receipt[48..56].copy_from_slice(&(payload_bytes as u64).to_le_bytes());
    let flags = 0x2fu64 | if capture_output_sha256 { 0x10 } else { 0 };
    receipt[56..64].copy_from_slice(&flags.to_le_bytes());
    for (index, (output_dim, output)) in output_dims.iter().zip(outputs.iter()).enumerate() {
        let start = 64 + index * 40;
        receipt[start..start + 8].copy_from_slice(&(*output_dim as u64).to_le_bytes());
        if capture_output_sha256 {
            receipt[start + 8..start + 40].copy_from_slice(&sha256_f32(output));
        }
    }
    receipt.into_boxed_slice()
}

#[allow(clippy::too_many_arguments)]
fn binary_ffn_receipt(
    invocation_count: u64,
    elapsed_ns: u64,
    rows: usize,
    hidden_dim: usize,
    ffn_dim: usize,
    payload_bytes: usize,
    scratch_bytes: usize,
    capture_output_sha256: bool,
) -> Box<[u8]> {
    let mut receipt = [0u8; 80];
    receipt[0..8].copy_from_slice(FFN_RECEIPT_MAGIC);
    receipt[8..16].copy_from_slice(&invocation_count.to_le_bytes());
    receipt[16..24].copy_from_slice(&elapsed_ns.to_le_bytes());
    receipt[24..32].copy_from_slice(&(rows as u64).to_le_bytes());
    receipt[32..40].copy_from_slice(&(hidden_dim as u64).to_le_bytes());
    receipt[40..48].copy_from_slice(&(ffn_dim as u64).to_le_bytes());
    receipt[48..56].copy_from_slice(&(payload_bytes as u64).to_le_bytes());
    receipt[56..64].copy_from_slice(&(scratch_bytes as u64).to_le_bytes());
    // Exact packed sources, caller-owned input/output, context-owned reusable
    // scratch, no Torch, no dense weights, and one complete FFN lifecycle.
    let flags = 0x7fu64 | if capture_output_sha256 { 0x80 } else { 0 };
    receipt[64..72].copy_from_slice(&flags.to_le_bytes());
    receipt[72..80].copy_from_slice(&3u64.to_le_bytes());
    Box::new(receipt)
}

unsafe extern "C" fn release_result(
    context: LokaiPrimitiveContextHandleV1,
    result: *mut LokaiPrimitiveExecutionResultV1,
) {
    if !context.is_null() {
        unsafe {
            (*context.cast::<HostQ1Context>()).active_receipt = None;
        }
    }
    if !result.is_null() {
        unsafe {
            *result = LokaiPrimitiveExecutionResultV1::empty();
        }
    }
}

unsafe extern "C" fn destroy_context(context: LokaiPrimitiveContextHandleV1) {
    if !context.is_null() {
        drop(unsafe { Box::from_raw(context.cast::<HostQ1Context>()) });
    }
}

unsafe extern "C" fn query_manifest(manifest_out: *mut LokaiBytesV1) -> i32 {
    if manifest_out.is_null() {
        return LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT;
    }
    unsafe {
        *manifest_out = LokaiBytesV1 {
            ptr: MODULE_MANIFEST.as_ptr(),
            len: MODULE_MANIFEST.len() as u64,
        };
    }
    LOKAI_RUNTIME_STATUS_OK
}

fn sha256_bytes(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

fn sha256_f32(values: &[f32]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    for value in values {
        hasher.update(value.to_bits().to_le_bytes());
    }
    hasher.finalize().into()
}

fn sha256_f32_group(outputs: &[&mut [f32]]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    for output in outputs {
        for value in output.iter() {
            hasher.update(value.to_bits().to_le_bytes());
        }
    }
    hasher.finalize().into()
}

static mut MODULE: LokaiPrimitiveModuleV1 = LokaiPrimitiveModuleV1 {
    header: LokaiAbiHeaderV1::new::<LokaiPrimitiveModuleV1>(),
    module_kind_flags: LOKAI_MODULE_KIND_PRIMITIVE_PROVIDER | LOKAI_MODULE_TRUST_REQUIRES_SANDBOX,
    module_id: LokaiBytesV1 {
        ptr: MODULE_ID.as_ptr(),
        len: MODULE_ID.len() as u64,
    },
    module_build_sha256: MODULE_BUILD_SHA256,
    create_context: Some(create_context),
    execute_primitive: Some(execute_primitive),
    release_result: Some(release_result),
    destroy_context: Some(destroy_context),
    query_manifest: Some(query_manifest),
    reserved: [0; 8],
};

#[no_mangle]
pub extern "C" fn lokai_primitive_module_v1(
    host_abi_version: u32,
) -> *const LokaiPrimitiveModuleV1 {
    if host_abi_version != LOKAI_RUNTIME_ABI_VERSION_V1 {
        return ptr::null();
    }
    ptr::addr_of!(MODULE)
}
