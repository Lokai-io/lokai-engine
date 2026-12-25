use lokai_quant_dispatch::{project_packed_batch, PackedFormat, PackedMatrix};
use lokai_runtime_abi::*;
use sha2::{Digest, Sha256};
use std::ptr;
use std::slice;
use std::str::FromStr;
use std::time::Instant;

const MODULE_ID: &[u8] = b"lokai.reference.packed_linear.cpu.v1";
const PRIMITIVE_ID: &[u8] = b"lokai.packed.linear.cpu.v1";
const CPU_ID: &[u8] = b"cpu";
const F32_ID: &[u8] = b"f32";
const WEIGHT_ROLE: &[u8] = b"weight";
const INPUT_ROLE: &[u8] = b"input";
const OUTPUT_ROLE: &[u8] = b"output";
const RECEIPT: &[u8] = br#"{"schema":"lokai.packed-quant-projection-receipt.v1","status":"completed","primitive_id":"lokai.packed.linear.cpu.v1","backend":"cpu","memory_domain":"host","dense_weight_materialized":false,"trust_claimed":false,"promotion_claimed":false}"#;
const MODULE_MANIFEST: &[u8] = br#"{"schema":"lokai.primitive_module_abi.v1","abi_version":1,"module_id":"lokai.reference.packed_linear.cpu.v1","purpose":"public_packed_quant_extension_reference","primitives":[{"primitive_id":"lokai.packed.linear.cpu.v1","backend":"cpu","memory_domain":"host","weight_storage_formats":["f32","f16","bf16","q2_0","q3_k","q4_k","q5_k","q6_k","iq4_nl","iq4_xs","q4_0","q5_0","q8_0"],"input_storage_format":"f32","output_storage_format":"f32","batched_rows":true,"dense_weight_materialized":false}],"qualification":{"trust_claimed":false,"promotion_claimed":false,"performance_claimed":false,"torch_used":false}}"#;

#[derive(Default)]
struct PrimitiveContext {
    invocation_count: u64,
}

unsafe fn bytes<'a>(value: LokaiBytesV1) -> Option<&'a [u8]> {
    if !value.is_well_formed() {
        return None;
    }
    Some(if value.len == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(value.ptr, usize::try_from(value.len).ok()?) }
    })
}

unsafe fn bytes_equal(value: LokaiBytesV1, expected: &[u8]) -> bool {
    unsafe { bytes(value) }.is_some_and(|actual| actual == expected)
}

unsafe fn validate_host_view(view: &LokaiPrimitiveTensorViewV1, role: &[u8], access: u32) -> bool {
    view.is_well_formed()
        && unsafe { bytes_equal(view.role, role) }
        && view.memory_domain == LOKAI_PRIMITIVE_MEMORY_HOST
        && view.access_flags == access
        && view.device_ordinal == 0
        && view.reserved.iter().all(|value| *value == 0)
}

unsafe extern "C" fn create_context(
    request: *const LokaiSessionOpenV1,
    context_out: *mut LokaiPrimitiveContextHandleV1,
) -> i32 {
    if request.is_null()
        || context_out.is_null()
        || !unsafe { (*request).is_well_formed() }
        || !unsafe { (*request).reserved.iter().all(|value| *value == 0) }
    {
        return LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT;
    }
    unsafe {
        *context_out = Box::into_raw(Box::new(PrimitiveContext::default())).cast();
    }
    LOKAI_RUNTIME_STATUS_OK
}

unsafe extern "C" fn execute_primitive(
    context: LokaiPrimitiveContextHandleV1,
    request: *const LokaiPrimitiveExecuteRequestV1,
    result_out: *mut LokaiPrimitiveExecutionResultV1,
) -> i32 {
    if context.is_null()
        || request.is_null()
        || result_out.is_null()
        || !unsafe { (*request).is_well_formed() }
    {
        return LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT;
    }
    let request = unsafe { &*request };
    if !unsafe { bytes_equal(request.primitive_id, PRIMITIVE_ID) }
        || !unsafe { bytes_equal(request.backend_id, CPU_ID) }
        || request.input_count != 2
        || request.output_count != 1
        || request.reserved.iter().any(|value| *value != 0)
    {
        return LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT;
    }
    let Some(contract) = (unsafe { bytes(request.execution_contract) }) else {
        return LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT;
    };
    let contract_hash: [u8; 32] = Sha256::digest(contract).into();
    if contract_hash != request.execution_contract_sha256 {
        return LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED;
    }

    let inputs = unsafe { slice::from_raw_parts(request.inputs, 2) };
    let outputs = unsafe { slice::from_raw_parts_mut(request.outputs, 1) };
    let weight = &inputs[0];
    let input = &inputs[1];
    let output = &mut outputs[0];
    if !unsafe { validate_host_view(weight, WEIGHT_ROLE, LOKAI_PRIMITIVE_ACCESS_READ) }
        || !unsafe { validate_host_view(input, INPUT_ROLE, LOKAI_PRIMITIVE_ACCESS_READ) }
        || !unsafe { validate_host_view(output, OUTPUT_ROLE, LOKAI_PRIMITIVE_ACCESS_WRITE) }
        || !unsafe { bytes_equal(input.storage_format, F32_ID) }
        || !unsafe { bytes_equal(output.storage_format, F32_ID) }
        || weight.rank != 2
        || input.rank != 2
        || output.rank != 2
        || weight.dims[1] != input.dims[1]
        || weight.dims[0] != output.dims[1]
        || input.dims[0] != output.dims[0]
        || input.byte_len != input.element_count.saturating_mul(4)
        || output.byte_len != output.element_count.saturating_mul(4)
        || input.strides_bytes[1] != 4
        || input.strides_bytes[0] != input.dims[1].saturating_mul(4)
        || output.strides_bytes[1] != 4
        || output.strides_bytes[0] != output.dims[1].saturating_mul(4)
    {
        return LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT;
    }

    let Some(format_name) = (unsafe { bytes(weight.storage_format) }) else {
        return LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT;
    };
    let Ok(format_name) = std::str::from_utf8(format_name) else {
        return LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT;
    };
    let Ok(format) = PackedFormat::from_str(format_name) else {
        return LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT;
    };
    let (Ok(batch), Ok(input_dim), Ok(output_dim), Ok(weight_bytes)) = (
        usize::try_from(input.dims[0]),
        usize::try_from(input.dims[1]),
        usize::try_from(output.dims[1]),
        usize::try_from(weight.byte_len),
    ) else {
        return LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT;
    };
    let (Some(input_count), Some(output_count)) =
        (batch.checked_mul(input_dim), batch.checked_mul(output_dim))
    else {
        return LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT;
    };
    let input_values = unsafe { slice::from_raw_parts(input.data.cast::<f32>(), input_count) };
    let packed = unsafe { slice::from_raw_parts(weight.data.cast::<u8>(), weight_bytes) };
    let started = Instant::now();
    let Ok(projected) = project_packed_batch(
        PackedMatrix {
            format,
            payload: packed,
            input_dim,
            output_dim,
        },
        input_values,
        batch,
    ) else {
        return LOKAI_RUNTIME_STATUS_EXECUTION_FAILED;
    };
    let output_values =
        unsafe { slice::from_raw_parts_mut(output.data.cast::<f32>(), output_count) };
    if output_values.len() != projected.len() {
        return LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT;
    }
    output_values.copy_from_slice(&projected);
    let elapsed_ns = started.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64;
    let output_hash: [u8; 32] =
        if request.execution_flags & LOKAI_EXECUTION_FLAG_CAPTURE_OUTPUT_SHA256 != 0 {
            let mut hasher = Sha256::new();
            for value in output_values {
                hasher.update(value.to_bits().to_le_bytes());
            }
            hasher.finalize().into()
        } else {
            [0; 32]
        };
    let receipt_hash: [u8; 32] = Sha256::digest(RECEIPT).into();
    unsafe {
        (*context.cast::<PrimitiveContext>()).invocation_count += 1;
        *result_out = LokaiPrimitiveExecutionResultV1 {
            header: LokaiAbiHeaderV1::new::<LokaiPrimitiveExecutionResultV1>(),
            status: LOKAI_RUNTIME_STATUS_OK,
            reserved_i32: 0,
            receipt: LokaiBytesV1 {
                ptr: RECEIPT.as_ptr(),
                len: RECEIPT.len() as u64,
            },
            output_bytes_sha256: output_hash,
            receipt_sha256: receipt_hash,
            module_elapsed_ns: elapsed_ns,
            reserved: [0; 8],
        };
    }
    LOKAI_RUNTIME_STATUS_OK
}

unsafe extern "C" fn release_result(
    _context: LokaiPrimitiveContextHandleV1,
    result: *mut LokaiPrimitiveExecutionResultV1,
) {
    if !result.is_null() {
        unsafe { *result = LokaiPrimitiveExecutionResultV1::empty() };
    }
}

unsafe extern "C" fn destroy_context(context: LokaiPrimitiveContextHandleV1) {
    if !context.is_null() {
        drop(unsafe { Box::from_raw(context.cast::<PrimitiveContext>()) });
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

static mut MODULE: LokaiPrimitiveModuleV1 = LokaiPrimitiveModuleV1 {
    header: LokaiAbiHeaderV1::new::<LokaiPrimitiveModuleV1>(),
    module_kind_flags: LOKAI_MODULE_KIND_PRIMITIVE_PROVIDER | LOKAI_MODULE_TRUST_REQUIRES_SANDBOX,
    module_id: LokaiBytesV1 {
        ptr: MODULE_ID.as_ptr(),
        len: MODULE_ID.len() as u64,
    },
    module_build_sha256: [0; 32],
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
