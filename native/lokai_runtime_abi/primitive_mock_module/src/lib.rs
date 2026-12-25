use lokai_runtime_abi::*;
use std::ptr;
use std::slice;

const MODULE_ID: &[u8] = b"lokai.reference.f32_linear.v1";
const PRIMITIVE_ID: &[u8] = b"lokai.f32.linear.v1";
const CPU_ID: &[u8] = b"cpu";
const F32_ID: &[u8] = b"f32";
const WEIGHT_ROLE: &[u8] = b"weight";
const INPUT_ROLE: &[u8] = b"input";
const OUTPUT_ROLE: &[u8] = b"output";
const MODULE_MANIFEST: &[u8] = br#"{"schema":"lokai.primitive_module_abi.v1","abi_version":1,"module_id":"lokai.reference.f32_linear.v1","purpose":"primitive_abi_conformance_only","primitives":[{"primitive_id":"lokai.f32.linear.v1","backend":"cpu","memory_domain":"host","storage_format":"f32"}],"qualification":{"trust_claimed":false,"promotion_claimed":false,"performance_claimed":false,"cuda_device_buffers":false,"vulkan_buffers":false}}"#;
const RECEIPT: &[u8] = br#"{"schema":"lokai.primitive_execution_receipt.v1","status":"completed","primitive_id":"lokai.f32.linear.v1","backend":"cpu","memory_domain":"host","storage_format":"f32","output_hash_claimed":false}"#;

#[derive(Default)]
struct PrimitiveContext {
    invocation_count: u64,
}

unsafe fn bytes_equal(value: LokaiBytesV1, expected: &[u8]) -> bool {
    if value.len != expected.len() as u64 || value.ptr.is_null() {
        return false;
    }
    unsafe { slice::from_raw_parts(value.ptr, value.len as usize) == expected }
}

unsafe fn validate_view(view: &LokaiPrimitiveTensorViewV1, role: &[u8], access: u32) -> bool {
    view.is_well_formed()
        && unsafe { bytes_equal(view.role, role) }
        && unsafe { bytes_equal(view.storage_format, F32_ID) }
        && view.memory_domain == LOKAI_PRIMITIVE_MEMORY_HOST
        && view.access_flags == access
        && view.device_ordinal == 0
        && view.byte_len == view.element_count.saturating_mul(4)
}

unsafe extern "C" fn create_context(
    request: *const LokaiSessionOpenV1,
    context_out: *mut LokaiPrimitiveContextHandleV1,
) -> i32 {
    if request.is_null() || context_out.is_null() || !unsafe { (*request).is_well_formed() } {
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
    {
        return LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT;
    }
    let inputs = unsafe { slice::from_raw_parts(request.inputs, 2) };
    let outputs = unsafe { slice::from_raw_parts_mut(request.outputs, 1) };
    let weight = &inputs[0];
    let input = &inputs[1];
    let output = &mut outputs[0];
    if !unsafe { validate_view(weight, WEIGHT_ROLE, LOKAI_PRIMITIVE_ACCESS_READ) }
        || !unsafe { validate_view(input, INPUT_ROLE, LOKAI_PRIMITIVE_ACCESS_READ) }
        || !unsafe { validate_view(output, OUTPUT_ROLE, LOKAI_PRIMITIVE_ACCESS_WRITE) }
        || weight.rank != 2
        || input.rank != 1
        || output.rank != 1
        || weight.dims[1] != input.dims[0]
        || weight.dims[0] != output.dims[0]
        || weight.strides_bytes[1] != 4
        || weight.strides_bytes[0] != weight.dims[1].saturating_mul(4)
        || input.strides_bytes[0] != 4
        || output.strides_bytes[0] != 4
    {
        return LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT;
    }

    let rows = weight.dims[0] as usize;
    let columns = weight.dims[1] as usize;
    let weights = unsafe { slice::from_raw_parts(weight.data.cast::<f32>(), rows * columns) };
    let inputs = unsafe { slice::from_raw_parts(input.data.cast::<f32>(), columns) };
    let outputs = unsafe { slice::from_raw_parts_mut(output.data.cast::<f32>(), rows) };
    for row in 0..rows {
        let mut sum = 0.0f32;
        for column in 0..columns {
            sum += weights[row * columns + column] * inputs[column];
        }
        outputs[row] = sum;
    }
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
            output_bytes_sha256: [0; 32],
            receipt_sha256: [0; 32],
            module_elapsed_ns: 0,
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
        unsafe {
            *result = LokaiPrimitiveExecutionResultV1::empty();
        }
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
#[allow(unused_unsafe)]
pub extern "C" fn lokai_primitive_module_v1(
    host_abi_version: u32,
) -> *const LokaiPrimitiveModuleV1 {
    if host_abi_version != LOKAI_RUNTIME_ABI_VERSION_V1 {
        return ptr::null();
    }
    unsafe { ptr::addr_of!(MODULE) }
}
