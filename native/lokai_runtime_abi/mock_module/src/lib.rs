use lokai_runtime_abi::*;
use std::ptr;
use std::slice;
use std::sync::atomic::{AtomicU64, Ordering};

const MODULE_ID: &[u8] = b"lokai.mock.echo.v1";
// Stable source identity for the public v0.1.0 fixture. The governed host
// rejects all-zero build identities before opening a session.
const MODULE_BUILD_SHA256: [u8; 32] = [
    0x0b, 0x95, 0xf2, 0x14, 0xc9, 0x1f, 0xbb, 0xc4, 0xf0, 0x51, 0xd7, 0x15, 0x1e, 0x01, 0xcc, 0x2c,
    0x07, 0x85, 0x74, 0x9c, 0x2b, 0x99, 0x6e, 0xce, 0xc6, 0xe7, 0x90, 0x07, 0x94, 0xe6, 0xfa, 0x62,
];
const MODULE_MANIFEST: &[u8] = br#"{"schema":"lokai.runtime_module_abi.v1","abi_version":1,"module_id":"lokai.mock.echo.v1","purpose":"abi_smoke_only","cancellation":{"symbol":"lokai_runtime_cancel_session_v1","sticky":true,"epoch_bound":true},"execution_assurance":{"classification":"compatibility_fixture_not_runtime","full_lokai_trusted_runtime_claimed":false}}"#;
const RECEIPT: &[u8] = br#"{"schema":"lokai.runtime_module_receipt.v1","status":"completed","authority":"sealed_phase_a_contract"}"#;

#[derive(Default)]
struct MockSession {
    output_tokens: Vec<u32>,
    output_row_offsets: Vec<u64>,
    cancellation_epoch: AtomicU64,
}

unsafe extern "C" fn create_session(
    request: *const LokaiSessionOpenV1,
    session_out: *mut LokaiSessionHandleV1,
) -> i32 {
    if request.is_null() || session_out.is_null() || !unsafe { (*request).is_well_formed() } {
        return LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT;
    }
    let session = Box::new(MockSession::default());
    unsafe {
        *session_out = Box::into_raw(session).cast();
    }
    LOKAI_RUNTIME_STATUS_OK
}

unsafe extern "C" fn execute_session(
    session: LokaiSessionHandleV1,
    request: *const LokaiExecuteRequestV1,
    result_out: *mut LokaiExecutionResultV1,
) -> i32 {
    if session.is_null()
        || request.is_null()
        || result_out.is_null()
        || !unsafe { (*request).is_well_formed() }
    {
        return LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT;
    }
    let state = unsafe { &mut *session.cast::<MockSession>() };
    let request = unsafe { &*request };
    if state.cancellation_epoch.load(Ordering::Acquire) > 0 {
        return LOKAI_RUNTIME_STATUS_CANCELLED;
    }
    state.output_tokens.clear();
    state.output_row_offsets.clear();
    if request.input.token_count > 0 {
        let input = unsafe {
            slice::from_raw_parts(request.input.token_ids, request.input.token_count as usize)
        };
        state.output_tokens.extend_from_slice(input);
    }
    if request.input.row_count > 0 {
        let offsets = unsafe {
            slice::from_raw_parts(request.input.row_offsets, request.input.row_count as usize)
        };
        state.output_row_offsets.extend_from_slice(offsets);
    }
    let mut extensions = [0u64; 8];
    if !state.output_row_offsets.is_empty() {
        extensions[0] = LOKAI_EXECUTION_RESULT_EXT_OUTPUT_ROW_OFFSETS_V1;
        extensions[3] = state.output_row_offsets.as_ptr() as usize as u64;
        extensions[4] = state.output_row_offsets.len() as u64;
    }
    unsafe {
        *result_out = LokaiExecutionResultV1 {
            header: LokaiAbiHeaderV1::new::<LokaiExecutionResultV1>(),
            status: LOKAI_RUNTIME_STATUS_OK,
            reserved_i32: 0,
            output_token_ids: state.output_tokens.as_ptr(),
            output_token_count: state.output_tokens.len() as u64,
            receipt: LokaiBytesV1 {
                ptr: RECEIPT.as_ptr(),
                len: RECEIPT.len() as u64,
            },
            generated_token_ids_sha256: [0; 32],
            receipt_sha256: [0; 32],
            module_elapsed_ns: 0,
            reserved: extensions,
        };
    }
    LOKAI_RUNTIME_STATUS_OK
}

unsafe extern "C" fn release_result(
    session: LokaiSessionHandleV1,
    result: *mut LokaiExecutionResultV1,
) {
    if !session.is_null() {
        unsafe { &mut *session.cast::<MockSession>() }
            .output_tokens
            .clear();
        unsafe { &mut *session.cast::<MockSession>() }
            .output_row_offsets
            .clear();
    }
    if !result.is_null() {
        unsafe {
            *result = LokaiExecutionResultV1::empty();
        }
    }
}

unsafe extern "C" fn destroy_session(session: LokaiSessionHandleV1) {
    if !session.is_null() {
        drop(unsafe { Box::from_raw(session.cast::<MockSession>()) });
    }
}

#[no_mangle]
pub unsafe extern "C" fn lokai_runtime_cancel_session_v1(
    session: LokaiSessionHandleV1,
    request: *const LokaiSessionCancelV1,
) -> i32 {
    if session.is_null() || request.is_null() || !unsafe { (*request).is_well_formed() } {
        return LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT;
    }
    let state = unsafe { &mut *session.cast::<MockSession>() };
    let epoch = unsafe { (*request).cancellation_epoch };
    match state
        .cancellation_epoch
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |current| {
            (epoch >= current).then_some(epoch)
        }) {
        Ok(_) => LOKAI_RUNTIME_STATUS_OK,
        Err(_) => LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED,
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

static mut MODULE: LokaiRuntimeModuleV1 = LokaiRuntimeModuleV1 {
    header: LokaiAbiHeaderV1::new::<LokaiRuntimeModuleV1>(),
    module_kind_flags: LOKAI_MODULE_KIND_MODEL_EXECUTOR
        | LOKAI_MODULE_TRUST_REQUIRES_SANDBOX
        | LOKAI_MODULE_CAP_LIVE_REPAIR_CONTROL,
    module_id: LokaiBytesV1 {
        ptr: MODULE_ID.as_ptr(),
        len: MODULE_ID.len() as u64,
    },
    module_build_sha256: MODULE_BUILD_SHA256,
    create_session: Some(create_session),
    execute_session: Some(execute_session),
    release_result: Some(release_result),
    destroy_session: Some(destroy_session),
    query_manifest: Some(query_manifest),
    reserved: [0; 8],
};

#[no_mangle]
#[allow(unused_unsafe)]
pub extern "C" fn lokai_runtime_module_v1(host_abi_version: u32) -> *const LokaiRuntimeModuleV1 {
    if host_abi_version != LOKAI_RUNTIME_ABI_VERSION_V1 {
        return ptr::null();
    }
    unsafe { ptr::addr_of!(MODULE) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn governed_fixture_has_a_nonzero_build_identity() {
        assert_ne!(MODULE_BUILD_SHA256, [0; 32]);
    }
}
