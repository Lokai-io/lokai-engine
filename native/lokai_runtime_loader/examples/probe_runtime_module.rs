use lokai_runtime_abi::{
    LokaiAbiHeaderV1, LokaiBytesV1, LokaiExecuteRequestV1, LokaiSessionCancelV1,
    LokaiSessionOpenV1, LokaiTokenRowsV1, LOKAI_RUNTIME_STATUS_CANCELLED,
};
use lokai_runtime_loader::{load_runtime_module, LoaderError};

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
    let module = load_runtime_module(&artifact, &expected_sha256)?;

    let request_id = b"loader-smoke";
    let model_id = b"mock";
    let backend_id = b"cpu";
    let payload = b"fixture";
    let phase_a = b"sealed-phase-a";
    let open = LokaiSessionOpenV1 {
        header: LokaiAbiHeaderV1::new::<LokaiSessionOpenV1>(),
        request_id: bytes(request_id),
        model_id: bytes(model_id),
        backend_id: bytes(backend_id),
        runtime_payload_handle: bytes(payload),
        sealed_phase_a_contract: bytes(phase_a),
        sealed_phase_a_contract_sha256: [0; 32],
        phase_a_epoch: 1,
        module_policy_flags: 0,
        reserved: [0; 8],
    };
    let mut session = module.into_owned_session(&open)?;

    let token_ids = [11u32, 22, 33];
    let row_offsets = [0u64];
    let work = b"sealed-work";
    let execute = LokaiExecuteRequestV1 {
        header: LokaiAbiHeaderV1::new::<LokaiExecuteRequestV1>(),
        input: LokaiTokenRowsV1 {
            token_ids: token_ids.as_ptr(),
            token_count: token_ids.len() as u64,
            row_offsets: row_offsets.as_ptr(),
            row_count: 1,
            reserved: 0,
        },
        requested_steps: 1,
        maximum_steps: 8,
        topk_trace_width: 2,
        reserved_u32: 0,
        execution_flags: 0,
        work_unit_contract: bytes(work),
        work_unit_contract_sha256: [0; 32],
        reserved: [0; 8],
    };
    let result = session.execute(&execute)?;
    let second = session.execute(&execute)?;
    if second.output_token_ids != result.output_token_ids {
        return Err("warm owned session changed the token result".into());
    }
    let cancellation = session.cancellation_handle()?;
    let cancel_result = std::thread::scope(|scope| {
        scope
            .spawn(move || {
                let cancel_reason = b"loader-smoke-complete";
                let cancel = LokaiSessionCancelV1 {
                    header: LokaiAbiHeaderV1::new::<LokaiSessionCancelV1>(),
                    reason: bytes(cancel_reason),
                    cancellation_epoch: 1,
                    flags: 0,
                    reserved: [0; 4],
                };
                cancellation.cancel(&cancel)
            })
            .join()
            .map_err(|_| "cancellation thread panicked")
    });
    cancel_result??;
    let post_cancel_rejected = matches!(
        session.execute(&execute),
        Err(LoaderError::SessionExecuteFailed(
            LOKAI_RUNTIME_STATUS_CANCELLED
        ))
    );
    if !post_cancel_rejected {
        return Err("post-cancel execution was not rejected".into());
    }
    let inspection = session.inspection();
    println!(
        "module_id={} sha256={} status={} tokens={:?} receipt_bytes={} warm_executions=2 full_glass_box={} cancellation_supported={} post_cancel_rejected={}",
        inspection.module_id,
        inspection.artifact_sha256,
        result.status,
        result.output_token_ids,
        result.receipt.len(),
        inspection.claims_full_glass_box_capabilities,
        inspection.cancellation_supported,
        post_cancel_rejected,
    );
    Ok(())
}
