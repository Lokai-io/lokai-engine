use lokai_runtime_abi::{
    LokaiAbiHeaderV1, LokaiBorrowedDeviceLeaseV1, LokaiBytesV1, LokaiExecutionPlanBufferV1,
    LokaiExecutionPlanNodeV1, LokaiModelExecutionPlanV1, LokaiSessionOpenV1,
    LOKAI_DEVICE_LEASE_SIGNAL_EPOCH, LOKAI_DEVICE_LEASE_SUBMIT_COMPUTE,
    LOKAI_DEVICE_LEASE_SUBMIT_TRANSFER, LOKAI_DEVICE_LEASE_WAIT_EPOCH,
    LOKAI_PLAN_BUFFER_CLASS_ACTIVATION, LOKAI_PLAN_BUFFER_CLASS_OUTPUT,
    LOKAI_PLAN_BUFFER_CLASS_SOURCE, LOKAI_PLAN_BUFFER_EXTERNAL_INPUT,
    LOKAI_PLAN_BUFFER_OWNER_HOST_BORROWED, LOKAI_PLAN_BUFFER_PERSISTENT,
    LOKAI_PLAN_NODE_DETERMINISTIC, LOKAI_PLAN_NODE_EMIT_EXACT_RECEIPT, LOKAI_PRIMITIVE_ACCESS_READ,
    LOKAI_PRIMITIVE_ACCESS_WRITE, LOKAI_PRIMITIVE_MEMORY_HOST,
};
use lokai_runtime_loader::{
    builtin_host_f32_linear, execute_host_f32_linear_island, load_primitive_module,
    validate_model_execution_plan, LoaderError, ModelExecutionPlanAdmissionReceipt,
    ModelExecutionPlanPolicy, PrimitiveAdmissionPolicy, PrimitiveFallbackMode,
};
use sha2::{Digest, Sha256};
use std::ptr;

fn bytes(value: &[u8]) -> LokaiBytesV1 {
    LokaiBytesV1 {
        ptr: value.as_ptr(),
        len: value.len() as u64,
    }
}

fn parse_sha256(value: &str) -> Result<[u8; 32], Box<dyn std::error::Error>> {
    if value.len() != 64 || !value.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err("execution-plan digest must be 64 hexadecimal characters".into());
    }
    let mut digest = [0u8; 32];
    for (index, byte) in digest.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&value[index * 2..index * 2 + 2], 16)?;
    }
    if digest.iter().all(|byte| *byte == 0) {
        return Err("execution-plan digest cannot be zero".into());
    }
    Ok(digest)
}

fn sha256_text(value: &str) -> [u8; 32] {
    Sha256::digest(value.as_bytes()).into()
}

fn hex_digest(value: &[u8; 32]) -> String {
    value.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[allow(clippy::too_many_arguments)]
fn plan_buffer(
    buffer_id: u64,
    role: &'static [u8],
    byte_len: u64,
    element_count: u64,
    dims: [u64; 4],
    strides_bytes: [u64; 4],
    access_flags: u32,
    lifecycle_flags: u64,
    first_epoch: u64,
    last_epoch: u64,
    source_identity_sha256: [u8; 32],
) -> LokaiExecutionPlanBufferV1 {
    LokaiExecutionPlanBufferV1 {
        header: LokaiAbiHeaderV1::new::<LokaiExecutionPlanBufferV1>(),
        buffer_id,
        role: bytes(role),
        storage_format: bytes(b"f32"),
        numeric_contract_id: bytes(b"lokai.numeric.f32.v1"),
        byte_len,
        element_count,
        rank: 2,
        memory_domain: LOKAI_PRIMITIVE_MEMORY_HOST,
        access_flags,
        device_ordinal: 0,
        lifecycle_flags,
        first_epoch,
        last_epoch,
        dims,
        strides_bytes,
        source_identity_sha256,
        reserved: [0; 4],
    }
}

#[allow(clippy::too_many_arguments)]
fn validate_projection_plan(
    backend_id: &str,
    rows: usize,
    cols: usize,
    plan_sha256: [u8; 32],
    approved_plan_sha256: [u8; 32],
    model_config_sha256: [u8; 32],
    tensor_map_sha256: [u8; 32],
    execution_contract_sha256: [u8; 32],
    source_identity_sha256: [u8; 32],
) -> Result<(ModelExecutionPlanAdmissionReceipt, [u8; 32]), Box<dyn std::error::Error>> {
    let rows_u64 = u64::try_from(rows)?;
    let cols_u64 = u64::try_from(cols)?;
    let source_elements = rows_u64
        .checked_mul(cols_u64)
        .ok_or("source element overflow")?;
    let source_bytes = source_elements
        .checked_mul(4)
        .ok_or("source byte overflow")?;
    let input_bytes = cols_u64.checked_mul(4).ok_or("input byte overflow")?;
    let output_bytes = rows_u64.checked_mul(4).ok_or("output byte overflow")?;
    let activation_bytes = input_bytes
        .checked_add(output_bytes)
        .ok_or("activation byte overflow")?;
    if model_config_sha256
        != sha256_text(&format!("lokai-reference-f32-linear-config:{rows}x{cols}"))
    {
        return Err("model config identity does not match the declared shape".into());
    }
    if tensor_map_sha256
        != sha256_text(&format!(
            "lokai-reference-f32-linear-tensor-map:{rows}x{cols}"
        ))
    {
        return Err("tensor map identity does not match the declared shape".into());
    }
    if execution_contract_sha256
        != sha256_text(&format!(
            "lokai-reference-{backend_id}-f32-linear-host-staged:{rows}x{cols}"
        ))
    {
        return Err("execution contract identity does not match the backend and shape".into());
    }
    if source_identity_sha256
        != sha256_text(&format!(
            "lokai-reference-{backend_id}-f32-linear-weight:{rows}x{cols}"
        ))
    {
        return Err("source identity does not match the backend and shape".into());
    }
    let buffers = [
        plan_buffer(
            1,
            b"hidden.input",
            input_bytes,
            cols_u64,
            [1, cols_u64, 0, 0],
            [input_bytes, 4, 0, 0],
            LOKAI_PRIMITIVE_ACCESS_READ,
            LOKAI_PLAN_BUFFER_CLASS_ACTIVATION
                | LOKAI_PLAN_BUFFER_OWNER_HOST_BORROWED
                | LOKAI_PLAN_BUFFER_EXTERNAL_INPUT,
            0,
            0,
            [0; 32],
        ),
        plan_buffer(
            2,
            b"projection.weight",
            source_bytes,
            source_elements,
            [rows_u64, cols_u64, 0, 0],
            [input_bytes, 4, 0, 0],
            LOKAI_PRIMITIVE_ACCESS_READ,
            LOKAI_PLAN_BUFFER_CLASS_SOURCE
                | LOKAI_PLAN_BUFFER_OWNER_HOST_BORROWED
                | LOKAI_PLAN_BUFFER_PERSISTENT,
            0,
            0,
            source_identity_sha256,
        ),
        plan_buffer(
            3,
            b"projection.output",
            output_bytes,
            rows_u64,
            [1, rows_u64, 0, 0],
            [output_bytes, 4, 0, 0],
            LOKAI_PRIMITIVE_ACCESS_WRITE,
            LOKAI_PLAN_BUFFER_CLASS_OUTPUT | LOKAI_PLAN_BUFFER_OWNER_HOST_BORROWED,
            1,
            1,
            [0; 32],
        ),
    ];
    let input_ids = [1u64, 2u64];
    let output_ids = [3u64];
    let backend_bytes = backend_id.as_bytes();
    let node = LokaiExecutionPlanNodeV1 {
        header: LokaiAbiHeaderV1::new::<LokaiExecutionPlanNodeV1>(),
        node_id: 10,
        primitive_id: bytes(b"lokai.f32.linear.v1"),
        semantic_role: bytes(b"projection.linear"),
        backend_id: bytes(backend_bytes),
        input_buffer_ids: input_ids.as_ptr(),
        input_count: input_ids.len() as u32,
        output_buffer_ids: output_ids.as_ptr(),
        output_count: output_ids.len() as u32,
        dependency_node_ids: ptr::null(),
        dependency_count: 0,
        node_flags: LOKAI_PLAN_NODE_DETERMINISTIC | LOKAI_PLAN_NODE_EMIT_EXACT_RECEIPT,
        scratch_bytes: 0,
        wait_epoch: 0,
        signal_epoch: 1,
        reserved: [0; 4],
    };
    let plan_id = format!("lokai.reference.{backend_id}.f32.linear.v1");
    let architecture_id = b"lokai.reference.f32.linear.v1";
    let plan = LokaiModelExecutionPlanV1 {
        header: LokaiAbiHeaderV1::new::<LokaiModelExecutionPlanV1>(),
        plan_id: bytes(plan_id.as_bytes()),
        architecture_id: bytes(architecture_id),
        backend_id: bytes(backend_bytes),
        plan_sha256,
        model_config_sha256,
        tensor_map_sha256,
        execution_contract_sha256,
        buffers: buffers.as_ptr(),
        buffer_count: buffers.len() as u32,
        nodes: &node,
        node_count: 1,
        max_inflight_nodes: 1,
        device_ordinal: 0,
        scratch_budget_bytes: 0,
        source_budget_bytes: source_bytes,
        activation_budget_bytes: activation_bytes,
        state_budget_bytes: 0,
        execution_flags: 0,
        reserved: [0; 8],
    };
    let lease_id = sha256_text(&format!(
        "lokai-device-lease:{backend_id}:0:{}",
        hex_digest(&plan_sha256)
    ));
    let lease = LokaiBorrowedDeviceLeaseV1 {
        header: LokaiAbiHeaderV1::new::<LokaiBorrowedDeviceLeaseV1>(),
        lease_id,
        backend_id: bytes(backend_bytes),
        memory_domain: LOKAI_PRIMITIVE_MEMORY_HOST,
        device_ordinal: 0,
        capability_flags: LOKAI_DEVICE_LEASE_SUBMIT_COMPUTE
            | LOKAI_DEVICE_LEASE_SUBMIT_TRANSFER
            | LOKAI_DEVICE_LEASE_WAIT_EPOCH
            | LOKAI_DEVICE_LEASE_SIGNAL_EPOCH,
        lease_epoch: 0,
        expires_after_epoch: 1,
        max_scratch_bytes: 0,
        max_inflight_nodes: 1,
        reserved_u32: 0,
        reserved: [0; 4],
    };
    let policy = ModelExecutionPlanPolicy {
        plan_id,
        architecture_id: String::from_utf8_lossy(architecture_id).into_owned(),
        backend_id: backend_id.into(),
        plan_sha256: approved_plan_sha256,
        model_config_sha256,
        tensor_map_sha256,
        execution_contract_sha256,
        memory_domain: LOKAI_PRIMITIVE_MEMORY_HOST,
        device_ordinal: 0,
        maximum_source_bytes: source_bytes,
        maximum_activation_bytes: activation_bytes,
        maximum_state_bytes: 0,
        maximum_scratch_bytes: 0,
        maximum_inflight_nodes: 1,
    };
    let receipt = unsafe { validate_model_execution_plan(&plan, &lease, &policy) }?;
    Ok((receipt, lease_id))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let artifact = args.next().ok_or("artifact path required")?;
    let expected_sha256 = args.next().ok_or("expected sha256 required")?;
    let module_id = args
        .next()
        .unwrap_or_else(|| "lokai.reference.f32_linear.v1".into());
    let backend_id = args.next().unwrap_or_else(|| "cpu".into());
    let rows = args
        .next()
        .map(|value| value.parse())
        .transpose()?
        .unwrap_or(2usize);
    let cols = args
        .next()
        .map(|value| value.parse())
        .transpose()?
        .unwrap_or(3usize);
    let repetitions = args
        .next()
        .map(|value| value.parse())
        .transpose()?
        .unwrap_or(1usize);
    if rows == 0 || cols == 0 || repetitions == 0 {
        return Err("rows, columns, and repetitions must be positive".into());
    }
    let plan_sha256_text = args.next();
    let plan_binding = if let Some(plan_sha256_text) = plan_sha256_text.as_deref() {
        let model_config_sha256 = args
            .next()
            .ok_or("model config sha256 required with execution plan")?;
        let tensor_map_sha256 = args
            .next()
            .ok_or("tensor map sha256 required with execution plan")?;
        let execution_contract_sha256 = args
            .next()
            .ok_or("execution contract sha256 required with execution plan")?;
        let source_identity_sha256 = args
            .next()
            .ok_or("source identity sha256 required with execution plan")?;
        let approved_plan_sha256 = args
            .next()
            .ok_or("host-approved plan sha256 required with execution plan")?;
        Some(validate_projection_plan(
            &backend_id,
            rows,
            cols,
            parse_sha256(plan_sha256_text)?,
            parse_sha256(&approved_plan_sha256)?,
            parse_sha256(&model_config_sha256)?,
            parse_sha256(&tensor_map_sha256)?,
            parse_sha256(&execution_contract_sha256)?,
            parse_sha256(&source_identity_sha256)?,
        )?)
    } else {
        None
    };
    if args.next().is_some() {
        return Err("unexpected arguments after execution-plan binding".into());
    }
    let policy = PrimitiveAdmissionPolicy {
        module_id,
        primitive_id: "lokai.f32.linear.v1".into(),
        backend_id: backend_id.clone(),
        storage_format: "f32".into(),
        role_storage_formats: Vec::new(),
        memory_domain: LOKAI_PRIMITIVE_MEMORY_HOST,
    };
    let module = load_primitive_module(&artifact, &expected_sha256, policy)?;

    let request_id = b"protected-host-primitive-canary";
    let model_id = b"public-f32-linear-fixture";
    let backend_id_bytes = backend_id.as_bytes();
    let payload = b"public-provider-artifact";
    let phase_a = b"sealed-canary-authority";
    let open = LokaiSessionOpenV1 {
        header: LokaiAbiHeaderV1::new::<LokaiSessionOpenV1>(),
        request_id: bytes(request_id),
        model_id: bytes(model_id),
        backend_id: bytes(backend_id_bytes),
        runtime_payload_handle: bytes(payload),
        sealed_phase_a_contract: bytes(phase_a),
        sealed_phase_a_contract_sha256: [0; 32],
        phase_a_epoch: 1,
        module_policy_flags: 0,
        reserved: [0; 8],
    };
    let mut context = module.create_context(&open)?;
    let element_count = rows.checked_mul(cols).ok_or("projection shape overflow")?;
    let (weights, input) = if rows == 2 && cols == 3 {
        (
            vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0],
            vec![2.0f32, -1.0, 0.5],
        )
    } else {
        let weights = (0..element_count)
            .map(|index| match index % 3 {
                0 => -1.0,
                1 => 0.0,
                _ => 1.0,
            })
            .collect();
        (weights, vec![1.0f32; cols])
    };
    let baseline_started = std::time::Instant::now();
    let mut baseline = None;
    for _ in 0..repetitions {
        baseline = Some(builtin_host_f32_linear(&weights, rows, cols, &input)?);
    }
    let baseline_elapsed_ns = baseline_started.elapsed().as_nanos();
    let baseline = baseline.ok_or("baseline did not execute")?;
    let provider_started = std::time::Instant::now();
    let mut provider = None;
    for _ in 0..repetitions {
        let result = execute_host_f32_linear_island(
            Some(&mut context),
            &weights,
            rows,
            cols,
            &input,
            PrimitiveFallbackMode::Strict,
        )?;
        if result.output != baseline {
            return Err("primitive provider output diverged from baseline".into());
        }
        provider = Some(result);
    }
    let provider_elapsed_ns = provider_started.elapsed().as_nanos();
    let provider = provider.ok_or("provider did not execute")?;
    let fallback = execute_host_f32_linear_island(
        None,
        &weights,
        rows,
        cols,
        &input,
        PrimitiveFallbackMode::AllowBuiltin,
    )?;
    let strict_missing_rejected = matches!(
        execute_host_f32_linear_island(
            None,
            &weights,
            rows,
            cols,
            &input,
            PrimitiveFallbackMode::Strict,
        ),
        Err(LoaderError::PrimitiveProviderRequired)
    );
    let exact_provider_parity = provider.output == baseline;
    let exact_fallback_parity = fallback.output == baseline;
    let accelerator_receipt_observed = std::str::from_utf8(&provider.provider_receipt)
        .map(|receipt| receipt.contains("\"device_execution\":\"cuda_driver\""))
        .unwrap_or(false);
    if !exact_provider_parity
        || !exact_fallback_parity
        || !strict_missing_rejected
        || (backend_id != "cpu" && !accelerator_receipt_observed)
    {
        return Err("primitive host canary failed".into());
    }
    let inspection = module.inspection();
    let execution_plan_bound = plan_binding.is_some();
    let (plan_receipt, lease_id) = plan_binding
        .as_ref()
        .map(|(receipt, lease_id)| (Some(receipt), Some(lease_id)))
        .unwrap_or((None, None));
    let admitted_plan_sha256 = plan_sha256_text.as_deref().unwrap_or("");
    let lease_id_sha256 = lease_id.map(hex_digest).unwrap_or_default();
    let plan_buffer_count = plan_receipt
        .map(|receipt| receipt.buffer_count)
        .unwrap_or(0);
    let plan_node_count = plan_receipt.map(|receipt| receipt.node_count).unwrap_or(0);
    let admitted_source_bytes = plan_receipt
        .map(|receipt| receipt.source_bytes)
        .unwrap_or(0);
    let admitted_activation_bytes = plan_receipt
        .map(|receipt| receipt.activation_and_output_bytes)
        .unwrap_or(0);
    let admitted_signal_epoch = plan_receipt
        .map(|receipt| receipt.maximum_signal_epoch)
        .unwrap_or(0);
    println!(
        concat!(
            "{{\"schema\":\"lokai.protected_primitive_host_canary.v1\",",
            "\"ok\":true,\"module_id\":\"{}\",\"artifact_sha256\":\"{}\",",
            "\"backend\":\"{}\",\"memory_domain\":\"host\",",
            "\"rows\":{},\"columns\":{},\"repetitions\":{},",
            "\"baseline_elapsed_ns\":{},\"provider_elapsed_ns\":{},",
            "\"baseline_mean_ns\":{},\"provider_mean_ns\":{},",
            "\"output_sample\":{:?},",
            "\"provider_output_sha256\":\"{}\",\"fallback_output_sha256\":\"{}\",",
            "\"provider_selected_path\":\"{}\",\"fallback_selected_path\":\"{}\",",
            "\"exact_provider_parity\":{},\"exact_fallback_parity\":{},",
            "\"strict_missing_provider_rejected\":{},\"provider_receipt_bytes\":{},",
            "\"accelerator_receipt_observed\":{},",
            "\"execution_plan_bound\":{},\"execution_plan_sha256\":\"{}\",",
            "\"device_lease_id_sha256\":\"{}\",\"plan_buffer_count\":{},",
            "\"plan_node_count\":{},\"admitted_source_bytes\":{},",
            "\"admitted_activation_and_output_bytes\":{},\"admitted_signal_epoch\":{},",
            "\"protected_asr_exposed\":false,\"protected_scheduler_exposed\":false,",
            "\"runtime_default_promoted\":false}}"
        ),
        inspection.module_id,
        inspection.artifact_sha256,
        backend_id,
        rows,
        cols,
        repetitions,
        baseline_elapsed_ns,
        provider_elapsed_ns,
        baseline_elapsed_ns / repetitions as u128,
        provider_elapsed_ns / repetitions as u128,
        &provider.output[..provider.output.len().min(8)],
        provider.output_sha256,
        fallback.output_sha256,
        provider.selected_path,
        fallback.selected_path,
        exact_provider_parity,
        exact_fallback_parity,
        strict_missing_rejected,
        provider.provider_receipt.len(),
        accelerator_receipt_observed,
        execution_plan_bound,
        admitted_plan_sha256,
        lease_id_sha256,
        plan_buffer_count,
        plan_node_count,
        admitted_source_bytes,
        admitted_activation_bytes,
        admitted_signal_epoch,
    );
    Ok(())
}
