use lokai_backend_cuda::flux_joint_body_component_loader::load_flux_joint_body_component;
use lokai_backend_cuda::flux_joint_body_contract::{
    FluxJointBodyComponentEntrypointV1, FluxJointBodyComponentV1, FluxJointBodySessionOpenV1,
    FLUX_JOINT_BODY_COMPONENT_ABI_V1, FLUX_JOINT_BODY_COMPONENT_CAPABILITIES,
    FLUX_JOINT_BODY_SESSION_STREAM_OWNED_NONBLOCKING,
};
use serde_json::json;
use std::mem::size_of;
use std::path::PathBuf;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let artifact = PathBuf::from(args.next().ok_or("module path required")?);
    let expected_sha256 = args.next().ok_or("module sha256 required")?;
    let architecture = args.next().unwrap_or_else(|| "compute_86".to_string());
    if args.next().is_some() {
        return Err("unexpected extra argument".into());
    }
    let diagnostic_library = unsafe { libloading::Library::new(&artifact)? };
    let diagnostic_entrypoint = unsafe {
        diagnostic_library
            .get::<FluxJointBodyComponentEntrypointV1>(b"lokai_flux_joint_body_component_v1\0")?
    };
    let diagnostic_component = unsafe {
        diagnostic_entrypoint(FLUX_JOINT_BODY_COMPONENT_ABI_V1)
            .as_ref()
            .ok_or("component rejected host ABI")?
    };
    eprintln!(
        "{}",
        serde_json::to_string(&json!({
            "schema_version": "lokai.flux_joint_body_component_contract_diagnostic.v1",
            "well_formed": diagnostic_component.is_well_formed(),
            "abi_version": diagnostic_component.abi_version,
            "component_struct_size": diagnostic_component.struct_size,
            "host_struct_size": size_of::<FluxJointBodyComponentV1>(),
            "capability_flags": diagnostic_component.capability_flags,
            "required_capability_flags": FLUX_JOINT_BODY_COMPONENT_CAPABILITIES,
            "module_id_len": diagnostic_component.module_id_len,
            "module_id_pointer_non_null": !diagnostic_component.module_id_ptr.is_null(),
            "function_presence": {
                "create_session": diagnostic_component.create_session.is_some(),
                "execute_residual_commit": diagnostic_component.execute_residual_commit.is_some(),
                "execute_bf16_projection": diagnostic_component.execute_bf16_projection.is_some(),
                "execute_ffn_gated_residual": diagnostic_component.execute_ffn_gated_residual.is_some(),
                "execute_borrowed_f32_ffn": diagnostic_component.execute_borrowed_f32_ffn.is_some(),
                "execute_borrowed_f32_norm_ffn": diagnostic_component.execute_borrowed_f32_norm_ffn.is_some(),
                "execute_borrowed_f32_post_attention_body": diagnostic_component.execute_borrowed_f32_post_attention_body.is_some(),
                "execute_borrowed_f32_joint_attention": diagnostic_component.execute_borrowed_f32_joint_attention.is_some(),
                "execute_resident_joint_attention": diagnostic_component.execute_resident_joint_attention.is_some(),
                "release_resident_joint_attention": diagnostic_component.release_resident_joint_attention.is_some(),
                "register_ffn_source": diagnostic_component.register_ffn_source.is_some(),
                "execute_resident_ffn": diagnostic_component.execute_resident_ffn.is_some(),
                "destroy_session": diagnostic_component.destroy_session.is_some(),
                "execute_resident_projected_attention": diagnostic_component.execute_resident_projected_attention.is_some(),
                "execute_streamed_bf16_projected_attention": diagnostic_component.execute_streamed_bf16_projected_attention.is_some(),
                "bind_projected_attention_source": diagnostic_component.bind_projected_attention_source.is_some(),
                "execute_managed_bf16_projected_attention": diagnostic_component.execute_managed_bf16_projected_attention.is_some(),
            },
            "reserved_zero": diagnostic_component.reserved.iter().all(|value| *value == 0),
        }))?
    );
    let component = load_flux_joint_body_component(&artifact, &expected_sha256)?;
    let request = FluxJointBodySessionOpenV1 {
        abi_version: FLUX_JOINT_BODY_COMPONENT_ABI_V1,
        struct_size: size_of::<FluxJointBodySessionOpenV1>() as u32,
        architecture_ptr: architecture.as_ptr(),
        architecture_len: architecture.len() as u64,
        maximum_resident_ffn_sources: 0,
        stream_mode: FLUX_JOINT_BODY_SESSION_STREAM_OWNED_NONBLOCKING,
        maximum_resident_ffn_source_bytes: 0,
        reserved: [0; 6],
    };
    let session = unsafe { component.create_session(&request)? };
    let inspection = component.inspection();
    println!(
        "{}",
        serde_json::to_string(&json!({
            "schema_version": "lokai.flux_joint_body_component_probe.v1",
            "ok": true,
            "module_id": inspection.module_id,
            "module_path": inspection.artifact_path,
            "module_sha256": inspection.artifact_sha256,
            "abi_version": inspection.abi_version,
            "capability_flags": inspection.capability_flags,
            "architecture": architecture,
            "session_created": true,
            "serialized_device_or_session_pointer": false,
        }))?
    );
    drop(session);
    Ok(())
}
