use lokai_model_qwen3::{bind_pack_identity, Qwen3DenseRolePlan};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::fs;
use std::path::PathBuf;

fn main() {
    if let Err(error) = run() {
        eprintln!("{error}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let config_path = absolute(args.next(), "model config")?;
    let tensor_map_path = absolute(args.next(), "tensor map")?;
    let identity_path = absolute(args.next(), "pack identity")?;
    if args.next().is_some() {
        return Err("unexpected extra argument".into());
    }
    let config_bytes = fs::read(&config_path).map_err(|error| error.to_string())?;
    let tensor_map_bytes = fs::read(&tensor_map_path).map_err(|error| error.to_string())?;
    let identity_bytes = fs::read(&identity_path).map_err(|error| error.to_string())?;
    let config: Value = serde_json::from_slice(&config_bytes).map_err(|error| error.to_string())?;
    let tensor_map: Value =
        serde_json::from_slice(&tensor_map_bytes).map_err(|error| error.to_string())?;
    let identity: Value =
        serde_json::from_slice(&identity_bytes).map_err(|error| error.to_string())?;
    let plan = Qwen3DenseRolePlan::bind_json(&config, &tensor_map)
        .map_err(|error| format!("role_plan:{error}"))?;
    let binding =
        bind_pack_identity(&plan, &identity).map_err(|error| format!("pack_identity:{error}"))?;
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "schema_version": "lokai.qwen3.dense-pack-audit.v1",
            "ok": true,
            "architecture_id": plan.architecture_id,
            "geometry": plan.geometry,
            "role_plan_sha256": plan.fingerprint_sha256,
            "unique_source_count": plan.unique_source_count,
            "declared_source_bytes": plan.declared_source_bytes(),
            "tied_output_source_slot": plan.output_head.plan_slot == plan.embedding.plan_slot,
            "model_config_sha256": hex_digest(&Sha256::digest(config_bytes)),
            "tensor_map_sha256": hex_digest(&Sha256::digest(tensor_map_bytes)),
            "pack_identity_sha256": hex_digest(&Sha256::digest(identity_bytes)),
            "binding": binding,
            "ownership": {
                "architecture_and_tensor_roles": "lokai_model_qwen3",
                "hardware_placement": "external_backend_provider",
                "routing_and_governance": "external_control_plane",
                "monolith_dependency": false,
                "torch_runtime_dependency": false
            },
            "qualification": {
                "packaging_passed": true,
                "runtime_passed": false,
                "promotion_allowed": false
            }
        }))
        .map_err(|error| error.to_string())?
    );
    Ok(())
}

fn absolute(raw: Option<String>, label: &str) -> Result<PathBuf, String> {
    let path = PathBuf::from(raw.ok_or_else(|| format!("{label} required"))?);
    if !path.is_absolute() {
        return Err(format!("{label} must be absolute:{}", path.display()));
    }
    Ok(path)
}

fn hex_digest(bytes: &[u8]) -> String {
    let mut output = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        use std::fmt::Write;
        let _ = write!(output, "{byte:02x}");
    }
    output
}
