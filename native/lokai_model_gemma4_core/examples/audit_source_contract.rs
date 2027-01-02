use lokai_model_gemma4_core::{Gemma4ModalitySourceInventory, Gemma4SourceContract};
use serde_json::{json, Value};
use std::env;
use std::fs;
use std::path::Path;

fn read_json(path: &Path) -> Result<Value, String> {
    let bytes =
        fs::read(path).map_err(|error| format!("read_failed:{}:{error}", path.display()))?;
    serde_json::from_slice(&bytes)
        .map_err(|error| format!("json_failed:{}:{error}", path.display()))
}

fn run() -> Result<Value, String> {
    let mut args = env::args_os().skip(1);
    let bridge_path = args
        .next()
        .ok_or("usage:audit_source_contract <bridge-plan.json> <tensor-map.json>")?;
    let tensor_map_path = args
        .next()
        .ok_or("usage:audit_source_contract <bridge-plan.json> <tensor-map.json>")?;
    if args.next().is_some() {
        return Err("unexpected_extra_argument".to_string());
    }

    let bridge_path = Path::new(&bridge_path);
    let tensor_map_path = Path::new(&tensor_map_path);
    let bridge_plan = read_json(bridge_path)?;
    let tensor_map = read_json(tensor_map_path)?;
    let contract = Gemma4SourceContract::from_json_values(&bridge_plan, &tensor_map)
        .map_err(|error| format!("contract_invalid:{error}"))?;
    let modalities = Gemma4ModalitySourceInventory::from_tensor_map(&tensor_map)
        .map_err(|error| format!("modality_contract_invalid:{error}"))?;

    Ok(json!({
        "schema_version": "lokai.gemma4.core.source-contract-audit.v1",
        "ok": true,
        "model_id": contract.model_id,
        "native_runtime_class": contract.native_runtime_class,
        "executor_ready": contract.executor_ready,
        "promotion_allowed": contract.promotion_allowed,
        "route_allowed": contract.route_allowed,
        "tensor_count": contract.tensor_count,
        "root_role_count": contract.root_roles.len(),
        "layer_count": contract.layers.len(),
        "total_role_count": contract.total_role_count(),
        "attention_counts": contract.attention_counts(),
        "double_wide_mlp_layers": contract.layers.iter()
            .filter(|layer| layer.is_double_wide_mlp)
            .count(),
        "modality_source_inventory": {
            "language_model_tensor_count": modalities.language_model_tensor_count,
            "vision_tower_tensor_count": modalities.vision_tower_tensor_count,
            "audio_tower_tensor_count": modalities.audio_tower_tensor_count,
            "vision_layer_count": modalities.vision_layer_count,
            "audio_layer_count": modalities.audio_layer_count,
            "vision_projection": modalities.vision_projection,
            "audio_projection": modalities.audio_projection,
            "vision_executor_ready": false,
            "audio_executor_ready": false,
            "video_preprocessor_ready": false
        },
        "source_paths": {
            "bridge_plan": bridge_path.display().to_string(),
            "tensor_map": tensor_map_path.display().to_string()
        }
    }))
}

fn main() {
    match run() {
        Ok(receipt) => {
            println!("{}", serde_json::to_string_pretty(&receipt).unwrap());
        }
        Err(error) => {
            eprintln!("{error}");
            std::process::exit(1);
        }
    }
}
