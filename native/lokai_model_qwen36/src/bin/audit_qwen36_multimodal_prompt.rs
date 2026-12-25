#[cfg(target_os = "linux")]
fn main() {
    if let Err(error) = run() {
        eprintln!("{error}");
        std::process::exit(1);
    }
}

#[cfg(target_os = "linux")]
fn run() -> Result<(), String> {
    use lokai_model_qwen36::{Qwen36ImageGrid, Qwen36MultimodalPromptPlan};
    use serde_json::{json, Value};
    use sha2::{Digest, Sha256};
    use std::fs;
    use std::path::{Path, PathBuf};

    let mut args = std::env::args().skip(1);
    let request_path = absolute(args.next(), "request")?;
    let output_root = absolute(args.next(), "output_root")?;
    if args.next().is_some() {
        return Err("qwen36_multimodal_prompt_audit_extra_argument".into());
    }
    fs::create_dir_all(&output_root)
        .map_err(|error| format!("qwen36_multimodal_prompt_output_create:{error}"))?;
    let request_bytes = fs::read(&request_path)
        .map_err(|error| format!("qwen36_multimodal_prompt_request_read:{error}"))?;
    let request: Value = serde_json::from_slice(&request_bytes)
        .map_err(|error| format!("qwen36_multimodal_prompt_request_parse:{error}"))?;
    let token_ids = request
        .get("token_ids")
        .and_then(Value::as_array)
        .ok_or_else(|| "qwen36_multimodal_prompt_token_ids_missing".to_string())?
        .iter()
        .map(|value| {
            value
                .as_u64()
                .and_then(|value| u32::try_from(value).ok())
                .ok_or_else(|| "qwen36_multimodal_prompt_token_id_invalid".to_string())
        })
        .collect::<Result<Vec<_>, _>>()?;
    let grid = request
        .get("image_grid_thw")
        .and_then(Value::as_array)
        .ok_or_else(|| "qwen36_multimodal_prompt_grid_missing".to_string())?;
    if grid.len() != 3 {
        return Err("qwen36_multimodal_prompt_grid_length".into());
    }
    let grid_value = |index: usize, name: &str| {
        grid[index]
            .as_u64()
            .and_then(|value| usize::try_from(value).ok())
            .ok_or_else(|| format!("qwen36_multimodal_prompt_grid_invalid:{name}"))
    };
    let plan = Qwen36MultimodalPromptPlan::bind_single_image(
        &token_ids,
        Qwen36ImageGrid {
            temporal: grid_value(0, "temporal")?,
            height: grid_value(1, "height")?,
            width: grid_value(2, "width")?,
        },
    )
    .map_err(|error| error.to_string())?;

    let positions_path = output_root.join("position_ids.u32le");
    let cos_path = output_root.join("rotary_cos.f32le");
    let sin_path = output_root.join("rotary_sin.f32le");
    write_u32(&positions_path, plan.position_ids.iter().flatten().copied())?;
    write_f32(&cos_path, plan.rotary_cos.iter().copied())?;
    write_f32(&sin_path, plan.rotary_sin.iter().copied())?;
    println!(
        "{}",
        serde_json::to_string(&json!({
            "schema_version": "lokai.qwen36.multimodal_prompt_audit.v1",
            "passed": true,
            "prompt_rows": plan.token_ids.len(),
            "image_start_row": plan.image_start_row,
            "image_rows": plan.image_rows,
            "unique_text_rows": plan.unique_text_token_ids.len(),
            "unique_text_token_ids": plan.unique_text_token_ids,
            "row_source_map": plan.row_source_map,
            "causal_positions": plan.causal_positions,
            "rope_delta": plan.rope_delta,
            "plan_fingerprint_sha256": hex(&plan.fingerprint_sha256),
            "position_ids": file_receipt(&positions_path)?,
            "rotary_cos": file_receipt(&cos_path)?,
            "rotary_sin": file_receipt(&sin_path)?,
        }))
        .map_err(|error| format!("qwen36_multimodal_prompt_receipt_serialize:{error}"))?
    );
    fn absolute(value: Option<String>, name: &str) -> Result<PathBuf, String> {
        let value = value.ok_or_else(|| format!("qwen36_multimodal_prompt_{name}_missing"))?;
        let path = PathBuf::from(value);
        if !path.is_absolute() {
            return Err(format!("qwen36_multimodal_prompt_{name}_not_absolute"));
        }
        Ok(path)
    }

    fn write_u32(path: &Path, values: impl Iterator<Item = u32>) -> Result<(), String> {
        let bytes = values.flat_map(u32::to_le_bytes).collect::<Vec<_>>();
        fs::write(path, bytes)
            .map_err(|error| format!("qwen36_multimodal_prompt_position_write:{error}"))
    }

    fn write_f32(path: &Path, values: impl Iterator<Item = f32>) -> Result<(), String> {
        let bytes = values
            .flat_map(|value| value.to_bits().to_le_bytes())
            .collect::<Vec<_>>();
        fs::write(path, bytes)
            .map_err(|error| format!("qwen36_multimodal_prompt_rotary_write:{error}"))
    }

    fn file_receipt(path: &Path) -> Result<Value, String> {
        let bytes = fs::read(path)
            .map_err(|error| format!("qwen36_multimodal_prompt_output_read:{error}"))?;
        Ok(json!({
            "path": path,
            "bytes": bytes.len(),
            "sha256": format!("{:x}", Sha256::digest(&bytes)),
        }))
    }

    fn hex(value: &[u8]) -> String {
        value.iter().map(|byte| format!("{byte:02x}")).collect()
    }

    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("audit_qwen36_multimodal_prompt requires Linux");
    std::process::exit(1);
}
