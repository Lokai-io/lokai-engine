//! Load and inspect one protected Q1/Q8 CUDA FFN component by exact digest.

use lokai_backend_cuda::q1_q8_ffn_component_loader::load_q1_q8_ffn_component;
use serde_json::json;
use std::env;
use std::path::PathBuf;

const SCHEMA: &str = "lokai.cuda_q1_q8_ffn_component_probe.v1";

fn main() {
    let mut arguments = env::args_os().skip(1);
    let artifact_path = arguments
        .next()
        .map(PathBuf::from)
        .unwrap_or_else(|| usage());
    let expected_sha256 = arguments
        .next()
        .and_then(|value| value.into_string().ok())
        .unwrap_or_else(|| usage());
    if arguments.next().is_some() {
        usage();
    }

    match load_q1_q8_ffn_component(&artifact_path, &expected_sha256) {
        Ok(component) => {
            let inspection = component.inspection();
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "schema": SCHEMA,
                    "status": "passed",
                    "artifact_path": inspection.artifact_path,
                    "artifact_sha256": inspection.artifact_sha256,
                    "module_id": inspection.module_id,
                    "abi_version": inspection.abi_version,
                    "capability_flags": inspection.capability_flags,
                    "math_executed": false,
                }))
                .expect("probe receipt serialization must succeed")
            );
        }
        Err(error) => {
            eprintln!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "schema": SCHEMA,
                    "status": "failed",
                    "artifact_path": artifact_path,
                    "expected_sha256": expected_sha256,
                    "error": error.to_string(),
                    "math_executed": false,
                }))
                .expect("probe failure serialization must succeed")
            );
            std::process::exit(1);
        }
    }
}

fn usage() -> ! {
    eprintln!("usage: probe_q1_q8_ffn_component <absolute-component-path> <sha256>");
    std::process::exit(2);
}
