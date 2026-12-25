use sha2::{Digest, Sha256};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

const SOURCE_CRATES: &[&str] = &[
    "lokai_backend_cuda",
    "lokai_backend_vulkan",
    "lokai_model_qwen36",
    "lokai_model_qwen36_core",
    "lokai_model_qwen36_module",
    "lokai_model_qwen36_session",
    "lokai_prefill_engine",
    "lokai_quant_q1",
    "lokai_quant_q2",
    "lokai_quant_q4_q5_q8",
    "lokai_runtime_abi",
    "lokai_runtime_core",
    "lokai_tokenizer",
];

fn collect_tree(root: &Path, output: &mut Vec<PathBuf>) {
    if !root.exists() {
        return;
    }
    println!("cargo:rerun-if-changed={}", root.display());
    let entries = fs::read_dir(root).unwrap_or_else(|error| {
        panic!("cannot read module source directory {}: {error}", root.display())
    });
    for entry in entries {
        let entry = entry.expect("cannot enumerate module source directory");
        let path = entry.path();
        if path.is_dir() {
            collect_tree(&path, output);
        } else if path
            .extension()
            .and_then(|value| value.to_str())
            .is_some_and(|value| matches!(value, "rs" | "cu" | "cuh" | "wgsl"))
        {
            output.push(path);
        }
    }
}

fn main() {
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_ROW_SET_RUNTIME");
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_ROW_SET_PHYSICAL_8");
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_ROW_SET_GROUP4_FFN");
    let row_set_runtime = env::var_os("CARGO_FEATURE_ROW_SET_RUNTIME").is_some();
    let row_set_physical_8 = env::var_os("CARGO_FEATURE_ROW_SET_PHYSICAL_8").is_some();
    let row_set_group4_ffn = env::var_os("CARGO_FEATURE_ROW_SET_GROUP4_FFN").is_some();
    let manifest_dir = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let native_root = manifest_dir.parent().unwrap();
    let mut sources = Vec::new();
    for crate_name in SOURCE_CRATES {
        let crate_root = native_root.join(crate_name);
        assert!(crate_root.join("Cargo.toml").is_file() && crate_root.join("src").is_dir(),
            "incomplete module source dependency: {crate_name}");
        for metadata in ["Cargo.toml", "Cargo.lock", "build.rs"] {
            let path = crate_root.join(metadata);
            if path.is_file() {
                sources.push(path);
            }
        }
        for directory in ["src", "shaders", "kernels", "experiments"] {
            collect_tree(&crate_root.join(directory), &mut sources);
        }
    }
    sources.sort();
    sources.dedup();

    let mut closure = Sha256::new();
    closure.update(b"lokai.native_module_source_closure.v2");
    closure.update([u8::from(row_set_runtime)]);
    closure.update([u8::from(row_set_physical_8)]);
    closure.update([u8::from(row_set_group4_ffn)]);
    for path in &sources {
        println!("cargo:rerun-if-changed={}", path.display());
        let bytes = fs::read(path).unwrap_or_else(|error| {
            panic!(
                "failed to read source closure member {}: {error}",
                path.display()
            )
        });
        let relative = path.strip_prefix(native_root).unwrap();
        let relative = relative.to_string_lossy().replace('\\', "/");
        closure.update((relative.len() as u64).to_le_bytes());
        closure.update(relative.as_bytes());
        closure.update((bytes.len() as u64).to_le_bytes());
        closure.update(Sha256::digest(&bytes));
    }
    let digest: [u8; 32] = closure.finalize().into();
    assert_ne!(digest, [0; 32]);
    let literal = digest
        .iter()
        .map(|byte| format!("0x{byte:02x}"))
        .collect::<Vec<_>>()
        .join(", ");
    let generated = format!("pub(crate) const MODULE_BUILD_SHA256: [u8; 32] = [{literal}];\n");
    let output = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("module_build_identity.rs");
    fs::write(output, generated).unwrap();
}
