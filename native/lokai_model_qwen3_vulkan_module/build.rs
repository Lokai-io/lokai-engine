use sha2::{Digest, Sha256};
use std::{
    env, fs,
    path::{Path, PathBuf},
};

// Hash only the local build closure. Host examples and model files are not module inputs.
const CRATES: &[&str] = &[
    "lokai_backend_vulkan",
    "lokai_model_qwen3",
    "lokai_model_qwen3_vulkan",
    "lokai_model_qwen3_vulkan_module",
    "lokai_model_qwen36_session",
    "lokai_prefill_engine",
    "lokai_quant_dispatch",
    "lokai_quant_q1",
    "lokai_quant_q4_q5_q8",
    "lokai_runtime_abi",
    "lokai_runtime_core",
    "lokai_tokenizer",
];

fn collect(dir: &Path, files: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).expect("missing module source") {
        let path = entry.unwrap().path();
        if path.is_dir() {
            collect(&path, files);
        } else if matches!(
            path.extension().and_then(|s| s.to_str()),
            Some("rs" | "wgsl")
        ) {
            files.push(path);
        }
    }
}

fn field(hash: &mut Sha256, value: &[u8]) {
    hash.update((value.len() as u64).to_le_bytes());
    hash.update(value);
}

fn main() {
    let root = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let native = root.parent().unwrap();
    let mut files = Vec::new();
    for name in CRATES {
        let path = native.join(name);
        let src = path.join("src");
        println!("cargo:rerun-if-changed={}", src.display());
        collect(&src, &mut files);
        if *name == "lokai_backend_vulkan" {
            let shaders = path.join("shaders");
            println!("cargo:rerun-if-changed={}", shaders.display());
            collect(&shaders, &mut files);
        }
        for file in ["Cargo.toml", "build.rs"] {
            if path.join(file).is_file() {
                files.push(path.join(file));
            }
        }
    }
    files.push(root.join("Cargo.lock"));
    files.sort();
    let mut hash = Sha256::new();
    hash.update(b"lokai.qwen3.vulkan.source.v2");
    hash.update([cfg!(feature = "q4") as u8]);
    for name in ["TARGET", "PROFILE", "CARGO_CFG_TARGET_FEATURE", "OPT_LEVEL"] {
        field(&mut hash, env::var(name).unwrap_or_default().as_bytes());
    }
    for path in files {
        println!("cargo:rerun-if-changed={}", path.display());
        let rel = path
            .strip_prefix(native)
            .unwrap()
            .to_str()
            .unwrap()
            .replace('\\', "/");
        field(&mut hash, rel.as_bytes());
        field(&mut hash, &fs::read(path).unwrap());
    }
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("closure.sha256");
    fs::write(out, hash.finalize()).unwrap();
}
