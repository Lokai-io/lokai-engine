//! Model-owned CUDA kernel binding for the exact Qwen Q4 session.
//!
//! The compatibility engine historically assembled these handles through
//! Python-aware helpers. This owner binds the same backend sources directly,
//! validates the complete PB1 contract once, and keeps every CUDA module alive
//! for the lifetime of the model session.

use lokai_backend_cuda::kv_cache_dtype::KvCacheDtype;
use lokai_backend_cuda::q4_full_block_session_component_loader::{
    load_q4_full_block_session_component, LoadedQ4FullBlockSessionComponent,
};
use lokai_backend_cuda::q4_linear_block_session_component_loader::{
    load_q4_linear_block_session_component, LoadedQ4LinearBlockSessionComponent,
};
use lokai_backend_cuda::q4_projection_module_runtime::{
    bind_bundled_projection_module, Q4ProjectionModuleBinding, Q4ProjectionModuleIdentity,
    Q4TokenIoKernelHandles,
};
use lokai_backend_cuda::q4_prompt_body_component_loader::{
    load_q4_prompt_body_component, LoadedQ4PromptBodyComponent,
};
use lokai_backend_cuda::q4_q8_body_source::CudaQ4Q8BodyVariant;
use lokai_backend_cuda::q4_row_set_body_component_loader::{
    load_q4_row_set_body_component, LoadedQ4RowSetBodyComponent,
};
use lokai_backend_cuda::q4_token_body_component_loader::{
    load_q4_token_body_component, LoadedQ4TokenBodyComponent,
};
use lokai_backend_cuda::qwen35_shared_kernel_module_runtime::{
    bind_qwen35_shared_kernel_modules_with_dtype, Qwen35SharedKernelHandles,
    Qwen35SharedKernelIdentity, Qwen35SharedKernelModuleBinding,
};
use lokai_backend_cuda::CudaQ4Q6ProjectionFunctionTable;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

pub const QWEN35_Q4_CUDA_BACKEND_PATH_ID: &str = "qwen3_5_hybrid.q4.cuda.spine";

pub struct Qwen35Q4CudaBackendBinding {
    architecture: String,
    variant: CudaQ4Q8BodyVariant,
    fingerprint_sha256: [u8; 32],
    projection: Q4ProjectionModuleBinding,
    shared: Qwen35SharedKernelModuleBinding,
}

unsafe impl Send for Qwen35Q4CudaBackendBinding {}

/// Hash-first component binding. Component code remains process pinned because
/// captured block sessions retain its function pointers for their lifetime.
pub struct Qwen35Q4ComponentBinding {
    artifact_path: PathBuf,
    artifact_sha256: String,
    linear: &'static LoadedQ4LinearBlockSessionComponent,
    full: &'static LoadedQ4FullBlockSessionComponent,
    token_body: &'static LoadedQ4TokenBodyComponent,
    row_set_body: &'static LoadedQ4RowSetBodyComponent,
    prompt_body: &'static LoadedQ4PromptBodyComponent,
}

unsafe impl Send for Qwen35Q4ComponentBinding {}

impl Qwen35Q4ComponentBinding {
    pub fn load(artifact_path: impl AsRef<Path>, expected_sha256: &str) -> Result<Self, String> {
        let artifact_path = artifact_path.as_ref();
        if !artifact_path.is_absolute() {
            return Err("qwen35_q4_component_artifact_path_not_absolute".into());
        }
        let expected_sha256 = expected_sha256.trim().to_ascii_lowercase();
        if expected_sha256.len() != 64
            || !expected_sha256.bytes().all(|byte| byte.is_ascii_hexdigit())
        {
            return Err("qwen35_q4_component_artifact_sha256_invalid".into());
        }
        let linear = Box::leak(Box::new(
            load_q4_linear_block_session_component(artifact_path, &expected_sha256)
                .map_err(|error| format!("qwen35_q4_linear_component_load:{error}"))?,
        ));
        let full = Box::leak(Box::new(
            load_q4_full_block_session_component(artifact_path, &expected_sha256)
                .map_err(|error| format!("qwen35_q4_full_component_load:{error}"))?,
        ));
        let token_body = Box::leak(Box::new(
            load_q4_token_body_component(artifact_path, &expected_sha256)
                .map_err(|error| format!("qwen35_q4_token_body_component_load:{error}"))?,
        ));
        let row_set_body = Box::leak(Box::new(
            load_q4_row_set_body_component(artifact_path, &expected_sha256)
                .map_err(|error| format!("qwen35_q4_row_set_body_component_load:{error}"))?,
        ));
        let prompt_body = Box::leak(Box::new(
            load_q4_prompt_body_component(artifact_path, &expected_sha256)
                .map_err(|error| format!("qwen35_q4_prompt_body_component_load:{error}"))?,
        ));
        for actual in [
            linear.inspection().artifact_sha256.as_str(),
            full.inspection().artifact_sha256.as_str(),
            token_body.inspection().artifact_sha256.as_str(),
            row_set_body.inspection().artifact_sha256.as_str(),
            prompt_body.inspection().artifact_sha256.as_str(),
        ] {
            if actual != expected_sha256 {
                return Err(format!(
                    "qwen35_q4_component_artifact_identity_changed:{actual}!={expected_sha256}"
                ));
            }
        }
        Ok(Self {
            artifact_path: artifact_path.to_path_buf(),
            artifact_sha256: expected_sha256,
            linear,
            full,
            token_body,
            row_set_body,
            prompt_body,
        })
    }

    pub fn linear(&self) -> &'static LoadedQ4LinearBlockSessionComponent {
        self.linear
    }

    pub fn full(&self) -> &'static LoadedQ4FullBlockSessionComponent {
        self.full
    }

    pub fn token_body(&self) -> &'static LoadedQ4TokenBodyComponent {
        self.token_body
    }

    pub fn row_set_body(&self) -> &'static LoadedQ4RowSetBodyComponent {
        self.row_set_body
    }

    pub fn prompt_body(&self) -> &'static LoadedQ4PromptBodyComponent {
        self.prompt_body
    }

    pub fn artifact_sha256(&self) -> &str {
        &self.artifact_sha256
    }

    pub fn receipt(&self) -> Value {
        json!({
            "schema_version": "lokai.qwen35.q4_component_binding.v1",
            "owner": "lokai_model_qwen36::q4_backend_runtime",
            "artifact_path": self.artifact_path,
            "artifact_sha256": self.artifact_sha256,
            "linear_module_id": self.linear.inspection().module_id,
            "full_module_id": self.full.inspection().module_id,
            "token_body_module_id": self.token_body.inspection().module_id,
            "row_set_body_module_id": self.row_set_body.inspection().module_id,
            "prompt_body_module_id": self.prompt_body.inspection().module_id,
            "prompt_body_transaction_rewind": self.prompt_body.supports_rewind(),
            "prompt_body_device_state_row_adoption": self.prompt_body.supports_adopt_rows(),
            "prompt_body_multimodal_mrope": self.prompt_body.supports_multimodal(),
            "hash_first": true,
            "process_pinned": true,
            "python_used": false,
            "monolith_callback": false,
        })
    }
}

impl Qwen35Q4CudaBackendBinding {
    pub fn bind(architecture: &str, variant: CudaQ4Q8BodyVariant) -> Result<Self, String> {
        Self::bind_with_kv_dtype(architecture, variant, KvCacheDtype::F32)
    }

    pub fn bind_with_kv_dtype(
        architecture: &str,
        variant: CudaQ4Q8BodyVariant,
        dtype: KvCacheDtype,
    ) -> Result<Self, String> {
        let projection = bind_bundled_projection_module(architecture, variant)?;
        projection.require_pb1_q4_body()?;
        let shared = bind_qwen35_shared_kernel_modules_with_dtype(architecture, dtype)?;
        if !shared.handles().is_complete() {
            return Err("qwen35_q4_backend_shared_handles_incomplete".into());
        }
        if projection.identity().architecture != shared.identity().architecture {
            return Err(format!(
                "qwen35_q4_backend_architecture_mismatch:{}!={}",
                projection.identity().architecture,
                shared.identity().architecture
            ));
        }
        let fingerprint_sha256 = backend_fingerprint(projection.identity(), shared.identity());
        Ok(Self {
            architecture: architecture.to_owned(),
            variant,
            fingerprint_sha256,
            projection,
            shared,
        })
    }

    pub fn architecture(&self) -> &str {
        &self.architecture
    }

    pub fn variant(&self) -> CudaQ4Q8BodyVariant {
        self.variant
    }

    pub fn projection_functions(&self) -> CudaQ4Q6ProjectionFunctionTable {
        self.projection.function_table()
    }

    pub fn token_io_handles(&self) -> Q4TokenIoKernelHandles {
        self.projection.token_io_handles()
    }

    pub fn shared_handles(&self) -> Qwen35SharedKernelHandles {
        self.shared.handles()
    }

    pub fn kv_dtype(&self) -> KvCacheDtype {
        self.shared.identity().kv_storage_dtype
    }

    pub fn fingerprint_sha256(&self) -> [u8; 32] {
        self.fingerprint_sha256
    }

    pub fn fingerprint_hex(&self) -> String {
        hex_sha256(self.fingerprint_sha256)
    }

    pub fn receipt(&self) -> Value {
        let projection = self.projection.identity();
        let shared = self.shared.identity();
        json!({
            "schema_version": "lokai.qwen35.q4_cuda_backend_binding.v1",
            "owner": "lokai_model_qwen36::q4_backend_runtime",
            "runtime_path_id": QWEN35_Q4_CUDA_BACKEND_PATH_ID,
            "architecture": self.architecture,
            "primary_kv_storage_dtype": self.kv_dtype().name(),
            "variant": self.variant.name(),
            "fingerprint_sha256": self.fingerprint_hex(),
            "projection_source_sha256": hex_sha256(projection.source_sha256),
            "projection_source_bytes": projection.source_bytes,
            "pointwise_source_sha256": hex_sha256(shared.pointwise_source_sha256),
            "pointwise_source_bytes": shared.pointwise_source_bytes,
            "linear_source_sha256": hex_sha256(shared.linear_source_sha256),
            "linear_source_bytes": shared.linear_source_bytes,
            "full_attention_source_sha256": hex_sha256(shared.full_attention_source_sha256),
            "full_attention_source_bytes": shared.full_attention_source_bytes,
            "full_attention_rows4_source_sha256": hex_sha256(shared.full_attention_rows4_source_sha256),
            "full_attention_rows4_source_bytes": shared.full_attention_rows4_source_bytes,
            "full_attention_segmented_source_sha256": hex_sha256(shared.full_attention_segmented_source_sha256),
            "full_attention_segmented_source_bytes": shared.full_attention_segmented_source_bytes,
            "projection_contract_complete": true,
            "token_io_contract_complete": self.token_io_handles().is_complete(),
            "shared_kernel_contract_complete": true,
            "python_used": false,
            "monolith_callback": false,
        })
    }
}

pub fn qwen35_q4_cuda_backend_fingerprint(
    architecture: &str,
    variant: CudaQ4Q8BodyVariant,
) -> Result<[u8; 32], String> {
    let projection =
        lokai_backend_cuda::q4_projection_module_runtime::source_identity(architecture, variant)?;
    let shared = lokai_backend_cuda::qwen35_shared_kernel_module_runtime::shared_kernel_identity(
        architecture,
    )?;
    Ok(backend_fingerprint(&projection, &shared))
}

fn backend_fingerprint(
    projection: &Q4ProjectionModuleIdentity,
    shared: &Qwen35SharedKernelIdentity,
) -> [u8; 32] {
    let mut digest = Sha256::new();
    digest.update(b"lokai.qwen35.q4_cuda_backend_binding.v1\0");
    digest.update((projection.architecture.len() as u64).to_le_bytes());
    digest.update(projection.architecture.as_bytes());
    digest.update((projection.variant.name().len() as u64).to_le_bytes());
    digest.update(projection.variant.name().as_bytes());
    digest.update(projection.source_sha256);
    digest.update(projection.source_bytes.to_le_bytes());
    digest.update(shared.pointwise_source_sha256);
    digest.update(shared.pointwise_source_bytes.to_le_bytes());
    digest.update(shared.linear_source_sha256);
    digest.update(shared.linear_source_bytes.to_le_bytes());
    digest.update(shared.full_attention_source_sha256);
    digest.update(shared.full_attention_source_bytes.to_le_bytes());
    digest.update(shared.full_attention_rows4_source_sha256);
    digest.update(shared.full_attention_rows4_source_bytes.to_le_bytes());
    digest.update(shared.full_attention_segmented_source_sha256);
    digest.update(shared.full_attention_segmented_source_bytes.to_le_bytes());
    digest.finalize().into()
}

fn hex_sha256(value: [u8; 32]) -> String {
    value.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fingerprint_binds_architecture_variant_and_every_source_role() {
        let reference =
            qwen35_q4_cuda_backend_fingerprint("compute_86", CudaQ4Q8BodyVariant::Reference)
                .unwrap();
        let vector =
            qwen35_q4_cuda_backend_fingerprint("compute_86", CudaQ4Q8BodyVariant::Pb1VectorHeaders)
                .unwrap();
        let other_arch =
            qwen35_q4_cuda_backend_fingerprint("compute_75", CudaQ4Q8BodyVariant::Reference)
                .unwrap();
        assert_ne!(reference, vector);
        assert_ne!(reference, other_arch);
        assert_ne!(reference, [0; 32]);
    }

    #[test]
    fn component_binding_rejects_unsealed_identity_before_dynamic_load() {
        assert!(Qwen35Q4ComponentBinding::load("relative.so", "invalid").is_err());
        assert!(Qwen35Q4ComponentBinding::load("relative.so", &"0".repeat(64)).is_err());
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires a built Q4 component artifact"]
    fn loads_all_q4_component_roles_from_one_sealed_artifact() {
        let path = std::env::var("LOKAI_TEST_Q4_COMPONENT_PATH").unwrap();
        let sha256 = std::env::var("LOKAI_TEST_Q4_COMPONENT_SHA256").unwrap();
        let binding = Qwen35Q4ComponentBinding::load(path, &sha256).unwrap();
        assert_eq!(binding.artifact_sha256(), sha256);
        assert_eq!(binding.receipt()["hash_first"], true);
        assert_eq!(binding.receipt()["monolith_callback"], false);
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires a CUDA device and NVRTC"]
    fn binds_complete_q4_backend_without_python_or_monolith() {
        let _stream = lokai_backend_cuda::cuda_session_stream::CudaSessionStream::create(
            "qwen35_q4_backend_runtime_test",
        )
        .unwrap();
        let architecture =
            std::env::var("LOKAI_TEST_CUDA_ARCH").unwrap_or_else(|_| "compute_86".to_owned());
        let binding =
            Qwen35Q4CudaBackendBinding::bind(&architecture, CudaQ4Q8BodyVariant::Pb1VectorHeaders)
                .unwrap();
        assert_eq!(binding.architecture(), architecture);
        assert!(binding.shared_handles().is_complete());
        assert_ne!(binding.fingerprint_sha256(), [0; 32]);
        assert_eq!(binding.receipt()["monolith_callback"], false);
    }
}
