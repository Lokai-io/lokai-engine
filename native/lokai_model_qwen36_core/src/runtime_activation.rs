//! Hash-bound model-pack activation for independently loaded Qwen sessions.
//!
//! Phase A supplies semantic authority. This module turns that authority into
//! one exact MLF catalog at session creation; token execution never receives
//! tensor-map JSON, filesystem search results, or process-local pointers.

use crate::{DenseTensorRolePlan, Qwen35ModelGeometry};
use lokai_runtime_core::{MlfSourceCatalog, MlfSourceSpec};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::fmt;
use std::path::{Component, Path, PathBuf};

pub const QWEN35_RUNTIME_PAYLOAD_SCHEMA_V1: &str = "lokai.qwen35.runtime_payload.v1";
pub const QWEN35_RUNTIME_PACK_LOCATOR_SCHEMA_V1: &str = "lokai.qwen35.runtime_pack_locator.v1";
pub const QWEN35_PHASE_A_MODULE_BINDING_SCHEMA_V1: &str = "lokai.phase_a.runtime_module_binding.v1";

const MAX_RUNTIME_PAYLOAD_BYTES: usize = 4 * 1024 * 1024;
const MAX_PHASE_A_CONTRACT_BYTES: usize = 4 * 1024 * 1024;
const MAX_MODEL_CONFIG_BYTES: u64 = 32 * 1024 * 1024;
const MAX_TENSOR_MAP_BYTES: u64 = 8 * 1024 * 1024;
const MAX_TOKENIZER_BYTES: u64 = 64 * 1024 * 1024;
const MAX_SOURCE_SPECS: usize = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Qwen35ExactSourcePipelineConfig {
    pub maximum_islands: usize,
    pub maximum_demands: usize,
    pub maximum_stage_bytes: u64,
    pub maximum_live_stages: usize,
    pub source_readers: usize,
    pub byte_balanced_readers: bool,
    pub automatic_read_ahead: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Qwen35Q1RuntimeBinding {
    pub cache_capacity_rows: u64,
    pub primary_kv_dtype_code: u32,
    pub output_projection_threads: u32,
    pub rope_theta: f32,
    pub top_k: u32,
    pub rms_epsilon: f32,
}

impl Qwen35Q1RuntimeBinding {
    pub fn kv_storage_name(self) -> &'static str {
        match self.primary_kv_dtype_code {
            1 => "f32",
            2 => "bf16",
            3 => "q8_page128_bf16_ring",
            _ => "unknown",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Qwen35Q4RuntimeBinding {
    pub component_artifact: PathBuf,
    pub component_sha256: [u8; 32],
    pub cuda_architecture: String,
    pub body_variant: String,
    pub cache_capacity_rows: u64,
    pub primary_kv_dtype_code: u32,
    pub projection_threads: u32,
    pub rope_theta: f32,
    pub top_k: u32,
    pub rms_epsilon: f32,
    pub prompt_prefill_mode: Qwen35Q4PromptPrefillMode,
    pub cached_decode_mode: Qwen35Q4CachedDecodeMode,
    pub input_rms_norm_mode: Qwen35Q4InputRmsNormMode,
    pub attention_input_mode: Qwen35Q4AttentionInputMode,
    pub output_head_mode: Qwen35Q4OutputHeadMode,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Qwen35MtpRuntimeBinding {
    pub pack_root: PathBuf,
    pub admitted_manifest_sha256: [u8; 32],
    pub model_config_sha256: [u8; 32],
    pub tokenizer_sha256: [u8; 32],
    pub expected_binding_sha256: [u8; 32],
    pub component_qualified_receipt_sha256: [u8; 32],
    pub full_lifecycle_speed_qualified: bool,
    pub production_admission: bool,
    pub policy_id: String,
    pub mode: String,
    pub draft_depth: u32,
    pub sources: Vec<MlfSourceSpec>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Qwen35Q4PromptPrefillMode {
    SequentialExact,
    BlockMajorExact,
}

impl Qwen35Q4PromptPrefillMode {
    pub fn from_name(value: &str) -> Option<Self> {
        match value {
            "sequential_exact" => Some(Self::SequentialExact),
            "block_major_exact" => Some(Self::BlockMajorExact),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::SequentialExact => "sequential_exact",
            Self::BlockMajorExact => "block_major_exact",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Qwen35Q4InputRmsNormMode {
    HostOrderF64,
    ParallelF32,
    ParallelF32Q8,
}

impl Qwen35Q4InputRmsNormMode {
    pub fn from_name(value: &str) -> Option<Self> {
        match value {
            "host_order_f64" => Some(Self::HostOrderF64),
            "parallel_f32" => Some(Self::ParallelF32),
            "parallel_f32_q8" => Some(Self::ParallelF32Q8),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::HostOrderF64 => "host_order_f64",
            Self::ParallelF32 => "parallel_f32",
            Self::ParallelF32Q8 => "parallel_f32_q8",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Qwen35Q4AttentionInputMode {
    ExactF32,
    GroupedQ8,
}

impl Qwen35Q4AttentionInputMode {
    pub fn from_name(value: &str) -> Option<Self> {
        match value {
            "exact_f32" => Some(Self::ExactF32),
            "grouped_q8" => Some(Self::GroupedQ8),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::ExactF32 => "exact_f32",
            Self::GroupedQ8 => "grouped_q8",
        }
    }

    pub const fn abi_code(self) -> u32 {
        match self {
            Self::ExactF32 => 0,
            Self::GroupedQ8 => 1,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Qwen35Q4OutputHeadMode {
    ExactF32,
    Q8,
    Q8FusedNorm,
}

impl Qwen35Q4OutputHeadMode {
    pub fn from_name(value: &str) -> Option<Self> {
        match value {
            "exact_f32" => Some(Self::ExactF32),
            "q8" => Some(Self::Q8),
            "q8_fused_norm" => Some(Self::Q8FusedNorm),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::ExactF32 => "exact_f32",
            Self::Q8 => "q8",
            Self::Q8FusedNorm => "q8_fused_norm",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Qwen35Q4CachedDecodeMode {
    Q8,
    ExactF32,
}

impl Qwen35Q4CachedDecodeMode {
    pub fn from_name(value: &str) -> Option<Self> {
        match value {
            "q8" => Some(Self::Q8),
            "exact_f32" => Some(Self::ExactF32),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Q8 => "q8",
            Self::ExactF32 => "exact_f32",
        }
    }
}

pub struct Qwen35RuntimeActivation {
    model_id: String,
    backend_id: String,
    qtype: String,
    phase_a_epoch: u64,
    phase_a_contract_sha256: [u8; 32],
    runtime_payload_sha256: [u8; 32],
    model_config_sha256: [u8; 32],
    tensor_map_sha256: [u8; 32],
    tokenizer_sha256: [u8; 32],
    role_plan_sha256: [u8; 32],
    role_plan: Option<DenseTensorRolePlan>,
    model_geometry: Option<Qwen35ModelGeometry>,
    kernel_module_sha256: [u8; 32],
    q1_runtime: Option<Qwen35Q1RuntimeBinding>,
    q4_runtime: Option<Qwen35Q4RuntimeBinding>,
    mtp_runtime: Option<Qwen35MtpRuntimeBinding>,
    source_pipeline: Qwen35ExactSourcePipelineConfig,
    catalog: MlfSourceCatalog,
}

#[derive(Debug)]
pub enum Qwen35RuntimeActivationError {
    EmptyIdentity(&'static str),
    InvalidEpoch,
    PayloadTooLarge(usize),
    PhaseAContractTooLarge(usize),
    PhaseAHashMismatch,
    PhaseAContractParse(String),
    PhaseAContractNotObject,
    PhaseASchemaMismatch(String),
    PhaseAContractUnexpectedField(String),
    PhaseAIdentityMismatch(&'static str),
    PhaseAPayloadHashMissing,
    PhaseAPayloadHashMismatch,
    PayloadParse(String),
    PayloadNotObject,
    PayloadSchemaMismatch(String),
    PayloadIdentityMismatch(&'static str),
    UnsupportedQtype(String),
    PackRootMissing,
    PackRootNotAbsolute(String),
    DigestMissing(&'static str),
    DigestInvalid(&'static str),
    DigestZero(&'static str),
    SourcesMissing,
    SourcesEmpty,
    SourcesExceeded(usize),
    SourcesInvalid(String),
    SourcePipelineMissing,
    SourcePipelineInvalid(&'static str),
    CatalogOpen(String),
    CatalogIdentityMismatch,
    CompiledRolePlanPartial,
    CompiledRolePlanInvalid(&'static str),
    CompiledRolePlanPathInvalid(&'static str),
    CompiledRolePlanRead(&'static str, String),
    CompiledRolePlanFileTooLarge(&'static str, u64),
    CompiledRolePlanParse(&'static str, String),
    CompiledRolePlanHashMismatch(&'static str),
    CompiledRolePlanBind(String),
    CompiledRolePlanIdentityMismatch,
    Q1RuntimeInvalid(&'static str),
    Q4RuntimeInvalid(&'static str),
    MtpRuntimeInvalid(&'static str),
}

impl fmt::Display for Qwen35RuntimeActivationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for Qwen35RuntimeActivationError {}

impl Qwen35RuntimeActivation {
    #[allow(clippy::too_many_arguments)]
    pub fn open(
        expected_model_id: &str,
        expected_backend_id: &str,
        phase_a_epoch: u64,
        sealed_phase_a_contract: &[u8],
        sealed_phase_a_contract_sha256: [u8; 32],
        runtime_payload: &[u8],
    ) -> Result<Self, Qwen35RuntimeActivationError> {
        if expected_model_id.trim().is_empty() {
            return Err(Qwen35RuntimeActivationError::EmptyIdentity("model_id"));
        }
        if expected_backend_id.trim().is_empty() {
            return Err(Qwen35RuntimeActivationError::EmptyIdentity("backend_id"));
        }
        if phase_a_epoch == 0 {
            return Err(Qwen35RuntimeActivationError::InvalidEpoch);
        }
        if runtime_payload.is_empty() || runtime_payload.len() > MAX_RUNTIME_PAYLOAD_BYTES {
            return Err(Qwen35RuntimeActivationError::PayloadTooLarge(
                runtime_payload.len(),
            ));
        }
        if sealed_phase_a_contract.is_empty()
            || sealed_phase_a_contract.len() > MAX_PHASE_A_CONTRACT_BYTES
        {
            return Err(Qwen35RuntimeActivationError::PhaseAContractTooLarge(
                sealed_phase_a_contract.len(),
            ));
        }
        if digest(sealed_phase_a_contract) != sealed_phase_a_contract_sha256 {
            return Err(Qwen35RuntimeActivationError::PhaseAHashMismatch);
        }

        let payload_sha256 = digest(runtime_payload);
        let phase_a: Value = serde_json::from_slice(sealed_phase_a_contract).map_err(|error| {
            Qwen35RuntimeActivationError::PhaseAContractParse(error.to_string())
        })?;
        let phase_a = phase_a
            .as_object()
            .ok_or(Qwen35RuntimeActivationError::PhaseAContractNotObject)?;
        const ALLOWED_PHASE_A_FIELDS: [&str; 9] = [
            "schema_version",
            "model_id",
            "backend_id",
            "runtime_path_id",
            "runtime_payload_sha256",
            "route_binding_sha256",
            "hardware_snapshot_sha256",
            "runtime_path_admission_sha256",
            "capability_route_receipt_sha256",
        ];
        if let Some(field) = phase_a
            .keys()
            .find(|field| !ALLOWED_PHASE_A_FIELDS.contains(&field.as_str()))
        {
            return Err(Qwen35RuntimeActivationError::PhaseAContractUnexpectedField(
                field.clone(),
            ));
        }
        let phase_schema = string_field(phase_a, "schema_version").unwrap_or_default();
        if phase_schema != QWEN35_PHASE_A_MODULE_BINDING_SCHEMA_V1 {
            return Err(Qwen35RuntimeActivationError::PhaseASchemaMismatch(
                phase_schema.to_string(),
            ));
        }
        require_identity(phase_a, "model_id", expected_model_id)
            .map_err(Qwen35RuntimeActivationError::PhaseAIdentityMismatch)?;
        require_identity(phase_a, "backend_id", expected_backend_id)
            .map_err(Qwen35RuntimeActivationError::PhaseAIdentityMismatch)?;
        let phase_payload_hash = string_field(phase_a, "runtime_payload_sha256")
            .ok_or(Qwen35RuntimeActivationError::PhaseAPayloadHashMissing)
            .and_then(|value| parse_digest(value, "runtime_payload_sha256"))?;
        if phase_payload_hash != payload_sha256 {
            return Err(Qwen35RuntimeActivationError::PhaseAPayloadHashMismatch);
        }

        let payload: Value = serde_json::from_slice(runtime_payload)
            .map_err(|error| Qwen35RuntimeActivationError::PayloadParse(error.to_string()))?;
        let payload = payload
            .as_object()
            .ok_or(Qwen35RuntimeActivationError::PayloadNotObject)?;
        let payload_schema = string_field(payload, "schema_version").unwrap_or_default();
        if payload_schema == QWEN35_RUNTIME_PACK_LOCATOR_SCHEMA_V1 {
            return Self::open_pack_locator(
                expected_model_id,
                expected_backend_id,
                phase_a_epoch,
                sealed_phase_a_contract_sha256,
                payload_sha256,
                payload,
            );
        }
        if payload_schema != QWEN35_RUNTIME_PAYLOAD_SCHEMA_V1 {
            return Err(Qwen35RuntimeActivationError::PayloadSchemaMismatch(
                payload_schema.to_string(),
            ));
        }
        require_identity(payload, "model_id", expected_model_id)
            .map_err(Qwen35RuntimeActivationError::PayloadIdentityMismatch)?;
        require_identity(payload, "backend_id", expected_backend_id)
            .map_err(Qwen35RuntimeActivationError::PayloadIdentityMismatch)?;
        let qtype = string_field(payload, "qtype")
            .ok_or(Qwen35RuntimeActivationError::EmptyIdentity("qtype"))?
            .to_ascii_uppercase();
        if !is_supported_runtime_qtype(&qtype) {
            return Err(Qwen35RuntimeActivationError::UnsupportedQtype(qtype));
        }
        let pack_root = string_field(payload, "pack_root")
            .ok_or(Qwen35RuntimeActivationError::PackRootMissing)?;
        if !Path::new(pack_root).is_absolute() {
            return Err(Qwen35RuntimeActivationError::PackRootNotAbsolute(
                pack_root.to_string(),
            ));
        }

        let admitted_manifest_sha256 = required_digest(payload, "admitted_manifest_sha256")?;
        let expected_catalog_sha256 = required_digest(payload, "catalog_sha256")?;
        let model_config_sha256 = required_digest(payload, "model_config_sha256")?;
        let tensor_map_sha256 = required_digest(payload, "tensor_map_sha256")?;
        let tokenizer_sha256 = required_digest(payload, "tokenizer_sha256")?;
        let role_plan_sha256 = required_digest(payload, "role_plan_sha256")?;
        let kernel_module_sha256 = required_digest(payload, "kernel_module_sha256")?;
        let q1_runtime = parse_q1_runtime(payload)?;
        let q4_runtime = parse_q4_runtime(payload)?;
        let mtp_runtime = parse_mtp_runtime(payload)?;
        let (role_plan, model_geometry) = parse_compiled_model_contract(
            payload,
            Path::new(pack_root),
            model_config_sha256,
            tensor_map_sha256,
            role_plan_sha256,
        )?;
        let source_pipeline = parse_source_pipeline(payload)?;
        let sources_value = payload
            .get("sources")
            .ok_or(Qwen35RuntimeActivationError::SourcesMissing)?;
        let source_count = sources_value
            .as_array()
            .ok_or(Qwen35RuntimeActivationError::SourcesMissing)?
            .len();
        if source_count == 0 {
            return Err(Qwen35RuntimeActivationError::SourcesEmpty);
        }
        if source_count > MAX_SOURCE_SPECS {
            return Err(Qwen35RuntimeActivationError::SourcesExceeded(source_count));
        }
        let sources: Vec<MlfSourceSpec> = serde_json::from_value(sources_value.clone())
            .map_err(|error| Qwen35RuntimeActivationError::SourcesInvalid(error.to_string()))?;
        let catalog = MlfSourceCatalog::open(pack_root, admitted_manifest_sha256, sources)
            .map_err(|error| Qwen35RuntimeActivationError::CatalogOpen(error.to_string()))?;
        if catalog.catalog_sha256() != expected_catalog_sha256 {
            return Err(Qwen35RuntimeActivationError::CatalogIdentityMismatch);
        }

        Ok(Self {
            model_id: expected_model_id.to_string(),
            backend_id: expected_backend_id.to_string(),
            qtype,
            phase_a_epoch,
            phase_a_contract_sha256: sealed_phase_a_contract_sha256,
            runtime_payload_sha256: payload_sha256,
            model_config_sha256,
            tensor_map_sha256,
            tokenizer_sha256,
            role_plan_sha256,
            role_plan,
            model_geometry,
            kernel_module_sha256,
            q1_runtime,
            q4_runtime,
            mtp_runtime,
            source_pipeline,
            catalog,
        })
    }

    fn open_pack_locator(
        expected_model_id: &str,
        expected_backend_id: &str,
        phase_a_epoch: u64,
        phase_a_contract_sha256: [u8; 32],
        runtime_payload_sha256: [u8; 32],
        payload: &serde_json::Map<String, Value>,
    ) -> Result<Self, Qwen35RuntimeActivationError> {
        require_identity(payload, "model_id", expected_model_id)
            .map_err(Qwen35RuntimeActivationError::PayloadIdentityMismatch)?;
        require_identity(payload, "backend_id", expected_backend_id)
            .map_err(Qwen35RuntimeActivationError::PayloadIdentityMismatch)?;
        let qtype = parse_qtype(payload)?;
        let pack_root = parse_pack_root(payload)?;
        let admitted_manifest_sha256 = required_digest(payload, "admitted_manifest_sha256")?;
        let source_artifact_sha256 = required_digest(payload, "source_artifact_sha256")?;
        let model_config_sha256 = required_digest(payload, "model_config_sha256")?;
        let tensor_map_sha256 = required_digest(payload, "tensor_map_sha256")?;
        let tokenizer_sha256 = required_digest(payload, "tokenizer_sha256")?;
        let kernel_module_sha256 = required_digest(payload, "kernel_module_sha256")?;
        let q1_runtime = parse_q1_runtime(payload)?;
        let q4_runtime = parse_q4_runtime(payload)?;
        let mtp_runtime = parse_mtp_runtime(payload)?;
        let source_pipeline = parse_source_pipeline(payload)?;
        let (role_plan, model_geometry) = bind_pack_locator_model_contract(
            payload,
            pack_root,
            model_config_sha256,
            tensor_map_sha256,
            tokenizer_sha256,
        )?;
        let sources = role_plan
            .bindings()
            .into_iter()
            .map(|binding| MlfSourceSpec {
                plan_slot: binding.plan_slot,
                relative_path: binding.mlf_relative_path.clone(),
                expected_tensor_name: binding.name.clone(),
                source_artifact_sha256,
                payload_slice: None,
            })
            .collect::<Vec<_>>();
        if sources.is_empty() {
            return Err(Qwen35RuntimeActivationError::SourcesEmpty);
        }
        if sources.len() > MAX_SOURCE_SPECS {
            return Err(Qwen35RuntimeActivationError::SourcesExceeded(sources.len()));
        }
        let catalog = MlfSourceCatalog::open(pack_root, admitted_manifest_sha256, sources)
            .map_err(|error| Qwen35RuntimeActivationError::CatalogOpen(error.to_string()))?;
        let role_plan_sha256 = role_plan.fingerprint_sha256;
        Ok(Self {
            model_id: expected_model_id.to_string(),
            backend_id: expected_backend_id.to_string(),
            qtype,
            phase_a_epoch,
            phase_a_contract_sha256,
            runtime_payload_sha256,
            model_config_sha256,
            tensor_map_sha256,
            tokenizer_sha256,
            role_plan_sha256,
            role_plan: Some(role_plan),
            model_geometry: Some(model_geometry),
            kernel_module_sha256,
            q1_runtime,
            q4_runtime,
            mtp_runtime,
            source_pipeline,
            catalog,
        })
    }

    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    pub fn backend_id(&self) -> &str {
        &self.backend_id
    }

    pub fn qtype(&self) -> &str {
        &self.qtype
    }

    pub fn catalog(&self) -> &MlfSourceCatalog {
        &self.catalog
    }

    pub fn source_pipeline_config(&self) -> Qwen35ExactSourcePipelineConfig {
        self.source_pipeline
    }

    pub fn role_plan(&self) -> Option<&DenseTensorRolePlan> {
        self.role_plan.as_ref()
    }

    pub fn model_geometry(&self) -> Option<&Qwen35ModelGeometry> {
        self.model_geometry.as_ref()
    }

    pub fn q4_runtime(&self) -> Option<&Qwen35Q4RuntimeBinding> {
        self.q4_runtime.as_ref()
    }

    pub fn q1_runtime(&self) -> Option<Qwen35Q1RuntimeBinding> {
        self.q1_runtime
    }

    pub fn mtp_runtime(&self) -> Option<&Qwen35MtpRuntimeBinding> {
        self.mtp_runtime.as_ref()
    }

    pub fn activation_receipt(&self) -> Value {
        serde_json::json!({
            "schema_version": "lokai.qwen35.runtime_activation_receipt.v1",
            "owner": "lokai_model_qwen36::runtime_activation",
            "model_id": self.model_id,
            "backend_id": self.backend_id,
            "qtype": self.qtype,
            "phase_a_epoch": self.phase_a_epoch,
            "phase_a_contract_sha256": hex_digest(&self.phase_a_contract_sha256),
            "runtime_payload_sha256": hex_digest(&self.runtime_payload_sha256),
            "admitted_manifest_sha256": hex_digest(&self.catalog.admitted_manifest_sha256()),
            "catalog_sha256": hex_digest(&self.catalog.catalog_sha256()),
            "model_config_sha256": hex_digest(&self.model_config_sha256),
            "tensor_map_sha256": hex_digest(&self.tensor_map_sha256),
            "tokenizer_sha256": hex_digest(&self.tokenizer_sha256),
            "role_plan_sha256": hex_digest(&self.role_plan_sha256),
            "compiled_role_plan": self.role_plan.is_some(),
            "compiled_role_plan_blocks": self.role_plan.as_ref().map(|plan| plan.blocks.len()).unwrap_or(0),
            "compiled_model_geometry": self.model_geometry.as_ref().map(|geometry| serde_json::json!({
                "hidden": geometry.hidden,
                "vocabulary": geometry.vocabulary,
                "blocks": geometry.blocks,
                "ffn": geometry.ffn,
                "rms_epsilon": geometry.rms_epsilon,
                "linear_num_k_heads": geometry.linear_num_k_heads,
                "linear_num_v_heads": geometry.linear_num_v_heads,
                "linear_head_k_dim": geometry.linear_head_k_dim,
                "linear_head_v_dim": geometry.linear_head_v_dim,
                "linear_conv_kernel": geometry.linear_conv_kernel,
                "full_heads": geometry.full_heads,
                "full_kv_heads": geometry.full_kv_heads,
                "full_head_dim": geometry.full_head_dim,
                "rope_dim": geometry.rope_dim,
                "rope_theta": geometry.rope_theta,
            })),
            "kernel_module_sha256": hex_digest(&self.kernel_module_sha256),
            "q1_runtime": self.q1_runtime.map(|binding| serde_json::json!({
                "primary_kv_storage_dtype": binding.kv_storage_name(),
                "cache_capacity_rows": binding.cache_capacity_rows,
                "output_projection_threads": binding.output_projection_threads,
                "rope_theta": binding.rope_theta,
                "top_k": binding.top_k,
                "rms_epsilon": binding.rms_epsilon,
            })),
            "q4_runtime": self.q4_runtime.as_ref().map(|binding| serde_json::json!({
                "component_artifact": binding.component_artifact,
                "component_sha256": hex_digest(&binding.component_sha256),
                "cuda_architecture": binding.cuda_architecture,
                "body_variant": binding.body_variant,
                "cache_capacity_rows": binding.cache_capacity_rows,
                "primary_kv_storage_dtype": if binding.primary_kv_dtype_code == 2 { "bf16" } else { "f32" },
                "projection_threads": binding.projection_threads,
                "rope_theta": binding.rope_theta,
                "top_k": binding.top_k,
                "rms_epsilon": binding.rms_epsilon,
                "prompt_prefill_mode": binding.prompt_prefill_mode.as_str(),
                "cached_decode_mode": binding.cached_decode_mode.as_str(),
                "input_rms_norm_mode": binding.input_rms_norm_mode.as_str(),
                "attention_input_mode": binding.attention_input_mode.as_str(),
                "output_head_mode": binding.output_head_mode.as_str(),
            })),
            "mtp_runtime": self.mtp_runtime.as_ref().map(|binding| serde_json::json!({
                "pack_root": binding.pack_root,
                "admitted_manifest_sha256": hex_digest(&binding.admitted_manifest_sha256),
                "model_config_sha256": hex_digest(&binding.model_config_sha256),
                "tokenizer_sha256": hex_digest(&binding.tokenizer_sha256),
                "expected_binding_sha256": hex_digest(&binding.expected_binding_sha256),
                "component_qualified_receipt_sha256": hex_digest(&binding.component_qualified_receipt_sha256),
                "full_lifecycle_speed_qualified": binding.full_lifecycle_speed_qualified,
                "production_admission": binding.production_admission,
                "policy_id": binding.policy_id,
                "mode": binding.mode,
                "draft_depth": binding.draft_depth,
                "source_count": binding.sources.len(),
            })),
            "source_count": self.catalog.len(),
            "source_pipeline": {
                "maximum_islands": self.source_pipeline.maximum_islands,
                "maximum_demands": self.source_pipeline.maximum_demands,
                "maximum_stage_bytes": self.source_pipeline.maximum_stage_bytes,
                "maximum_live_stages": self.source_pipeline.maximum_live_stages,
                "source_readers": self.source_pipeline.source_readers,
                "byte_balanced_readers": self.source_pipeline.byte_balanced_readers,
                "automatic_read_ahead": self.source_pipeline.automatic_read_ahead,
            },
            "tensor_map_lookup_in_token_loop": false,
            "process_local_pointer_in_payload": false,
            "torch_used": false,
        })
    }
}

fn parse_q1_runtime(
    payload: &serde_json::Map<String, Value>,
) -> Result<Option<Qwen35Q1RuntimeBinding>, Qwen35RuntimeActivationError> {
    let Some(value) = payload.get("q1_runtime") else {
        if payload.contains_key("tiled_context_kv_dtype") || payload.contains_key("tiled_context_candidate") {
            return Err(Qwen35RuntimeActivationError::Q1RuntimeInvalid("missing_q1_runtime"));
        }
        return Ok(None);
    };
    let object = value
        .as_object()
        .ok_or(Qwen35RuntimeActivationError::Q1RuntimeInvalid("object"))?;
    const ALLOWED_FIELDS: [&str; 5] = [
        "cache_capacity_rows",
        "output_projection_threads",
        "rope_theta",
        "top_k",
        "rms_epsilon",
    ];
    if object
        .keys()
        .any(|field| !ALLOWED_FIELDS.contains(&field.as_str()))
    {
        return Err(Qwen35RuntimeActivationError::Q1RuntimeInvalid(
            "unexpected_field",
        ));
    }
    let cache_capacity_rows = object
        .get("cache_capacity_rows")
        .and_then(Value::as_u64)
        .filter(|rows| match *rows {
            1..=8_192 => payload.get("tiled_context_candidate").is_none(),
            8_193..=262_144 if *rows <= 65_536 || matches!(
                payload.get("tiled_context_kv_dtype").and_then(Value::as_str),
                Some("bf16" | "q8_page128_bf16_ring")
            ) => {
                payload.get("tiled_context_candidate").and_then(Value::as_bool) == Some(true)
                    && payload.get("context_capacity_rows").and_then(Value::as_u64) == Some(*rows)
            }
            _ => false,
        })
        .ok_or(Qwen35RuntimeActivationError::Q1RuntimeInvalid(
            "cache_capacity_rows",
        ))?;
    let output_projection_threads = object
        .get("output_projection_threads")
        .and_then(Value::as_u64)
        .filter(|threads| (32..=1_024).contains(threads) && threads % 32 == 0)
        .and_then(|threads| u32::try_from(threads).ok())
        .ok_or(Qwen35RuntimeActivationError::Q1RuntimeInvalid(
            "output_projection_threads",
        ))?;
    let rope_theta = object
        .get("rope_theta")
        .and_then(Value::as_f64)
        .map(|value| value as f32)
        .filter(|value| value.is_finite() && *value > 0.0)
        .ok_or(Qwen35RuntimeActivationError::Q1RuntimeInvalid("rope_theta"))?;
    let top_k = object
        .get("top_k")
        .and_then(Value::as_u64)
        .filter(|value| matches!(value, 1 | 2))
        .and_then(|value| u32::try_from(value).ok())
        .ok_or(Qwen35RuntimeActivationError::Q1RuntimeInvalid("top_k"))?;
    let rms_epsilon = object
        .get("rms_epsilon")
        .and_then(Value::as_f64)
        .map(|value| value as f32)
        .filter(|value| value.is_finite() && *value > 0.0)
        .ok_or(Qwen35RuntimeActivationError::Q1RuntimeInvalid(
            "rms_epsilon",
        ))?;
    let primary_kv_dtype_code = match payload.get("tiled_context_kv_dtype") {
        None => 1,
        Some(Value::String(name)) if cache_capacity_rows > 8192 && name == "bf16" => 2,
        Some(Value::String(name))
            if cache_capacity_rows >= 65_536 && name == "q8_page128_bf16_ring" => 3,
        _ => return Err(Qwen35RuntimeActivationError::Q1RuntimeInvalid("tiled_context_kv_dtype")),
    };
    Ok(Some(Qwen35Q1RuntimeBinding {
        cache_capacity_rows,
        primary_kv_dtype_code,
        output_projection_threads,
        rope_theta,
        top_k,
        rms_epsilon,
    }))
}

fn parse_mtp_runtime(
    payload: &serde_json::Map<String, Value>,
) -> Result<Option<Qwen35MtpRuntimeBinding>, Qwen35RuntimeActivationError> {
    let Some(value) = payload.get("mtp_runtime") else {
        return Ok(None);
    };
    let object = value
        .as_object()
        .ok_or(Qwen35RuntimeActivationError::MtpRuntimeInvalid("object"))?;
    const ALLOWED_FIELDS: [&str; 12] = [
        "pack_root",
        "admitted_manifest_sha256",
        "model_config_sha256",
        "tokenizer_sha256",
        "expected_binding_sha256",
        "policy_id",
        "mode",
        "draft_depth",
        "sources",
        "component_qualified_receipt_sha256",
        "full_lifecycle_speed_qualified",
        "production_admission",
    ];
    if object
        .keys()
        .any(|field| !ALLOWED_FIELDS.contains(&field.as_str()))
    {
        return Err(Qwen35RuntimeActivationError::MtpRuntimeInvalid(
            "unexpected_field",
        ));
    }
    let pack_root = string_field(object, "pack_root")
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
        .ok_or(Qwen35RuntimeActivationError::MtpRuntimeInvalid("pack_root"))?;
    if !pack_root.is_absolute() {
        return Err(Qwen35RuntimeActivationError::MtpRuntimeInvalid(
            "pack_root_absolute",
        ));
    }
    let admitted_manifest_sha256 = required_digest(object, "admitted_manifest_sha256")?;
    let model_config_sha256 = required_digest(object, "model_config_sha256")?;
    let tokenizer_sha256 = required_digest(object, "tokenizer_sha256")?;
    let expected_binding_sha256 = required_digest(object, "expected_binding_sha256")?;
    let component_qualified_receipt_sha256 =
        required_digest(object, "component_qualified_receipt_sha256")?;
    let full_lifecycle_speed_qualified = object
        .get("full_lifecycle_speed_qualified")
        .and_then(Value::as_bool)
        .filter(|value| !*value)
        .ok_or(Qwen35RuntimeActivationError::MtpRuntimeInvalid(
            "full_lifecycle_speed_qualified",
        ))?;
    let production_admission = object
        .get("production_admission")
        .and_then(Value::as_bool)
        .filter(|value| !*value)
        .ok_or(Qwen35RuntimeActivationError::MtpRuntimeInvalid(
            "production_admission",
        ))?;
    let policy_id = string_field(object, "policy_id")
        .filter(|value| {
            !value.is_empty()
                && value.len() <= 256
                && value
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'))
        })
        .ok_or(Qwen35RuntimeActivationError::MtpRuntimeInvalid("policy_id"))?
        .to_owned();
    let mode = string_field(object, "mode")
        .filter(|value| *value == "prompt_boundary_once")
        .ok_or(Qwen35RuntimeActivationError::MtpRuntimeInvalid("mode"))?
        .to_owned();
    let draft_depth = object
        .get("draft_depth")
        .and_then(Value::as_u64)
        .and_then(|value| u32::try_from(value).ok())
        .filter(|value| *value == 3)
        .ok_or(Qwen35RuntimeActivationError::MtpRuntimeInvalid(
            "draft_depth",
        ))?;
    let sources_value = object
        .get("sources")
        .ok_or(Qwen35RuntimeActivationError::MtpRuntimeInvalid("sources"))?;
    let sources: Vec<MlfSourceSpec> = serde_json::from_value(sources_value.clone())
        .map_err(|_| Qwen35RuntimeActivationError::MtpRuntimeInvalid("sources"))?;
    if sources.len() != crate::QWEN35_MTP_ROLE_COUNT {
        return Err(Qwen35RuntimeActivationError::MtpRuntimeInvalid(
            "source_count",
        ));
    }
    for role in crate::QWEN35_MTP_ROLES {
        let Some(source) = sources
            .iter()
            .find(|source| source.plan_slot == role.plan_slot)
        else {
            return Err(Qwen35RuntimeActivationError::MtpRuntimeInvalid(
                "source_role_missing",
            ));
        };
        if source.expected_tensor_name != role.name
            || source.payload_slice.is_some()
            || source.source_artifact_sha256 == [0; 32]
        {
            return Err(Qwen35RuntimeActivationError::MtpRuntimeInvalid(
                "source_role_invalid",
            ));
        }
    }
    Ok(Some(Qwen35MtpRuntimeBinding {
        pack_root,
        admitted_manifest_sha256,
        model_config_sha256,
        tokenizer_sha256,
        expected_binding_sha256,
        component_qualified_receipt_sha256,
        full_lifecycle_speed_qualified,
        production_admission,
        policy_id,
        mode,
        draft_depth,
        sources,
    }))
}

fn parse_q4_runtime(
    payload: &serde_json::Map<String, Value>,
) -> Result<Option<Qwen35Q4RuntimeBinding>, Qwen35RuntimeActivationError> {
    let Some(value) = payload.get("q4_runtime") else {
        return Ok(None);
    };
    let object = value
        .as_object()
        .ok_or(Qwen35RuntimeActivationError::Q4RuntimeInvalid("object"))?;
    const ALLOWED_FIELDS: [&str; 15] = [
        "component_artifact",
        "component_sha256",
        "cuda_architecture",
        "body_variant",
        "cache_capacity_rows",
        "projection_threads",
        "rope_theta",
        "top_k",
        "rms_epsilon",
        "prompt_prefill_mode",
        "cached_decode_mode",
        "input_rms_norm_mode",
        "attention_input_mode",
        "output_head_mode",
        "primary_kv_storage_dtype",
    ];
    if object
        .keys()
        .any(|field| !ALLOWED_FIELDS.contains(&field.as_str()))
    {
        return Err(Qwen35RuntimeActivationError::Q4RuntimeInvalid(
            "unexpected_field",
        ));
    }
    let component_artifact = string_field(object, "component_artifact")
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
        .ok_or(Qwen35RuntimeActivationError::Q4RuntimeInvalid(
            "component_artifact",
        ))?;
    if !component_artifact.is_absolute() {
        return Err(Qwen35RuntimeActivationError::Q4RuntimeInvalid(
            "component_artifact_absolute",
        ));
    }
    let component_sha256 = required_digest(object, "component_sha256")?;
    let cuda_architecture = string_field(object, "cuda_architecture")
        .filter(|value| !value.is_empty() && value.len() <= 64)
        .ok_or(Qwen35RuntimeActivationError::Q4RuntimeInvalid(
            "cuda_architecture",
        ))?
        .to_owned();
    let body_variant = string_field(object, "body_variant")
        .filter(|value| {
            matches!(
                *value,
                "reference"
                    | "optimized"
                    | "pb1_vector_headers"
                    | "pb1_vector_headers_multiwarp_down"
                    | "pb1_vector_headers_multiwarp_ffn4x128"
                    | "pb1_vector_headers_row_pair"
                    | "pb1_vector_headers_row_pair_ffn"
                    | "pb1_vector_headers_row_pair_q8_sums"
                    | "pb1_vector_headers_mmvq_ffn4x128"
                    | "pb1_vector_headers_mmvq_ffn_mixer4x128"
                    | "pb1_vector_headers_mmvq_ffn_mixer_attention4x128"
                    | "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_tile8_4x128"
                    | "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_4x128"
                    | "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_4x128"
                    | "pb1_vector_headers_mmvq_ffn8x256_mixer_attention_prompt_vector_tile4_fused_norm_q8"
                    | "pb1_vector_headers_mmvq_ffn2x64_mixer_attention_prompt_vector_tile4_fused_norm_q8"
                    | "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_recurrent_update_output"
                    | "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_recurrent_split64"
                    | "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_compact_down_sums4x128"
                    | "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_pair_factors4x128"
                    | "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_pair_factors_half_broadcast4x128"
                    | "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_pair_factors_narrow_pair_headers4x128"
                    | "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_row_parallel4_fused_norm_q8_pair_factors4x128"
                    | "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_gate_up_role_parallel4_fused_norm_q8_pair_factors4x128"
                    | "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_all_pair_factors4x128"
                    | "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_pair_factors_gate8x256_down4x128"
                    | "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_decode_pair_factors4x128"
                    | "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_pair_factors_down_row_pair4x128"
                    | "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_pair_factors_fused_full_attention4x128"
                    | "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_pair_factors_sequential_rows2_4x128"
                    | "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_pair_factors_launch_bounds14_4x128"
                    | "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_pair_factors_streaming_loads4x128"
                    | "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_shared_tile8_fused_norm_q8_pair_factors8x256"
                    | "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_source_row_tile8_fused_norm_q8_pair_factors2x64"
                    | "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_pair_factors_cooperative_ffn4x128"
                    | "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_pair_factors_gate_up_output_q8_2x128"
                    | "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_pair_factors_decode_narrow_headers4x128"
                    | "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_pair_factors_parallel_state4x128"
                    | "pb1_vector_headers_mmvq_ffn_mixer_attention_broadcast4x128"
                    | "pb1_vector_headers_mmvq_ffn_mixer_attention_index32_4x128"
                    | "pb1_vector_headers_mmvq_ffn_mixer_attention_branchless_factors4x128"
                    | "pb1_vector_headers_mmvq_ffn_mixer_attention_narrow_headers4x128"
                    | "pb1_vector_headers_mmvq_ffn_mixer_attention_fast_math4x128"
                    | "pb1_vector_headers_mmvq_ffn_mixer_attention_fused_norm_q8_4x128"
                    | "pb1_vector_headers_mmvq_ffn_mixer_attention_q8_sums4x128"
            )
        })
        .ok_or(Qwen35RuntimeActivationError::Q4RuntimeInvalid(
            "body_variant",
        ))?
        .to_owned();
    let cache_capacity_rows = object
        .get("cache_capacity_rows")
        .and_then(Value::as_u64)
        .filter(|value| (1..=1_048_576).contains(value))
        .ok_or(Qwen35RuntimeActivationError::Q4RuntimeInvalid(
            "cache_capacity_rows",
        ))?;
    let projection_threads = match object.get("projection_threads") {
        None => 256,
        Some(Value::Number(value)) => value
            .as_u64()
            .and_then(|value| u32::try_from(value).ok())
            .filter(|value| (32..=1024).contains(value) && value % 32 == 0)
            .ok_or(Qwen35RuntimeActivationError::Q4RuntimeInvalid(
                "projection_threads",
            ))?,
        Some(_) => {
            return Err(Qwen35RuntimeActivationError::Q4RuntimeInvalid(
                "projection_threads",
            ))
        }
    };
    let rope_theta = object
        .get("rope_theta")
        .and_then(Value::as_f64)
        .map(|value| value as f32)
        .filter(|value| value.is_finite() && *value > 0.0)
        .ok_or(Qwen35RuntimeActivationError::Q4RuntimeInvalid("rope_theta"))?;
    let top_k = object
        .get("top_k")
        .and_then(Value::as_u64)
        .and_then(|value| u32::try_from(value).ok())
        .filter(|value| (1..=256).contains(value))
        .ok_or(Qwen35RuntimeActivationError::Q4RuntimeInvalid("top_k"))?;
    let rms_epsilon = object
        .get("rms_epsilon")
        .and_then(Value::as_f64)
        .map(|value| value as f32)
        .filter(|value| value.is_finite() && *value > 0.0)
        .ok_or(Qwen35RuntimeActivationError::Q4RuntimeInvalid(
            "rms_epsilon",
        ))?;
    let prompt_prefill_mode = match object.get("prompt_prefill_mode") {
        None => Qwen35Q4PromptPrefillMode::SequentialExact,
        Some(Value::String(value)) => Qwen35Q4PromptPrefillMode::from_name(value).ok_or(
            Qwen35RuntimeActivationError::Q4RuntimeInvalid("prompt_prefill_mode"),
        )?,
        Some(_) => {
            return Err(Qwen35RuntimeActivationError::Q4RuntimeInvalid(
                "prompt_prefill_mode",
            ))
        }
    };
    let cached_decode_mode = string_field(object, "cached_decode_mode")
        .and_then(Qwen35Q4CachedDecodeMode::from_name)
        .ok_or(Qwen35RuntimeActivationError::Q4RuntimeInvalid(
            "cached_decode_mode",
        ))?;
    let input_rms_norm_mode = match object.get("input_rms_norm_mode") {
        None => Qwen35Q4InputRmsNormMode::HostOrderF64,
        Some(Value::String(value)) => Qwen35Q4InputRmsNormMode::from_name(value).ok_or(
            Qwen35RuntimeActivationError::Q4RuntimeInvalid("input_rms_norm_mode"),
        )?,
        Some(_) => {
            return Err(Qwen35RuntimeActivationError::Q4RuntimeInvalid(
                "input_rms_norm_mode",
            ))
        }
    };
    let attention_input_mode = match object.get("attention_input_mode") {
        None => Qwen35Q4AttentionInputMode::ExactF32,
        Some(Value::String(value)) => Qwen35Q4AttentionInputMode::from_name(value).ok_or(
            Qwen35RuntimeActivationError::Q4RuntimeInvalid("attention_input_mode"),
        )?,
        Some(_) => {
            return Err(Qwen35RuntimeActivationError::Q4RuntimeInvalid(
                "attention_input_mode",
            ))
        }
    };
    let output_head_mode = match object.get("output_head_mode") {
        None => Qwen35Q4OutputHeadMode::ExactF32,
        Some(Value::String(value)) => Qwen35Q4OutputHeadMode::from_name(value).ok_or(
            Qwen35RuntimeActivationError::Q4RuntimeInvalid("output_head_mode"),
        )?,
        Some(_) => {
            return Err(Qwen35RuntimeActivationError::Q4RuntimeInvalid(
                "output_head_mode",
            ))
        }
    };
    let primary_kv_dtype_code = match object.get("primary_kv_storage_dtype") {
        None => 1,
        Some(Value::String(value)) if value == "f32" => 1,
        Some(Value::String(value)) if value == "bf16" => 2,
        Some(_) => {
            return Err(Qwen35RuntimeActivationError::Q4RuntimeInvalid(
                "primary_kv_storage_dtype",
            ))
        }
    };
    Ok(Some(Qwen35Q4RuntimeBinding {
        component_artifact,
        component_sha256,
        cuda_architecture,
        body_variant,
        cache_capacity_rows,
        primary_kv_dtype_code,
        projection_threads,
        rope_theta,
        top_k,
        rms_epsilon,
        prompt_prefill_mode,
        cached_decode_mode,
        input_rms_norm_mode,
        attention_input_mode,
        output_head_mode,
    }))
}

fn parse_qtype(
    payload: &serde_json::Map<String, Value>,
) -> Result<String, Qwen35RuntimeActivationError> {
    let qtype = string_field(payload, "qtype")
        .ok_or(Qwen35RuntimeActivationError::EmptyIdentity("qtype"))?
        .to_ascii_uppercase();
    if !is_supported_runtime_qtype(&qtype) {
        return Err(Qwen35RuntimeActivationError::UnsupportedQtype(qtype));
    }
    Ok(qtype)
}

fn is_supported_runtime_qtype(qtype: &str) -> bool {
    matches!(qtype, "BF16" | "Q1_0" | "Q2_0" | "Q4_K" | "Q6_K" | "Q8_0")
}

fn parse_pack_root<'a>(
    payload: &'a serde_json::Map<String, Value>,
) -> Result<&'a Path, Qwen35RuntimeActivationError> {
    let pack_root =
        string_field(payload, "pack_root").ok_or(Qwen35RuntimeActivationError::PackRootMissing)?;
    let path = Path::new(pack_root);
    if !path.is_absolute() {
        return Err(Qwen35RuntimeActivationError::PackRootNotAbsolute(
            pack_root.to_string(),
        ));
    }
    Ok(path)
}

fn bind_pack_locator_model_contract(
    payload: &serde_json::Map<String, Value>,
    pack_root: &Path,
    model_config_sha256: [u8; 32],
    tensor_map_sha256: [u8; 32],
    tokenizer_sha256: [u8; 32],
) -> Result<(DenseTensorRolePlan, Qwen35ModelGeometry), Qwen35RuntimeActivationError> {
    let relative_path = |field: &'static str| {
        payload
            .get(field)
            .and_then(Value::as_str)
            .filter(|value| !value.is_empty())
            .ok_or(Qwen35RuntimeActivationError::CompiledRolePlanInvalid(field))
    };
    let model_config_path = relative_path("model_config_relative_path")?;
    let tensor_map_path = relative_path("tensor_map_relative_path")?;
    let tokenizer_path = relative_path("tokenizer_relative_path")?;
    let block_count = payload
        .get("role_plan_block_count")
        .and_then(Value::as_u64)
        .and_then(|value| usize::try_from(value).ok())
        .filter(|value| *value > 0 && *value <= 256)
        .ok_or(Qwen35RuntimeActivationError::CompiledRolePlanInvalid(
            "role_plan_block_count",
        ))?;
    let config_bytes = read_bound_pack_file(
        pack_root,
        model_config_path,
        "model_config_relative_path",
        MAX_MODEL_CONFIG_BYTES,
    )?;
    let tensor_map_bytes = read_bound_pack_file(
        pack_root,
        tensor_map_path,
        "tensor_map_relative_path",
        MAX_TENSOR_MAP_BYTES,
    )?;
    let tokenizer_bytes = read_bound_pack_file(
        pack_root,
        tokenizer_path,
        "tokenizer_relative_path",
        MAX_TOKENIZER_BYTES,
    )?;
    for (field, actual, expected) in [
        (
            "model_config_relative_path",
            digest(&config_bytes),
            model_config_sha256,
        ),
        (
            "tensor_map_relative_path",
            digest(&tensor_map_bytes),
            tensor_map_sha256,
        ),
        (
            "tokenizer_relative_path",
            digest(&tokenizer_bytes),
            tokenizer_sha256,
        ),
    ] {
        if actual != expected {
            return Err(Qwen35RuntimeActivationError::CompiledRolePlanHashMismatch(
                field,
            ));
        }
    }
    let config: Value = serde_json::from_slice(&config_bytes).map_err(|error| {
        Qwen35RuntimeActivationError::CompiledRolePlanParse(
            "model_config_relative_path",
            error.to_string(),
        )
    })?;
    let tensor_map: Value = serde_json::from_slice(&tensor_map_bytes).map_err(|error| {
        Qwen35RuntimeActivationError::CompiledRolePlanParse(
            "tensor_map_relative_path",
            error.to_string(),
        )
    })?;
    let role_plan = DenseTensorRolePlan::bind_json(&config, &tensor_map, block_count)
        .map_err(|error| Qwen35RuntimeActivationError::CompiledRolePlanBind(error.to_string()))?;
    let geometry = Qwen35ModelGeometry::bind_json(&config, &role_plan)
        .map_err(|error| Qwen35RuntimeActivationError::CompiledRolePlanBind(error.to_string()))?;
    Ok((role_plan, geometry))
}

fn parse_compiled_model_contract(
    payload: &serde_json::Map<String, Value>,
    pack_root: &Path,
    model_config_sha256: [u8; 32],
    tensor_map_sha256: [u8; 32],
    role_plan_sha256: [u8; 32],
) -> Result<(Option<DenseTensorRolePlan>, Option<Qwen35ModelGeometry>), Qwen35RuntimeActivationError>
{
    let inline_config = payload.get("model_config_json");
    let inline_tensor_map = payload.get("tensor_map_json");
    let path_config = payload.get("model_config_relative_path");
    let path_tensor_map = payload.get("tensor_map_relative_path");
    let block_count = payload.get("role_plan_block_count");
    if inline_config.is_none()
        && inline_tensor_map.is_none()
        && path_config.is_none()
        && path_tensor_map.is_none()
        && block_count.is_none()
    {
        return Ok((None, None));
    }
    let inline_complete = inline_config.is_some() && inline_tensor_map.is_some();
    let path_complete = path_config.is_some() && path_tensor_map.is_some();
    let inline_partial = inline_config.is_some() != inline_tensor_map.is_some();
    let path_partial = path_config.is_some() != path_tensor_map.is_some();
    if block_count.is_none() || inline_partial || path_partial || inline_complete == path_complete {
        return Err(Qwen35RuntimeActivationError::CompiledRolePlanPartial);
    }
    let block_count = block_count
        .and_then(Value::as_u64)
        .and_then(|value| usize::try_from(value).ok())
        .filter(|value| *value > 0 && *value <= 256)
        .ok_or(Qwen35RuntimeActivationError::CompiledRolePlanInvalid(
            "role_plan_block_count",
        ))?;
    let (config_bytes, tensor_map_bytes, config_field, tensor_map_field) = if inline_complete {
        let config = inline_config.and_then(Value::as_str).ok_or(
            Qwen35RuntimeActivationError::CompiledRolePlanInvalid("model_config_json"),
        )?;
        let tensor_map = inline_tensor_map.and_then(Value::as_str).ok_or(
            Qwen35RuntimeActivationError::CompiledRolePlanInvalid("tensor_map_json"),
        )?;
        (
            config.as_bytes().to_vec(),
            tensor_map.as_bytes().to_vec(),
            "model_config_json",
            "tensor_map_json",
        )
    } else {
        let config_path = path_config.and_then(Value::as_str).ok_or(
            Qwen35RuntimeActivationError::CompiledRolePlanInvalid("model_config_relative_path"),
        )?;
        let tensor_map_path = path_tensor_map.and_then(Value::as_str).ok_or(
            Qwen35RuntimeActivationError::CompiledRolePlanInvalid("tensor_map_relative_path"),
        )?;
        (
            read_bound_pack_file(
                pack_root,
                config_path,
                "model_config_relative_path",
                MAX_MODEL_CONFIG_BYTES,
            )?,
            read_bound_pack_file(
                pack_root,
                tensor_map_path,
                "tensor_map_relative_path",
                MAX_TENSOR_MAP_BYTES,
            )?,
            "model_config_relative_path",
            "tensor_map_relative_path",
        )
    };
    if digest(&config_bytes) != model_config_sha256 {
        return Err(Qwen35RuntimeActivationError::CompiledRolePlanHashMismatch(
            config_field,
        ));
    }
    if digest(&tensor_map_bytes) != tensor_map_sha256 {
        return Err(Qwen35RuntimeActivationError::CompiledRolePlanHashMismatch(
            tensor_map_field,
        ));
    }
    let config: Value = serde_json::from_slice(&config_bytes).map_err(|error| {
        Qwen35RuntimeActivationError::CompiledRolePlanParse(config_field, error.to_string())
    })?;
    let tensor_map: Value = serde_json::from_slice(&tensor_map_bytes).map_err(|error| {
        Qwen35RuntimeActivationError::CompiledRolePlanParse(tensor_map_field, error.to_string())
    })?;
    let role_plan = DenseTensorRolePlan::bind_json(&config, &tensor_map, block_count)
        .map_err(|error| Qwen35RuntimeActivationError::CompiledRolePlanBind(error.to_string()))?;
    if role_plan.fingerprint_sha256 != role_plan_sha256 {
        return Err(Qwen35RuntimeActivationError::CompiledRolePlanIdentityMismatch);
    }
    let geometry = Qwen35ModelGeometry::bind_json(&config, &role_plan)
        .map_err(|error| Qwen35RuntimeActivationError::CompiledRolePlanBind(error.to_string()))?;
    Ok((Some(role_plan), Some(geometry)))
}

fn read_bound_pack_file(
    pack_root: &Path,
    relative_path: &str,
    field: &'static str,
    maximum_bytes: u64,
) -> Result<Vec<u8>, Qwen35RuntimeActivationError> {
    let relative = Path::new(relative_path);
    if relative_path.is_empty()
        || relative.is_absolute()
        || !relative
            .components()
            .all(|component| matches!(component, Component::Normal(_)))
    {
        return Err(Qwen35RuntimeActivationError::CompiledRolePlanPathInvalid(
            field,
        ));
    }
    let canonical_root = pack_root.canonicalize().map_err(|error| {
        Qwen35RuntimeActivationError::CompiledRolePlanRead(field, error.to_string())
    })?;
    let path = canonical_root
        .join(relative)
        .canonicalize()
        .map_err(|error| {
            Qwen35RuntimeActivationError::CompiledRolePlanRead(field, error.to_string())
        })?;
    if !path.starts_with(&canonical_root) {
        return Err(Qwen35RuntimeActivationError::CompiledRolePlanPathInvalid(
            field,
        ));
    }
    let length = path
        .metadata()
        .map_err(|error| {
            Qwen35RuntimeActivationError::CompiledRolePlanRead(field, error.to_string())
        })?
        .len();
    if length == 0 || length > maximum_bytes {
        return Err(Qwen35RuntimeActivationError::CompiledRolePlanFileTooLarge(
            field, length,
        ));
    }
    std::fs::read(path).map_err(|error| {
        Qwen35RuntimeActivationError::CompiledRolePlanRead(field, error.to_string())
    })
}

fn parse_source_pipeline(
    payload: &serde_json::Map<String, Value>,
) -> Result<Qwen35ExactSourcePipelineConfig, Qwen35RuntimeActivationError> {
    let source = payload
        .get("source_pipeline")
        .and_then(Value::as_object)
        .ok_or(Qwen35RuntimeActivationError::SourcePipelineMissing)?;
    let bounded_usize = |field: &'static str, maximum: u64| {
        let value = source
            .get(field)
            .and_then(Value::as_u64)
            .ok_or(Qwen35RuntimeActivationError::SourcePipelineInvalid(field))?;
        if value == 0 || value > maximum || value > usize::MAX as u64 {
            return Err(Qwen35RuntimeActivationError::SourcePipelineInvalid(field));
        }
        Ok(value as usize)
    };
    let maximum_stage_bytes = source
        .get("maximum_stage_bytes")
        .and_then(Value::as_u64)
        .filter(|value| *value > 0 && *value <= 16 * 1024 * 1024 * 1024)
        .ok_or(Qwen35RuntimeActivationError::SourcePipelineInvalid(
            "maximum_stage_bytes",
        ))?;
    let boolean = |field: &'static str| {
        source
            .get(field)
            .and_then(Value::as_bool)
            .ok_or(Qwen35RuntimeActivationError::SourcePipelineInvalid(field))
    };
    Ok(Qwen35ExactSourcePipelineConfig {
        maximum_islands: bounded_usize("maximum_islands", 256)?,
        maximum_demands: bounded_usize("maximum_demands", MAX_SOURCE_SPECS as u64)?,
        maximum_stage_bytes,
        maximum_live_stages: bounded_usize("maximum_live_stages", 4)?,
        source_readers: bounded_usize("source_readers", 64)?,
        byte_balanced_readers: boolean("byte_balanced_readers")?,
        automatic_read_ahead: boolean("automatic_read_ahead")?,
    })
}

fn string_field<'a>(object: &'a serde_json::Map<String, Value>, field: &str) -> Option<&'a str> {
    object.get(field).and_then(Value::as_str)
}

fn require_identity(
    object: &serde_json::Map<String, Value>,
    field: &'static str,
    expected: &str,
) -> Result<(), &'static str> {
    if string_field(object, field) == Some(expected) {
        Ok(())
    } else {
        Err(field)
    }
}

fn required_digest(
    object: &serde_json::Map<String, Value>,
    field: &'static str,
) -> Result<[u8; 32], Qwen35RuntimeActivationError> {
    let value =
        string_field(object, field).ok_or(Qwen35RuntimeActivationError::DigestMissing(field))?;
    parse_digest(value, field)
}

fn parse_digest(
    value: &str,
    field: &'static str,
) -> Result<[u8; 32], Qwen35RuntimeActivationError> {
    if value.len() != 64 {
        return Err(Qwen35RuntimeActivationError::DigestInvalid(field));
    }
    let mut result = [0u8; 32];
    for (index, byte) in result.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&value[index * 2..index * 2 + 2], 16)
            .map_err(|_| Qwen35RuntimeActivationError::DigestInvalid(field))?;
    }
    if result == [0; 32] {
        return Err(Qwen35RuntimeActivationError::DigestZero(field));
    }
    Ok(result)
}

fn digest(value: &[u8]) -> [u8; 32] {
    Sha256::digest(value).into()
}

fn hex_digest(value: &[u8; 32]) -> String {
    value.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_head_mode_names_are_sealed_and_round_trip() {
        for mode in [
            Qwen35Q4OutputHeadMode::ExactF32,
            Qwen35Q4OutputHeadMode::Q8,
            Qwen35Q4OutputHeadMode::Q8FusedNorm,
        ] {
            assert_eq!(Qwen35Q4OutputHeadMode::from_name(mode.as_str()), Some(mode));
        }
        assert_eq!(Qwen35Q4OutputHeadMode::from_name("fused"), None);
    }
    use lokai_runtime_core::MlfPayloadSlice;
    use serde_json::json;
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_root(label: &str) -> std::path::PathBuf {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!("lokai-{label}-{nonce}"));
        fs::create_dir_all(&root).unwrap();
        root
    }

    fn write_mlf(path: &Path, name: &str, payload: &[u8]) {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"MLF1");
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.push(1);
        bytes.push(0);
        bytes.extend_from_slice(&(name.len() as u16).to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        bytes.extend_from_slice(name.as_bytes());
        bytes.extend_from_slice(payload);
        fs::write(path, bytes).unwrap();
    }

    fn fixture() -> (std::path::PathBuf, Vec<u8>, Vec<u8>, [u8; 32]) {
        let root = temp_root("qwen35-runtime-activation");
        write_mlf(&root.join("tensor.mlf"), "tensor", &[1, 2, 3, 4]);
        let manifest = [3; 32];
        let source = MlfSourceSpec {
            plan_slot: 1,
            relative_path: "tensor.mlf".into(),
            expected_tensor_name: "tensor".into(),
            source_artifact_sha256: [4; 32],
            payload_slice: Some(MlfPayloadSlice {
                offset_bytes: 0,
                length_bytes: 4,
            }),
        };
        let catalog = MlfSourceCatalog::open(&root, manifest, [source.clone()]).unwrap();
        let payload = serde_json::to_vec(&json!({
            "schema_version": QWEN35_RUNTIME_PAYLOAD_SCHEMA_V1,
            "model_id": "bonsai-qwen35",
            "backend_id": "cuda",
            "qtype": "Q1_0",
            "pack_root": root,
            "admitted_manifest_sha256": hex_digest(&manifest),
            "catalog_sha256": hex_digest(&catalog.catalog_sha256()),
            "model_config_sha256": hex_digest(&[5; 32]),
            "tensor_map_sha256": hex_digest(&[6; 32]),
            "tokenizer_sha256": hex_digest(&[7; 32]),
            "role_plan_sha256": hex_digest(&[8; 32]),
            "kernel_module_sha256": hex_digest(&[9; 32]),
            "source_pipeline": {
                "maximum_islands": 64,
                "maximum_demands": 1024,
                "maximum_stage_bytes": 1073741824u64,
                "maximum_live_stages": 2,
                "source_readers": 4,
                "byte_balanced_readers": true,
                "automatic_read_ahead": false,
            },
            "sources": [source],
        }))
        .unwrap();
        let phase_a = serde_json::to_vec(&json!({
            "schema_version": QWEN35_PHASE_A_MODULE_BINDING_SCHEMA_V1,
            "model_id": "bonsai-qwen35",
            "backend_id": "cuda",
            "runtime_payload_sha256": hex_digest(&digest(&payload)),
        }))
        .unwrap();
        let phase_hash = digest(&phase_a);
        (root, payload, phase_a, phase_hash)
    }

    #[test]
    fn opens_exact_catalog_from_sealed_phase_a_binding() {
        let (root, payload, phase_a, phase_hash) = fixture();
        let activation = Qwen35RuntimeActivation::open(
            "bonsai-qwen35",
            "cuda",
            7,
            &phase_a,
            phase_hash,
            &payload,
        )
        .unwrap();
        assert_eq!(activation.qtype(), "Q1_0");
        assert_eq!(activation.catalog().len(), 1);
        assert_eq!(activation.source_pipeline_config().source_readers, 4);
        assert!(activation.role_plan().is_none());
        assert_eq!(activation.activation_receipt()["phase_a_epoch"], 7);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn admits_bf16_activation_without_claiming_an_executor() {
        let (root, payload, _, _) = fixture();
        let mut payload_value: Value = serde_json::from_slice(&payload).unwrap();
        payload_value["qtype"] = json!("bf16");
        let payload = serde_json::to_vec(&payload_value).unwrap();
        let phase_a = serde_json::to_vec(&json!({
            "schema_version": QWEN35_PHASE_A_MODULE_BINDING_SCHEMA_V1,
            "model_id": "bonsai-qwen35",
            "backend_id": "cuda",
            "runtime_payload_sha256": hex_digest(&digest(&payload)),
        }))
        .unwrap();
        let activation = Qwen35RuntimeActivation::open(
            "bonsai-qwen35",
            "cuda",
            7,
            &phase_a,
            digest(&phase_a),
            &payload,
        )
        .unwrap();
        assert_eq!(activation.qtype(), "BF16");
        assert!(activation.q1_runtime().is_none());
        assert!(activation.q4_runtime().is_none());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn rejects_unmanaged_f32_activation() {
        let (root, payload, _, _) = fixture();
        let mut payload_value: Value = serde_json::from_slice(&payload).unwrap();
        payload_value["qtype"] = json!("F32");
        let payload = serde_json::to_vec(&payload_value).unwrap();
        let phase_a = serde_json::to_vec(&json!({
            "schema_version": QWEN35_PHASE_A_MODULE_BINDING_SCHEMA_V1,
            "model_id": "bonsai-qwen35",
            "backend_id": "cuda",
            "runtime_payload_sha256": hex_digest(&digest(&payload)),
        }))
        .unwrap();
        assert!(matches!(
            Qwen35RuntimeActivation::open(
                "bonsai-qwen35",
                "cuda",
                7,
                &phase_a,
                digest(&phase_a),
                &payload,
            ),
            Err(Qwen35RuntimeActivationError::UnsupportedQtype(qtype)) if qtype == "F32"
        ));
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn rejects_payload_changed_after_phase_a_seal() {
        let (root, mut payload, phase_a, phase_hash) = fixture();
        payload.push(b' ');
        assert!(matches!(
            Qwen35RuntimeActivation::open(
                "bonsai-qwen35",
                "cuda",
                7,
                &phase_a,
                phase_hash,
                &payload,
            ),
            Err(Qwen35RuntimeActivationError::PhaseAPayloadHashMismatch)
        ));
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn rejects_semantic_overlay_in_runtime_binding() {
        let (root, payload, phase_a, _) = fixture();
        let mut phase_a_value: Value = serde_json::from_slice(&phase_a).unwrap();
        phase_a_value["charm_overlay"] = json!({"applied": true});
        let phase_a = serde_json::to_vec(&phase_a_value).unwrap();
        assert!(matches!(
            Qwen35RuntimeActivation::open(
                "bonsai-qwen35",
                "cuda",
                7,
                &phase_a,
                digest(&phase_a),
                &payload,
            ),
            Err(Qwen35RuntimeActivationError::PhaseAContractUnexpectedField(field))
                if field == "charm_overlay"
        ));
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn extended_q1_requires_an_explicit_matching_capacity() {
        let mut payload = json!({
            "q1_runtime": {
                "cache_capacity_rows": 8_193,
                "output_projection_threads": 1024,
                "rope_theta": 10_000_000.0,
                "top_k": 2,
                "rms_epsilon": 1.0e-6,
            }
        });
        assert!(parse_q1_runtime(payload.as_object().unwrap()).is_err());
        payload["tiled_context_candidate"] = json!(true);
        assert!(parse_q1_runtime(payload.as_object().unwrap()).is_err());
        payload["context_capacity_rows"] = json!(8_192);
        assert!(parse_q1_runtime(payload.as_object().unwrap()).is_err());
        for (rows, valid) in [(8_192, false), (8_193, true), (65_536, true), (65_537, false)] {
            payload["context_capacity_rows"] = json!(rows);
            payload["q1_runtime"]["cache_capacity_rows"] = json!(rows);
            assert_eq!(parse_q1_runtime(payload.as_object().unwrap()).is_ok(), valid);
        }
        payload["context_capacity_rows"] = json!(65_536);
        payload["q1_runtime"]["cache_capacity_rows"] = json!(65_536);
        let parse = |v: &Value| parse_q1_runtime(v.as_object().unwrap());
        assert_eq!(parse(&payload).unwrap().unwrap().primary_kv_dtype_code, 1);
        payload["tiled_context_kv_dtype"] = json!("bf16");
        assert_eq!(parse(&payload).unwrap().unwrap().primary_kv_dtype_code, 2);
        for rows in [65_537, 131_072, 131_073, 262_144, 262_145] {
            payload["context_capacity_rows"] = json!(rows);
            payload["q1_runtime"]["cache_capacity_rows"] = json!(rows);
            assert_eq!(parse(&payload).is_ok(), rows <= 262_144);
        }
        payload["context_capacity_rows"] = json!(65_536);
        payload["q1_runtime"]["cache_capacity_rows"] = json!(65_536);
        payload["tiled_context_kv_dtype"] = json!("q8_page128_bf16_ring");
        for rows in [8_192, 65_535, 65_536, 131_073, 262_144, 262_145] {
            payload["q1_runtime"]["cache_capacity_rows"] = json!(rows);
            payload["context_capacity_rows"] = json!(rows);
            let result = parse(&payload);
            if (65_536..=262_144).contains(&rows) {
                let binding = result.unwrap().unwrap();
                assert_eq!(binding.primary_kv_dtype_code, 3);
                assert_eq!(binding.kv_storage_name(), "q8_page128_bf16_ring");
            } else {
                assert!(result.is_err());
            }
        }
        payload["q1_runtime"]["cache_capacity_rows"] = json!(65_536);
        payload["context_capacity_rows"] = json!(65_536);
        for invalid in [json!("f16"), json!(2), Value::Null] {
            payload["tiled_context_kv_dtype"] = invalid;
            assert!(parse(&payload).is_err());
        }
        payload["tiled_context_kv_dtype"] = json!("bf16");
        payload.as_object_mut().unwrap().remove("tiled_context_candidate");
        payload["q1_runtime"]["cache_capacity_rows"] = json!(2_048);
        assert!(parse(&payload).is_err());
        payload.as_object_mut().unwrap().remove("q1_runtime");
        assert!(parse(&payload).is_err());
    }

    #[test]
    fn binds_q1_hardware_shape_inside_sealed_payload() {
        let (root, payload, _, _) = fixture();
        let mut payload_value: Value = serde_json::from_slice(&payload).unwrap();
        payload_value["q1_runtime"] = json!({
            "cache_capacity_rows": 2048,
            "output_projection_threads": 1024,
            "rope_theta": 10_000_000.0,
            "top_k": 2,
            "rms_epsilon": 1.0e-6,
        });
        let payload = serde_json::to_vec(&payload_value).unwrap();
        let phase_a = serde_json::to_vec(&json!({
            "schema_version": QWEN35_PHASE_A_MODULE_BINDING_SCHEMA_V1,
            "model_id": "bonsai-qwen35",
            "backend_id": "cuda",
            "runtime_payload_sha256": hex_digest(&digest(&payload)),
        }))
        .unwrap();
        let activation = Qwen35RuntimeActivation::open(
            "bonsai-qwen35",
            "cuda",
            7,
            &phase_a,
            digest(&phase_a),
            &payload,
        )
        .unwrap();
        let binding = activation.q1_runtime().unwrap();
        assert_eq!(binding.cache_capacity_rows, 2048);
        assert_eq!(binding.output_projection_threads, 1024);
        assert_eq!(binding.top_k, 2);
        assert_eq!(
            activation.activation_receipt()["q1_runtime"]["cache_capacity_rows"],
            2048
        );
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn binds_q4_component_and_hardware_policy_inside_sealed_payload() {
        let (root, payload, _, _) = fixture();
        let mut payload_value: Value = serde_json::from_slice(&payload).unwrap();
        payload_value["qtype"] = json!("Q4_K");
        payload_value["q4_runtime"] = json!({
            "component_artifact": root.join("libq4_component.so"),
            "component_sha256": hex_digest(&[10; 32]),
            "cuda_architecture": "compute_86",
            "body_variant": "pb1_vector_headers_mmvq_ffn2x64_mixer_attention_prompt_vector_tile4_fused_norm_q8",
            "cache_capacity_rows": 256,
            "projection_threads": 128,
            "rope_theta": 10_000_000.0,
            "top_k": 2,
            "rms_epsilon": 1.0e-6,
            "prompt_prefill_mode": "block_major_exact",
            "cached_decode_mode": "exact_f32",
            "input_rms_norm_mode": "parallel_f32",
            "attention_input_mode": "grouped_q8",
            "output_head_mode": "q8",
        });
        let payload = serde_json::to_vec(&payload_value).unwrap();
        let phase_a = serde_json::to_vec(&json!({
            "schema_version": QWEN35_PHASE_A_MODULE_BINDING_SCHEMA_V1,
            "model_id": "bonsai-qwen35",
            "backend_id": "cuda",
            "runtime_payload_sha256": hex_digest(&digest(&payload)),
        }))
        .unwrap();
        let activation = Qwen35RuntimeActivation::open(
            "bonsai-qwen35",
            "cuda",
            7,
            &phase_a,
            digest(&phase_a),
            &payload,
        )
        .unwrap();
        let binding = activation.q4_runtime().unwrap();
        assert_eq!(binding.component_sha256, [10; 32]);
        assert_eq!(binding.cuda_architecture, "compute_86");
        assert_eq!(
            binding.body_variant,
            "pb1_vector_headers_mmvq_ffn2x64_mixer_attention_prompt_vector_tile4_fused_norm_q8"
        );
        assert_eq!(binding.cache_capacity_rows, 256);
        assert_eq!(binding.projection_threads, 128);
        assert_eq!(
            binding.prompt_prefill_mode,
            Qwen35Q4PromptPrefillMode::BlockMajorExact
        );
        assert_eq!(
            binding.cached_decode_mode,
            Qwen35Q4CachedDecodeMode::ExactF32
        );
        assert_eq!(
            binding.input_rms_norm_mode,
            Qwen35Q4InputRmsNormMode::ParallelF32
        );
        assert_eq!(
            binding.attention_input_mode,
            Qwen35Q4AttentionInputMode::GroupedQ8
        );
        assert_eq!(binding.output_head_mode, Qwen35Q4OutputHeadMode::Q8);
        assert_eq!(activation.activation_receipt()["q4_runtime"]["top_k"], 2);
        assert_eq!(
            activation.activation_receipt()["q4_runtime"]["projection_threads"],
            128
        );
        assert_eq!(
            activation.activation_receipt()["q4_runtime"]["prompt_prefill_mode"],
            "block_major_exact"
        );
        assert_eq!(
            activation.activation_receipt()["q4_runtime"]["cached_decode_mode"],
            "exact_f32"
        );
        assert_eq!(
            activation.activation_receipt()["q4_runtime"]["input_rms_norm_mode"],
            "parallel_f32"
        );
        assert_eq!(
            activation.activation_receipt()["q4_runtime"]["attention_input_mode"],
            "grouped_q8"
        );
        assert_eq!(
            activation.activation_receipt()["q4_runtime"]["output_head_mode"],
            "q8"
        );
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn q4_primary_kv_storage_is_explicit_with_legacy_f32_default() {
        let (root, _, _, _) = fixture();
        let mut payload = json!({"q4_runtime": {
            "component_artifact": root.join("libq4_component.so"),
            "component_sha256": hex_digest(&[10; 32]), "cuda_architecture": "compute_86",
            "body_variant": "pb1_vector_headers", "cache_capacity_rows": 256,
            "rope_theta": 10_000_000.0, "top_k": 2, "rms_epsilon": 1.0e-6,
            "cached_decode_mode": "exact_f32"
        }});
        assert_eq!(
            parse_q4_runtime(payload.as_object().unwrap())
                .unwrap()
                .unwrap()
                .primary_kv_dtype_code,
            1
        );
        payload["q4_runtime"]["primary_kv_storage_dtype"] = json!("bf16");
        assert_eq!(
            parse_q4_runtime(payload.as_object().unwrap())
                .unwrap()
                .unwrap()
                .primary_kv_dtype_code,
            2
        );
        for invalid in [json!("q8"), json!(2), Value::Null] {
            payload["q4_runtime"]["primary_kv_storage_dtype"] = invalid;
            assert!(parse_q4_runtime(payload.as_object().unwrap()).is_err());
        }
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn admits_sealed_pair_factor_q4_body_variant() {
        let (root, payload, _, _) = fixture();
        let mut payload_value: Value = serde_json::from_slice(&payload).unwrap();
        payload_value["q4_runtime"] = json!({
            "component_artifact": root.join("libq4_component.so"),
            "component_sha256": hex_digest(&[10; 32]),
            "cuda_architecture": "compute_86",
            "body_variant": "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_pair_factors4x128",
            "cache_capacity_rows": 256,
            "projection_threads": 128,
            "rope_theta": 10_000_000.0,
            "top_k": 2,
            "rms_epsilon": 1.0e-6,
            "prompt_prefill_mode": "block_major_exact",
            "cached_decode_mode": "q8",
            "input_rms_norm_mode": "parallel_f32_q8",
            "attention_input_mode": "grouped_q8",
        });
        let binding = parse_q4_runtime(payload_value.as_object().unwrap())
            .unwrap()
            .unwrap();
        assert_eq!(
            binding.body_variant,
            "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_pair_factors4x128"
        );
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn admits_sealed_parallel_state_q4_body_variant() {
        let (root, payload, _, _) = fixture();
        let mut payload_value: Value = serde_json::from_slice(&payload).unwrap();
        let variant = "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_pair_factors_parallel_state4x128";
        payload_value["q4_runtime"] = json!({
            "component_artifact": root.join("libq4_component.so"),
            "component_sha256": hex_digest(&[10; 32]),
            "cuda_architecture": "compute_86",
            "body_variant": variant,
            "cache_capacity_rows": 256,
            "projection_threads": 128,
            "rope_theta": 10_000_000.0,
            "top_k": 2,
            "rms_epsilon": 1.0e-6,
            "prompt_prefill_mode": "block_major_exact",
            "cached_decode_mode": "q8",
            "input_rms_norm_mode": "parallel_f32_q8",
            "attention_input_mode": "grouped_q8",
        });
        let binding = parse_q4_runtime(payload_value.as_object().unwrap())
            .unwrap()
            .unwrap();
        assert_eq!(binding.body_variant, variant);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn admits_sealed_pair_factor_half_broadcast_q4_body_variant() {
        let (root, payload, _, _) = fixture();
        let mut payload_value: Value = serde_json::from_slice(&payload).unwrap();
        let variant = "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_pair_factors_half_broadcast4x128";
        payload_value["q4_runtime"] = json!({
            "component_artifact": root.join("libq4_component.so"),
            "component_sha256": hex_digest(&[10; 32]),
            "cuda_architecture": "compute_86",
            "body_variant": variant,
            "cache_capacity_rows": 256,
            "projection_threads": 128,
            "rope_theta": 10_000_000.0,
            "top_k": 2,
            "rms_epsilon": 1.0e-6,
            "prompt_prefill_mode": "block_major_exact",
            "cached_decode_mode": "q8",
            "input_rms_norm_mode": "parallel_f32_q8",
            "attention_input_mode": "grouped_q8",
        });
        let binding = parse_q4_runtime(payload_value.as_object().unwrap())
            .unwrap()
            .unwrap();
        assert_eq!(binding.body_variant, variant);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn admits_sealed_pair_factor_narrow_pair_headers_q4_body_variant() {
        let (root, payload, _, _) = fixture();
        let mut payload_value: Value = serde_json::from_slice(&payload).unwrap();
        let variant = "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_pair_factors_narrow_pair_headers4x128";
        payload_value["q4_runtime"] = json!({
            "component_artifact": root.join("libq4_component.so"),
            "component_sha256": hex_digest(&[10; 32]),
            "cuda_architecture": "compute_86",
            "body_variant": variant,
            "cache_capacity_rows": 256,
            "projection_threads": 128,
            "rope_theta": 10_000_000.0,
            "top_k": 2,
            "rms_epsilon": 1.0e-6,
            "prompt_prefill_mode": "block_major_exact",
            "cached_decode_mode": "q8",
            "input_rms_norm_mode": "parallel_f32_q8",
            "attention_input_mode": "grouped_q8",
        });
        let binding = parse_q4_runtime(payload_value.as_object().unwrap())
            .unwrap()
            .unwrap();
        assert_eq!(binding.body_variant, variant);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn admits_sealed_prompt_row_parallel4_q4_body_variant() {
        let (root, payload, _, _) = fixture();
        let mut payload_value: Value = serde_json::from_slice(&payload).unwrap();
        let variant = "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_row_parallel4_fused_norm_q8_pair_factors4x128";
        payload_value["q4_runtime"] = json!({
            "component_artifact": root.join("libq4_component.so"),
            "component_sha256": hex_digest(&[10; 32]),
            "cuda_architecture": "compute_86",
            "body_variant": variant,
            "cache_capacity_rows": 256,
            "projection_threads": 128,
            "rope_theta": 10_000_000.0,
            "top_k": 2,
            "rms_epsilon": 1.0e-6,
            "prompt_prefill_mode": "block_major_exact",
            "cached_decode_mode": "q8",
            "input_rms_norm_mode": "parallel_f32_q8",
            "attention_input_mode": "grouped_q8",
        });
        let binding = parse_q4_runtime(payload_value.as_object().unwrap())
            .unwrap()
            .unwrap();
        assert_eq!(binding.body_variant, variant);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn admits_sealed_prompt_gate_up_role_parallel4_q4_body_variant() {
        let (root, payload, _, _) = fixture();
        let mut payload_value: Value = serde_json::from_slice(&payload).unwrap();
        let variant = "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_gate_up_role_parallel4_fused_norm_q8_pair_factors4x128";
        payload_value["q4_runtime"] = json!({
            "component_artifact": root.join("libq4_component.so"),
            "component_sha256": hex_digest(&[10; 32]),
            "cuda_architecture": "compute_86",
            "body_variant": variant,
            "cache_capacity_rows": 256,
            "projection_threads": 128,
            "rope_theta": 10_000_000.0,
            "top_k": 2,
            "rms_epsilon": 1.0e-6,
            "prompt_prefill_mode": "block_major_exact",
            "cached_decode_mode": "q8",
            "input_rms_norm_mode": "parallel_f32_q8",
            "attention_input_mode": "grouped_q8",
        });
        let binding = parse_q4_runtime(payload_value.as_object().unwrap())
            .unwrap()
            .unwrap();
        assert_eq!(binding.body_variant, variant);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn admits_sealed_prompt_all_pair_factors_q4_body_variant() {
        let (root, payload, _, _) = fixture();
        let mut payload_value: Value = serde_json::from_slice(&payload).unwrap();
        let variant = "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_all_pair_factors4x128";
        payload_value["q4_runtime"] = json!({
            "component_artifact": root.join("libq4_component.so"),
            "component_sha256": hex_digest(&[10; 32]),
            "cuda_architecture": "compute_86",
            "body_variant": variant,
            "cache_capacity_rows": 256,
            "projection_threads": 128,
            "rope_theta": 10_000_000.0,
            "top_k": 2,
            "rms_epsilon": 1.0e-6,
            "prompt_prefill_mode": "block_major_exact",
            "cached_decode_mode": "q8",
            "input_rms_norm_mode": "parallel_f32_q8",
            "attention_input_mode": "grouped_q8",
        });
        let binding = parse_q4_runtime(payload_value.as_object().unwrap())
            .unwrap()
            .unwrap();
        assert_eq!(binding.body_variant, variant);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn admits_sealed_prompt_split_gate_down_geometry_q4_body_variant() {
        let (root, payload, _, _) = fixture();
        let mut payload_value: Value = serde_json::from_slice(&payload).unwrap();
        let variant = "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_pair_factors_gate8x256_down4x128";
        payload_value["q4_runtime"] = json!({
            "component_artifact": root.join("libq4_component.so"),
            "component_sha256": hex_digest(&[10; 32]),
            "cuda_architecture": "compute_86",
            "body_variant": variant,
            "cache_capacity_rows": 256,
            "projection_threads": 128,
            "rope_theta": 10_000_000.0,
            "top_k": 2,
            "rms_epsilon": 1.0e-6,
            "prompt_prefill_mode": "block_major_exact",
            "cached_decode_mode": "q8",
            "input_rms_norm_mode": "parallel_f32_q8",
            "attention_input_mode": "grouped_q8",
        });
        let binding = parse_q4_runtime(payload_value.as_object().unwrap())
            .unwrap()
            .unwrap();
        assert_eq!(binding.body_variant, variant);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn admits_only_the_qualified_prompt_boundary_mtp_binding() {
        let (root, payload, _, _) = fixture();
        let mut payload_value: Value = serde_json::from_slice(&payload).unwrap();
        let sources = crate::QWEN35_MTP_ROLES
            .iter()
            .map(|role| {
                json!({
                    "plan_slot": role.plan_slot,
                    "relative_path": format!("{}_s000000.mlf", role.name),
                    "expected_tensor_name": role.name,
                    "source_artifact_sha256": vec![role.plan_slot as u8 + 1; 32],
                    "payload_slice": null,
                })
            })
            .collect::<Vec<_>>();
        payload_value["mtp_runtime"] = json!({
            "pack_root": root,
            "admitted_manifest_sha256": hex_digest(&[1; 32]),
            "model_config_sha256": hex_digest(&[2; 32]),
            "tokenizer_sha256": hex_digest(&[3; 32]),
            "expected_binding_sha256": hex_digest(&[4; 32]),
            "component_qualified_receipt_sha256": hex_digest(&[5; 32]),
            "full_lifecycle_speed_qualified": false,
            "production_admission": false,
            "policy_id": "policy.qwen36.q4.mtp.prompt_boundary.v1",
            "mode": "prompt_boundary_once",
            "draft_depth": 3,
            "sources": sources,
        });
        let binding = parse_mtp_runtime(payload_value.as_object().unwrap())
            .unwrap()
            .unwrap();
        assert_eq!(binding.draft_depth, 3);
        assert_eq!(binding.sources.len(), crate::QWEN35_MTP_ROLE_COUNT);
        assert!(!binding.full_lifecycle_speed_qualified);
        assert!(!binding.production_admission);

        payload_value["mtp_runtime"]["full_lifecycle_speed_qualified"] = json!(true);
        assert!(matches!(
            parse_mtp_runtime(payload_value.as_object().unwrap()),
            Err(Qwen35RuntimeActivationError::MtpRuntimeInvalid(
                "full_lifecycle_speed_qualified"
            ))
        ));
        payload_value["mtp_runtime"]["full_lifecycle_speed_qualified"] = json!(false);

        payload_value["mtp_runtime"]["draft_depth"] = json!(4);
        assert!(matches!(
            parse_mtp_runtime(payload_value.as_object().unwrap()),
            Err(Qwen35RuntimeActivationError::MtpRuntimeInvalid(
                "draft_depth"
            ))
        ));
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn rejects_relative_q4_component_before_native_activation() {
        let (root, payload, _, _) = fixture();
        let mut payload_value: Value = serde_json::from_slice(&payload).unwrap();
        payload_value["qtype"] = json!("Q4_K");
        payload_value["q4_runtime"] = json!({
            "component_artifact": "libq4_component.so",
            "component_sha256": hex_digest(&[10; 32]),
            "cuda_architecture": "compute_86",
            "body_variant": "pb1_vector_headers",
            "cache_capacity_rows": 256,
            "rope_theta": 10_000_000.0,
            "top_k": 2,
            "rms_epsilon": 1.0e-6,
            "cached_decode_mode": "q8",
        });
        let payload = serde_json::to_vec(&payload_value).unwrap();
        let phase_a = serde_json::to_vec(&json!({
            "schema_version": QWEN35_PHASE_A_MODULE_BINDING_SCHEMA_V1,
            "model_id": "bonsai-qwen35",
            "backend_id": "cuda",
            "runtime_payload_sha256": hex_digest(&digest(&payload)),
        }))
        .unwrap();
        assert!(matches!(
            Qwen35RuntimeActivation::open(
                "bonsai-qwen35",
                "cuda",
                7,
                &phase_a,
                digest(&phase_a),
                &payload,
            ),
            Err(Qwen35RuntimeActivationError::Q4RuntimeInvalid(
                "component_artifact_absolute"
            ))
        ));
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn rejects_relative_pack_root_before_filesystem_resolution() {
        let (root, payload, _, _) = fixture();
        let mut payload_value: Value = serde_json::from_slice(&payload).unwrap();
        payload_value["pack_root"] = json!("relative-pack");
        let payload = serde_json::to_vec(&payload_value).unwrap();
        let phase_a = serde_json::to_vec(&json!({
            "schema_version": QWEN35_PHASE_A_MODULE_BINDING_SCHEMA_V1,
            "model_id": "bonsai-qwen35",
            "backend_id": "cuda",
            "runtime_payload_sha256": hex_digest(&digest(&payload)),
        }))
        .unwrap();
        assert!(matches!(
            Qwen35RuntimeActivation::open(
                "bonsai-qwen35",
                "cuda",
                7,
                &phase_a,
                digest(&phase_a),
                &payload,
            ),
            Err(Qwen35RuntimeActivationError::PackRootNotAbsolute(_))
        ));
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn rejects_partial_compiled_role_plan_payload() {
        let (root, payload, _, _) = fixture();
        let mut payload_value: Value = serde_json::from_slice(&payload).unwrap();
        payload_value["model_config_json"] = json!("{}");
        let payload = serde_json::to_vec(&payload_value).unwrap();
        let phase_a = serde_json::to_vec(&json!({
            "schema_version": QWEN35_PHASE_A_MODULE_BINDING_SCHEMA_V1,
            "model_id": "bonsai-qwen35",
            "backend_id": "cuda",
            "runtime_payload_sha256": hex_digest(&digest(&payload)),
        }))
        .unwrap();
        assert!(matches!(
            Qwen35RuntimeActivation::open(
                "bonsai-qwen35",
                "cuda",
                7,
                &phase_a,
                digest(&phase_a),
                &payload,
            ),
            Err(Qwen35RuntimeActivationError::CompiledRolePlanPartial)
        ));
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn rejects_compiled_role_plan_path_outside_pack() {
        let (root, payload, _, _) = fixture();
        let mut payload_value: Value = serde_json::from_slice(&payload).unwrap();
        payload_value["model_config_relative_path"] = json!("../model_config.json");
        payload_value["tensor_map_relative_path"] = json!("tensor_map.json");
        payload_value["role_plan_block_count"] = json!(64);
        let payload = serde_json::to_vec(&payload_value).unwrap();
        let phase_a = serde_json::to_vec(&json!({
            "schema_version": QWEN35_PHASE_A_MODULE_BINDING_SCHEMA_V1,
            "model_id": "bonsai-qwen35",
            "backend_id": "cuda",
            "runtime_payload_sha256": hex_digest(&digest(&payload)),
        }))
        .unwrap();
        assert!(matches!(
            Qwen35RuntimeActivation::open(
                "bonsai-qwen35",
                "cuda",
                7,
                &phase_a,
                digest(&phase_a),
                &payload,
            ),
            Err(Qwen35RuntimeActivationError::CompiledRolePlanPathInvalid(
                "model_config_relative_path"
            ))
        ));
        fs::remove_dir_all(root).unwrap();
    }
}
