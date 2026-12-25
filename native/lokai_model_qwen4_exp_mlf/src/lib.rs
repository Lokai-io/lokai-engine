//! Exact MLF-backed storage provider for the reusable Qwen4Exp executor.

use lokai_conditional_memory::{
    gather_exact_rows_cached, gather_exact_rows_cached_parallel, ExactNgramSpec, ExactRowCache, ExactRowSource, FileRowSource,
    ShardedFileRowSource,
};
use lokai_model_qwen4_exp_core::executor::{
    expected_text_tensor_specs, validate_text_tensor_inventory, Qwen4ExpRuntimeSource,
    Qwen4ExpTopology, TensorDescriptor,
};
use lokai_model_qwen4_exp_core::{
    FullAttentionBodyWeights, GatedResidualWeights, HyperConnectionMixerWeights,
    LinearAttentionBodyWeights, MtpPreFcWeights, PackedFullAttentionProjectionWeights,
    PackedLinearAttentionProjectionWeights, PackedSharedExpertWeights, PackedSparseExpertWeights,
    PleWeights,
};
use lokai_quant_dispatch::{PackedFormat, PackedMatrix};
use lokai_quant_iq4_nl::decode_iq4_nl_rows;
use lokai_quant_q3_q5_k::decode_q3_k;
use lokai_quant_q4_q5_q8::{decode as decode_classic, ClassicQuantType};
use memmap2::{Mmap, MmapOptions};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::str::FromStr;

#[cfg(target_os = "linux")]
mod cross_layer_predictor;
#[cfg(target_os = "linux")]
mod q4_graph_admission;
pub mod source_config;
#[cfg(target_os = "linux")]
pub mod cuda_packed_linear_bridge;
#[cfg(target_os = "linux")]
pub mod row_exact_prefill_provider;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

const EXPECTED_MODEL_ID: &str = "qwen3_8_flash_next_q2_0_full";
const EXPECTED_TENSOR_COUNT: usize = 1_224;
const NATIVE_MODEL_ID: &str = "qwen38_flash_next_native_text_mtp_mixed_v1";
const NATIVE_FAST_K_MODEL_ID: &str = "qwen38_flash_next_native_fast_k_mixed_v1";
const NATIVE_FAST_K_Q8_DENSE_MODEL_ID: &str = "qwen38_flash_next_native_fast_k_q8_dense_mixed_v1";
const NATIVE_ROLE_Q3_MODEL_ID: &str = "qwen38_flash_next_native_role_q3_mixed_v2";
const NATIVE_SHARED_Q2_MODEL_ID: &str = "qwen38_flash_next_native_shared_expert_q2_overlay_v1";
const NATIVE_TENSOR_COUNT: usize = 1_325;
const NATIVE_PLE_SHARD_COUNT: usize = 128;
const MLF_FIXED_HEADER_BYTES: usize = 32;
const PLE_TENSOR_NAME: &str = "per_layer_token_embd.weight";
const TOKEN_EMBEDDING_NAME: &str = "token_embd.weight";
const DEFAULT_PLE_ROW_CACHE_ROWS: usize = 4_096;
const MAXIMUM_PLE_ROW_CACHE_ROWS: usize = 65_536;

fn ple_row_cache_capacity() -> usize {
    std::env::var("LOKAI_QWEN4EXP_PLE_ROW_CACHE_ROWS")
        .ok()
        .and_then(|value| value.trim().parse::<usize>().ok())
        .unwrap_or(DEFAULT_PLE_ROW_CACHE_ROWS)
        .min(MAXIMUM_PLE_ROW_CACHE_ROWS)
}

fn ple_source_read_workers() -> usize {
    std::env::var("LOKAI_QWEN4EXP_PLE_SOURCE_READ_WORKERS")
        .ok().and_then(|value| value.trim().parse::<usize>().ok())
        .unwrap_or(1).max(1)
        .min(std::thread::available_parallelism().map_or(1, |count| count.get()))
}

#[derive(Debug, Clone, Deserialize)]
struct TensorMap {
    tensor_count: usize,
    tensors: Vec<TensorMapEntry>,
}

#[derive(Debug, Clone, Deserialize)]
struct TensorMapEntry {
    name: String,
    shape: Vec<usize>,
    n_bytes: u64,
    ggml_type_name: String,
}

#[derive(Debug, Clone, Deserialize)]
struct AuthoringReceipt {
    status: String,
    model_id: String,
    authoring: AuthoringMode,
    output: AuthoringOutput,
}

#[derive(Debug, Clone, Deserialize)]
struct AuthoringMode {
    meta_only: bool,
}

#[derive(Debug, Clone, Deserialize)]
struct AuthoringOutput {
    tensor_count: usize,
    tensor_map_sha256: String,
    pack_identity: Option<PackIdentity>,
}

#[derive(Debug, Clone, Deserialize)]
struct PackIdentity {
    model_id: String,
    pack_layout: String,
    tensor_shard_count: usize,
    files: Vec<PackFile>,
}

#[derive(Debug, Clone, Deserialize)]
struct PackFile {
    path: String,
    sha256: String,
    size_bytes: u64,
}

#[derive(Debug)]
struct MlfHeader {
    version: u16,
    tensor_name: String,
    payload_bytes: u64,
    shape: Vec<usize>,
    payload_offset: u64,
}

#[derive(Debug)]
struct MappedTensor {
    mmap: Mmap,
    payload_start: usize,
    payload_end: usize,
    shape: Vec<usize>,
    format: PackedFormat,
}

impl MappedTensor {
    fn payload(&self) -> &[u8] {
        &self.mmap[self.payload_start..self.payload_end]
    }

    fn matrix(&self, input_dim: usize, output_dim: usize) -> Result<PackedMatrix<'_>, String> {
        let exact_matrix = self.shape == [input_dim, output_dim];
        let single_output_vector = output_dim == 1 && self.shape == [input_dim];
        if !exact_matrix && !single_output_vector {
            return Err(format!(
                "qwen4exp_mlf_matrix_shape:{:?}!=[{input_dim},{output_dim}]",
                self.shape
            ));
        }
        Ok(PackedMatrix {
            format: self.format,
            payload: self.payload(),
            input_dim,
            output_dim,
        })
    }

    fn source_matrix(
        &self,
        input_dim: usize,
        output_dim: usize,
    ) -> Result<PackedMatrix<'_>, String> {
        let exact_matrix = self.shape == [output_dim, input_dim];
        let single_output_vector = output_dim == 1 && self.shape == [1, input_dim];
        if !exact_matrix && !single_output_vector {
            return Err(format!(
                "qwen4exp_native_matrix_shape:{:?}!=[{output_dim},{input_dim}]",
                self.shape
            ));
        }
        Ok(PackedMatrix {
            format: self.format,
            payload: self.payload(),
            input_dim,
            output_dim,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SourceLayout {
    LegacyGguf,
    NativeSafetensors,
}

fn source_layout_for_model_id(model_id: &str) -> Option<(SourceLayout, usize)> {
    match model_id {
        EXPECTED_MODEL_ID => Some((SourceLayout::LegacyGguf, EXPECTED_TENSOR_COUNT)),
        NATIVE_MODEL_ID
        | NATIVE_FAST_K_MODEL_ID
        | NATIVE_FAST_K_Q8_DENSE_MODEL_ID
        | NATIVE_ROLE_Q3_MODEL_ID
        | NATIVE_SHARED_Q2_MODEL_ID => Some((SourceLayout::NativeSafetensors, NATIVE_TENSOR_COUNT)),
        _ => None,
    }
}

#[derive(Debug)]
enum PleRowSource {
    Legacy(FileRowSource),
    Native(ShardedFileRowSource),
}

impl ExactRowSource for PleRowSource {
    fn source_identity(&self) -> &str {
        match self {
            Self::Legacy(source) => source.source_identity(),
            Self::Native(source) => source.source_identity(),
        }
    }

    fn source_kind(&self) -> &'static str {
        match self {
            Self::Legacy(source) => source.source_kind(),
            Self::Native(source) => source.source_kind(),
        }
    }

    fn row_count(&self) -> u64 {
        match self {
            Self::Legacy(source) => source.row_count(),
            Self::Native(source) => source.row_count(),
        }
    }

    fn row_width_bytes(&self) -> usize {
        match self {
            Self::Legacy(source) => source.row_width_bytes(),
            Self::Native(source) => source.row_width_bytes(),
        }
    }

    fn read_row(
        &self,
        row_id: u64,
        output: &mut [u8],
    ) -> Result<(), lokai_conditional_memory::ConditionalMemoryError> {
        match self {
            Self::Legacy(source) => source.read_row(row_id, output),
            Self::Native(source) => source.read_row(row_id, output),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Qwen4ExpMlfAdmissionReceipt {
    pub linear_value_head_layout: &'static str,
    pub schema: &'static str,
    pub model_id: String,
    pub source_identity_sha256: String,
    pub authoring_receipt_sha256: String,
    pub tensor_map_sha256: String,
    pub tensor_count: usize,
    pub mapped_tensor_count: usize,
    pub positioned_tensor_count: usize,
    pub mapped_file_bytes: u64,
    pub mapped_payload_bytes: u64,
    pub positioned_payload_bytes: u64,
    pub ple_source_read_workers: usize,
    pub ple_storage_format: &'static str,
    pub ple_integer_controls_verified: bool,
    pub decoded_f32_values: usize,
    pub source_config_sha256: Option<String>,
    pub source_config_defaulted_fields: Vec<&'static str>,
    pub mtp_included: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct Qwen4ExpMlfTelemetry {
    pub ple_gather_calls: u64,
    pub ple_parallel_gather_calls: u64,
    pub ple_rows_requested: u64,
    pub ple_unique_rows_read: u64,
    pub ple_source_bytes_read: u64,
    pub ple_cache_hit_rows: u64,
    pub ple_cache_miss_rows: u64,
    pub ple_cache_evicted_rows: u64,
    pub ple_cache_resident_rows: usize,
    pub ple_cache_capacity_rows: usize,
    pub ple_gather_ns: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Qwen4ExpTensorSliceIdentity {
    pub schema: &'static str,
    pub source_identity_sha256: String,
    pub tensor_name: String,
    pub expert_index: usize,
    pub tensor_slice_offset_bytes: u64,
    pub tensor_file_offset_bytes: u64,
    pub payload_bytes: u64,
    pub format: String,
    pub stable_identity_sha256: String,
}

#[derive(Debug, Default)]
struct SourceTelemetry {
    ple_gather_calls: AtomicU64,
    ple_parallel_gather_calls: AtomicU64,
    ple_rows_requested: AtomicU64,
    ple_unique_rows_read: AtomicU64,
    ple_source_bytes_read: AtomicU64,
    ple_cache_hit_rows: AtomicU64,
    ple_cache_miss_rows: AtomicU64,
    ple_cache_evicted_rows: AtomicU64,
    ple_gather_ns: AtomicU64,
}

/// Model-owned source state. Mappings remain lazy at the OS page level; only
/// exact conditional-memory rows use positioned reads.
pub struct Qwen4ExpMlfSource {
    topology: Qwen4ExpTopology,
    layout: SourceLayout,
    tensors: BTreeMap<String, MappedTensor>,
    f32_values: BTreeMap<String, Vec<f32>>,
    converted_payloads: BTreeMap<String, Vec<u8>>,
    ple_source: PleRowSource,
    ple_format: PackedFormat,
    ple_row_cache: Mutex<ExactRowCache>,
    ple_source_read_workers: usize,
    ple_spec: ExactNgramSpec,
    admission: Qwen4ExpMlfAdmissionReceipt,
    has_mtp: bool,
    telemetry: SourceTelemetry,
}

pub struct Qwen4ExpMtpRuntimeSource<'a> {
    source: &'a Qwen4ExpMlfSource,
}

impl Qwen4ExpMlfSource {
    pub fn open(
        pack_root: impl AsRef<Path>,
        authoring_receipt_path: impl AsRef<Path>,
    ) -> Result<Self, String> {
        let pack_root = pack_root
            .as_ref()
            .canonicalize()
            .map_err(|error| format!("qwen4exp_mlf_pack_root:{error}"))?;
        let receipt_bytes = std::fs::read(authoring_receipt_path.as_ref())
            .map_err(|error| format!("qwen4exp_mlf_receipt_read:{error}"))?;
        let receipt_sha256 = sha256_hex(&receipt_bytes);
        let receipt: AuthoringReceipt = serde_json::from_slice(&receipt_bytes)
            .map_err(|error| format!("qwen4exp_mlf_receipt_json:{error}"))?;
        if receipt.status != "complete" || receipt.authoring.meta_only {
            return Err("qwen4exp_mlf_pack_not_materialized".to_owned());
        }
        let identity = receipt
            .output
            .pack_identity
            .as_ref()
            .ok_or_else(|| "qwen4exp_mlf_pack_identity_missing".to_owned())?;
        if identity.model_id != receipt.model_id
            || identity.pack_layout != "flat_mlf_v1"
            || identity.tensor_shard_count != receipt.output.tensor_count
        {
            return Err("qwen4exp_mlf_pack_identity_mismatch".to_owned());
        }
        let manifest_files = validate_manifest_files(identity)?;

        let tensor_map_path = pack_root.join("tensor_map.json");
        let tensor_map_bytes = std::fs::read(&tensor_map_path)
            .map_err(|error| format!("qwen4exp_mlf_tensor_map_read:{error}"))?;
        let tensor_map_sha256 = sha256_hex(&tensor_map_bytes);
        if tensor_map_sha256 != receipt.output.tensor_map_sha256 {
            return Err(format!(
                "qwen4exp_mlf_tensor_map_hash:{tensor_map_sha256}!={}",
                receipt.output.tensor_map_sha256
            ));
        }
        validate_manifest_file(
            &tensor_map_path,
            "tensor_map.json",
            &manifest_files,
            Some(&tensor_map_sha256),
        )?;
        let tensor_map: TensorMap = serde_json::from_slice(&tensor_map_bytes)
            .map_err(|error| format!("qwen4exp_mlf_tensor_map_json:{error}"))?;
        if tensor_map.tensor_count != receipt.output.tensor_count
            || tensor_map.tensors.len() != receipt.output.tensor_count
        {
            return Err("qwen4exp_mlf_tensor_map_count_mismatch".to_owned());
        }

        let mut config_sha256 = None;
        let configured = if manifest_files.contains_key("source_config.json") {
            let path = checked_pack_path(&pack_root, "source_config.json")?;
            let bytes = std::fs::read(&path).map_err(|e| format!("qwen4exp_source_config_read:{e}"))?;
            let digest = sha256_hex(&bytes);
            validate_manifest_file(&path, "source_config.json", &manifest_files, Some(&digest))?;
            config_sha256 = Some(digest);
            Some(source_config::NativeTextArchitecture::from_json(&bytes)?)
        } else {
            if pack_root.join("source_config.json").exists() {
                return Err("qwen4exp_source_config_not_bound_by_manifest".to_owned());
            }
            None
        };
        let has_mtp = tensor_map.tensors.iter().any(|entry| entry.name.starts_with("mtp."));
        let (layout, topology, ple_spec, ple_shard_count, expected_tensor_count) = if let Some(config) = &configured {
            if has_mtp && config.mtp_layer_kinds != [lokai_model_qwen4_exp_core::executor::AttentionKind::Indexed] {
                return Err("qwen4exp_native_mtp_operator_not_implemented".to_owned());
            }
            let mut topology = config.topology.clone();
            topology.expert_catalog_layer_count = topology.layer_kinds.len() + usize::from(has_mtp);
            let count = native_text_tensor_specs(&topology, config.ple_shard_count, has_mtp)?.len();
            (SourceLayout::NativeSafetensors, topology, config.ple_spec.clone(), config.ple_shard_count, count)
        } else {
            let (layout, count) = source_layout_for_model_id(&receipt.model_id)
                .ok_or_else(|| format!("qwen4exp_mlf_model_id_unsupported:{}", receipt.model_id))?;
            (layout, Qwen4ExpTopology::qwen38_flash_next(),
             ExactNgramSpec::qwen38_flash_next().map_err(|e| format!("qwen4exp_mlf_ple_spec:{e}"))?,
             NATIVE_PLE_SHARD_COUNT, count)
        };
        if receipt.output.tensor_count != expected_tensor_count {
            return Err(format!("qwen4exp_mlf_receipt_tensor_count:{}!={expected_tensor_count}", receipt.output.tensor_count));
        }
        let descriptors = tensor_map
            .tensors
            .iter()
            .map(|entry| TensorDescriptor {
                name: &entry.name,
                shape: &entry.shape,
            })
            .collect::<Vec<_>>();
        let expected_names = match layout {
            SourceLayout::LegacyGguf => {
                validate_text_tensor_inventory(&topology, &descriptors)
                    .map_err(|error| format!("qwen4exp_mlf_inventory:{error}"))?;
                expected_text_tensor_specs(&topology)
                    .map_err(|error| format!("qwen4exp_mlf_expected_inventory:{error}"))?
                    .into_iter()
                    .map(|item| item.name)
                    .collect::<BTreeSet<_>>()
            }
            SourceLayout::NativeSafetensors => {
                validate_native_text_mtp_inventory(&topology, &descriptors, ple_shard_count, has_mtp)?
            }
        };

        let mut tensors = BTreeMap::new();
        let mut f32_values = BTreeMap::new();
        let mut converted_payloads = BTreeMap::new();
        let mut ple_source = None;
        let mut native_ple_shards = Vec::new();
        let mut native_ple_format = None;
        let mut mapped_file_bytes = 0u64;
        let mut mapped_payload_bytes = 0u64;
        let mut positioned_payload_bytes = 0u64;

        for entry in &tensor_map.tensors {
            if !expected_names.contains(entry.name.as_str()) {
                return Err(format!("qwen4exp_mlf_unexpected_tensor:{}", entry.name));
            }
            let relative_path = tensor_relative_path(&entry.name)?;
            let path = checked_pack_path(&pack_root, &relative_path)?;
            validate_manifest_file(&path, &relative_path, &manifest_files, None)?;
            let header = read_mlf_header(&path)?;
            validate_header(entry, &header)?;
            let format = PackedFormat::from_str(&entry.ggml_type_name)
                .map_err(|error| format!("qwen4exp_mlf_format:{}:{error}", entry.name))?;

            if layout == SourceLayout::LegacyGguf && entry.name == PLE_TENSOR_NAME {
                if format != PackedFormat::Iq4Nl {
                    return Err(format!("qwen4exp_mlf_ple_format:{}", entry.ggml_type_name));
                }
                let row_count = u64::try_from(topology.ple_table_rows)
                    .map_err(|_| "qwen4exp_mlf_ple_rows_overflow".to_owned())?;
                if header.payload_bytes % row_count != 0 {
                    return Err("qwen4exp_mlf_ple_row_bytes_not_integral".to_owned());
                }
                let row_width = usize::try_from(header.payload_bytes / row_count)
                    .map_err(|_| "qwen4exp_mlf_ple_row_width_overflow".to_owned())?;
                ple_source = Some(PleRowSource::Legacy(
                    FileRowSource::open(
                        &path,
                        format!("{receipt_sha256}:{PLE_TENSOR_NAME}"),
                        header.payload_offset,
                        row_count,
                        row_width,
                    )
                    .map_err(|error| format!("qwen4exp_mlf_ple_source:{error}"))?,
                ));
                positioned_payload_bytes = header.payload_bytes;
                continue;
            }
            if layout == SourceLayout::NativeSafetensors {
                if let Some(shard_index) = native_ple_shard_index(&entry.name, topology.ple_layer_ids[0], ple_shard_count) {
                    let shard_rows = topology.ple_table_rows / ple_shard_count;
                    let row_values = topology.ple_embedding_dim / ple_spec.head_count();
                    if !matches!(format, PackedFormat::Q4_0 | PackedFormat::Bf16)
                        || entry.shape != [shard_rows, row_values]
                        || header.payload_bytes != lokai_quant_dispatch::expected_matrix_payload_bytes(
                            format, row_values, shard_rows,
                        ).map_err(|e| format!("qwen4exp_native_ple_shard_geometry:{e}"))? as u64
                    {
                        return Err(format!(
                            "qwen4exp_native_ple_shard_contract:{}:{}:{:?}",
                            entry.name, entry.ggml_type_name, entry.shape
                        ));
                    }
                    if native_ple_format.is_some_and(|prior| prior != format) {
                        return Err("qwen4exp_native_ple_mixed_shard_formats".to_owned());
                    }
                    native_ple_format = Some(format);
                    let row_width = usize::try_from(header.payload_bytes / shard_rows as u64)
                        .map_err(|_| "qwen4exp_native_ple_row_width_overflow".to_owned())?;
                    native_ple_shards.push((
                        shard_index,
                        path,
                        header.payload_offset,
                        shard_rows as u64,
                        row_width,
                    ));
                    positioned_payload_bytes =
                        positioned_payload_bytes.saturating_add(header.payload_bytes);
                    continue;
                }
            }

            let file = File::open(&path)
                .map_err(|error| format!("qwen4exp_mlf_tensor_open:{}:{error}", entry.name))?;
            let file_bytes = file
                .metadata()
                .map_err(|error| format!("qwen4exp_mlf_tensor_metadata:{}:{error}", entry.name))?
                .len();
            // The immutable file remains valid for the lifetime of the mapping;
            // admission already bound its path, size, header, and manifest hash.
            let mmap = unsafe { MmapOptions::new().map(&file) }
                .map_err(|error| format!("qwen4exp_mlf_tensor_mmap:{}:{error}", entry.name))?;
            let payload_start = usize::try_from(header.payload_offset)
                .map_err(|_| format!("qwen4exp_mlf_payload_offset:{}", entry.name))?;
            let payload_end = usize::try_from(
                header
                    .payload_offset
                    .checked_add(header.payload_bytes)
                    .ok_or_else(|| format!("qwen4exp_mlf_payload_end:{}", entry.name))?,
            )
            .map_err(|_| format!("qwen4exp_mlf_payload_end:{}", entry.name))?;
            if payload_start >= payload_end || payload_end > mmap.len() {
                return Err(format!("qwen4exp_mlf_payload_bounds:{}", entry.name));
            }
            let tensor = MappedTensor {
                mmap,
                payload_start,
                payload_end,
                shape: entry.shape.clone(),
                format,
            };
            if format == PackedFormat::F32 {
                f32_values.insert(
                    entry.name.clone(),
                    decode_f32(tensor.payload(), &entry.name)?,
                );
            } else if layout == SourceLayout::NativeSafetensors
                && native_runtime_f32_role(&entry.name).is_some()
            {
                let transform = native_runtime_f32_role(&entry.name)
                    .ok_or_else(|| "qwen4exp_native_f32_role_missing".to_owned())?;
                let mut values = decode_bf16(tensor.payload(), &entry.name)?;
                apply_native_f32_transform(&mut values, transform);
                f32_values.insert(entry.name.clone(), values);
            }
            if layout == SourceLayout::NativeSafetensors
                && entry.name.ends_with(".ple.conv1d.weight")
            {
                converted_payloads.insert(
                    entry.name.clone(),
                    bf16_payload_to_f16(tensor.payload(), &entry.name)?,
                );
            }
            mapped_file_bytes = mapped_file_bytes.saturating_add(file_bytes);
            mapped_payload_bytes = mapped_payload_bytes.saturating_add(header.payload_bytes);
            if tensors.insert(entry.name.clone(), tensor).is_some() {
                return Err(format!("qwen4exp_mlf_duplicate_tensor:{}", entry.name));
            }
        }

        if layout == SourceLayout::NativeSafetensors {
            validate_native_ple_controls(&tensors, topology.ple_layer_ids[0], &ple_spec)?;
            native_ple_shards.sort_by_key(|item| item.0);
            if native_ple_shards.len() != ple_shard_count
                || native_ple_shards
                    .iter()
                    .enumerate()
                    .any(|(expected, item)| item.0 != expected)
            {
                return Err(format!(
                    "qwen4exp_native_ple_shard_inventory:{}!={ple_shard_count}",
                    native_ple_shards.len()
                ));
            }
            let row_width = native_ple_shards[0].4;
            if native_ple_shards.iter().any(|item| item.4 != row_width) {
                return Err("qwen4exp_native_ple_row_width_mismatch".to_owned());
            }
            let source = ShardedFileRowSource::open(
                format!("{receipt_sha256}:native_ple_shards"),
                row_width,
                native_ple_shards
                    .iter()
                    .map(|item| (item.1.as_path(), item.2, item.3)),
            )
            .map_err(|error| format!("qwen4exp_native_ple_source:{error}"))?;
            ple_source = Some(PleRowSource::Native(source));
        }
        let ple_source = ple_source.ok_or_else(|| "qwen4exp_mlf_ple_missing".to_owned())?;
        let ple_format = match layout {
            SourceLayout::LegacyGguf => PackedFormat::Iq4Nl,
            SourceLayout::NativeSafetensors => native_ple_format
                .ok_or_else(|| "qwen4exp_native_ple_format_missing".to_owned())?,
        };
        let ple_row_cache = ExactRowCache::new(&ple_source, ple_row_cache_capacity());
        let positioned_tensor_count = match layout {
            SourceLayout::LegacyGguf => 1,
            SourceLayout::NativeSafetensors => ple_shard_count,
        };
        if tensors.len() + positioned_tensor_count != expected_tensor_count {
            return Err(format!(
                "qwen4exp_mlf_mapped_count:{}+{positioned_tensor_count}!={expected_tensor_count}",
                tensors.len()
            ));
        }
        if ple_spec.padded_row_count() != topology.ple_table_rows as u64 {
            return Err("qwen4exp_mlf_ple_geometry_mismatch".to_owned());
        }
        let source_identity_sha256 = source_identity(
            &receipt_sha256,
            &tensor_map_sha256,
            identity,
            mapped_payload_bytes,
            positioned_payload_bytes,
        );
        let decoded_f32_values = f32_values.values().map(Vec::len).sum();
        let ple_source_read_workers = ple_source_read_workers();
        let admission = Qwen4ExpMlfAdmissionReceipt {
            linear_value_head_layout: match layout {
                SourceLayout::LegacyGguf => "gguf_tiled_modulo_v1",
                SourceLayout::NativeSafetensors => "hf_grouped_source_v1",
            },
            schema: "lokai.qwen4exp.mlf-source-admission.v1",
            model_id: receipt.model_id,
            source_identity_sha256,
            authoring_receipt_sha256: receipt_sha256,
            tensor_map_sha256,
            tensor_count: expected_tensor_count,
            mapped_tensor_count: tensors.len(),
            positioned_tensor_count,
            mapped_file_bytes,
            mapped_payload_bytes,
            positioned_payload_bytes,
            ple_source_read_workers,
            ple_storage_format: ple_format.name(),
            ple_integer_controls_verified: layout == SourceLayout::NativeSafetensors,
            decoded_f32_values,
            source_config_sha256: config_sha256,
            source_config_defaulted_fields: configured.as_ref().map_or_else(Vec::new, |c| c.config_defaulted_fields.clone()),
            mtp_included: has_mtp,
        };
        Ok(Self {
            topology,
            layout,
            tensors,
            f32_values,
            converted_payloads,
            ple_source,
            ple_format,
            ple_row_cache: Mutex::new(ple_row_cache),
            ple_source_read_workers,
            ple_spec,
            admission,
            has_mtp,
            telemetry: SourceTelemetry::default(),
        })
    }

    pub fn admission_receipt(&self) -> &Qwen4ExpMlfAdmissionReceipt {
        &self.admission
    }

    pub fn topology(&self) -> &Qwen4ExpTopology {
        &self.topology
    }

    pub fn source_common_projection_weights(&self) -> Result<Vec<PackedMatrix<'_>>, String> {
        Ok(self.source_projection_weights_by_owner()?.into_iter().map(|(_, m)| m).collect())
    }

    pub(crate) fn source_projection_weights_by_owner(&self) -> Result<Vec<(bool, PackedMatrix<'_>)>, String> {
        if self.layout != SourceLayout::NativeSafetensors {
            return Err("source_projection_prewarm_requires_native_source_layout".into());
        }
        self.tensors.iter().filter(|(name, tensor)| {
            source_common_projection_candidate(name, &tensor.shape)
        }).map(|(name, tensor)| {
            Ok((source_output_projection_candidate(name, &tensor.shape),
                tensor.source_matrix(tensor.shape[1], tensor.shape[0])?))
        }).collect()
    }

    pub fn source_output_projection_weights(&self) -> Result<Vec<(bool, PackedMatrix<'_>)>, String> {
        if self.layout != SourceLayout::NativeSafetensors {
            return Err("source_projection_prewarm_requires_native_source_layout".into());
        }
        self.tensors.iter().filter(|(name, tensor)| {
            source_output_projection_candidate(name, &tensor.shape)
        }).map(|(name, tensor)| {
            Ok((name.ends_with(".self_attn.o_proj.weight"),
                tensor.source_matrix(tensor.shape[1], tensor.shape[0])?))
        }).collect()
    }

    pub fn mtp_runtime_source(&self) -> Result<Qwen4ExpMtpRuntimeSource<'_>, String> {
        if self.layout != SourceLayout::NativeSafetensors || !self.has_mtp {
            return Err("qwen4exp_mtp_requires_native_source".to_owned());
        }
        Ok(Qwen4ExpMtpRuntimeSource { source: self })
    }

    pub fn mtp_token_embeddings_f32(&self, token_ids: &[u32]) -> Result<Vec<f32>, String> {
        <Self as Qwen4ExpRuntimeSource>::token_embeddings_f32(self, token_ids)
    }

    pub fn mtp_prefc_weights(&self) -> Result<MtpPreFcWeights<'_>, String> {
        if self.layout != SourceLayout::NativeSafetensors {
            return Err("qwen4exp_mtp_requires_native_source".to_owned());
        }
        let hidden = self.topology.hidden_size;
        let hyper = hidden
            .checked_mul(self.topology.hc_count)
            .ok_or_else(|| "qwen4exp_mtp_hyper_overflow".to_owned())?;
        Ok(MtpPreFcWeights {
            embedding_norm_f32: self.f32("mtp.pre_fc_norm_embedding.weight", hidden)?,
            hidden_norm_f32: self.f32("mtp.pre_fc_norm_hidden.weight", hyper)?,
            embedding_projection: self
                .tensor("mtp.fc_embedding.weight")?
                .source_matrix(hidden, hidden)?,
            hidden_projection: self
                .tensor("mtp.fc_hidden.weight")?
                .source_matrix(hidden, hidden)?,
        })
    }

    pub fn telemetry(&self) -> Qwen4ExpMlfTelemetry {
        let (ple_cache_resident_rows, ple_cache_capacity_rows) = self
            .ple_row_cache
            .lock()
            .map(|cache| (cache.resident_rows(), cache.capacity_rows()))
            .unwrap_or((0, 0));
        Qwen4ExpMlfTelemetry {
            ple_gather_calls: self.telemetry.ple_gather_calls.load(Ordering::Relaxed),
            ple_parallel_gather_calls: self.telemetry.ple_parallel_gather_calls.load(Ordering::Relaxed),
            ple_rows_requested: self.telemetry.ple_rows_requested.load(Ordering::Relaxed),
            ple_unique_rows_read: self.telemetry.ple_unique_rows_read.load(Ordering::Relaxed),
            ple_source_bytes_read: self.telemetry.ple_source_bytes_read.load(Ordering::Relaxed),
            ple_cache_hit_rows: self.telemetry.ple_cache_hit_rows.load(Ordering::Relaxed),
            ple_cache_miss_rows: self.telemetry.ple_cache_miss_rows.load(Ordering::Relaxed),
            ple_cache_evicted_rows: self
                .telemetry
                .ple_cache_evicted_rows
                .load(Ordering::Relaxed),
            ple_cache_resident_rows,
            ple_cache_capacity_rows,
            ple_gather_ns: self.telemetry.ple_gather_ns.load(Ordering::Relaxed),
        }
    }

    pub fn selected_expert_source_plan(
        &self,
        layer_index: usize,
        expert_indices: &[usize],
    ) -> Result<Vec<Qwen4ExpTensorSliceIdentity>, String> {
        if layer_index >= self.topology.layer_kinds.len() {
            return Err(format!("qwen4exp_mlf_source_plan_layer_oob:{layer_index}"));
        }
        let mut canonical = expert_indices.to_vec();
        canonical.sort_unstable();
        canonical.dedup();
        if canonical.len() != expert_indices.len() {
            return Err("qwen4exp_mlf_source_plan_duplicate_expert".to_owned());
        }

        if self.layout == SourceLayout::NativeSafetensors {
            let prefix = format!("model.language_model.layers.{layer_index}.mlp.experts.");
            let gate_up_name = format!("{prefix}gate_up_proj");
            let down_name = format!("{prefix}down_proj");
            let gate_up = self.tensor(&gate_up_name)?;
            let down = self.tensor(&down_name)?;
            let mut plan = Vec::with_capacity(canonical.len().saturating_mul(3));
            for expert_index in canonical {
                if expert_index >= self.topology.expert_count {
                    return Err(format!(
                        "qwen4exp_mlf_source_plan_expert_oob:{expert_index}"
                    ));
                }
                let ranges = native_expert_payload_ranges(
                    self.topology.expert_count,
                    expert_index,
                    gate_up.payload().len(),
                    down.payload().len(),
                )?;
                for (name, tensor, (slice_offset, payload_bytes)) in [
                    (&gate_up_name, gate_up, ranges[0]),
                    (&gate_up_name, gate_up, ranges[1]),
                    (&down_name, down, ranges[2]),
                ] {
                    let file_offset = tensor
                        .payload_start
                        .checked_add(slice_offset)
                        .ok_or_else(|| format!("qwen4exp_mlf_source_plan_file_offset:{name}"))?;
                    let slice_offset_u64 = u64::try_from(slice_offset)
                        .map_err(|_| format!("qwen4exp_mlf_source_plan_offset_u64:{name}"))?;
                    let file_offset_u64 = u64::try_from(file_offset)
                        .map_err(|_| format!("qwen4exp_mlf_source_plan_file_offset_u64:{name}"))?;
                    let payload_bytes_u64 = u64::try_from(payload_bytes)
                        .map_err(|_| format!("qwen4exp_mlf_source_plan_length_u64:{name}"))?;
                    let stable_identity_sha256 = tensor_slice_identity_sha256(
                        &self.admission.source_identity_sha256,
                        name,
                        expert_index,
                        slice_offset_u64,
                        payload_bytes_u64,
                        tensor.format.name(),
                    );
                    plan.push(Qwen4ExpTensorSliceIdentity {
                        schema: "lokai.qwen4exp.tensor-slice-identity.v1",
                        source_identity_sha256: self.admission.source_identity_sha256.clone(),
                        tensor_name: name.clone(),
                        expert_index,
                        tensor_slice_offset_bytes: slice_offset_u64,
                        tensor_file_offset_bytes: file_offset_u64,
                        payload_bytes: payload_bytes_u64,
                        format: tensor.format.name().to_owned(),
                        stable_identity_sha256,
                    });
                }
            }
            return Ok(plan);
        }

        let prefix = layer_prefix(layer_index);
        let names = [
            format!("{prefix}ffn_gate_exps.weight"),
            format!("{prefix}ffn_up_exps.weight"),
            format!("{prefix}ffn_down_exps.weight"),
        ];
        let mut plan = Vec::with_capacity(canonical.len().saturating_mul(names.len()));
        for expert_index in canonical {
            if expert_index >= self.topology.expert_count {
                return Err(format!(
                    "qwen4exp_mlf_source_plan_expert_oob:{expert_index}"
                ));
            }
            for name in &names {
                let tensor = self.tensor(name)?;
                if tensor.payload().len() % self.topology.expert_count != 0 {
                    return Err(format!("qwen4exp_mlf_source_plan_bytes:{name}"));
                }
                let expert_bytes = tensor.payload().len() / self.topology.expert_count;
                let slice_offset = expert_index
                    .checked_mul(expert_bytes)
                    .ok_or_else(|| format!("qwen4exp_mlf_source_plan_offset:{name}"))?;
                let file_offset = tensor
                    .payload_start
                    .checked_add(slice_offset)
                    .ok_or_else(|| format!("qwen4exp_mlf_source_plan_file_offset:{name}"))?;
                let slice_offset_u64 = u64::try_from(slice_offset)
                    .map_err(|_| format!("qwen4exp_mlf_source_plan_offset_u64:{name}"))?;
                let file_offset_u64 = u64::try_from(file_offset)
                    .map_err(|_| format!("qwen4exp_mlf_source_plan_file_offset_u64:{name}"))?;
                let expert_bytes_u64 = u64::try_from(expert_bytes)
                    .map_err(|_| format!("qwen4exp_mlf_source_plan_length_u64:{name}"))?;
                let stable_identity_sha256 = tensor_slice_identity_sha256(
                    &self.admission.source_identity_sha256,
                    name,
                    expert_index,
                    slice_offset_u64,
                    expert_bytes_u64,
                    tensor.format.name(),
                );
                plan.push(Qwen4ExpTensorSliceIdentity {
                    schema: "lokai.qwen4exp.tensor-slice-identity.v1",
                    source_identity_sha256: self.admission.source_identity_sha256.clone(),
                    tensor_name: name.clone(),
                    expert_index,
                    tensor_slice_offset_bytes: slice_offset_u64,
                    tensor_file_offset_bytes: file_offset_u64,
                    payload_bytes: expert_bytes_u64,
                    format: tensor.format.name().to_owned(),
                    stable_identity_sha256,
                });
            }
        }
        Ok(plan)
    }

    fn tensor(&self, name: &str) -> Result<&MappedTensor, String> {
        self.tensors
            .get(name)
            .ok_or_else(|| format!("qwen4exp_mlf_tensor_missing:{name}"))
    }

    fn f32(&self, name: &str, expected: usize) -> Result<&[f32], String> {
        let values = self
            .f32_values
            .get(name)
            .ok_or_else(|| format!("qwen4exp_mlf_f32_missing:{name}"))?;
        if values.len() != expected {
            return Err(format!(
                "qwen4exp_mlf_f32_length:{name}:{}!={expected}",
                values.len()
            ));
        }
        Ok(values)
    }

    fn matrix(&self, name: &str, input: usize, output: usize) -> Result<PackedMatrix<'_>, String> {
        self.tensor(name)?.matrix(input, output)
    }

    fn role_name<'a>(&self, legacy: &'a str, native: &'a str) -> &'a str {
        match self.layout {
            SourceLayout::LegacyGguf => legacy,
            SourceLayout::NativeSafetensors => native,
        }
    }

    fn role_matrix(
        &self,
        legacy: &str,
        native: &str,
        input: usize,
        output: usize,
    ) -> Result<PackedMatrix<'_>, String> {
        let name = self.role_name(legacy, native);
        match self.layout {
            SourceLayout::LegacyGguf => self.tensor(name)?.matrix(input, output),
            SourceLayout::NativeSafetensors => self.tensor(name)?.source_matrix(input, output),
        }
    }

    fn role_f32(&self, legacy: &str, native: &str, expected: usize) -> Result<&[f32], String> {
        self.f32(self.role_name(legacy, native), expected)
    }

    fn role_typed_payload(
        &self,
        legacy: &str,
        native: &str,
        input: usize,
        output: usize,
        format: PackedFormat,
    ) -> Result<&[u8], String> {
        let matrix = self.role_matrix(legacy, native, input, output)?;
        if matrix.format != format {
            return Err(format!(
                "qwen4exp_mlf_typed_format:{}:{}!={}",
                self.role_name(legacy, native),
                matrix.format.name(),
                format.name()
            ));
        }
        Ok(matrix.payload)
    }

    fn native_output_slice(
        &self,
        name: &str,
        output_offset: usize,
        output_dim: usize,
        input_dim: usize,
    ) -> Result<PackedMatrix<'_>, String> {
        let tensor = self.tensor(name)?;
        let total_outputs = tensor.shape.first().copied().ok_or_else(|| {
            format!(
                "qwen4exp_native_output_slice_shape:{name}:{:?}",
                tensor.shape
            )
        })?;
        if tensor.shape != [total_outputs, input_dim]
            || output_offset.saturating_add(output_dim) > total_outputs
            || tensor.payload().len() % total_outputs != 0
        {
            return Err(format!(
                "qwen4exp_native_output_slice_contract:{name}:{:?}",
                tensor.shape
            ));
        }
        let row_bytes = tensor.payload().len() / total_outputs;
        let start = output_offset
            .checked_mul(row_bytes)
            .ok_or_else(|| format!("qwen4exp_native_output_slice_offset:{name}"))?;
        let length = output_dim
            .checked_mul(row_bytes)
            .ok_or_else(|| format!("qwen4exp_native_output_slice_length:{name}"))?;
        Ok(PackedMatrix {
            format: tensor.format,
            payload: &tensor.payload()[start..start + length],
            input_dim,
            output_dim,
        })
    }

    fn typed_payload(
        &self,
        name: &str,
        input: usize,
        output: usize,
        format: PackedFormat,
    ) -> Result<&[u8], String> {
        let matrix = self.matrix(name, input, output)?;
        if matrix.format != format {
            return Err(format!(
                "qwen4exp_mlf_typed_format:{name}:{}!={}",
                matrix.format.name(),
                format.name()
            ));
        }
        Ok(matrix.payload)
    }

    fn expert_matrix(
        &self,
        name: &str,
        expert_index: usize,
        input: usize,
        output: usize,
    ) -> Result<PackedMatrix<'_>, String> {
        if expert_index >= self.topology.expert_count {
            return Err(format!("qwen4exp_mlf_expert_oob:{expert_index}"));
        }
        let tensor = self.tensor(name)?;
        if tensor.shape != [input, output, self.topology.expert_count] {
            return Err(format!(
                "qwen4exp_mlf_expert_shape:{name}:{:?}",
                tensor.shape
            ));
        }
        if tensor.payload().len() % self.topology.expert_count != 0 {
            return Err(format!("qwen4exp_mlf_expert_bytes:{name}"));
        }
        let expert_bytes = tensor.payload().len() / self.topology.expert_count;
        let start = expert_index
            .checked_mul(expert_bytes)
            .ok_or_else(|| format!("qwen4exp_mlf_expert_offset:{name}"))?;
        Ok(PackedMatrix {
            format: tensor.format,
            payload: &tensor.payload()[start..start + expert_bytes],
            input_dim: input,
            output_dim: output,
        })
    }

    fn native_expert_matrices(
        &self,
        layer_index: usize,
        expert_index: usize,
    ) -> Result<(PackedMatrix<'_>, PackedMatrix<'_>, PackedMatrix<'_>), String> {
        self.native_expert_matrices_at_prefix(
            &format!("model.language_model.layers.{layer_index}.mlp.experts."),
            expert_index,
        )
    }

    fn native_expert_matrices_at_prefix(
        &self,
        prefix: &str,
        expert_index: usize,
    ) -> Result<(PackedMatrix<'_>, PackedMatrix<'_>, PackedMatrix<'_>), String> {
        if expert_index >= self.topology.expert_count {
            return Err(format!("qwen4exp_native_expert_oob:{expert_index}"));
        }
        let gate_up_name = format!("{prefix}gate_up_proj");
        let down_name = format!("{prefix}down_proj");
        let gate_up = self.tensor(&gate_up_name)?;
        let down = self.tensor(&down_name)?;
        let hidden = self.topology.hidden_size;
        let intermediate = self.topology.expert_intermediate_size;
        if gate_up.shape != [self.topology.expert_count, 2 * intermediate, hidden]
            || down.shape != [self.topology.expert_count, hidden, intermediate]
            || gate_up.payload().len() % self.topology.expert_count != 0
            || down.payload().len() % self.topology.expert_count != 0
        {
            return Err(format!(
                "qwen4exp_native_expert_shape:{:?}:{:?}",
                gate_up.shape, down.shape
            ));
        }
        let ranges = native_expert_payload_ranges(
            self.topology.expert_count,
            expert_index,
            gate_up.payload().len(),
            down.payload().len(),
        )?;
        let (gate_start, projection_bytes) = ranges[0];
        let (up_start, up_bytes) = ranges[1];
        let (down_start, down_expert_bytes) = ranges[2];
        let matrix = |format, payload, input_dim, output_dim| PackedMatrix {
            format,
            payload,
            input_dim,
            output_dim,
        };
        Ok((
            matrix(
                gate_up.format,
                &gate_up.payload()[gate_start..gate_start + projection_bytes],
                hidden,
                intermediate,
            ),
            matrix(
                gate_up.format,
                &gate_up.payload()[up_start..up_start + up_bytes],
                hidden,
                intermediate,
            ),
            matrix(
                down.format,
                &down.payload()[down_start..down_start + down_expert_bytes],
                intermediate,
                hidden,
            ),
        ))
    }

    fn gated_weights(
        &self,
        layer_index: usize,
        branch: &str,
    ) -> Result<GatedResidualWeights<'_>, String> {
        let hyper = self.topology.hidden_size * self.topology.hc_count;
        let legacy_prefix = layer_prefix(layer_index);
        let native_prefix = format!(
            "model.language_model.layers.{layer_index}.{}_hyper_connection.",
            if branch == "attn" { "attn" } else { "mlp" }
        );
        Ok(GatedResidualWeights {
            norm_f32: self.role_f32(
                &format!("{legacy_prefix}hc_{branch}_norm.weight"),
                &format!("{native_prefix}hc_norm.weight"),
                hyper,
            )?,
            down_bf16: self.role_typed_payload(
                &format!("{legacy_prefix}hc_{branch}_down.weight"),
                &format!("{native_prefix}input_mix_weight_down.weight"),
                hyper,
                self.topology.hc_low_rank,
                PackedFormat::Bf16,
            )?,
            up_bf16: self.role_typed_payload(
                &format!("{legacy_prefix}hc_{branch}_up.weight"),
                &format!("{native_prefix}input_mix_weight_up.weight"),
                self.topology.hc_low_rank,
                hyper,
                PackedFormat::Bf16,
            )?,
            inject_bf16: self.role_typed_payload(
                &format!("{legacy_prefix}hc_{branch}_inject.weight"),
                &format!("{native_prefix}block_inject_weight.weight"),
                hyper,
                self.topology.hc_count,
                PackedFormat::Bf16,
            )?,
        })
    }
}

fn native_expert_payload_ranges(
    expert_count: usize,
    expert_index: usize,
    gate_up_payload_bytes: usize,
    down_payload_bytes: usize,
) -> Result<[(usize, usize); 3], String> {
    if expert_count == 0 || expert_index >= expert_count {
        return Err(format!(
            "qwen4exp_native_expert_range_oob:{expert_index}/{expert_count}"
        ));
    }
    if gate_up_payload_bytes % expert_count != 0 || down_payload_bytes % expert_count != 0 {
        return Err("qwen4exp_native_expert_payload_bytes".to_owned());
    }
    let gate_up_expert_bytes = gate_up_payload_bytes / expert_count;
    if gate_up_expert_bytes % 2 != 0 {
        return Err("qwen4exp_native_gate_up_bytes".to_owned());
    }
    let projection_bytes = gate_up_expert_bytes / 2;
    let gate_start = expert_index
        .checked_mul(gate_up_expert_bytes)
        .ok_or_else(|| "qwen4exp_native_gate_up_offset".to_owned())?;
    let up_start = gate_start
        .checked_add(projection_bytes)
        .ok_or_else(|| "qwen4exp_native_up_offset".to_owned())?;
    let down_expert_bytes = down_payload_bytes / expert_count;
    let down_start = expert_index
        .checked_mul(down_expert_bytes)
        .ok_or_else(|| "qwen4exp_native_down_offset".to_owned())?;
    Ok([
        (gate_start, projection_bytes),
        (up_start, projection_bytes),
        (down_start, down_expert_bytes),
    ])
}

impl Qwen4ExpRuntimeSource for Qwen4ExpMlfSource {
    type Error = String;

    fn prompt_token_rows_bf16(&self, token_ids: &[u32]) -> Result<Option<Vec<u8>>, Self::Error> {
        if !matches!(self.layout, SourceLayout::NativeSafetensors) { return Ok(None); }
        let table = self.tensor("model.language_model.embed_tokens.weight")?;
        if table.format != PackedFormat::Bf16 { return Ok(None); }
        if table.shape != [self.topology.vocab_size, self.topology.hidden_size] {
            return Err("qwen4exp_native_prompt_bf16_shape".into());
        }
        gather_prompt_token_rows_bf16(table.payload(), self.topology.vocab_size,
            self.topology.hidden_size, token_ids).map(Some)
    }

    fn token_embeddings_f32(&self, token_ids: &[u32]) -> Result<Vec<f32>, Self::Error> {
        let name = self.role_name(
            TOKEN_EMBEDDING_NAME,
            "model.language_model.embed_tokens.weight",
        );
        let tensor = self.tensor(name)?;
        let (format_allowed, expected_shape) = match self.layout {
            SourceLayout::LegacyGguf => (
                tensor.format == PackedFormat::Q3K,
                vec![self.topology.hidden_size, self.topology.vocab_size],
            ),
            SourceLayout::NativeSafetensors => (
                matches!(tensor.format, PackedFormat::Q8_0 | PackedFormat::Bf16),
                vec![self.topology.vocab_size, self.topology.hidden_size],
            ),
        };
        if !format_allowed || tensor.shape != expected_shape {
            return Err(format!(
                "qwen4exp_mlf_token_embedding_contract:{}:{:?}",
                tensor.format.name(),
                tensor.shape
            ));
        }
        if tensor.payload().len() % self.topology.vocab_size != 0 {
            return Err("qwen4exp_mlf_token_embedding_row_bytes".to_owned());
        }
        let row_bytes = tensor.payload().len() / self.topology.vocab_size;
        let mut output = Vec::with_capacity(token_ids.len() * self.topology.hidden_size);
        for &token_id in token_ids {
            let token = usize::try_from(token_id)
                .map_err(|_| "qwen4exp_mlf_token_id_overflow".to_owned())?;
            if token >= self.topology.vocab_size {
                return Err(format!("qwen4exp_mlf_token_oob:{token}"));
            }
            let start = token
                .checked_mul(row_bytes)
                .ok_or_else(|| "qwen4exp_mlf_token_offset".to_owned())?;
            output.extend(match self.layout {
                SourceLayout::LegacyGguf => decode_q3_k(
                    &tensor.payload()[start..start + row_bytes],
                    self.topology.hidden_size,
                )
                .map_err(|error| format!("qwen4exp_mlf_token_decode:{error}"))?,
                SourceLayout::NativeSafetensors if tensor.format == PackedFormat::Bf16 =>
                    decode_bf16(&tensor.payload()[start..start + row_bytes], "token embeddings")?,
                SourceLayout::NativeSafetensors => decode_classic(
                    ClassicQuantType::Q8_0,
                    &tensor.payload()[start..start + row_bytes],
                    self.topology.hidden_size,
                )
                .map_err(|error| format!("qwen4exp_native_token_decode:{error}"))?,
            });
        }
        Ok(output)
    }

    fn ple_embeddings_f32(
        &self,
        layer_index: usize,
        previous_token_ids: &[u32],
        token_ids: &[u32],
    ) -> Result<Vec<f32>, Self::Error> {
        if !self.topology.ple_layer_ids.contains(&layer_index) {
            return Err(format!("qwen4exp_mlf_ple_layer:{layer_index}"));
        }
        let addresses = self
            .ple_spec
            .row_ids_with_context(previous_token_ids, token_ids)
            .map_err(|error| format!("qwen4exp_mlf_ple_address:{error}"))?;
        let gathered = {
            let mut cache = self
                .ple_row_cache
                .lock()
                .map_err(|_| "qwen4exp_mlf_ple_cache_poisoned".to_owned())?;
            if self.ple_source_read_workers > 1 && addresses.token_count >= self.ple_source_read_workers {
                self.telemetry.ple_parallel_gather_calls.fetch_add(1, Ordering::Relaxed);
                gather_exact_rows_cached_parallel(
                    &self.ple_source, &addresses.row_ids, &mut cache, self.ple_source_read_workers,
                )
            } else {
                gather_exact_rows_cached(&self.ple_source, &addresses.row_ids, &mut cache)
            }.map_err(|error| format!("qwen4exp_mlf_ple_gather:{error}"))?
        };
        self.telemetry
            .ple_gather_calls
            .fetch_add(1, Ordering::Relaxed);
        self.telemetry
            .ple_rows_requested
            .fetch_add(gathered.receipt.rows_requested as u64, Ordering::Relaxed);
        self.telemetry
            .ple_unique_rows_read
            .fetch_add(gathered.receipt.unique_rows_read as u64, Ordering::Relaxed);
        self.telemetry
            .ple_source_bytes_read
            .fetch_add(gathered.receipt.source_bytes_read, Ordering::Relaxed);
        self.telemetry
            .ple_cache_hit_rows
            .fetch_add(gathered.receipt.cache_hit_rows as u64, Ordering::Relaxed);
        self.telemetry
            .ple_cache_miss_rows
            .fetch_add(gathered.receipt.cache_miss_rows as u64, Ordering::Relaxed);
        self.telemetry.ple_cache_evicted_rows.fetch_add(
            gathered.receipt.cache_evicted_rows as u64,
            Ordering::Relaxed,
        );
        self.telemetry
            .ple_gather_ns
            .fetch_add(gathered.receipt.total_ns, Ordering::Relaxed);
        let row_width = self.topology.ple_embedding_dim / addresses.heads_per_token;
        decode_ple_rows(self.ple_format, &gathered.bytes, addresses.row_ids.len(), row_width)
    }

    fn ple_weights(&self, layer_index: usize) -> Result<PleWeights<'_>, Self::Error> {
        let legacy_prefix = layer_prefix(layer_index);
        let native_prefix = format!("model.language_model.layers.{layer_index}.ple.");
        let hyper = self.topology.hidden_size * self.topology.hc_count;
        let legacy_key_name = format!("{legacy_prefix}ple_key.weight");
        let native_key_name = format!("{native_prefix}key_proj.weight");
        let legacy_value_name = format!("{legacy_prefix}ple_value.weight");
        let native_value_name = format!("{native_prefix}value_proj.weight");
        let key_name = self.role_name(&legacy_key_name, &native_key_name);
        let value_name = self.role_name(&legacy_value_name, &native_value_name);
        let key = self.role_matrix(
            &legacy_key_name,
            &native_key_name,
            self.topology.ple_embedding_dim,
            hyper,
        )?;
        let value = self.role_matrix(
            &legacy_value_name,
            &native_value_name,
            self.topology.ple_embedding_dim,
            self.topology.hidden_size,
        )?;
        if !matches!(key.format, PackedFormat::Q2_0 | PackedFormat::Bf16)
            || value.format != PackedFormat::Bf16 {
            return Err(format!(
                "qwen4exp_mlf_ple_projection_format:{key_name}:{}:{value_name}:{}",
                key.format.name(),
                value.format.name()
            ));
        }
        let legacy_conv_name = format!("{legacy_prefix}ple_conv1d.weight");
        let native_conv_name = format!("{native_prefix}conv1d.weight");
        let conv_name = self.role_name(&legacy_conv_name, &native_conv_name);
        let conv_f16 = match self.layout {
            SourceLayout::LegacyGguf => self.typed_payload(
                conv_name,
                self.topology.ple_conv_kernel,
                hyper,
                PackedFormat::F16,
            )?,
            SourceLayout::NativeSafetensors => self
                .converted_payloads
                .get(conv_name)
                .map(Vec::as_slice)
                .ok_or_else(|| format!("qwen4exp_native_converted_payload_missing:{conv_name}"))?,
        };
        Ok(PleWeights {
            key,
            value_bf16: value.payload,
            norm_key_f32: self.role_f32(
                &format!("{legacy_prefix}ple_norm_key.weight"),
                &format!("{native_prefix}norm_key.weight"),
                hyper,
            )?,
            norm_query_f32: self.role_f32(
                &format!("{legacy_prefix}ple_norm_query.weight"),
                &format!("{native_prefix}norm_query.weight"),
                hyper,
            )?,
            norm_conv_f32: self.role_f32(
                &format!("{legacy_prefix}ple_norm_conv.weight"),
                &format!("{native_prefix}norm_conv.weight"),
                hyper,
            )?,
            conv_f16,
        })
    }

    fn attention_hyper_weights(
        &self,
        layer_index: usize,
    ) -> Result<GatedResidualWeights<'_>, Self::Error> {
        self.gated_weights(layer_index, "attn")
    }

    fn linear_projection_weights(
        &self,
        layer_index: usize,
    ) -> Result<PackedLinearAttentionProjectionWeights<'_>, Self::Error> {
        let legacy_prefix = layer_prefix(layer_index);
        let native_prefix = format!("model.language_model.layers.{layer_index}.linear_attn.");
        let qkv = 2 * self.topology.linear_num_key_heads * self.topology.linear_key_head_dim
            + self.topology.linear_num_value_heads * self.topology.linear_value_head_dim;
        let value = self.topology.linear_num_value_heads * self.topology.linear_value_head_dim;
        Ok(PackedLinearAttentionProjectionWeights {
            qkv: self.role_matrix(
                &format!("{legacy_prefix}attn_qkv.weight"),
                &format!("{native_prefix}in_proj_qkv.weight"),
                self.topology.hidden_size,
                qkv,
            )?,
            z: self.role_matrix(
                &format!("{legacy_prefix}attn_gate.weight"),
                &format!("{native_prefix}in_proj_z.weight"),
                self.topology.hidden_size,
                value,
            )?,
            beta: self.role_matrix(
                &format!("{legacy_prefix}ssm_beta.weight"),
                &format!("{native_prefix}in_proj_b.weight"),
                self.topology.hidden_size,
                self.topology.linear_num_value_heads,
            )?,
            alpha: self.role_matrix(
                &format!("{legacy_prefix}ssm_alpha.weight"),
                &format!("{native_prefix}in_proj_a.weight"),
                self.topology.hidden_size,
                self.topology.linear_num_value_heads,
            )?,
        })
    }

    fn linear_body_weights(
        &self,
        layer_index: usize,
    ) -> Result<LinearAttentionBodyWeights<'_>, Self::Error> {
        let legacy_prefix = layer_prefix(layer_index);
        let native_prefix = format!("model.language_model.layers.{layer_index}.linear_attn.");
        let qkv = 2 * self.topology.linear_num_key_heads * self.topology.linear_key_head_dim
            + self.topology.linear_num_value_heads * self.topology.linear_value_head_dim;
        Ok(LinearAttentionBodyWeights {
            value_head_layout: match self.layout {
                SourceLayout::LegacyGguf => {
                    lokai_model_qwen4_exp_core::LinearValueHeadLayout::GgufTiled
                }
                SourceLayout::NativeSafetensors => {
                    lokai_model_qwen4_exp_core::LinearValueHeadLayout::HfGrouped
                }
            },
            conv_f32: self.role_f32(
                &format!("{legacy_prefix}ssm_conv1d.weight"),
                &format!("{native_prefix}conv1d.weight"),
                self.topology.linear_conv_kernel * qkv,
            )?,
            ssm_a_f32: self.role_f32(
                &format!("{legacy_prefix}ssm_a"),
                &format!("{native_prefix}A_log"),
                self.topology.linear_num_value_heads,
            )?,
            dt_bias_f32: self.role_f32(
                &format!("{legacy_prefix}ssm_dt.bias"),
                &format!("{native_prefix}dt_bias"),
                self.topology.linear_num_value_heads,
            )?,
            norm_f32: self.role_f32(
                &format!("{legacy_prefix}ssm_norm.weight"),
                &format!("{native_prefix}norm.weight"),
                self.topology.linear_value_head_dim,
            )?,
        })
    }

    fn full_projection_weights(
        &self,
        layer_index: usize,
    ) -> Result<PackedFullAttentionProjectionWeights<'_>, Self::Error> {
        let legacy_prefix = layer_prefix(layer_index);
        let native_prefix = format!("model.language_model.layers.{layer_index}.self_attn.");
        let width = self.topology.full_num_attention_heads * self.topology.full_head_dim;
        let kv = self.topology.full_num_key_value_heads * self.topology.full_head_dim;
        let index_q = self.topology.index_num_attention_heads * self.topology.index_head_dim;
        let (index_query, index_key) = match self.layout {
            SourceLayout::LegacyGguf => (
                self.matrix(
                    &format!("{legacy_prefix}indexer.q_proj.weight"),
                    self.topology.hidden_size,
                    index_q,
                )?,
                self.matrix(
                    &format!("{legacy_prefix}indexer.k_proj.weight"),
                    self.topology.hidden_size,
                    self.topology.index_head_dim,
                )?,
            ),
            SourceLayout::NativeSafetensors => {
                let combined = format!("{native_prefix}indexer.index_qk_proj.weight");
                (
                    self.native_output_slice(&combined, 0, index_q, self.topology.hidden_size)?,
                    self.native_output_slice(
                        &combined,
                        index_q,
                        self.topology.index_head_dim,
                        self.topology.hidden_size,
                    )?,
                )
            }
        };
        Ok(PackedFullAttentionProjectionWeights {
            query_gate: self.role_matrix(
                &format!("{legacy_prefix}attn_q.weight"),
                &format!("{native_prefix}q_proj.weight"),
                self.topology.hidden_size,
                2 * width,
            )?,
            key: self.role_matrix(
                &format!("{legacy_prefix}attn_k.weight"),
                &format!("{native_prefix}k_proj.weight"),
                self.topology.hidden_size,
                kv,
            )?,
            value: self.role_matrix(
                &format!("{legacy_prefix}attn_v.weight"),
                &format!("{native_prefix}v_proj.weight"),
                self.topology.hidden_size,
                kv,
            )?,
            index_query,
            index_key,
        })
    }

    fn full_body_weights(
        &self,
        layer_index: usize,
    ) -> Result<FullAttentionBodyWeights<'_>, Self::Error> {
        let legacy_prefix = layer_prefix(layer_index);
        let native_prefix = format!("model.language_model.layers.{layer_index}.self_attn.");
        Ok(FullAttentionBodyWeights {
            query_norm_f32: self.role_f32(
                &format!("{legacy_prefix}attn_q_norm.weight"),
                &format!("{native_prefix}q_norm.weight"),
                self.topology.full_head_dim,
            )?,
            key_norm_f32: self.role_f32(
                &format!("{legacy_prefix}attn_k_norm.weight"),
                &format!("{native_prefix}k_norm.weight"),
                self.topology.full_head_dim,
            )?,
            index_query_norm_f32: self.role_f32(
                &format!("{legacy_prefix}indexer.q_norm.weight"),
                &format!("{native_prefix}indexer.q_layernorm.weight"),
                self.topology.index_head_dim,
            )?,
            index_key_norm_f32: self.role_f32(
                &format!("{legacy_prefix}indexer.k_norm.weight"),
                &format!("{native_prefix}indexer.k_layernorm.weight"),
                self.topology.index_head_dim,
            )?,
        })
    }

    fn attention_output_weight(&self, layer_index: usize) -> Result<PackedMatrix<'_>, Self::Error> {
        let legacy_prefix = layer_prefix(layer_index);
        let native_prefix = format!("model.language_model.layers.{layer_index}.");
        let (legacy_name, native_name, input) = if (layer_index + 1) % 4 == 0 {
            (
                format!("{legacy_prefix}attn_output.weight"),
                format!("{native_prefix}self_attn.o_proj.weight"),
                self.topology.full_num_attention_heads * self.topology.full_head_dim,
            )
        } else {
            (
                format!("{legacy_prefix}ssm_out.weight"),
                format!("{native_prefix}linear_attn.out_proj.weight"),
                self.topology.linear_num_value_heads * self.topology.linear_value_head_dim,
            )
        };
        self.role_matrix(&legacy_name, &native_name, input, self.topology.hidden_size)
    }

    fn ffn_hyper_weights(
        &self,
        layer_index: usize,
    ) -> Result<GatedResidualWeights<'_>, Self::Error> {
        self.gated_weights(layer_index, "ffn")
    }

    fn router_bf16(&self, layer_index: usize) -> Result<&[u8], Self::Error> {
        self.role_typed_payload(
            &format!("{}ffn_gate_inp.weight", layer_prefix(layer_index)),
            &format!("model.language_model.layers.{layer_index}.mlp.gate.weight"),
            self.topology.hidden_size,
            self.topology.expert_count,
            PackedFormat::Bf16,
        )
    }

    fn selected_experts(
        &self,
        layer_index: usize,
        expert_indices: &[usize],
    ) -> Result<Vec<PackedSparseExpertWeights<'_>>, Self::Error> {
        let prefix = layer_prefix(layer_index);
        expert_indices
            .iter()
            .map(|&expert_index| {
                if self.layout == SourceLayout::NativeSafetensors {
                    let (gate, up, down) =
                        self.native_expert_matrices(layer_index, expert_index)?;
                    return Ok(PackedSparseExpertWeights {
                        expert_index,
                        gate,
                        up,
                        down,
                    });
                }
                Ok(PackedSparseExpertWeights {
                    expert_index,
                    gate: self.expert_matrix(
                        &format!("{prefix}ffn_gate_exps.weight"),
                        expert_index,
                        self.topology.hidden_size,
                        self.topology.expert_intermediate_size,
                    )?,
                    up: self.expert_matrix(
                        &format!("{prefix}ffn_up_exps.weight"),
                        expert_index,
                        self.topology.hidden_size,
                        self.topology.expert_intermediate_size,
                    )?,
                    down: self.expert_matrix(
                        &format!("{prefix}ffn_down_exps.weight"),
                        expert_index,
                        self.topology.expert_intermediate_size,
                        self.topology.hidden_size,
                    )?,
                })
            })
            .collect()
    }

    fn shared_expert(
        &self,
        layer_index: usize,
    ) -> Result<PackedSharedExpertWeights<'_>, Self::Error> {
        let legacy_prefix = layer_prefix(layer_index);
        let native_prefix = format!("model.language_model.layers.{layer_index}.mlp.shared_expert.");
        Ok(PackedSharedExpertWeights {
            gate: self.role_matrix(
                &format!("{legacy_prefix}ffn_gate_shexp.weight"),
                &format!("{native_prefix}gate_proj.weight"),
                self.topology.hidden_size,
                self.topology.expert_intermediate_size,
            )?,
            up: self.role_matrix(
                &format!("{legacy_prefix}ffn_up_shexp.weight"),
                &format!("{native_prefix}up_proj.weight"),
                self.topology.hidden_size,
                self.topology.expert_intermediate_size,
            )?,
            down: self.role_matrix(
                &format!("{legacy_prefix}ffn_down_shexp.weight"),
                &format!("{native_prefix}down_proj.weight"),
                self.topology.expert_intermediate_size,
                self.topology.hidden_size,
            )?,
            output_gate: self.role_matrix(
                &format!("{legacy_prefix}ffn_gate_inp_shexp.weight"),
                &format!("model.language_model.layers.{layer_index}.mlp.shared_expert_gate.weight"),
                self.topology.hidden_size,
                1,
            )?,
        })
    }

    fn terminal_mixer_weights(&self) -> Result<HyperConnectionMixerWeights<'_>, Self::Error> {
        let hyper = self.topology.hidden_size * self.topology.hc_count;
        Ok(HyperConnectionMixerWeights {
            norm_f32: self.role_f32(
                "output_hc_norm.weight",
                "model.language_model.hyper_connection_mixer.hc_norm.weight",
                hyper,
            )?,
            down_bf16: self.role_typed_payload(
                "output_hc_down.weight",
                "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
                hyper,
                self.topology.hc_low_rank,
                PackedFormat::Bf16,
            )?,
            up_bf16: self.role_typed_payload(
                "output_hc_up.weight",
                "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
                self.topology.hc_low_rank,
                hyper,
                PackedFormat::Bf16,
            )?,
        })
    }

    fn output_head(&self) -> Result<PackedMatrix<'_>, Self::Error> {
        self.role_matrix(
            "output.weight",
            "lm_head.weight",
            self.topology.hidden_size,
            self.topology.vocab_size,
        )
    }
}

impl Qwen4ExpMtpRuntimeSource<'_> {
    fn require_layer_zero(layer_index: usize) -> Result<(), String> {
        if layer_index == 0 {
            Ok(())
        } else {
            Err(format!("qwen4exp_mtp_layer_oob:{layer_index}"))
        }
    }

    fn gated_weights(&self, branch: &str) -> Result<GatedResidualWeights<'_>, String> {
        let hyper = self.source.topology.hidden_size * self.source.topology.hc_count;
        let prefix = format!("mtp.layers.0.{branch}_hyper_connection.");
        Ok(GatedResidualWeights {
            norm_f32: self.source.f32(&format!("{prefix}hc_norm.weight"), hyper)?,
            down_bf16: self.source.role_typed_payload(
                "",
                &format!("{prefix}input_mix_weight_down.weight"),
                hyper,
                self.source.topology.hc_low_rank,
                PackedFormat::Bf16,
            )?,
            up_bf16: self.source.role_typed_payload(
                "",
                &format!("{prefix}input_mix_weight_up.weight"),
                self.source.topology.hc_low_rank,
                hyper,
                PackedFormat::Bf16,
            )?,
            inject_bf16: self.source.role_typed_payload(
                "",
                &format!("{prefix}block_inject_weight.weight"),
                hyper,
                self.source.topology.hc_count,
                PackedFormat::Bf16,
            )?,
        })
    }
}

impl Qwen4ExpRuntimeSource for Qwen4ExpMtpRuntimeSource<'_> {
    type Error = String;

    fn token_embeddings_f32(&self, token_ids: &[u32]) -> Result<Vec<f32>, Self::Error> {
        self.source.mtp_token_embeddings_f32(token_ids)
    }

    fn ple_embeddings_f32(
        &self,
        _layer_index: usize,
        _previous_token_ids: &[u32],
        _token_ids: &[u32],
    ) -> Result<Vec<f32>, Self::Error> {
        Err("qwen4exp_mtp_has_no_ple".to_owned())
    }

    fn ple_weights(&self, _layer_index: usize) -> Result<PleWeights<'_>, Self::Error> {
        Err("qwen4exp_mtp_has_no_ple".to_owned())
    }

    fn attention_hyper_weights(
        &self,
        layer_index: usize,
    ) -> Result<GatedResidualWeights<'_>, Self::Error> {
        Self::require_layer_zero(layer_index)?;
        self.gated_weights("attn")
    }

    fn linear_projection_weights(
        &self,
        _layer_index: usize,
    ) -> Result<PackedLinearAttentionProjectionWeights<'_>, Self::Error> {
        Err("qwen4exp_mtp_has_no_linear_attention".to_owned())
    }

    fn linear_body_weights(
        &self,
        _layer_index: usize,
    ) -> Result<LinearAttentionBodyWeights<'_>, Self::Error> {
        Err("qwen4exp_mtp_has_no_linear_attention".to_owned())
    }

    fn full_projection_weights(
        &self,
        layer_index: usize,
    ) -> Result<PackedFullAttentionProjectionWeights<'_>, Self::Error> {
        Self::require_layer_zero(layer_index)?;
        let topology = &self.source.topology;
        let hidden = topology.hidden_size;
        let width = topology.full_num_attention_heads * topology.full_head_dim;
        let kv = topology.full_num_key_value_heads * topology.full_head_dim;
        let index_q = topology.index_num_attention_heads * topology.index_head_dim;
        let prefix = "mtp.layers.0.self_attn.";
        let combined = format!("{prefix}indexer.index_qk_proj.weight");
        Ok(PackedFullAttentionProjectionWeights {
            query_gate: self
                .source
                .tensor(&format!("{prefix}q_proj.weight"))?
                .source_matrix(hidden, 2 * width)?,
            key: self
                .source
                .tensor(&format!("{prefix}k_proj.weight"))?
                .source_matrix(hidden, kv)?,
            value: self
                .source
                .tensor(&format!("{prefix}v_proj.weight"))?
                .source_matrix(hidden, kv)?,
            index_query: self
                .source
                .native_output_slice(&combined, 0, index_q, hidden)?,
            index_key: self.source.native_output_slice(
                &combined,
                index_q,
                topology.index_head_dim,
                hidden,
            )?,
        })
    }

    fn full_body_weights(
        &self,
        layer_index: usize,
    ) -> Result<FullAttentionBodyWeights<'_>, Self::Error> {
        Self::require_layer_zero(layer_index)?;
        let topology = &self.source.topology;
        let prefix = "mtp.layers.0.self_attn.";
        Ok(FullAttentionBodyWeights {
            query_norm_f32: self
                .source
                .f32(&format!("{prefix}q_norm.weight"), topology.full_head_dim)?,
            key_norm_f32: self
                .source
                .f32(&format!("{prefix}k_norm.weight"), topology.full_head_dim)?,
            index_query_norm_f32: self.source.f32(
                &format!("{prefix}indexer.q_layernorm.weight"),
                topology.index_head_dim,
            )?,
            index_key_norm_f32: self.source.f32(
                &format!("{prefix}indexer.k_layernorm.weight"),
                topology.index_head_dim,
            )?,
        })
    }

    fn attention_output_weight(&self, layer_index: usize) -> Result<PackedMatrix<'_>, Self::Error> {
        Self::require_layer_zero(layer_index)?;
        let topology = &self.source.topology;
        let width = topology.full_num_attention_heads * topology.full_head_dim;
        self.source
            .tensor("mtp.layers.0.self_attn.o_proj.weight")?
            .source_matrix(width, topology.hidden_size)
    }

    fn ffn_hyper_weights(
        &self,
        layer_index: usize,
    ) -> Result<GatedResidualWeights<'_>, Self::Error> {
        Self::require_layer_zero(layer_index)?;
        self.gated_weights("mlp")
    }

    fn router_bf16(&self, layer_index: usize) -> Result<&[u8], Self::Error> {
        Self::require_layer_zero(layer_index)?;
        let matrix = self
            .source
            .tensor("mtp.layers.0.mlp.gate.weight")?
            .source_matrix(
                self.source.topology.hidden_size,
                self.source.topology.expert_count,
            )?;
        if matrix.format != PackedFormat::Bf16 {
            return Err(format!(
                "qwen4exp_mtp_router_format:{}",
                matrix.format.name()
            ));
        }
        Ok(matrix.payload)
    }

    fn selected_experts(
        &self,
        layer_index: usize,
        expert_indices: &[usize],
    ) -> Result<Vec<PackedSparseExpertWeights<'_>>, Self::Error> {
        Self::require_layer_zero(layer_index)?;
        expert_indices
            .iter()
            .map(|&expert_index| {
                let (gate, up, down) = self
                    .source
                    .native_expert_matrices_at_prefix("mtp.layers.0.mlp.experts.", expert_index)?;
                Ok(PackedSparseExpertWeights {
                    expert_index,
                    gate,
                    up,
                    down,
                })
            })
            .collect()
    }

    fn shared_expert(
        &self,
        layer_index: usize,
    ) -> Result<PackedSharedExpertWeights<'_>, Self::Error> {
        Self::require_layer_zero(layer_index)?;
        let topology = &self.source.topology;
        let hidden = topology.hidden_size;
        let intermediate = topology.expert_intermediate_size;
        let prefix = "mtp.layers.0.mlp.";
        Ok(PackedSharedExpertWeights {
            gate: self
                .source
                .tensor(&format!("{prefix}shared_expert.gate_proj.weight"))?
                .source_matrix(hidden, intermediate)?,
            up: self
                .source
                .tensor(&format!("{prefix}shared_expert.up_proj.weight"))?
                .source_matrix(hidden, intermediate)?,
            down: self
                .source
                .tensor(&format!("{prefix}shared_expert.down_proj.weight"))?
                .source_matrix(intermediate, hidden)?,
            output_gate: self
                .source
                .tensor(&format!("{prefix}shared_expert_gate.weight"))?
                .source_matrix(hidden, 1)?,
        })
    }

    fn terminal_mixer_weights(&self) -> Result<HyperConnectionMixerWeights<'_>, Self::Error> {
        let topology = &self.source.topology;
        let hyper = topology.hidden_size * topology.hc_count;
        let prefix = "mtp.hyper_connection_mixer.";
        Ok(HyperConnectionMixerWeights {
            norm_f32: self.source.f32(&format!("{prefix}hc_norm.weight"), hyper)?,
            down_bf16: self.source.role_typed_payload(
                "",
                &format!("{prefix}input_mix_weight_down.weight"),
                hyper,
                topology.hc_low_rank,
                PackedFormat::Bf16,
            )?,
            up_bf16: self.source.role_typed_payload(
                "",
                &format!("{prefix}input_mix_weight_up.weight"),
                topology.hc_low_rank,
                hyper,
                PackedFormat::Bf16,
            )?,
        })
    }

    fn output_head(&self) -> Result<PackedMatrix<'_>, Self::Error> {
        <Qwen4ExpMlfSource as Qwen4ExpRuntimeSource>::output_head(self.source)
    }
}

#[derive(Debug, Clone, Copy)]
enum NativeF32Transform {
    Identity,
    PlusOne,
    NegativeExp,
}

fn source_common_projection_candidate(name: &str, shape: &[usize]) -> bool {
    name.starts_with("model.language_model.layers.")
        && !name.contains(".mlp.experts.")
        && !name.contains(".ngram_embedding.")
        && shape.len() == 2 && shape.iter().all(|dim| *dim > 0)
}

fn source_output_projection_candidate(name: &str, shape: &[usize]) -> bool {
    source_common_projection_candidate(name, shape)
        && (name.ends_with(".linear_attn.out_proj.weight")
            || name.ends_with(".self_attn.o_proj.weight"))
}

fn native_runtime_f32_role(name: &str) -> Option<NativeF32Transform> {
    if name.ends_with(".linear_attn.A_log") {
        return Some(NativeF32Transform::NegativeExp);
    }
    if name.ends_with(".linear_attn.conv1d.weight")
        || name.ends_with(".linear_attn.dt_bias")
        || name.ends_with(".linear_attn.norm.weight")
    {
        return Some(NativeF32Transform::Identity);
    }
    if name == "model.language_model.hyper_connection_mixer.hc_norm.weight"
        || name == "mtp.hyper_connection_mixer.hc_norm.weight"
        || name == "mtp.pre_fc_norm_embedding.weight"
        || name == "mtp.pre_fc_norm_hidden.weight"
        || name.ends_with("_hyper_connection.hc_norm.weight")
        || name.ends_with(".self_attn.q_norm.weight")
        || name.ends_with(".self_attn.k_norm.weight")
        || name.ends_with(".self_attn.indexer.q_layernorm.weight")
        || name.ends_with(".self_attn.indexer.k_layernorm.weight")
        || name.ends_with(".ple.norm_key.weight")
        || name.ends_with(".ple.norm_query.weight")
        || name.ends_with(".ple.norm_conv.weight")
    {
        return Some(NativeF32Transform::PlusOne);
    }
    None
}

fn apply_native_f32_transform(values: &mut [f32], transform: NativeF32Transform) {
    match transform {
        NativeF32Transform::Identity => {}
        NativeF32Transform::PlusOne => {
            for value in values {
                *value += 1.0;
            }
        }
        NativeF32Transform::NegativeExp => {
            for value in values {
                *value = -value.exp();
            }
        }
    }
}

fn gather_prompt_token_rows_bf16(
    table: &[u8], vocab: usize, width: usize, ids: &[u32],
) -> Result<Vec<u8>, String> {
    let stride = width.checked_mul(2).filter(|n| *n > 0).ok_or("qwen4exp_token_stride")?;
    if vocab.checked_mul(stride) != Some(table.len()) {
        return Err("qwen4exp_token_table_size".into());
    }
    let mut output = Vec::with_capacity(ids.len().checked_mul(stride).ok_or("qwen4exp_token_rows_size")?);
    for &id in ids {
        let index = id as usize;
        if index >= vocab { return Err(format!("qwen4exp_mlf_token_oob:{index}")); }
        output.extend_from_slice(&table[index * stride..(index + 1) * stride]);
    }
    Ok(output)
}

#[test]
fn packed_prompt_preserves_requested_rows_and_bf16_bits() {
    let table = [0x00, 0x80, 0x7f, 0x3f, 0x81, 0x7f, 0xff, 0xff];
    let rows = gather_prompt_token_rows_bf16(&table, 2, 2, &[1, 0, 1]).unwrap();
    assert_eq!(rows, [&table[4..], &table[..4], &table[4..]].concat());
    assert!(gather_prompt_token_rows_bf16(&table, 2, 2, &[2]).is_err());
    assert!(gather_prompt_token_rows_bf16(&table[..7], 2, 2, &[1]).is_err());
    assert!(gather_prompt_token_rows_bf16(&table, 2, usize::MAX, &[0]).is_err());
}

fn decode_bf16(payload: &[u8], name: &str) -> Result<Vec<f32>, String> {
    if payload.len() % 2 != 0 {
        return Err(format!("qwen4exp_native_bf16_bytes:{name}"));
    }
    Ok(payload
        .chunks_exact(2)
        .map(|word| f32::from_bits(u32::from(u16::from_le_bytes([word[0], word[1]])) << 16))
        .collect())
}

fn validate_native_ple_controls(
    tensors: &BTreeMap<String, MappedTensor>, layer: usize, spec: &ExactNgramSpec,
) -> Result<(), String> {
    for (suffix, expected) in [
        ("layer_multipliers", spec.multipliers()),
        ("ngram_heads_offsets", spec.head_offsets()),
        ("ngram_heads_vocab_sizes", spec.head_vocab_sizes()),
    ] {
        let name = format!("model.language_model.layers.{layer}.ple.ple_embedding.{suffix}");
        let tensor = tensors.get(&name).ok_or_else(|| format!("qwen4exp_native_ple_control_missing:{name}"))?;
        validate_ple_control_payload(&name, tensor.format, tensor.payload(), expected)?;
    }
    Ok(())
}

fn validate_ple_control_payload(name: &str, format: PackedFormat, payload: &[u8], expected: &[u64]) -> Result<(), String> {
    if format != PackedFormat::I64 || payload.len() != expected.len() * 8
        || !payload.chunks_exact(8).zip(expected).all(|(raw, expected)|
            u64::from_le_bytes(raw.try_into().expect("eight-byte control")) == *expected)
    {
        return Err(format!("qwen4exp_native_ple_control_mismatch:{name}"));
    }
    Ok(())
}

fn decode_ple_rows(format: PackedFormat, payload: &[u8], rows: usize, width: usize) -> Result<Vec<f32>, String> {
    let expected = lokai_quant_dispatch::expected_matrix_payload_bytes(format, width, rows)
        .map_err(|e| format!("qwen4exp_mlf_ple_row_geometry:{e}"))?;
    if payload.len() != expected {
        return Err("qwen4exp_mlf_ple_row_payload_length".to_owned());
    }
    match format {
        PackedFormat::Iq4Nl => decode_iq4_nl_rows(payload, rows, width)
            .map(|(values, _)| values).map_err(|e| format!("qwen4exp_mlf_ple_decode:{e}")),
        PackedFormat::Q4_0 => decode_classic(ClassicQuantType::Q4_0, payload, rows * width)
            .map_err(|e| format!("qwen4exp_native_ple_decode:{e}")),
        PackedFormat::Bf16 => decode_bf16(payload, "PLE gathered rows"),
        _ => Err(format!("qwen4exp_mlf_ple_decode_format:{}", format.name())),
    }
}

fn bf16_payload_to_f16(payload: &[u8], name: &str) -> Result<Vec<u8>, String> {
    let values = decode_bf16(payload, name)?;
    let mut output = Vec::with_capacity(payload.len());
    for value in values {
        output.extend_from_slice(&f32_to_f16_bits(value).to_le_bytes());
    }
    Ok(output)
}

fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32;
    let mantissa = bits & 0x7f_ffff;
    if exponent == 0xff {
        return sign | 0x7c00 | if mantissa == 0 { 0 } else { 0x0200 };
    }
    let half_exponent = exponent - 127 + 15;
    if half_exponent >= 0x1f {
        return sign | 0x7c00;
    }
    if half_exponent <= 0 {
        if half_exponent < -10 {
            return sign;
        }
        let normalized = mantissa | 0x80_0000;
        let shift = (14 - half_exponent) as u32;
        let mut half_mantissa = (normalized >> shift) as u16;
        let remainder = normalized & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        if remainder > halfway || (remainder == halfway && half_mantissa & 1 != 0) {
            half_mantissa = half_mantissa.wrapping_add(1);
        }
        return sign | half_mantissa;
    }
    let mut half = sign | ((half_exponent as u16) << 10) | ((mantissa >> 13) as u16);
    let remainder = mantissa & 0x1fff;
    if remainder > 0x1000 || (remainder == 0x1000 && half & 1 != 0) {
        half = half.wrapping_add(1);
    }
    half
}

fn native_ple_shard_index(name: &str, layer: usize, shard_count: usize) -> Option<usize> {
    let prefix = format!("model.language_model.layers.{layer}.ple.ple_embedding.ngram_embedding.shard_");
    const SUFFIX: &str = ".weight";
    name.strip_prefix(&prefix)?
        .strip_suffix(SUFFIX)?
        .parse::<usize>()
        .ok()
        .filter(|index| *index < shard_count)
}

fn insert_native_spec(
    specs: &mut BTreeMap<String, Vec<usize>>,
    name: impl Into<String>,
    shape: impl Into<Vec<usize>>,
) -> Result<(), String> {
    let name = name.into();
    if specs.insert(name.clone(), shape.into()).is_some() {
        return Err(format!("qwen4exp_native_expected_duplicate:{name}"));
    }
    Ok(())
}

fn native_expected_base_specs(
    topology: &Qwen4ExpTopology,
    ple_shard_count: usize,
) -> Result<BTreeMap<String, Vec<usize>>, String> {
    topology.validate().map_err(|error| format!("qwen4exp_native_topology:{error}"))?;
    if topology.ple_layer_ids.len() != 1 || ple_shard_count == 0
        || topology.ple_table_rows % ple_shard_count != 0 {
        return Err("qwen4exp_native_ple_source_geometry".to_owned());
    }
    let hidden = topology.hidden_size;
    let hyper = hidden * topology.hc_count;
    let intermediate = topology.expert_intermediate_size;
    let linear_key = topology.linear_num_key_heads * topology.linear_key_head_dim;
    let linear_value = topology.linear_num_value_heads * topology.linear_value_head_dim;
    let linear_qkv = 2 * linear_key + linear_value;
    let full = topology.full_num_attention_heads * topology.full_head_dim;
    let full_kv = topology.full_num_key_value_heads * topology.full_head_dim;
    let index_q = topology.index_num_attention_heads * topology.index_head_dim;
    let mut expected = BTreeMap::new();

    insert_native_spec(
        &mut expected,
        "model.language_model.embed_tokens.weight",
        [topology.vocab_size, hidden],
    )?;
    insert_native_spec(
        &mut expected,
        "lm_head.weight",
        [topology.vocab_size, hidden],
    )?;
    insert_native_spec(
        &mut expected,
        "model.language_model.hyper_connection_mixer.hc_norm.weight",
        [hyper],
    )?;
    insert_native_spec(
        &mut expected,
        "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
        [topology.hc_low_rank, hyper],
    )?;
    insert_native_spec(
        &mut expected,
        "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
        [hyper, topology.hc_low_rank],
    )?;

    for (layer, kind) in topology.layer_kinds.iter().enumerate() {
        let prefix = format!("model.language_model.layers.{layer}.");
        for branch in ["attn", "mlp"] {
            let hyper_prefix = format!("{prefix}{branch}_hyper_connection.");
            insert_native_spec(
                &mut expected,
                format!("{hyper_prefix}block_inject_weight.weight"),
                [topology.hc_count, hyper],
            )?;
            insert_native_spec(
                &mut expected,
                format!("{hyper_prefix}hc_norm.weight"),
                [hyper],
            )?;
            insert_native_spec(
                &mut expected,
                format!("{hyper_prefix}input_mix_weight_down.weight"),
                [topology.hc_low_rank, hyper],
            )?;
            insert_native_spec(
                &mut expected,
                format!("{hyper_prefix}input_mix_weight_up.weight"),
                [hyper, topology.hc_low_rank],
            )?;
        }
        let mlp = format!("{prefix}mlp.");
        insert_native_spec(
            &mut expected,
            format!("{mlp}experts.gate_up_proj"),
            [topology.expert_count, 2 * intermediate, hidden],
        )?;
        insert_native_spec(
            &mut expected,
            format!("{mlp}experts.down_proj"),
            [topology.expert_count, hidden, intermediate],
        )?;
        insert_native_spec(
            &mut expected,
            format!("{mlp}gate.weight"),
            [topology.expert_count, hidden],
        )?;
        insert_native_spec(
            &mut expected,
            format!("{mlp}shared_expert.gate_proj.weight"),
            [intermediate, hidden],
        )?;
        insert_native_spec(
            &mut expected,
            format!("{mlp}shared_expert.up_proj.weight"),
            [intermediate, hidden],
        )?;
        insert_native_spec(
            &mut expected,
            format!("{mlp}shared_expert.down_proj.weight"),
            [hidden, intermediate],
        )?;
        insert_native_spec(
            &mut expected,
            format!("{mlp}shared_expert_gate.weight"),
            [1, hidden],
        )?;

        match kind {
            lokai_model_qwen4_exp_core::executor::AttentionKind::Linear => {
                let linear = format!("{prefix}linear_attn.");
                for (suffix, shape) in [
                    ("A_log", vec![topology.linear_num_value_heads]),
                    (
                        "conv1d.weight",
                        vec![linear_qkv, 1, topology.linear_conv_kernel],
                    ),
                    ("dt_bias", vec![topology.linear_num_value_heads]),
                    (
                        "in_proj_a.weight",
                        vec![topology.linear_num_value_heads, hidden],
                    ),
                    (
                        "in_proj_b.weight",
                        vec![topology.linear_num_value_heads, hidden],
                    ),
                    ("in_proj_qkv.weight", vec![linear_qkv, hidden]),
                    ("in_proj_z.weight", vec![linear_value, hidden]),
                    ("norm.weight", vec![topology.linear_value_head_dim]),
                    ("out_proj.weight", vec![hidden, linear_value]),
                ] {
                    insert_native_spec(&mut expected, format!("{linear}{suffix}"), shape)?;
                }
            }
            lokai_model_qwen4_exp_core::executor::AttentionKind::Indexed => {
                let attention = format!("{prefix}self_attn.");
                for (suffix, shape) in [
                    (
                        "indexer.index_qk_proj.weight",
                        vec![index_q + topology.index_head_dim, hidden],
                    ),
                    ("indexer.k_layernorm.weight", vec![topology.index_head_dim]),
                    ("indexer.q_layernorm.weight", vec![topology.index_head_dim]),
                    ("k_norm.weight", vec![topology.full_head_dim]),
                    ("k_proj.weight", vec![full_kv, hidden]),
                    ("o_proj.weight", vec![hidden, full]),
                    ("q_norm.weight", vec![topology.full_head_dim]),
                    ("q_proj.weight", vec![2 * full, hidden]),
                    ("v_proj.weight", vec![full_kv, hidden]),
                ] {
                    insert_native_spec(&mut expected, format!("{attention}{suffix}"), shape)?;
                }
            }
        }
    }

    let ple = format!("model.language_model.layers.{}.ple.", topology.ple_layer_ids[0]);
    let ple_heads = (topology.ple_ngram_size - 1) * topology.ple_heads_per_ngram;
    for (suffix, shape) in [
        ("conv1d.weight", vec![hyper, 1, topology.ple_conv_kernel]),
        ("key_proj.weight", vec![hyper, topology.ple_embedding_dim]),
        ("norm_conv.weight", vec![hyper]),
        ("norm_key.weight", vec![hyper]),
        ("norm_query.weight", vec![hyper]),
        (
            "value_proj.weight",
            vec![topology.hidden_size, topology.ple_embedding_dim],
        ),
        ("ple_embedding.layer_multipliers", vec![topology.ple_ngram_size]),
        ("ple_embedding.ngram_heads_offsets", vec![ple_heads]),
        ("ple_embedding.ngram_heads_vocab_sizes", vec![ple_heads]),
    ] {
        insert_native_spec(&mut expected, format!("{ple}{suffix}"), shape)?;
    }
    for shard in 0..ple_shard_count {
        insert_native_spec(
            &mut expected,
            format!("{ple}ple_embedding.ngram_embedding.shard_{shard}.weight"),
            [topology.ple_table_rows / ple_shard_count, topology.ple_embedding_dim / ple_heads],
        )?;
    }
    Ok(expected)
}

/// Compile source-layout roles from geometry, independently of runtime admission.
pub fn native_text_tensor_specs(
    topology: &Qwen4ExpTopology,
    ple_shard_count: usize,
    include_mtp: bool,
) -> Result<BTreeMap<String, Vec<usize>>, String> {
    let mut expected = native_expected_base_specs(topology, ple_shard_count)?;
    if include_mtp {
        if topology.expert_catalog_layer_count != topology.layer_kinds.len() + 1 {
            return Err("qwen4exp_native_single_mtp_source_required".to_owned());
        }
        for (name, shape) in native_expected_mtp_specs(topology)? {
            insert_native_spec(&mut expected, name, shape)?;
        }
    }
    Ok(expected)
}

fn native_expected_mtp_specs(
    topology: &Qwen4ExpTopology,
) -> Result<BTreeMap<String, Vec<usize>>, String> {
    let hidden = topology.hidden_size;
    let hyper = hidden
        .checked_mul(topology.hc_count)
        .ok_or_else(|| "qwen4exp_native_mtp_hyper_overflow".to_owned())?;
    let full = topology
        .full_num_attention_heads
        .checked_mul(topology.full_head_dim)
        .ok_or_else(|| "qwen4exp_native_mtp_full_overflow".to_owned())?;
    let full_kv = topology
        .full_num_key_value_heads
        .checked_mul(topology.full_head_dim)
        .ok_or_else(|| "qwen4exp_native_mtp_full_kv_overflow".to_owned())?;
    let index_q = topology
        .index_num_attention_heads
        .checked_mul(topology.index_head_dim)
        .ok_or_else(|| "qwen4exp_native_mtp_index_q_overflow".to_owned())?;
    let intermediate = topology.expert_intermediate_size;
    let mut expected = BTreeMap::new();

    for (suffix, shape) in [
        ("hc_norm.weight", vec![hyper]),
        (
            "input_mix_weight_down.weight",
            vec![topology.hc_low_rank, hyper],
        ),
        (
            "input_mix_weight_up.weight",
            vec![hyper, topology.hc_low_rank],
        ),
    ] {
        insert_native_spec(
            &mut expected,
            format!("mtp.hyper_connection_mixer.{suffix}"),
            shape,
        )?;
    }

    for branch in ["attn", "mlp"] {
        let prefix = format!("mtp.layers.0.{branch}_hyper_connection.");
        for (suffix, shape) in [
            ("block_inject_weight.weight", vec![topology.hc_count, hyper]),
            ("hc_norm.weight", vec![hyper]),
            (
                "input_mix_weight_down.weight",
                vec![topology.hc_low_rank, hyper],
            ),
            (
                "input_mix_weight_up.weight",
                vec![hyper, topology.hc_low_rank],
            ),
        ] {
            insert_native_spec(&mut expected, format!("{prefix}{suffix}"), shape)?;
        }
    }

    let mlp = "mtp.layers.0.mlp.";
    for (suffix, shape) in [
        (
            "experts.gate_up_proj",
            vec![topology.expert_count, 2 * intermediate, hidden],
        ),
        (
            "experts.down_proj",
            vec![topology.expert_count, hidden, intermediate],
        ),
        ("gate.weight", vec![topology.expert_count, hidden]),
        ("shared_expert_gate.weight", vec![1, hidden]),
        ("shared_expert.gate_proj.weight", vec![intermediate, hidden]),
        ("shared_expert.up_proj.weight", vec![intermediate, hidden]),
        ("shared_expert.down_proj.weight", vec![hidden, intermediate]),
    ] {
        insert_native_spec(&mut expected, format!("{mlp}{suffix}"), shape)?;
    }

    let attention = "mtp.layers.0.self_attn.";
    for (suffix, shape) in [
        (
            "indexer.index_qk_proj.weight",
            vec![index_q + topology.index_head_dim, hidden],
        ),
        ("indexer.k_layernorm.weight", vec![topology.index_head_dim]),
        ("indexer.q_layernorm.weight", vec![topology.index_head_dim]),
        ("k_norm.weight", vec![topology.full_head_dim]),
        ("k_proj.weight", vec![full_kv, hidden]),
        ("o_proj.weight", vec![hidden, full]),
        ("q_norm.weight", vec![topology.full_head_dim]),
        ("q_proj.weight", vec![2 * full, hidden]),
        ("v_proj.weight", vec![full_kv, hidden]),
    ] {
        insert_native_spec(&mut expected, format!("{attention}{suffix}"), shape)?;
    }

    for (name, shape) in [
        ("mtp.pre_fc_norm_embedding.weight", vec![hidden]),
        ("mtp.pre_fc_norm_hidden.weight", vec![hyper]),
        ("mtp.fc_embedding.weight", vec![hidden, hidden]),
        ("mtp.fc_hidden.weight", vec![hidden, hidden]),
    ] {
        insert_native_spec(&mut expected, name, shape)?;
    }
    if expected.len() != 31 {
        return Err(format!(
            "qwen4exp_native_expected_mtp_count:{}!=31",
            expected.len()
        ));
    }
    Ok(expected)
}

fn validate_native_text_mtp_inventory(
    topology: &Qwen4ExpTopology,
    descriptors: &[TensorDescriptor<'_>],
    ple_shard_count: usize,
    include_mtp: bool,
) -> Result<BTreeSet<String>, String> {
    let expected = native_text_tensor_specs(topology, ple_shard_count, include_mtp)?;
    let mut observed = BTreeMap::new();
    for descriptor in descriptors {
        if observed.insert(descriptor.name, descriptor.shape).is_some() {
            return Err(format!("qwen4exp_native_duplicate:{}", descriptor.name));
        }
    }
    for (name, shape) in &expected {
        let actual = observed
            .get(name.as_str())
            .ok_or_else(|| format!("qwen4exp_native_missing:{name}"))?;
        if *actual != shape.as_slice() {
            return Err(format!(
                "qwen4exp_native_shape:{name}:{actual:?}!={shape:?}"
            ));
        }
    }
    if observed.len() != expected.len() {
        return Err(format!(
            "qwen4exp_native_inventory_count:{}!={}",
            observed.len(),
            expected.len()
        ));
    }
    Ok(descriptors
        .iter()
        .map(|descriptor| descriptor.name.to_owned())
        .collect())
}

fn layer_prefix(layer_index: usize) -> String {
    format!("blk.{layer_index}.")
}

fn tensor_relative_path(name: &str) -> Result<String, String> {
    if name.is_empty() || name.contains('/') || name.contains('\\') || name.contains("..") {
        return Err(format!("qwen4exp_mlf_tensor_name_unsafe:{name}"));
    }
    Ok(format!("{name}_s000000.mlf"))
}

fn checked_pack_path(pack_root: &Path, relative_path: &str) -> Result<PathBuf, String> {
    let relative = Path::new(relative_path);
    if relative.is_absolute()
        || relative
            .components()
            .any(|component| !matches!(component, Component::Normal(_)))
    {
        return Err(format!("qwen4exp_mlf_relative_path:{relative_path}"));
    }
    let path = pack_root.join(relative);
    let canonical = path
        .canonicalize()
        .map_err(|error| format!("qwen4exp_mlf_path:{relative_path}:{error}"))?;
    if !canonical.starts_with(pack_root) {
        return Err(format!("qwen4exp_mlf_path_escape:{relative_path}"));
    }
    Ok(canonical)
}

fn validate_manifest_files(identity: &PackIdentity) -> Result<BTreeMap<String, &PackFile>, String> {
    let mut files = BTreeMap::new();
    for file in &identity.files {
        if !is_sha256(&file.sha256) || file.size_bytes == 0 {
            return Err(format!("qwen4exp_mlf_manifest_entry:{}", file.path));
        }
        if files.insert(file.path.clone(), file).is_some() {
            return Err(format!("qwen4exp_mlf_manifest_duplicate:{}", file.path));
        }
    }
    Ok(files)
}

fn validate_manifest_file(
    path: &Path,
    relative_path: &str,
    files: &BTreeMap<String, &PackFile>,
    observed_sha256: Option<&str>,
) -> Result<(), String> {
    let manifest = files
        .get(relative_path)
        .ok_or_else(|| format!("qwen4exp_mlf_manifest_missing:{relative_path}"))?;
    let size = path
        .metadata()
        .map_err(|error| format!("qwen4exp_mlf_manifest_metadata:{relative_path}:{error}"))?
        .len();
    if size != manifest.size_bytes {
        return Err(format!(
            "qwen4exp_mlf_manifest_size:{relative_path}:{size}!={}",
            manifest.size_bytes
        ));
    }
    if let Some(observed) = observed_sha256 {
        if observed != manifest.sha256 {
            return Err(format!("qwen4exp_mlf_manifest_hash:{relative_path}"));
        }
    }
    Ok(())
}

fn read_mlf_header(path: &Path) -> Result<MlfHeader, String> {
    let mut file = File::open(path).map_err(|error| format!("mlf_header_open:{error}"))?;
    let mut fixed = [0u8; MLF_FIXED_HEADER_BYTES];
    file.read_exact(&mut fixed)
        .map_err(|error| format!("mlf_header_fixed:{error}"))?;
    if &fixed[..4] != b"MLF1" {
        return Err("mlf_header_magic".to_owned());
    }
    let version = u16::from_le_bytes([fixed[4], fixed[5]]);
    let name_len = u16::from_le_bytes([fixed[8], fixed[9]]) as usize;
    let payload_bytes = u64::from_le_bytes(
        fixed[22..30]
            .try_into()
            .map_err(|_| "mlf_header_payload".to_owned())?,
    );
    let rank = u16::from_le_bytes([fixed[30], fixed[31]]) as usize;
    if version != 1 || name_len == 0 || name_len > 16 * 1024 || rank == 0 || rank > 32 {
        return Err("mlf_header_bounds".to_owned());
    }
    let mut shape_bytes = vec![0u8; rank * 8];
    file.read_exact(&mut shape_bytes)
        .map_err(|error| format!("mlf_header_shape:{error}"))?;
    let shape = shape_bytes
        .chunks_exact(8)
        .map(|bytes| {
            usize::try_from(u64::from_le_bytes(
                bytes.try_into().expect("eight-byte dimension"),
            ))
            .map_err(|_| "mlf_header_shape_overflow".to_owned())
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut name_bytes = vec![0u8; name_len];
    file.read_exact(&mut name_bytes)
        .map_err(|error| format!("mlf_header_name:{error}"))?;
    let tensor_name = String::from_utf8(name_bytes).map_err(|_| "mlf_header_utf8".to_owned())?;
    let payload_offset = (MLF_FIXED_HEADER_BYTES as u64)
        .checked_add((rank * 8) as u64)
        .and_then(|value| value.checked_add(name_len as u64))
        .ok_or_else(|| "mlf_header_offset".to_owned())?;
    let file_bytes = file
        .metadata()
        .map_err(|error| format!("mlf_header_metadata:{error}"))?
        .len();
    let expected_file_bytes = payload_offset
        .checked_add(payload_bytes)
        .and_then(|value| value.checked_add(8))
        .ok_or_else(|| "mlf_header_extent".to_owned())?;
    if expected_file_bytes != file_bytes {
        return Err(format!(
            "mlf_header_extent:{expected_file_bytes}!={file_bytes}"
        ));
    }
    Ok(MlfHeader {
        version,
        tensor_name,
        payload_bytes,
        shape,
        payload_offset,
    })
}

fn validate_header(entry: &TensorMapEntry, header: &MlfHeader) -> Result<(), String> {
    if header.version != 1
        || header.tensor_name != entry.name
        || header.shape != entry.shape
        || header.payload_bytes != entry.n_bytes
    {
        return Err(format!("qwen4exp_mlf_header_mismatch:{}", entry.name));
    }
    Ok(())
}

fn decode_f32(payload: &[u8], name: &str) -> Result<Vec<f32>, String> {
    if payload.len() % 4 != 0 {
        return Err(format!("qwen4exp_mlf_f32_bytes:{name}"));
    }
    Ok(payload
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().expect("four-byte f32")))
        .collect())
}

fn source_identity(
    receipt_sha256: &str,
    tensor_map_sha256: &str,
    identity: &PackIdentity,
    mapped_payload_bytes: u64,
    positioned_payload_bytes: u64,
) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"lokai.qwen4exp.mlf-source.v1\0");
    hasher.update(receipt_sha256.as_bytes());
    hasher.update(tensor_map_sha256.as_bytes());
    hasher.update(identity.model_id.as_bytes());
    hasher.update((identity.tensor_shard_count as u64).to_le_bytes());
    hasher.update(mapped_payload_bytes.to_le_bytes());
    hasher.update(positioned_payload_bytes.to_le_bytes());
    hex_digest(hasher.finalize().as_slice())
}

fn tensor_slice_identity_sha256(
    source_identity_sha256: &str,
    tensor_name: &str,
    expert_index: usize,
    tensor_slice_offset_bytes: u64,
    payload_bytes: u64,
    format: &str,
) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"lokai.qwen4exp.tensor-slice.v1\0");
    hasher.update(source_identity_sha256.as_bytes());
    hasher.update(b"\0");
    hasher.update(tensor_name.as_bytes());
    hasher.update(b"\0");
    hasher.update((expert_index as u64).to_le_bytes());
    hasher.update(tensor_slice_offset_bytes.to_le_bytes());
    hasher.update(payload_bytes.to_le_bytes());
    hasher.update(format.as_bytes());
    hex_digest(hasher.finalize().as_slice())
}

fn sha256_hex(bytes: &[u8]) -> String {
    hex_digest(Sha256::digest(bytes).as_slice())
}

fn hex_digest(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn is_sha256(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|byte| byte.is_ascii_hexdigit())
}

#[cfg(test)]
mod tests {
    #[test]
    fn output_projection_prewarm_excludes_same_shape_input_matrices() {
        for name in ["model.language_model.layers.0.linear_attn.out_proj.weight",
                     "model.language_model.layers.39.self_attn.o_proj.weight"] {
            assert!(super::source_output_projection_candidate(name, &[2048, 4096]));
        }
        for name in ["model.language_model.layers.0.linear_attn.in_proj_z.weight",
                     "model.language_model.layers.39.self_attn.q_proj.weight",
                     "mtp.layers.0.self_attn.o_proj.weight"] {
            assert!(!super::source_output_projection_candidate(name, &[2048, 4096]));
        }
    }

    #[test]
    fn common_projection_prewarm_excludes_routed_and_lookup_bodies() {
        for name in ["model.language_model.layers.0.linear_attn.out_proj.weight",
                     "model.language_model.layers.2.ple.key_proj.weight",
                     "model.language_model.layers.3.mlp.shared_expert.down_proj.weight"] {
            assert!(super::source_common_projection_candidate(name, &[512, 2048]));
        }
        for name in ["model.language_model.layers.0.mlp.experts.down_proj",
                     "model.language_model.layers.2.ple.ple_embedding.ngram_embedding.shard_0.weight",
                     "mtp.layers.0.mlp.shared_expert.down_proj.weight", "lm_head.weight",
                     "model.language_model.embed_tokens.weight"] {
            assert!(!super::source_common_projection_candidate(name, &[512, 2048]));
        }
        assert!(!super::source_common_projection_candidate(
            "model.language_model.layers.0.input_layernorm.weight", &[2048]));
        assert!(!super::source_common_projection_candidate(
            "model.language_model.layers.0.linear_attn.out_proj.weight", &[0, 2048]));
    }
    use super::*;

    #[test]
    fn exact_tensor_paths_are_flat_and_fail_closed() {
        assert_eq!(
            tensor_relative_path("blk.1.ple_key.weight").unwrap(),
            "blk.1.ple_key.weight_s000000.mlf"
        );
        assert!(tensor_relative_path("../secret").is_err());
        assert!(tensor_relative_path("nested/tensor").is_err());
    }

    #[test]
    fn expected_inventory_remains_exact() {
        let topology = Qwen4ExpTopology::qwen38_flash_next();
        let specs = expected_text_tensor_specs(&topology).unwrap();
        assert_eq!(specs.len(), EXPECTED_TENSOR_COUNT);
        assert!(specs.iter().any(|item| item.name == PLE_TENSOR_NAME));
        assert!(specs.iter().any(|item| item.name == TOKEN_EMBEDDING_NAME));
    }

    #[test]
    fn q8_dense_sibling_uses_native_layout_without_aliasing_unknown_models() {
        assert_eq!(
            source_layout_for_model_id(NATIVE_FAST_K_Q8_DENSE_MODEL_ID),
            Some((SourceLayout::NativeSafetensors, NATIVE_TENSOR_COUNT))
        );
        assert_eq!(source_layout_for_model_id("qwen38_unsealed_unknown"), None);
    }

    #[test]
    fn native_inventory_keeps_base_and_mtp_boundaries_explicit() {
        let topology = Qwen4ExpTopology::qwen38_flash_next();
        let specs = native_expected_base_specs(&topology, NATIVE_PLE_SHARD_COUNT).unwrap();
        let mtp_specs = native_expected_mtp_specs(&topology).unwrap();
        assert_eq!(specs.len(), NATIVE_TENSOR_COUNT - 31);
        assert_eq!(mtp_specs.len(), 31);
        assert_eq!(
            specs["model.language_model.layers.0.mlp.experts.gate_up_proj"],
            vec![512, 1280, 2560]
        );
        assert_eq!(
            specs["model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_127.weight"],
            vec![2_500_012, 160]
        );
        assert_eq!(
            mtp_specs["mtp.layers.0.self_attn.q_proj.weight"],
            vec![12_288, 2_560]
        );
        assert_eq!(
            mtp_specs["mtp.layers.0.mlp.experts.gate_up_proj"],
            vec![512, 1_280, 2_560]
        );
        let mut owned = specs.into_iter().collect::<Vec<_>>();
        owned.extend(mtp_specs);
        let descriptors = owned
            .iter()
            .map(|(name, shape)| TensorDescriptor {
                name,
                shape: shape.as_slice(),
            })
            .collect::<Vec<_>>();
        let admitted = validate_native_text_mtp_inventory(&topology, &descriptors, NATIVE_PLE_SHARD_COUNT, true).unwrap();
        assert_eq!(admitted.len(), NATIVE_TENSOR_COUNT);

        let mut malformed = owned;
        malformed
            .iter_mut()
            .find(|(name, _)| name == "mtp.fc_hidden.weight")
            .unwrap()
            .1 = vec![1];
        let malformed_descriptors = malformed
            .iter()
            .map(|(name, shape)| TensorDescriptor {
                name,
                shape: shape.as_slice(),
            })
            .collect::<Vec<_>>();
        assert!(validate_native_text_mtp_inventory(&topology, &malformed_descriptors, NATIVE_PLE_SHARD_COUNT, true).is_err());
    }

    #[test]
    fn native_source_transforms_match_runtime_conventions() {
        let mut norm = [0.25, -0.5];
        apply_native_f32_transform(&mut norm, NativeF32Transform::PlusOne);
        assert_eq!(norm, [1.25, 0.5]);
        let mut a_log = [0.0, 2.0f32.ln()];
        apply_native_f32_transform(&mut a_log, NativeF32Transform::NegativeExp);
        assert_eq!(a_log, [-1.0, -2.0]);
        assert_eq!(f32_to_f16_bits(1.0), 0x3c00);
        assert_eq!(f32_to_f16_bits(-2.0), 0xc000);
        assert_eq!(
            native_ple_shard_index(
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_127.weight", 1, 128
            ),
            Some(127)
        );
        assert_eq!(
            native_ple_shard_index(
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_128.weight", 1, 128
            ),
            None
        );
    }

    #[test]
    fn hashes_are_lowercase_and_bounded() {
        let digest = sha256_hex(b"qwen4exp");
        assert!(is_sha256(&digest));
        assert_eq!(digest, digest.to_ascii_lowercase());
    }

    #[test]
    fn source_bf16_and_legacy_q4_conditional_rows_decode_exactly() {
        let bf16: Vec<u8> = (0..64).flat_map(|_| 0x3f80u16.to_le_bytes()).collect();
        let mut q4 = Vec::new();
        for _ in 0..2 { q4.extend_from_slice(&0x3c00u16.to_le_bytes()); q4.extend([0x99; 16]); }
        assert_eq!(decode_ple_rows(PackedFormat::Bf16, &bf16, 2, 32).unwrap(), vec![1.0; 64]);
        assert_eq!(decode_ple_rows(PackedFormat::Q4_0, &q4, 2, 32).unwrap(), vec![1.0; 64]);
        assert!(decode_ple_rows(PackedFormat::Bf16, &bf16[..126], 2, 32).is_err());
        assert!(decode_ple_rows(PackedFormat::I64, &[0; 512], 2, 32).is_err());
    }

    #[test]
    fn source_integer_controls_bind_the_actual_ngram_addressing() {
        let expected = [u64::MAX, 7, 13];
        let payload: Vec<u8> = expected.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert!(validate_ple_control_payload("fixture", PackedFormat::I64, &payload, &expected).is_ok());
        assert!(validate_ple_control_payload("fixture", PackedFormat::Bf16, &payload, &expected).is_err());
        assert!(validate_ple_control_payload("fixture", PackedFormat::I64, &payload[..16], &expected).is_err());
        assert!(validate_ple_control_payload("fixture", PackedFormat::I64, &payload, &[1, 7, 13]).is_err());
    }

    #[test]
    fn tensor_slice_identity_is_stable_and_binds_exact_range() {
        let source = "a".repeat(64);
        let first = tensor_slice_identity_sha256(
            &source,
            "blk.7.ffn_gate_exps.weight",
            12,
            4096,
            2048,
            "Q2_0",
        );
        let repeated = tensor_slice_identity_sha256(
            &source,
            "blk.7.ffn_gate_exps.weight",
            12,
            4096,
            2048,
            "Q2_0",
        );
        let different_range = tensor_slice_identity_sha256(
            &source,
            "blk.7.ffn_gate_exps.weight",
            13,
            6144,
            2048,
            "Q2_0",
        );
        assert_eq!(first, repeated);
        assert_ne!(first, different_range);
        assert!(is_sha256(&first));
    }

    #[test]
    fn native_expert_ranges_split_combined_gate_up_without_copying() {
        let ranges = native_expert_payload_ranges(4, 2, 800, 400).unwrap();
        assert_eq!(ranges, [(400, 100), (500, 100), (200, 100)]);
        assert!(native_expert_payload_ranges(4, 4, 800, 400).is_err());
        assert!(native_expert_payload_ranges(4, 0, 801, 400).is_err());
    }
}
