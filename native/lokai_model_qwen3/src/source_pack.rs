use crate::mlf_catalog::{MlfSourceCatalog, MlfSourceSpec, MlfTensorCoordinate};
use crate::{
    bind_pack_identity, Qwen3BlockRolePlan, Qwen3DenseRolePlan, Qwen3TensorBinding,
};
use lokai_quant_dispatch::{expected_matrix_payload_bytes, PackedFormat, PackedMatrix};
use lokai_quant_q4_q5_q8::{decode, ClassicQuantType};
use memmap2::{Mmap, MmapOptions};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::File;
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::{Arc, Mutex};

const SOURCE_PACK_ID_DOMAIN: &[u8] = b"lokai.qwen3.packed.cpu.source-pack.v2\0";

#[derive(Clone, Debug)]
pub struct Qwen3SourcePackOpen {
    pub pack_root: PathBuf,
    pub model_config_json: Vec<u8>,
    pub tensor_map_json: Vec<u8>,
    pub identity_manifest_json: Vec<u8>,
}

/// Immutable payload view. Mapping establishes addressability, not residency;
/// the OS page cache remains free to adapt to available memory.
#[derive(Debug)]
pub struct Qwen3MappedPayload {
    mmap: Mmap,
    payload_start: usize,
    payload_end: usize,
    tensor_name: String,
    shape: Vec<usize>,
    format: PackedFormat,
    identity_sha256: [u8; 32],
}

impl Qwen3MappedPayload {
    pub fn payload(&self) -> &[u8] {
        &self.mmap[self.payload_start..self.payload_end]
    }

    pub fn tensor_name(&self) -> &str {
        &self.tensor_name
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn format(&self) -> PackedFormat {
        self.format
    }

    pub fn identity_sha256(&self) -> [u8; 32] {
        self.identity_sha256
    }
}

#[derive(Clone, Debug)]
pub struct Qwen3Matrix {
    source: Arc<Qwen3MappedPayload>,
    #[cfg(all(target_arch = "x86_64", feature = "cpu-ffn-panels"))]
    pub(crate) panel: crate::ffn_panels::CachedPanel,
    input_dim: usize,
    output_dim: usize,
}

impl Qwen3Matrix {
    pub fn packed(&self) -> PackedMatrix<'_> {
        PackedMatrix {
            format: self.source.format,
            payload: self.source.payload(),
            input_dim: self.input_dim,
            output_dim: self.output_dim,
        }
    }

    pub fn source(&self) -> &Arc<Qwen3MappedPayload> {
        &self.source
    }

    pub fn input_dim(&self) -> usize {
        self.input_dim
    }

    pub fn output_dim(&self) -> usize {
        self.output_dim
    }

    pub fn decode_row(&self, row: usize) -> Result<Vec<f32>, String> {
        if row >= self.output_dim {
            return Err(format!(
                "qwen3_cpu_matrix_row_oob:{}:{row}>={}",
                self.source.tensor_name, self.output_dim
            ));
        }
        let layout = self.source.format.storage_layout();
        let row_bytes = self
            .input_dim
            .checked_div(layout.block_values)
            .and_then(|blocks| blocks.checked_mul(layout.block_bytes))
            .ok_or_else(|| "qwen3_cpu_matrix_row_bytes_overflow".to_string())?;
        let start = row
            .checked_mul(row_bytes)
            .ok_or_else(|| "qwen3_cpu_matrix_row_offset_overflow".to_string())?;
        let end = start
            .checked_add(row_bytes)
            .ok_or_else(|| "qwen3_cpu_matrix_row_end_overflow".to_string())?;
        let payload = self.source.payload().get(start..end).ok_or_else(|| {
            format!(
                "qwen3_cpu_matrix_row_range:{}:{start}:{end}",
                self.source.tensor_name
            )
        })?;
        decode_row(self.source.format, payload, self.input_dim)
    }
}

#[derive(Clone, Debug)]
pub struct Qwen3BlockSources {
    pub block_index: usize,
    pub input_norm: Arc<Vec<f32>>,
    pub query: Qwen3Matrix,
    pub key: Qwen3Matrix,
    pub value: Qwen3Matrix,
    pub query_norm: Arc<Vec<f32>>,
    pub key_norm: Arc<Vec<f32>>,
    pub attention_output: Qwen3Matrix,
    pub post_attention_norm: Arc<Vec<f32>>,
    pub gate: Qwen3Matrix,
    pub up: Qwen3Matrix,
    pub down: Qwen3Matrix,
    pub stable_source_identity_sha256: String,
}

#[derive(Clone, Debug)]
pub struct Qwen3TerminalSources {
    pub embedding: Qwen3Matrix,
    pub final_norm: Arc<Vec<f32>>,
    pub output_head: Qwen3Matrix,
    pub tied_output_head: bool,
}

#[derive(Debug)]
pub struct Qwen3SourcePack {
    catalog: MlfSourceCatalog,
    role_plan: Qwen3DenseRolePlan,
    identity_manifest_sha256: [u8; 32],
    stable_source_identity_sha256: String,
    matrix_qtypes: Vec<String>,
    primary_qtype: String,
    terminal: Qwen3TerminalSources,
    blocks: Mutex<Vec<Option<Arc<Qwen3BlockSources>>>>,
    #[cfg(all(target_arch = "x86_64", feature = "cpu-ffn-panels"))]
    pub(crate) panel_budget: Arc<crate::ffn_panels::PanelBudget>,
}

impl Qwen3SourcePack {
    pub fn open(input: Qwen3SourcePackOpen) -> Result<Self, String> {
        if !input.pack_root.is_absolute() {
            return Err("qwen3_cpu_source_pack_root_not_absolute".into());
        }
        let config: Value = serde_json::from_slice(&input.model_config_json)
            .map_err(|error| format!("qwen3_cpu_model_config_parse:{error}"))?;
        let tensor_map: Value = serde_json::from_slice(&input.tensor_map_json)
            .map_err(|error| format!("qwen3_cpu_tensor_map_parse:{error}"))?;
        let identity: Value = serde_json::from_slice(&input.identity_manifest_json)
            .map_err(|error| format!("qwen3_cpu_identity_parse:{error}"))?;
        let role_plan = Qwen3DenseRolePlan::bind_json(&config, &tensor_map)
            .map_err(|error| format!("qwen3_cpu_role_plan:{error}"))?;
        let (matrix_qtypes, primary_qtype) = matrix_qtype_profile(&role_plan);
        bind_pack_identity(&role_plan, &identity)
            .map_err(|error| format!("qwen3_cpu_pack_identity:{error}"))?;

        let manifest_files = manifest_files(&identity)?;
        let specs = role_plan
            .unique_bindings()
            .into_iter()
            .map(|binding| {
                Ok(MlfSourceSpec {
                    plan_slot: binding.plan_slot,
                    relative_path: binding.mlf_relative_path.clone(),
                    expected_tensor_name: binding.name.clone(),
                    source_artifact_sha256: manifest_files
                        .get(&binding.mlf_relative_path)
                        .copied()
                        .ok_or_else(|| {
                            format!(
                                "qwen3_cpu_identity_source_missing:{}",
                                binding.mlf_relative_path
                            )
                        })?,
                    payload_slice: None,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        let identity_manifest_sha256: [u8; 32] =
            Sha256::digest(&input.identity_manifest_json).into();
        let catalog = MlfSourceCatalog::open(&input.pack_root, identity_manifest_sha256, specs)
            .map_err(|error| format!("qwen3_cpu_source_catalog:{error}"))?;

        let embedding = map_matrix(&catalog, &role_plan.embedding)?;
        let final_norm = decode_vector(&catalog, &role_plan.final_norm)?;
        let output_head = if role_plan.output_head.plan_slot == role_plan.embedding.plan_slot {
            embedding.clone()
        } else {
            map_matrix(&catalog, &role_plan.output_head)?
        };
        let stable_source_identity_sha256 = source_pack_identity(&catalog, &role_plan);
        let layer_count = role_plan.geometry.layer_count;
        Ok(Self {
            catalog,
            terminal: Qwen3TerminalSources {
                embedding,
                final_norm,
                output_head,
                tied_output_head: role_plan.geometry.tie_word_embeddings,
            },
            role_plan,
            identity_manifest_sha256,
            stable_source_identity_sha256,
            matrix_qtypes,
            primary_qtype,
            blocks: Mutex::new(vec![None; layer_count]),
            #[cfg(all(target_arch = "x86_64", feature = "cpu-ffn-panels"))]
            panel_budget: crate::ffn_panels::PanelBudget::from_env()?,
        })
    }

    pub fn role_plan(&self) -> &Qwen3DenseRolePlan {
        &self.role_plan
    }

    /// Stable catalog identities, not paths or mappings. A trace need not reopen
    /// the source files or reconstruct their private storage layout.
    pub fn catalog_sha256(&self) -> [u8; 32] {
        self.catalog.catalog_sha256()
    }

    pub fn tensor_identity_sha256(&self, plan_slot: u64) -> Result<[u8; 32], String> {
        self.catalog.resolve(plan_slot)
            .map(|coordinate| coordinate.identity_sha256)
            .map_err(|error| format!("qwen3_tensor_identity:{error}"))
    }

    pub fn terminal(&self) -> &Qwen3TerminalSources {
        &self.terminal
    }

    pub fn stable_source_identity_sha256(&self) -> &str {
        &self.stable_source_identity_sha256
    }

    pub fn matrix_qtypes(&self) -> &[String] {
        &self.matrix_qtypes
    }

    pub fn primary_qtype(&self) -> &str {
        &self.primary_qtype
    }

    pub fn embedding(&self, token_id: u32) -> Result<Vec<f32>, String> {
        if token_id as usize >= self.role_plan.geometry.vocabulary_size {
            return Err(format!("qwen3_cpu_embedding_token_oob:{token_id}"));
        }
        self.terminal.embedding.decode_row(token_id as usize)
    }

    pub fn block(&self, block_index: usize) -> Result<Arc<Qwen3BlockSources>, String> {
        self.block_with_cache_status(block_index)
            .map(|(block, _cache_hit)| block)
    }

    /// Map one block for a single upload, without retaining it in the CPU
    /// execution cache or allocating its optional CPU panels.
    pub fn map_upload_block(&self, block_index: usize) -> Result<Qwen3BlockSources, String> {
        let plan = self
            .role_plan
            .blocks
            .get(block_index)
            .ok_or_else(|| format!("qwen3_cpu_source_pack_plan_block_oob:{block_index}"))?;
        build_block(&self.catalog, plan)
    }

    pub fn block_with_cache_status(
        &self,
        block_index: usize,
    ) -> Result<(Arc<Qwen3BlockSources>, bool), String> {
        let mut blocks = self
            .blocks
            .lock()
            .map_err(|_| "qwen3_cpu_source_pack_block_cache_lock".to_string())?;
        let slot = blocks
            .get_mut(block_index)
            .ok_or_else(|| format!("qwen3_cpu_source_pack_block_oob:{block_index}"))?;
        if let Some(block) = slot {
            return Ok((Arc::clone(block), true));
        }
        let block = self.map_upload_block(block_index)?;
        #[cfg(all(target_arch = "x86_64", feature = "cpu-ffn-panels"))]
        let block = {
            let mut block = block;
            for matrix in [&mut block.gate, &mut block.up, &mut block.down] {
                matrix.panel.assign(&self.panel_budget);
            }
            if self.panel_budget.attention_enabled() {
                for matrix in [&mut block.query, &mut block.key, &mut block.value, &mut block.attention_output] {
                    matrix.panel.assign(&self.panel_budget);
                }
            }
            block
        };
        let block = Arc::new(block);
        *slot = Some(Arc::clone(&block));
        Ok((block, false))
    }

    #[cfg(all(target_arch = "x86_64", feature = "cpu-ffn-panels"))]
    pub fn panel_receipt(&self) -> Value {
        self.panel_budget.receipt()
    }

    pub fn receipt(&self) -> Value {
        let cached_blocks = self
            .blocks
            .lock()
            .map(|blocks| blocks.iter().filter(|block| block.is_some()).count())
            .unwrap_or(0);
        json!({
            "schema_version": "lokai.qwen3.packed.cpu.source-pack.v2",
            "owner": "lokai_model_qwen3_cpu",
            "role_plan_sha256": self.role_plan.fingerprint_sha256,
            "identity_manifest_sha256": hex_digest(&self.identity_manifest_sha256),
            "stable_source_identity_sha256": self.stable_source_identity_sha256,
            "matrix_qtypes": self.matrix_qtypes,
            "primary_qtype": self.primary_qtype,
            "catalog_sha256": hex_digest(&self.catalog.catalog_sha256()),
            "catalog_roles": self.catalog.len(),
            "blocks": self.role_plan.geometry.layer_count,
            "cached_blocks": cached_blocks,
            "tied_output_head": self.terminal.tied_output_head,
            "mmap_is_residency": false,
            "tensor_map_lookup_in_token_loop": false,
            "python_hotpath_required": false,
            "monolith_dependency": false,
        })
    }
}

fn matrix_qtype_profile(role_plan: &Qwen3DenseRolePlan) -> (Vec<String>, String) {
    let mut counts = BTreeMap::<String, usize>::new();
    for binding in role_plan.unique_bindings() {
        if binding.shape.len() == 2 {
            *counts.entry(binding.dtype.clone()).or_default() += 1;
        }
    }
    summarize_matrix_qtypes(&counts)
}

fn summarize_matrix_qtypes(counts: &BTreeMap<String, usize>) -> (Vec<String>, String) {
    let matrix_qtypes = counts.keys().cloned().collect::<Vec<_>>();
    let packed = matrix_qtypes
        .iter()
        .filter(|qtype| !matches!(qtype.as_str(), "F32" | "F16" | "BF16"))
        .cloned()
        .collect::<Vec<_>>();
    let primary_qtype = match packed.as_slice() {
        [only] => only.clone(),
        [] if matrix_qtypes.len() == 1 => matrix_qtypes[0].clone(),
        _ => "MIXED".to_string(),
    };
    (matrix_qtypes, primary_qtype)
}

fn build_block(
    catalog: &MlfSourceCatalog,
    plan: &Qwen3BlockRolePlan,
) -> Result<Qwen3BlockSources, String> {
    let mut hasher = Sha256::new();
    hasher.update(SOURCE_PACK_ID_DOMAIN);
    hasher.update((plan.block_index as u64).to_le_bytes());
    for binding in plan.bindings() {
        hasher.update(
            catalog
                .resolve(binding.plan_slot)
                .map_err(|error| format!("qwen3_cpu_block_identity:{error}"))?
                .identity_sha256,
        );
    }
    Ok(Qwen3BlockSources {
        block_index: plan.block_index,
        input_norm: decode_vector(catalog, &plan.input_norm)?,
        query: map_matrix(catalog, &plan.query)?,
        key: map_matrix(catalog, &plan.key)?,
        value: map_matrix(catalog, &plan.value)?,
        query_norm: decode_vector(catalog, &plan.query_norm)?,
        key_norm: decode_vector(catalog, &plan.key_norm)?,
        attention_output: map_matrix(catalog, &plan.attention_output)?,
        post_attention_norm: decode_vector(catalog, &plan.post_attention_norm)?,
        gate: map_matrix(catalog, &plan.gate)?,
        up: map_matrix(catalog, &plan.up)?,
        down: map_matrix(catalog, &plan.down)?,
        stable_source_identity_sha256: hex_digest(&hasher.finalize().into()),
    })
}

fn map_matrix(
    catalog: &MlfSourceCatalog,
    binding: &Qwen3TensorBinding,
) -> Result<Qwen3Matrix, String> {
    let [output_dim, input_dim] = binding.shape.as_slice() else {
        return Err(format!("qwen3_cpu_matrix_rank:{}", binding.name));
    };
    let format = PackedFormat::from_str(&binding.dtype)
        .map_err(|error| format!("qwen3_cpu_matrix_format:{}:{error}", binding.name))?;
    let expected = expected_matrix_payload_bytes(format, *input_dim, *output_dim)
        .map_err(|error| format!("qwen3_cpu_matrix_geometry:{}:{error}", binding.name))?;
    let source = map_binding(catalog, binding, format)?;
    if source.payload().len() != expected || binding.source_bytes != expected as u64 {
        return Err(format!(
            "qwen3_cpu_matrix_payload:{}:{}:{}!={expected}",
            binding.name,
            binding.source_bytes,
            source.payload().len()
        ));
    }
    Ok(Qwen3Matrix {
        source: Arc::new(source),
        #[cfg(all(target_arch = "x86_64", feature = "cpu-ffn-panels"))]
        panel: crate::ffn_panels::CachedPanel::default(),
        input_dim: *input_dim,
        output_dim: *output_dim,
    })
}

fn decode_vector(
    catalog: &MlfSourceCatalog,
    binding: &Qwen3TensorBinding,
) -> Result<Arc<Vec<f32>>, String> {
    let [values] = binding.shape.as_slice() else {
        return Err(format!("qwen3_cpu_vector_rank:{}", binding.name));
    };
    let format = PackedFormat::from_str(&binding.dtype)
        .map_err(|error| format!("qwen3_cpu_vector_format:{}:{error}", binding.name))?;
    if format.storage_layout().is_block_packed() {
        return Err(format!(
            "qwen3_cpu_vector_packed_format_unsupported:{}:{}",
            binding.name,
            format.name()
        ));
    }
    let source = map_binding(catalog, binding, format)?;
    let decoded = decode_plain(source.payload(), *values, format)
        .map_err(|error| format!("qwen3_cpu_vector_decode:{}:{error}", binding.name))?;
    Ok(Arc::new(decoded))
}

fn map_binding(
    catalog: &MlfSourceCatalog,
    binding: &Qwen3TensorBinding,
    format: PackedFormat,
) -> Result<Qwen3MappedPayload, String> {
    let coordinate = catalog
        .resolve(binding.plan_slot)
        .map_err(|error| format!("qwen3_cpu_source_resolve:{}:{error}", binding.name))?;
    validate_coordinate(binding, coordinate)?;
    let file = File::open(&coordinate.path)
        .map_err(|error| format!("qwen3_cpu_source_open:{}:{error}", binding.name))?;
    let current_bytes = file
        .metadata()
        .map_err(|error| format!("qwen3_cpu_source_metadata:{}:{error}", binding.name))?
        .len();
    if current_bytes != coordinate.file_bytes {
        return Err(format!(
            "qwen3_cpu_source_file_changed:{}:{current_bytes}!={}",
            binding.name, coordinate.file_bytes
        ));
    }
    let mmap = unsafe { MmapOptions::new().map(&file) }
        .map_err(|error| format!("qwen3_cpu_source_mmap:{}:{error}", binding.name))?;
    let payload_start = usize::try_from(coordinate.source_offset)
        .map_err(|_| format!("qwen3_cpu_source_offset:{}", binding.name))?;
    let payload_end = usize::try_from(coordinate.source_end)
        .map_err(|_| format!("qwen3_cpu_source_end:{}", binding.name))?;
    if payload_start >= payload_end || payload_end > mmap.len() {
        return Err(format!(
            "qwen3_cpu_source_range:{}:{payload_start}:{payload_end}:{}",
            binding.name,
            mmap.len()
        ));
    }
    Ok(Qwen3MappedPayload {
        mmap,
        payload_start,
        payload_end,
        tensor_name: binding.name.clone(),
        shape: binding.shape.clone(),
        format,
        identity_sha256: coordinate.identity_sha256,
    })
}

fn validate_coordinate(
    binding: &Qwen3TensorBinding,
    coordinate: &MlfTensorCoordinate,
) -> Result<(), String> {
    let header_shape = coordinate
        .header
        .shape
        .iter()
        .map(|dimension| usize::try_from(*dimension))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| format!("qwen3_cpu_header_shape:{}", binding.name))?;
    if coordinate.header.tensor_name != binding.name
        || header_shape != binding.shape
        || coordinate.source_offset != coordinate.tensor_payload_offset
        || coordinate.source_end != coordinate.tensor_payload_end
        || coordinate
            .source_end
            .saturating_sub(coordinate.source_offset)
            != binding.source_bytes
    {
        return Err(format!(
            "qwen3_cpu_source_coordinate:{}:name={}:shape={header_shape:?}:range={}..{}:declared={}",
            binding.name,
            coordinate.header.tensor_name,
            coordinate.source_offset,
            coordinate.source_end,
            binding.source_bytes
        ));
    }
    Ok(())
}

fn decode_row(format: PackedFormat, payload: &[u8], values: usize) -> Result<Vec<f32>, String> {
    match format {
        PackedFormat::Q4_0 => decode(ClassicQuantType::Q4_0, payload, values),
        PackedFormat::Q5_0 => decode(ClassicQuantType::Q5_0, payload, values),
        PackedFormat::Q8_0 => decode(ClassicQuantType::Q8_0, payload, values),
        PackedFormat::F32 | PackedFormat::F16 | PackedFormat::Bf16 => {
            return decode_plain(payload, values, format)
        }
        _ => {
            return Err(format!(
                "qwen3_cpu_embedding_format_unsupported:{}",
                format.name()
            ))
        }
    }
    .map_err(|error| error.to_string())
}

fn decode_plain(payload: &[u8], values: usize, format: PackedFormat) -> Result<Vec<f32>, String> {
    let bytes_per_value = format.storage_layout().block_bytes;
    let expected = values
        .checked_mul(bytes_per_value)
        .ok_or_else(|| "qwen3_cpu_plain_bytes_overflow".to_string())?;
    if payload.len() != expected {
        return Err(format!(
            "qwen3_cpu_plain_payload:{}!={expected}",
            payload.len()
        ));
    }
    match format {
        PackedFormat::F32 => Ok(payload
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect()),
        PackedFormat::Bf16 => Ok(payload
            .chunks_exact(2)
            .map(|chunk| f32::from_bits(u32::from(u16::from_le_bytes([chunk[0], chunk[1]])) << 16))
            .collect()),
        PackedFormat::F16 => Ok(payload
            .chunks_exact(2)
            .map(|chunk| f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])))
            .collect()),
        _ => Err(format!("qwen3_cpu_plain_format_invalid:{}", format.name())),
    }
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1);
    let exponent = u32::from((bits >> 10) & 0x1f);
    let mantissa = u32::from(bits & 0x03ff);
    let value = if exponent == 0 {
        if mantissa == 0 {
            sign << 31
        } else {
            let mut exponent = -14i32;
            let mut mantissa = mantissa;
            while mantissa & 0x0400 == 0 {
                mantissa <<= 1;
                exponent -= 1;
            }
            mantissa &= 0x03ff;
            (sign << 31) | (((exponent + 127) as u32) << 23) | (mantissa << 13)
        }
    } else if exponent == 0x1f {
        (sign << 31) | 0x7f80_0000 | (mantissa << 13)
    } else {
        (sign << 31) | (((exponent as i32 - 15 + 127) as u32) << 23) | (mantissa << 13)
    };
    f32::from_bits(value)
}

fn manifest_files(identity: &Value) -> Result<BTreeMap<String, [u8; 32]>, String> {
    if identity.get("type").and_then(Value::as_str) != Some("lokai_mlf_pack_identity_manifest")
        || identity.get("schema_version").and_then(Value::as_u64) != Some(1)
    {
        return Err("qwen3_cpu_identity_contract_mismatch".into());
    }
    let mut files = BTreeMap::new();
    for row in identity
        .get("files")
        .and_then(Value::as_array)
        .ok_or_else(|| "qwen3_cpu_identity_files_missing".to_string())?
    {
        let path = row
            .get("path")
            .and_then(Value::as_str)
            .ok_or_else(|| "qwen3_cpu_identity_path_missing".to_string())?;
        let digest = parse_sha256(
            row.get("sha256")
                .and_then(Value::as_str)
                .ok_or_else(|| format!("qwen3_cpu_identity_sha_missing:{path}"))?,
        )?;
        if files.insert(path.to_string(), digest).is_some() {
            return Err(format!("qwen3_cpu_identity_path_duplicate:{path}"));
        }
    }
    Ok(files)
}

fn parse_sha256(value: &str) -> Result<[u8; 32], String> {
    if value.len() != 64 {
        return Err("qwen3_cpu_identity_sha_length".into());
    }
    let mut output = [0u8; 32];
    for (index, byte) in output.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&value[index * 2..index * 2 + 2], 16)
            .map_err(|_| "qwen3_cpu_identity_sha_hex".to_string())?;
    }
    Ok(output)
}

fn source_pack_identity(catalog: &MlfSourceCatalog, plan: &Qwen3DenseRolePlan) -> String {
    let mut hasher = Sha256::new();
    hasher.update(SOURCE_PACK_ID_DOMAIN);
    hasher.update(catalog.catalog_sha256());
    hasher.update(plan.fingerprint_sha256.as_bytes());
    for binding in plan.unique_bindings() {
        if let Ok(coordinate) = catalog.resolve(binding.plan_slot) {
            hasher.update(coordinate.identity_sha256);
        }
    }
    hex_digest(&hasher.finalize().into())
}

fn hex_digest(value: &[u8; 32]) -> String {
    value.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_decoders_preserve_known_values() {
        assert_eq!(
            decode_plain(&1.5f32.to_le_bytes(), 1, PackedFormat::F32).unwrap(),
            vec![1.5]
        );
        assert_eq!(
            decode_plain(&0x3f80u16.to_le_bytes(), 1, PackedFormat::Bf16).unwrap(),
            vec![1.0]
        );
        assert_eq!(
            decode_plain(&0x3c00u16.to_le_bytes(), 1, PackedFormat::F16).unwrap(),
            vec![1.0]
        );
    }

    #[test]
    fn identity_digest_parser_fails_closed() {
        assert!(parse_sha256("12").is_err());
        assert!(parse_sha256(&"z".repeat(64)).is_err());
        assert_eq!(parse_sha256(&"ab".repeat(32)).unwrap(), [0xab; 32]);
    }

    #[test]
    fn matrix_qtype_summary_reports_the_observed_packed_contract() {
        let q4 = BTreeMap::from([("BF16".to_string(), 1), ("Q4_0".to_string(), 253)]);
        assert_eq!(
            summarize_matrix_qtypes(&q4),
            (
                vec!["BF16".to_string(), "Q4_0".to_string()],
                "Q4_0".to_string()
            )
        );
        let mixed = BTreeMap::from([("Q4_0".to_string(), 1), ("Q8_0".to_string(), 1)]);
        assert_eq!(summarize_matrix_qtypes(&mixed).1, "MIXED");
    }
}
