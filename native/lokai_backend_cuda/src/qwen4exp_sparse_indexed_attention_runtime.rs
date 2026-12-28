//! Native Qwen3.8 Flash Next sparse indexed attention decode boundary.

use crate::cuda_nvrtc_module::{
    bind_bundled_cuda_module, source_identity, CudaNvrtcMathMode, CudaNvrtcModule,
};
use crate::qwen35_block_tail_runtime::{open_first, symbol};
use crate::cuda_session_stream::CudaSessionWorkspace;
use libc::{c_int, c_uint, c_void};
use serde::{Deserialize, Serialize};
use std::time::Instant;
use std::sync::Mutex;

#[cfg(not(feature = "vision-rows"))]
const SOURCE: &str = include_str!("qwen4exp_sparse_indexed_attention_runtime.cu");
#[cfg(feature = "vision-rows")]
const SOURCE: &str = concat!(include_str!("image_rotary.cuh"), "\n", include_str!("qwen4exp_sparse_indexed_attention_runtime.cu"));
const CACHE_LABEL: &str = "qwen4exp_sparse_indexed_attention_runtime_v1";
const MAX_RADIX_PARTITIONS: usize = 32;
const MAX_PARTITIONED_TOP_K: usize = 1024;
const SERIAL_RADIX_BLOCK_LIMIT: usize = 8192;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DecodeRadix {
    Standard,
    Wide,
    Partitioned,
    AutoSm86,
}

impl DecodeRadix {
    fn select(arch: u32, radix: bool, wide: Option<&str>, partitioned: Option<&str>) -> Self {
        if arch < 70 {
            return Self::Standard;
        }
        // A single explicit override opts out of automatic pairing, including "off".
        if arch == 86 && radix && wide.is_none() && partitioned.is_none() {
            return Self::AutoSm86;
        }
        if !matches!(wide.map(str::trim), Some("1" | "true" | "on")) {
            Self::Standard
        } else if matches!(partitioned, Some("1" | "true" | "on")) {
            Self::Partitioned
        } else {
            Self::Wide
        }
    }

    fn wide(self, geometry: Qwen4ExpSparseIndexedAttentionGeometry, blocks: usize) -> bool {
        match self {
            Self::Standard => false,
            Self::Wide | Self::Partitioned => true,
            Self::AutoSm86 => blocks > SERIAL_RADIX_BLOCK_LIMIT && geometry == FLASH_NEXT_GEOMETRY,
        }
    }
}

// With both block caches active only the not-yet-pooled suffix is live.
// Include the initial dense prefix: its keys are pooled on the first sparse call.
fn index_key_ring_mask(ring_rows: usize, blocks_cached: usize, block_size: usize,
    before: usize, after: usize, block_cache_enabled: bool) -> Result<u64, String> {
    if ring_rows == 0 { return Ok(u64::MAX); }
    let start = blocks_cached.checked_mul(block_size).ok_or("qsa_ring_start_overflow")?;
    if !block_cache_enabled || !ring_rows.is_power_of_two() || start > before
        || after <= before || after - start > ring_rows
    {
        return Err(format!("qsa_ring_live_span_invalid:{start}:{before}:{after}:{ring_rows}"));
    }
    Ok((ring_rows - 1) as u64)
}

type CudaFunction = *mut c_void;
type CudaStream = *mut c_void;
type CuLaunchKernel = unsafe extern "C" fn(
    CudaFunction,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    CudaStream,
    *mut *mut c_void,
    *mut *mut c_void,
) -> c_int;

#[derive(Clone, Copy)]
struct DriverApi {
    _library: usize,
    launch_kernel: CuLaunchKernel,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Qwen4ExpSparseIndexedAttentionGeometry {
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub index_heads: usize,
    pub index_dim: usize,
    pub block_size: usize,
    pub block_top_k: usize,
}

const FLASH_NEXT_GEOMETRY: Qwen4ExpSparseIndexedAttentionGeometry =
    Qwen4ExpSparseIndexedAttentionGeometry {
        heads: 24, kv_heads: 2, head_dim: 256, rope_dim: 64,
        index_heads: 4, index_dim: 128, block_size: 4, block_top_k: 512,
    };

impl Qwen4ExpSparseIndexedAttentionGeometry {
    pub fn validate(self) -> Result<(), String> {
        if self.heads == 0
            || self.kv_heads == 0
            || self.heads % self.kv_heads != 0
            || self.head_dim != 256
            || self.rope_dim == 0
            || self.rope_dim > self.index_dim
            || self.rope_dim > self.head_dim
            || self.rope_dim % 2 != 0
            || self.index_heads == 0
            || self.index_dim != 128
            || self.block_size == 0
            || self.block_top_k == 0
            || !self.block_top_k.is_power_of_two()
            || self.block_top_k > 1_024
        {
            return Err(format!(
                "qwen4exp_sparse_indexed_invalid_geometry:{}:{}:{}:{}:{}:{}:{}:{}",
                self.heads,
                self.kv_heads,
                self.head_dim,
                self.rope_dim,
                self.index_heads,
                self.index_dim,
                self.block_size,
                self.block_top_k,
            ));
        }
        Ok(())
    }

    pub fn selection_capacity(self) -> Result<usize, String> {
        self.block_top_k
            .checked_mul(self.block_size)
            .and_then(|budget| budget.checked_add(self.block_size - 1))
            .ok_or_else(|| "qwen4exp_sparse_indexed_selection_capacity_overflow".into())
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Qwen4ExpSparseIndexedAttentionRequest {
    pub packed_query_gate_f32_device_address: u64,
    pub index_query_f32_device_address: u64,
    pub index_key_f32_device_address: u64,
    pub query_norm_f32_device_address: u64,
    pub index_query_norm_f32_device_address: u64,
    pub index_key_norm_f32_device_address: u64,
    pub key_cache_f32_device_address: u64,
    pub value_cache_f32_device_address: u64,
    pub index_key_cache_f32_device_address: u64,
    pub index_key_ring_rows: usize,
    pub block_key_cache_f32_device_address: u64,
    pub cached_complete_block_count: usize,
    pub radix_select: bool,
    pub position_device_address: Option<u64>,
    pub step_u32_device_address: u64,
    pub query_rotated_f32_device_address: u64,
    pub gate_f32_device_address: u64,
    pub index_query_rotated_f32_device_address: u64,
    pub block_scores_f32_device_address: u64,
    pub selected_scores_f32_device_address: u64,
    pub selected_blocks_u32_device_address: u64,
    pub selected_ids_u32_device_address: u64,
    pub selected_count_u32_device_address: u64,
    pub logits_f32_device_address: u64,
    pub output_f32_device_address: u64,
    pub cache_rows_before: usize,
    pub cache_capacity_rows: usize,
    pub geometry: Qwen4ExpSparseIndexedAttentionGeometry,
    pub rope_theta: f32,
    pub epsilon: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Qwen4ExpSparseIndexedAttentionRowsRequest {
    pub packed_query_gate_f32_device_address: u64,
    pub index_query_f32_device_address: u64,
    pub index_key_f32_device_address: u64,
    pub query_norm_f32_device_address: u64,
    pub index_query_norm_f32_device_address: u64,
    pub index_key_norm_f32_device_address: u64,
    pub key_cache_f32_device_address: u64,
    pub value_cache_f32_device_address: u64,
    pub index_key_cache_f32_device_address: u64,
    pub index_key_ring_rows: usize,
    pub block_key_cache_f32_device_address: u64,
    pub cached_complete_block_count: usize,
    pub step_u32_device_address: u64,
    pub query_rotated_f32_device_address: u64,
    pub gate_f32_device_address: u64,
    pub index_query_rotated_f32_device_address: u64,
    pub block_scores_f32_device_address: u64,
    pub selected_scores_f32_device_address: u64,
    pub selected_blocks_u32_device_address: u64,
    pub selected_ids_u32_device_address: u64,
    pub selected_count_u32_device_address: u64,
    pub logits_f32_device_address: u64,
    pub output_f32_device_address: u64,
    pub cache_rows_before: usize,
    pub cache_capacity_rows: usize,
    pub rows: usize,
    pub scratch_row_capacity: usize,
    pub score_scratch_row_capacity: usize,
    pub geometry: Qwen4ExpSparseIndexedAttentionGeometry,
    pub rope_theta: f32,
    pub epsilon: f32,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Qwen4ExpSparseIndexedAttentionReceipt {
    pub schema_version: String,
    pub control_owner: String,
    pub operation: String,
    pub launch_count: u32,
    pub submission_elapsed_us: u64,
    pub completion_deferred_to_caller: bool,
    pub cache_rows_after: u64,
    pub complete_block_count: u64,
    pub selected_complete_block_count: u64,
    pub selected_token_count: u64,
    pub selection_capacity: u64,
    pub block_key_cache_enabled: bool,
    pub block_key_build_count: u64,
    pub cached_complete_block_count_after: u64,
    pub compact_prompt_score_grid_enabled: bool,
    pub warp_prompt_scores_enabled: bool,
    pub tiled_prompt_scores_enabled: bool,
    #[serde(default)]
    pub tf32x3_prompt_scores_enabled: bool,
    #[serde(default)]
    pub register8_prompt_launches: u32,
    #[serde(default)]
    pub register16_prompt_launches: u32,
    pub register32_keys_prompt_launches: u32,
    #[serde(default)]
    pub bf16x3_prompt_scores_enabled: bool,
    pub radix_select_enabled: bool,
    #[serde(default)]
    pub wide_radix_decode_enabled: bool,
    #[serde(default)]
    pub radix_decode_partitions: u32,
    #[serde(default)]
    pub wide_radix_prompt_enabled: bool,
    pub kv_cache_precision: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen4ExpSparseIndexedAttentionKernelIdentity {
    pub architecture: String,
    pub source_sha256: [u8; 32],
    pub source_bytes: u64,
}

#[derive(Clone, Copy)]
struct Handles {
    write_step: CudaFunction,
    append_index_key: CudaFunction,
    prepare_query_gate: CudaFunction,
    prepare_index_query: CudaFunction,
    block_scores: CudaFunction,
    build_block_keys: CudaFunction,
    cached_block_scores: CudaFunction,
    select_blocks: CudaFunction,
    select_blocks_radix: CudaFunction,
    select_blocks_wide_radix: CudaFunction,
    select_blocks_partition: CudaFunction,
    select_blocks_merge: CudaFunction,
    select_blocks_merge_compact: CudaFunction,
    select_blocks_merge_register: CudaFunction,
    sparse_logits: CudaFunction,
    sparse_output: CudaFunction,
    write_steps_rows: CudaFunction,
    append_index_key_rows: CudaFunction,
    prepare_query_gate_rows: CudaFunction,
    prepare_index_query_rows: CudaFunction,
    block_scores_rows: CudaFunction,
    cached_block_scores_rows: CudaFunction,
    cached_block_scores_rows_warp: CudaFunction,
    cached_block_scores_rows_tiled: CudaFunction,
    cached_block_scores_rows_tf32x3: CudaFunction,
    cached_block_scores_rows_tf32x3_wide: CudaFunction,
    cached_scores_register8: CudaFunction,
    cached_scores_register16: CudaFunction,
    cached_scores_register8x32: CudaFunction,
    cached_scores_register16x32: CudaFunction,
    prepare_tf32x3_operands: CudaFunction,
    cached_block_scores_rows_prepacked_tf32x3: CudaFunction,
    cached_block_scores_rows_bf16x3: CudaFunction,
    select_blocks_rows: CudaFunction,
    select_blocks_rows_wide_radix: CudaFunction,
    select_blocks_rows_compact_radix: CudaFunction,
    sparse_logits_rows: CudaFunction,
    sparse_output_rows: CudaFunction,
}

pub struct Qwen4ExpSparseIndexedAttentionSession {
    identity: Qwen4ExpSparseIndexedAttentionKernelIdentity,
    stream_address: u64,
    label: String,
    driver: DriverApi,
    handles: Handles,
    compact_prompt_score_grid_enabled: bool,
    warp_prompt_scores_enabled: bool,
    tiled_prompt_scores_enabled: bool,
    tf32x3_prompt_scores_enabled: bool,
    wide_tf32x3_prompt_scores_enabled: bool,
    register_tf32x3_prompt_rows: Option<usize>,
    register_tf32x3_keys: usize,
    prepacked_tf32x3_prompt_scores_enabled: bool,
    tf32x3_operands: Mutex<Option<CudaSessionWorkspace>>,
    bf16x3_prompt_scores_enabled: bool,
    warp_decode_scores_enabled: bool,
    decode_radix: DecodeRadix,
    radix_partitions: Option<CudaSessionWorkspace>,
    compact_radix_decode_merge_enabled: bool,
    register_radix_decode_merge_enabled: bool,
    wide_radix_prompt_enabled: bool,
    compact_radix_prompt_enabled: bool,
    prompt_score_batch_rows: Option<usize>,
    _module: CudaNvrtcModule,
}

unsafe impl Send for Qwen4ExpSparseIndexedAttentionSession {}

fn populated_score_grid_blocks(complete_blocks: usize) -> Result<u32, String> {
    u32::try_from(complete_blocks.max(1))
        .map_err(|_| "qwen4exp_sparse_indexed_block_grid_overflow".into())
}

fn tiled_prompt_score_grid(rows: usize, blocks: usize) -> Result<u32, String> {
    if rows == 0 || blocks == 0 { return Err("qsa_tiled_index_empty_grid".into()); }
    rows.div_ceil(4).checked_mul(blocks.div_ceil(8))
        .and_then(|grid| u32::try_from(grid).ok())
        .ok_or_else(|| "qsa_tiled_index_grid_overflow".into())
}

fn tf32x3_prompt_score_grid(rows: usize, blocks: usize) -> Result<u32, String> {
    tensor_prompt_score_grid(rows, blocks, 4)
}

fn tensor_prompt_score_grid(rows: usize, blocks: usize, queries_per_tile: usize) -> Result<u32, String> {
    prompt_grid_for_keys(rows, blocks, queries_per_tile, 16)
}

fn prompt_grid_for_keys(rows: usize, blocks: usize, queries_per_tile: usize, keys_per_warp: usize) -> Result<u32, String> {
    if rows == 0 || blocks == 0 || queries_per_tile == 0 { return Err("qsa_tf32x3_index_empty_grid".into()); }
    if !matches!(keys_per_warp, 16 | 32) { return Err("qsa_register_score_keys_invalid".into()); }
    rows.div_ceil(queries_per_tile).checked_mul(blocks.div_ceil(4 * keys_per_warp))
        .and_then(|grid| u32::try_from(grid).ok())
        .ok_or_else(|| "qsa_tf32x3_index_grid_overflow".into())
}

pub fn kernel_identity(
    architecture: &str,
) -> Result<Qwen4ExpSparseIndexedAttentionKernelIdentity, String> {
    let identity = source_identity(CACHE_LABEL, architecture, SOURCE)?;
    Ok(Qwen4ExpSparseIndexedAttentionKernelIdentity {
        architecture: architecture.into(),
        source_sha256: identity.source_sha256,
        source_bytes: identity.source_bytes,
    })
}

impl Qwen4ExpSparseIndexedAttentionSession {
    #[cfg(all(feature = "vision-rows", target_os = "linux"))]
    pub fn set_image_layout(&self, shape: [usize; 3]) -> Result<(), String> {
        self._module.set_image_layout(self.stream_address, shape)
    }

    pub fn create(
        architecture: &str,
        stream_address: u64,
        label: impl Into<String>,
    ) -> Result<Self, String> {
        let label = label.into();
        // CUDA stream 0 is the valid legacy/default stream used by the
        // existing indexed-attention owner when no private stream is bound.
        if label.trim().is_empty() {
            return Err("qwen4exp_sparse_indexed_invalid_session".into());
        }
        let identity = kernel_identity(architecture)?;
        let module = bind_bundled_cuda_module(
            CACHE_LABEL,
            "lokai_qwen4exp_sparse_indexed_attention_runtime.cu",
            architecture,
            SOURCE,
            CudaNvrtcMathMode::Strict,
        )?;
        let handles = Handles {
            write_step: module.required_function("lokai_qwen4exp_qsa_write_step")? as CudaFunction,
            append_index_key: module.required_function("lokai_qwen4exp_qsa_append_index_key_f32")?
                as CudaFunction,
            prepare_query_gate: module
                .required_function("lokai_qwen4exp_qsa_prepare_query_gate_pb1_f32")?
                as CudaFunction,
            prepare_index_query: module
                .required_function("lokai_qwen4exp_qsa_prepare_index_query_pb1_f32")?
                as CudaFunction,
            block_scores: module.required_function("lokai_qwen4exp_qsa_block_scores_f32")?
                as CudaFunction,
            build_block_keys: module.required_function("lokai_qwen4exp_qsa_build_block_keys_f32")?
                as CudaFunction,
            cached_block_scores: module
                .required_function("lokai_qwen4exp_qsa_cached_block_scores_f32")?
                as CudaFunction,
            select_blocks: module.required_function("lokai_qwen4exp_qsa_select_blocks_f32")?
                as CudaFunction,
            select_blocks_radix: module
                .required_function("lokai_qwen4exp_qsa_select_blocks_radix_f32")?
                as CudaFunction,
            select_blocks_wide_radix: module
                .required_function("lokai_qwen4exp_qsa_select_blocks_wide_radix_f32")?
                as CudaFunction,
            select_blocks_partition: module
                .required_function("lokai_qwen4exp_qsa_select_blocks_partition_f32")? as CudaFunction,
            select_blocks_merge: module
                .required_function("lokai_qwen4exp_qsa_select_blocks_merge_f32")? as CudaFunction,
            select_blocks_merge_compact: module
                .required_function("lokai_qwen4exp_qsa_select_blocks_merge_compact_f32")? as CudaFunction,
            select_blocks_merge_register: module
                .required_function("lokai_qwen4exp_qsa_select_blocks_merge_register_f32")? as CudaFunction,
            sparse_logits: module.required_function("lokai_qwen4exp_qsa_sparse_logits_f32")?
                as CudaFunction,
            sparse_output: module.required_function("lokai_qwen4exp_qsa_sparse_output_gated_f32")?
                as CudaFunction,
            write_steps_rows: module.required_function("lokai_qwen4exp_qsa_write_steps_rows")?
                as CudaFunction,
            append_index_key_rows: module
                .required_function("lokai_qwen4exp_qsa_append_index_key_rows_f32")?
                as CudaFunction,
            prepare_query_gate_rows: module
                .required_function("lokai_qwen4exp_qsa_prepare_query_gate_rows_f32")?
                as CudaFunction,
            prepare_index_query_rows: module
                .required_function("lokai_qwen4exp_qsa_prepare_index_query_rows_f32")?
                as CudaFunction,
            block_scores_rows: module
                .required_function("lokai_qwen4exp_qsa_block_scores_rows_f32")?
                as CudaFunction,
            cached_block_scores_rows: module
                .required_function("lokai_qwen4exp_qsa_cached_block_scores_rows_f32")?
                as CudaFunction,
            cached_block_scores_rows_warp: module
                .required_function("lokai_qwen4exp_qsa_cached_block_scores_rows_warp_f32")?
                as CudaFunction,
            cached_block_scores_rows_tiled: module
                .required_function("lokai_qwen4exp_qsa_cached_block_scores_rows_tiled_f32")?
                as CudaFunction,
            cached_block_scores_rows_tf32x3: module
                .required_function("lokai_qwen4exp_qsa_cached_block_scores_rows_tf32x3")?
                as CudaFunction,
            cached_block_scores_rows_tf32x3_wide: module
                .required_function("lokai_qwen4exp_qsa_cached_block_scores_rows_tf32x3_wide")?
                as CudaFunction,
            cached_scores_register8: module.required_function("lokai_qwen4exp_qsa_scores_register8")? as CudaFunction,
            cached_scores_register16: module.required_function("lokai_qwen4exp_qsa_scores_register16")? as CudaFunction,
            cached_scores_register8x32: module.required_function("lokai_qwen4exp_qsa_scores_register8x32")? as CudaFunction,
            cached_scores_register16x32: module.required_function("lokai_qwen4exp_qsa_scores_register16x32")? as CudaFunction,
            prepare_tf32x3_operands: module
                .required_function("lokai_qwen4exp_qsa_prepare_tf32x3_operands")? as CudaFunction,
            cached_block_scores_rows_prepacked_tf32x3: module
                .required_function("lokai_qwen4exp_qsa_cached_block_scores_rows_prepacked_tf32x3")? as CudaFunction,
            cached_block_scores_rows_bf16x3: module
                .required_function("lokai_qwen4exp_qsa_cached_block_scores_rows_bf16x3")?
                as CudaFunction,
            select_blocks_rows: module
                .required_function("lokai_qwen4exp_qsa_select_blocks_rows_f32")?
                as CudaFunction,
            select_blocks_rows_wide_radix: module
                .required_function("lokai_qwen4exp_qsa_select_blocks_rows_wide_radix_f32")?
                as CudaFunction,
            select_blocks_rows_compact_radix: module
                .required_function("lokai_qwen4exp_qsa_select_blocks_rows_compact_radix_f32")?
                as CudaFunction,
            sparse_logits_rows: module
                .required_function("lokai_qwen4exp_qsa_sparse_logits_rows_f32")?
                as CudaFunction,
            sparse_output_rows: module
                .required_function("lokai_qwen4exp_qsa_sparse_output_rows_gated_f32")?
                as CudaFunction,
        };
        let library = open_first(&["libcuda.so.1", "libcuda.so"])?;
        let driver = unsafe {
            DriverApi {
                _library: library,
                launch_kernel: symbol(library, "cuLaunchKernel")?,
            }
        };
        let compact_prompt_score_grid_enabled =
            match std::env::var("LOKAI_QWEN4EXP_CUDA_QSA_COMPACT_PROMPT_SCORE_GRID_CANARY") {
                Ok(value) if matches!(value.trim(), "1" | "true" | "on") => true,
                Ok(value) if matches!(value.trim(), "0" | "false" | "off" | "") => false,
                Ok(value) => {
                    return Err(format!(
                        "invalid_qwen4exp_cuda_qsa_compact_prompt_score_grid:{value}"
                    ))
                }
                Err(std::env::VarError::NotPresent) => false,
                Err(error) => {
                    return Err(format!(
                        "invalid_qwen4exp_cuda_qsa_compact_prompt_score_grid_env:{error}"
                    ))
                }
            };
        let warp_prompt_scores_enabled =
            match std::env::var("LOKAI_QWEN4EXP_CUDA_QSA_WARP_PROMPT_SCORES") {
                Ok(value) if matches!(value.trim(), "1" | "true" | "on") => true,
                Ok(value) if matches!(value.trim(), "0" | "false" | "off" | "") => false,
                Err(std::env::VarError::NotPresent) => false,
                other => return Err(format!("invalid_qwen4exp_qsa_warp_prompt_scores:{other:?}")),
            };
        let warp_decode_scores_enabled =
            match std::env::var("LOKAI_QWEN4EXP_CUDA_QSA_WARP_DECODE_SCORES") {
                Ok(value) if matches!(value.trim(), "1" | "true" | "on") => true,
                Ok(value) if matches!(value.trim(), "0" | "false" | "off" | "") => false,
                Err(std::env::VarError::NotPresent) => false,
                other => return Err(format!("invalid_qwen4exp_qsa_warp_decode_scores:{other:?}")),
            };
        let compute_arch = architecture.strip_prefix("compute_")
            .and_then(|value| value.parse::<u32>().ok()).unwrap_or(0);
        let tensor_core_scores_supported = compute_arch >= 80;
        let wide = std::env::var_os("LOKAI_QWEN4EXP_CUDA_QSA_WIDE_RADIX_DECODE");
        let partitioned = std::env::var_os("LOKAI_QWEN4EXP_CUDA_QSA_PARTITIONED_RADIX_DECODE");
        let decode_radix = DecodeRadix::select(
            compute_arch,
            matches!(
                std::env::var("LOKAI_QWEN4EXP_CUDA_SPARSE_INDEXED_DECODE_RADIX_SELECT_CANARY"),
                Ok(v) if matches!(v.trim(), "1" | "true" | "on")
            ),
            wide.as_deref().map(|v| v.to_str().unwrap_or_default()),
            partitioned.as_deref().map(|v| v.to_str().unwrap_or_default()),
        );
        let prompt_score_batch_rows = match std::env::var("LOKAI_QWEN4EXP_CUDA_QSA_SCORE_BATCH_ROWS") {
            Ok(value) => Some(value.parse::<usize>().ok()
                .filter(|rows| *rows >= 4 && rows % 4 == 0)
                .ok_or("invalid_qsa_score_batch_rows")?),
            Err(std::env::VarError::NotPresent) => None,
            Err(_) => return Err("invalid_qsa_score_batch_rows".into()),
        };
        Ok(Self {
            identity,
            stream_address,
            label,
            driver,
            handles,
            compact_prompt_score_grid_enabled,
            warp_prompt_scores_enabled,
            tiled_prompt_scores_enabled: matches!(
                std::env::var("LOKAI_QWEN4EXP_CUDA_QSA_TILED_PROMPT_INDEX_SCORES"),
                Ok(value) if matches!(value.trim(), "1" | "true" | "on")
            ),
            tf32x3_prompt_scores_enabled: matches!(
                std::env::var("LOKAI_QWEN4EXP_CUDA_QSA_TF32X3_PROMPT_INDEX_SCORES_CANARY"),
                Ok(value) if matches!(value.trim(), "1" | "true" | "on")
            ) && tensor_core_scores_supported,
            wide_tf32x3_prompt_scores_enabled: matches!(
                std::env::var("LOKAI_QWEN4EXP_CUDA_QSA_WIDE_TF32X3_PROMPT_SCORES").as_deref(),
                Ok("1" | "true" | "on")
            ) && tensor_core_scores_supported,
            register_tf32x3_prompt_rows: match std::env::var("LOKAI_QWEN4EXP_CUDA_QSA_REGISTER_SCORE_ROWS").as_deref() {
                Ok("8") => Some(8),
                Ok("16") => Some(16),
                Ok("0" | "") | Err(_) => None,
                _ => return Err("qsa_register_score_rows_invalid".into()),
            },
            register_tf32x3_keys: match std::env::var("LOKAI_QWEN4EXP_CUDA_QSA_REGISTER_SCORE_KEYS").as_deref() {
                Ok("32") => 32,
                Ok("16" | "") | Err(_) => 16,
                _ => return Err("qsa_register_score_keys_invalid".into()),
            },
            prepacked_tf32x3_prompt_scores_enabled: matches!(
                std::env::var("LOKAI_QWEN4EXP_CUDA_QSA_PREPACKED_TF32X3").as_deref(),
                Ok("1" | "true" | "on")
            ) && tensor_core_scores_supported,
            tf32x3_operands: Mutex::new(None),
            bf16x3_prompt_scores_enabled: matches!(
                std::env::var("LOKAI_QWEN4EXP_CUDA_QSA_BF16X3_PROMPT_INDEX_SCORES"),
                Ok(value) if matches!(value.trim(), "1" | "true" | "on")
            ) && tensor_core_scores_supported,
            warp_decode_scores_enabled,
            decode_radix,
            radix_partitions: matches!(decode_radix, DecodeRadix::AutoSm86 | DecodeRadix::Partitioned)
                .then(|| CudaSessionWorkspace::allocate(
                MAX_RADIX_PARTITIONS * MAX_PARTITIONED_TOP_K * size_of::<u32>(), "qsa_radix_partitions"
            )).transpose()?,
            register_radix_decode_merge_enabled: compute_arch >= 70 && matches!(
                std::env::var("LOKAI_QWEN4EXP_CUDA_QSA_REGISTER_DECODE_MERGE").as_deref(),
                Ok("1" | "true" | "on")
            ),
            compact_radix_decode_merge_enabled: matches!(
                std::env::var("LOKAI_QWEN4EXP_CUDA_QSA_COMPACT_RADIX_DECODE_MERGE").as_deref(),
                Ok("1" | "true" | "on")
            ),
            wide_radix_prompt_enabled: matches!(
                std::env::var("LOKAI_QWEN4EXP_CUDA_QSA_WIDE_RADIX_PROMPT"),
                Ok(value) if matches!(value.trim(), "1" | "true" | "on")
            ) && compute_arch >= 70,
            compact_radix_prompt_enabled: matches!(
                std::env::var("LOKAI_QWEN4EXP_CUDA_QSA_COMPACT_RADIX_PROMPT").as_deref(),
                Ok("1" | "true" | "on")
            ) && compute_arch >= 70,
            prompt_score_batch_rows,
            _module: module,
        })
    }

    pub fn identity(&self) -> &Qwen4ExpSparseIndexedAttentionKernelIdentity {
        &self.identity
    }

    pub fn score_scratch_rows(&self, rows: usize, index_heads: usize, index_dim: usize,
        block_key_cache: bool) -> usize {
        if block_key_cache && index_heads == 4 && index_dim == 128
            && (self.tf32x3_prompt_scores_enabled || self.bf16x3_prompt_scores_enabled)
        {
            rows.min(self.prompt_score_batch_rows.unwrap_or(rows))
        } else {
            rows
        }
    }

    pub fn release_prompt_workspace_after_stream_sync(&self) -> Result<usize, String> {
        Ok(self.tf32x3_operands.lock()
            .map_err(|_| "qsa_tf32x3_workspace_poisoned")?.take()
            .map_or(0, |workspace| workspace.bytes()))
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_prepacked_tf32x3(&self, query: u64, keys: u64, step: u64, scores: u64,
        rows: usize, max_blocks: usize, score_blocks: usize, live_blocks: usize) -> Result<(), String> {
        let query_values = rows.checked_mul(4 * 128).ok_or("qsa_tf32x3_query_overflow")?;
        let key_values = live_blocks.checked_mul(128).ok_or("qsa_tf32x3_keys_overflow")?;
        let count = query_values.checked_add(key_values).ok_or("qsa_tf32x3_operands_overflow")?;
        let bytes = count.checked_mul(8).ok_or("qsa_tf32x3_workspace_overflow")?;
        let mut workspace = self.tf32x3_operands.lock()
            .map_err(|_| "qsa_tf32x3_workspace_poisoned")?;
        if workspace.as_ref().is_none_or(|buffer| buffer.bytes() < bytes) {
            let capacity = bytes.checked_next_power_of_two().unwrap_or(bytes);
            *workspace = Some(CudaSessionWorkspace::allocate(capacity, "qsa_tf32x3_operands")?);
        }
        let address = workspace.as_ref().ok_or("qsa_tf32x3_workspace_missing")?.address();
        let mut prepare = [query, keys, address, query_values as u64, key_values as u64];
        let mut args = prepare.each_mut().map(|arg| (arg as *mut u64).cast());
        self.launch(self.handles.prepare_tf32x3_operands, count.div_ceil(256).min(65535) as u32,
            256, 0, &mut args, "prepare_tf32x3_operands")?;
        let packed_keys = address.checked_add((query_values * 8) as u64)
            .ok_or("qsa_tf32x3_workspace_address_overflow")?;
        let mut launch = [address, packed_keys, step, scores, rows as u64, max_blocks as u64,
            score_blocks.min(live_blocks) as u64, 4, 128];
        let mut args = launch.each_mut().map(|arg| (arg as *mut u64).cast());
        self.launch(self.handles.cached_block_scores_rows_prepacked_tf32x3,
            tf32x3_prompt_score_grid(rows, score_blocks)?, 128, 0, &mut args, "cached_scores_prepacked")
    }

    #[allow(clippy::too_many_arguments)]
    pub fn enqueue_append_index_keys(
        &self,
        index_key_f32_device_address: u64,
        index_key_cache_f32_device_address: u64,
        position_device_address: Option<u64>,
        position_host: usize,
        rows: usize,
        index_dim: usize,
        block_size: usize,
        block_top_k: usize,
        step_u32_device_address: u64,
    ) -> Result<(), String> {
        if index_key_f32_device_address == 0
            || index_key_cache_f32_device_address == 0
            || step_u32_device_address == 0
            || position_device_address.is_some_and(|address| address == 0)
            || rows == 0
            || index_dim == 0
            || block_size == 0
            || block_top_k == 0
            || position_host
                .checked_add(rows)
                .is_none_or(|end| end > u32::MAX as usize)
        {
            return Err("qwen4exp_sparse_indexed_invalid_index_append".into());
        }
        let mut position_device = position_device_address.unwrap_or(0) as usize as *const u64;
        let mut position_host_u64 = position_host as u64;
        let mut block_size_u64 = block_size as u64;
        let mut token_budget = block_top_k
            .checked_mul(block_size)
            .ok_or_else(|| "qwen4exp_sparse_indexed_token_budget_overflow".to_string())?
            as u64;
        let mut step = step_u32_device_address as usize as *mut u32;
        let mut step_args = [
            (&mut position_device as *mut *const u64).cast(),
            (&mut position_host_u64 as *mut u64).cast(),
            (&mut block_size_u64 as *mut u64).cast(),
            (&mut token_budget as *mut u64).cast(),
            (&mut step as *mut *mut u32).cast(),
        ];
        self.launch(
            self.handles.write_step,
            1,
            1,
            0,
            &mut step_args,
            "write_step",
        )?;

        let mut index_key = index_key_f32_device_address as usize as *const f32;
        let mut index_key_cache = index_key_cache_f32_device_address as usize as *mut f32;
        let mut rows_u64 = rows as u64;
        let mut index_dim_u64 = index_dim as u64;
        let mut ring_mask = u64::MAX;
        let mut append_args = [
            (&mut index_key as *mut *const f32).cast(),
            (&mut index_key_cache as *mut *mut f32).cast(),
            (&mut step as *mut *mut u32).cast(),
            (&mut rows_u64 as *mut u64).cast(),
            (&mut index_dim_u64 as *mut u64).cast(),
            (&mut ring_mask as *mut u64).cast(),
        ];
        let values = rows
            .checked_mul(index_dim)
            .ok_or_else(|| "qwen4exp_sparse_indexed_append_values_overflow".to_string())?;
        self.launch(
            self.handles.append_index_key,
            values.div_ceil(256).min(65_535) as u32,
            256,
            0,
            &mut append_args,
            "append_index_key",
        )
    }

    pub fn enqueue_decode_pb1(
        &self,
        request: Qwen4ExpSparseIndexedAttentionRequest,
    ) -> Result<Qwen4ExpSparseIndexedAttentionReceipt, String> {
        self.enqueue_decode_pb1_inner(request, true)
    }

    pub fn enqueue_select_pb1(
        &self,
        request: Qwen4ExpSparseIndexedAttentionRequest,
    ) -> Result<Qwen4ExpSparseIndexedAttentionReceipt, String> {
        self.enqueue_decode_pb1_inner(request, false)
    }

    fn enqueue_decode_pb1_inner(
        &self,
        request: Qwen4ExpSparseIndexedAttentionRequest,
        execute_attention: bool,
    ) -> Result<Qwen4ExpSparseIndexedAttentionReceipt, String> {
        request.geometry.validate()?;
        let geometry = request.geometry;
        let selection_capacity = geometry.selection_capacity()?;
        let cache_rows_after = request
            .cache_rows_before
            .checked_add(1)
            .ok_or_else(|| "qwen4exp_sparse_indexed_position_overflow".to_string())?;
        let complete_block_count = cache_rows_after / geometry.block_size;
        let selected_complete_block_count = complete_block_count.min(geometry.block_top_k);
        let selected_token_count = selected_complete_block_count
            .checked_mul(geometry.block_size)
            .and_then(|count| count.checked_add(cache_rows_after % geometry.block_size))
            .ok_or_else(|| "qwen4exp_sparse_indexed_selection_count_overflow".to_string())?;
        let block_key_cache_enabled = request.block_key_cache_f32_device_address != 0;
        let mut ring_mask = index_key_ring_mask(request.index_key_ring_rows,
            request.cached_complete_block_count, geometry.block_size,
            request.cache_rows_before, cache_rows_after, block_key_cache_enabled)?;
        if (!block_key_cache_enabled && request.cached_complete_block_count != 0)
            || request.cached_complete_block_count > complete_block_count
        {
            return Err(format!(
                "qwen4exp_sparse_indexed_block_key_cache_invalid:{}:{}:{complete_block_count}",
                block_key_cache_enabled, request.cached_complete_block_count
            ));
        }
        let block_key_build_count = if block_key_cache_enabled {
            complete_block_count - request.cached_complete_block_count
        } else {
            0
        };
        if cache_rows_after > request.cache_capacity_rows
            || request.cache_capacity_rows > u32::MAX as usize
            || request.cache_rows_before > u32::MAX as usize
            || !request.rope_theta.is_finite()
            || request.rope_theta <= 0.0
            || !request.epsilon.is_finite()
            || request.epsilon <= 0.0
        {
            return Err("qwen4exp_sparse_indexed_invalid_request".into());
        }
        let addresses = [
            request.packed_query_gate_f32_device_address,
            request.index_query_f32_device_address,
            request.index_key_f32_device_address,
            request.query_norm_f32_device_address,
            request.index_query_norm_f32_device_address,
            request.index_key_norm_f32_device_address,
            request.key_cache_f32_device_address,
            request.value_cache_f32_device_address,
            request.index_key_cache_f32_device_address,
            request.step_u32_device_address,
            request.query_rotated_f32_device_address,
            request.gate_f32_device_address,
            request.index_query_rotated_f32_device_address,
            request.block_scores_f32_device_address,
            request.selected_scores_f32_device_address,
            request.selected_blocks_u32_device_address,
            request.selected_ids_u32_device_address,
            request.selected_count_u32_device_address,
            request.output_f32_device_address,
        ];
        if addresses.iter().any(|address| *address == 0)
            || (execute_attention && request.logits_f32_device_address == 0)
            || request
                .position_device_address
                .is_some_and(|address| address == 0)
        {
            return Err("qwen4exp_sparse_indexed_null_device_address".into());
        }

        let started = Instant::now();
        let max_blocks = request.cache_capacity_rows.div_ceil(geometry.block_size);
        let max_blocks_u32 = u32::try_from(max_blocks)
            .map_err(|_| "qwen4exp_sparse_indexed_block_grid_overflow".to_string())?;
        // Selection reads only completed blocks. Keep the allocation stride,
        // but do not schedule no-op CTAs for unpopulated context capacity.
        let score_blocks_u32 = populated_score_grid_blocks(complete_block_count)?;
        let mut position_device =
            request.position_device_address.unwrap_or(0) as usize as *const u64;
        let mut position_host = request.cache_rows_before as u64;
        let mut block_size = geometry.block_size as u64;
        let mut token_budget = geometry
            .block_top_k
            .checked_mul(geometry.block_size)
            .ok_or_else(|| "qwen4exp_sparse_indexed_token_budget_overflow".to_string())?
            as u64;
        let mut step = request.step_u32_device_address as usize as *mut u32;
        let mut step_args = [
            (&mut position_device as *mut *const u64).cast(),
            (&mut position_host as *mut u64).cast(),
            (&mut block_size as *mut u64).cast(),
            (&mut token_budget as *mut u64).cast(),
            (&mut step as *mut *mut u32).cast(),
        ];
        self.launch(
            self.handles.write_step,
            1,
            1,
            0,
            &mut step_args,
            "write_step",
        )?;

        let mut index_key = request.index_key_f32_device_address as usize as *const f32;
        let mut index_key_cache = request.index_key_cache_f32_device_address as usize as *mut f32;
        let mut rows = 1u64;
        let mut index_dim = geometry.index_dim as u64;
        let mut append_args = [
            (&mut index_key as *mut *const f32).cast(),
            (&mut index_key_cache as *mut *mut f32).cast(),
            (&mut step as *mut *mut u32).cast(),
            (&mut rows as *mut u64).cast(),
            (&mut index_dim as *mut u64).cast(),
            (&mut ring_mask as *mut u64).cast(),
        ];
        self.launch(
            self.handles.append_index_key,
            geometry.index_dim.div_ceil(256) as u32,
            256,
            0,
            &mut append_args,
            "append_index_key",
        )?;

        let mut packed_query_gate =
            request.packed_query_gate_f32_device_address as usize as *const f32;
        let mut query_norm = request.query_norm_f32_device_address as usize as *const f32;
        let mut query_rotated = request.query_rotated_f32_device_address as usize as *mut f32;
        let mut gate = request.gate_f32_device_address as usize as *mut f32;
        let mut heads = geometry.heads as u64;
        let mut head_dim = geometry.head_dim as u64;
        let mut rope_dim = geometry.rope_dim as u64;
        let mut rope_theta = request.rope_theta;
        let mut epsilon = request.epsilon;
        let mut query_args = [
            (&mut packed_query_gate as *mut *const f32).cast(),
            (&mut query_norm as *mut *const f32).cast(),
            (&mut step as *mut *mut u32).cast(),
            (&mut query_rotated as *mut *mut f32).cast(),
            (&mut gate as *mut *mut f32).cast(),
            (&mut heads as *mut u64).cast(),
            (&mut head_dim as *mut u64).cast(),
            (&mut rope_dim as *mut u64).cast(),
            (&mut rope_theta as *mut f32).cast(),
            (&mut epsilon as *mut f32).cast(),
        ];
        self.launch(
            self.handles.prepare_query_gate,
            geometry.heads as u32,
            geometry.head_dim as u32,
            0,
            &mut query_args,
            "prepare_query_gate",
        )?;

        let mut index_query = request.index_query_f32_device_address as usize as *const f32;
        let mut index_query_norm =
            request.index_query_norm_f32_device_address as usize as *const f32;
        let mut index_query_rotated =
            request.index_query_rotated_f32_device_address as usize as *mut f32;
        let mut index_heads = geometry.index_heads as u64;
        let mut index_query_args = [
            (&mut index_query as *mut *const f32).cast(),
            (&mut index_query_norm as *mut *const f32).cast(),
            (&mut step as *mut *mut u32).cast(),
            (&mut index_query_rotated as *mut *mut f32).cast(),
            (&mut index_heads as *mut u64).cast(),
            (&mut index_dim as *mut u64).cast(),
            (&mut rope_dim as *mut u64).cast(),
            (&mut rope_theta as *mut f32).cast(),
            (&mut epsilon as *mut f32).cast(),
        ];
        self.launch(
            self.handles.prepare_index_query,
            geometry.index_heads as u32,
            geometry.index_dim as u32,
            0,
            &mut index_query_args,
            "prepare_index_query",
        )?;

        let mut index_key_norm = request.index_key_norm_f32_device_address as usize as *const f32;
        let mut block_scores = request.block_scores_f32_device_address as usize as *mut f32;
        if block_key_cache_enabled {
            let mut block_key_cache =
                request.block_key_cache_f32_device_address as usize as *mut f32;
            if block_key_build_count > 0 {
                let mut block_start = request.cached_complete_block_count as u64;
                let mut build_count = block_key_build_count as u64;
                let mut build_args = [
                    (&mut index_key_cache as *mut *mut f32).cast(),
                    (&mut index_key_norm as *mut *const f32).cast(),
                    (&mut block_key_cache as *mut *mut f32).cast(),
                    (&mut block_start as *mut u64).cast(),
                    (&mut build_count as *mut u64).cast(),
                    (&mut index_dim as *mut u64).cast(),
                    (&mut rope_dim as *mut u64).cast(),
                    (&mut block_size as *mut u64).cast(),
                    (&mut rope_theta as *mut f32).cast(),
                    (&mut epsilon as *mut f32).cast(),
                    (&mut ring_mask as *mut u64).cast(),
                ];
                self.launch(
                    self.handles.build_block_keys,
                    u32::try_from(block_key_build_count).map_err(|_| {
                        "qwen4exp_sparse_indexed_block_key_build_grid_overflow".to_string()
                    })?,
                    geometry.index_dim as u32,
                    0,
                    &mut build_args,
                    "build_block_keys",
                )?;
            }
            let mut cached_score_args = [
                (&mut index_query_rotated as *mut *mut f32).cast(),
                (&mut block_key_cache as *mut *mut f32).cast(),
                (&mut step as *mut *mut u32).cast(),
                (&mut block_scores as *mut *mut f32).cast(),
                (&mut index_heads as *mut u64).cast(),
                (&mut index_dim as *mut u64).cast(),
            ];
            if self.warp_decode_scores_enabled && geometry.index_dim == 128 {
                let mut rows = 1u64;
                let mut max_blocks = max_blocks_u32 as u64;
                let mut score_blocks = score_blocks_u32 as u64;
                let mut warp_args = [
                    cached_score_args[0], cached_score_args[1], cached_score_args[2],
                    cached_score_args[3], (&mut rows as *mut u64).cast(),
                    (&mut max_blocks as *mut u64).cast(),
                    (&mut score_blocks as *mut u64).cast(),
                    cached_score_args[4], cached_score_args[5],
                ];
                self.launch(
                    self.handles.cached_block_scores_rows_warp,
                    score_blocks_u32.div_ceil(4), 128, 0, &mut warp_args,
                    "cached_block_scores_decode_warp",
                )?;
            } else {
                self.launch(
                    self.handles.cached_block_scores,
                    score_blocks_u32,
                    geometry.index_dim as u32,
                    0,
                    &mut cached_score_args,
                    "cached_block_scores",
                )?;
            }
        } else {
            let mut score_args = [
                (&mut index_query_rotated as *mut *mut f32).cast(),
                (&mut index_key_cache as *mut *mut f32).cast(),
                (&mut index_key_norm as *mut *const f32).cast(),
                (&mut step as *mut *mut u32).cast(),
                (&mut block_scores as *mut *mut f32).cast(),
                (&mut index_heads as *mut u64).cast(),
                (&mut index_dim as *mut u64).cast(),
                (&mut rope_dim as *mut u64).cast(),
                (&mut block_size as *mut u64).cast(),
                (&mut rope_theta as *mut f32).cast(),
                (&mut epsilon as *mut f32).cast(),
            ];
            self.launch(
                self.handles.block_scores,
                score_blocks_u32,
                geometry.index_dim as u32,
                0,
                &mut score_args,
                "block_scores",
            )?;
        }

        let mut selected_scores = request.selected_scores_f32_device_address as usize as *mut f32;
        let mut selected_blocks = request.selected_blocks_u32_device_address as usize as *mut u32;
        let mut selected_ids = request.selected_ids_u32_device_address as usize as *mut u32;
        let mut selected_count = request.selected_count_u32_device_address as usize as *mut u32;
        let mut block_top_k = geometry.block_top_k as u64;
        let mut select_args = [
            (&mut block_scores as *mut *mut f32).cast(),
            (&mut step as *mut *mut u32).cast(),
            (&mut selected_scores as *mut *mut f32).cast(),
            (&mut selected_blocks as *mut *mut u32).cast(),
            (&mut selected_ids as *mut *mut u32).cast(),
            (&mut selected_count as *mut *mut u32).cast(),
            (&mut block_size as *mut u64).cast(),
            (&mut block_top_k as *mut u64).cast(),
        ];
        let wide_radix_decode_enabled = request.radix_select
            && self.decode_radix.wide(geometry, complete_block_count);
        let radix_decode_partitions = if let Some(scratch) = self.radix_partitions.as_ref().filter(|_| {
            wide_radix_decode_enabled && complete_block_count > SERIAL_RADIX_BLOCK_LIMIT
                && geometry.block_top_k <= MAX_PARTITIONED_TOP_K
        }) {
            let partitions = complete_block_count.div_ceil(2048).min(MAX_RADIX_PARTITIONS) as u32;
            self.launch_partitioned_radix(&select_args, scratch.address(), partitions,
                geometry.block_top_k.max(256) as u32, self.compact_radix_decode_merge_enabled,
                self.register_radix_decode_merge_enabled && geometry.block_top_k == 512)?;
            partitions
        } else {
            self.launch(
                if wide_radix_decode_enabled {
                    self.handles.select_blocks_wide_radix
                } else if request.radix_select {
                    self.handles.select_blocks_radix
                } else {
                    self.handles.select_blocks
                },
                1,
                if request.radix_select {
                    geometry.block_top_k.max(512) as u32
                } else {
                    geometry.block_top_k as u32
                },
                0,
                &mut select_args,
                if wide_radix_decode_enabled {
                    "select_blocks_wide_radix"
                } else if request.radix_select {
                    "select_blocks_radix"
                } else {
                    "select_blocks"
                },
            )?;
            0
        };

        if execute_attention {
            let mut key_cache = request.key_cache_f32_device_address as usize as *const f32;
            let mut logits = request.logits_f32_device_address as usize as *mut f32;
            let mut kv_heads = geometry.kv_heads as u64;
            let mut selection_capacity_u64 = selection_capacity as u64;
            let mut logits_args = [
                (&mut query_rotated as *mut *mut f32).cast(),
                (&mut key_cache as *mut *const f32).cast(),
                (&mut selected_ids as *mut *mut u32).cast(),
                (&mut selected_count as *mut *mut u32).cast(),
                (&mut logits as *mut *mut f32).cast(),
                (&mut heads as *mut u64).cast(),
                (&mut kv_heads as *mut u64).cast(),
                (&mut head_dim as *mut u64).cast(),
                (&mut selection_capacity_u64 as *mut u64).cast(),
            ];
            self.launch(
                self.handles.sparse_logits,
                geometry.heads as u32,
                256,
                0,
                &mut logits_args,
                "sparse_logits",
            )?;

            let mut value_cache = request.value_cache_f32_device_address as usize as *const f32;
            let mut output = request.output_f32_device_address as usize as *mut f32;
            let mut output_args = [
                (&mut logits as *mut *mut f32).cast(),
                (&mut value_cache as *mut *const f32).cast(),
                (&mut gate as *mut *mut f32).cast(),
                (&mut selected_ids as *mut *mut u32).cast(),
                (&mut selected_count as *mut *mut u32).cast(),
                (&mut output as *mut *mut f32).cast(),
                (&mut heads as *mut u64).cast(),
                (&mut kv_heads as *mut u64).cast(),
                (&mut head_dim as *mut u64).cast(),
                (&mut selection_capacity_u64 as *mut u64).cast(),
            ];
            self.launch(
                self.handles.sparse_output,
                geometry.heads as u32,
                geometry.head_dim as u32,
                0,
                &mut output_args,
                "sparse_output",
            )?;
        }

        Ok(Qwen4ExpSparseIndexedAttentionReceipt {
            schema_version: "lokai.qwen4exp_sparse_indexed_attention_receipt.v1".into(),
            control_owner: "lokai_backend_cuda::qwen4exp_sparse_indexed_attention_runtime".into(),
            operation: if execute_attention {
                "qsa_decode_pb1_f32"
            } else {
                "qsa_select_pb1_f32"
            }
            .into(),
            launch_count: (if execute_attention { 8 } else { 6 })
                + u32::from(block_key_build_count > 0) + u32::from(radix_decode_partitions > 0),
            submission_elapsed_us: elapsed_us(started),
            completion_deferred_to_caller: true,
            cache_rows_after: cache_rows_after as u64,
            complete_block_count: complete_block_count as u64,
            selected_complete_block_count: selected_complete_block_count as u64,
            selected_token_count: selected_token_count as u64,
            selection_capacity: selection_capacity as u64,
            block_key_cache_enabled,
            block_key_build_count: block_key_build_count as u64,
            cached_complete_block_count_after: complete_block_count as u64,
            compact_prompt_score_grid_enabled: false,
            warp_prompt_scores_enabled: false,
            tiled_prompt_scores_enabled: false,
            tf32x3_prompt_scores_enabled: false,
            register8_prompt_launches: 0,
            register16_prompt_launches: 0,
            register32_keys_prompt_launches: 0,
            bf16x3_prompt_scores_enabled: false,
            radix_select_enabled: request.radix_select,
            wide_radix_decode_enabled,
            radix_decode_partitions,
            wide_radix_prompt_enabled: false,
            kv_cache_precision: "f32".into(),
        })
    }

    fn launch_partitioned_radix(&self, select_args: &[*mut c_void; 8], scratch: u64,
        mut partitions: u32, threads: u32, compact_merge: bool, register_merge: bool) -> Result<(), String> {
        let mut scratch = scratch;
        let scratch_arg = (&mut scratch as *mut u64).cast();
        let mut first = [select_args[0], select_args[1], scratch_arg, select_args[7]];
        self.launch(self.handles.select_blocks_partition, partitions, threads, 0, &mut first,
            "select_blocks_partition")?;
        let mut merge = [std::ptr::null_mut(); 10];
        merge[..8].copy_from_slice(select_args);
        merge[8] = scratch_arg;
        merge[9] = (&mut partitions as *mut u32).cast();
        let (function, name) = if register_merge {
            (self.handles.select_blocks_merge_register, "select_blocks_merge_register")
        } else if compact_merge {
            (self.handles.select_blocks_merge_compact, "select_blocks_merge_compact")
        } else {
            (self.handles.select_blocks_merge, "select_blocks_merge")
        };
        self.launch(function, 1, threads, 0, &mut merge, name)
    }

    pub fn enqueue_prompt_pb1(
        &self,
        request: Qwen4ExpSparseIndexedAttentionRowsRequest,
    ) -> Result<Qwen4ExpSparseIndexedAttentionReceipt, String> {
        self.enqueue_decode_pb1(Self::prompt_pb1_request(request)?)
    }

    pub fn enqueue_prompt_select_pb1(
        &self,
        request: Qwen4ExpSparseIndexedAttentionRowsRequest,
    ) -> Result<Qwen4ExpSparseIndexedAttentionReceipt, String> {
        self.enqueue_select_pb1(Self::prompt_pb1_request(request)?)
    }

    fn prompt_pb1_request(
        request: Qwen4ExpSparseIndexedAttentionRowsRequest,
    ) -> Result<Qwen4ExpSparseIndexedAttentionRequest, String> {
        if request.rows != 1 || request.scratch_row_capacity != 1 {
            return Err(format!(
                "qwen4exp_sparse_indexed_prompt_pb1_requires_one_row:{}:{}",
                request.rows, request.scratch_row_capacity
            ));
        }
        Ok(Qwen4ExpSparseIndexedAttentionRequest {
            packed_query_gate_f32_device_address: request.packed_query_gate_f32_device_address,
            index_query_f32_device_address: request.index_query_f32_device_address,
            index_key_f32_device_address: request.index_key_f32_device_address,
            query_norm_f32_device_address: request.query_norm_f32_device_address,
            index_query_norm_f32_device_address: request.index_query_norm_f32_device_address,
            index_key_norm_f32_device_address: request.index_key_norm_f32_device_address,
            key_cache_f32_device_address: request.key_cache_f32_device_address,
            value_cache_f32_device_address: request.value_cache_f32_device_address,
            index_key_cache_f32_device_address: request.index_key_cache_f32_device_address,
            index_key_ring_rows: request.index_key_ring_rows,
            block_key_cache_f32_device_address: request.block_key_cache_f32_device_address,
            cached_complete_block_count: request.cached_complete_block_count,
            radix_select: false,
            position_device_address: None,
            step_u32_device_address: request.step_u32_device_address,
            query_rotated_f32_device_address: request.query_rotated_f32_device_address,
            gate_f32_device_address: request.gate_f32_device_address,
            index_query_rotated_f32_device_address: request.index_query_rotated_f32_device_address,
            block_scores_f32_device_address: request.block_scores_f32_device_address,
            selected_scores_f32_device_address: request.selected_scores_f32_device_address,
            selected_blocks_u32_device_address: request.selected_blocks_u32_device_address,
            selected_ids_u32_device_address: request.selected_ids_u32_device_address,
            selected_count_u32_device_address: request.selected_count_u32_device_address,
            logits_f32_device_address: request.logits_f32_device_address,
            output_f32_device_address: request.output_f32_device_address,
            cache_rows_before: request.cache_rows_before,
            cache_capacity_rows: request.cache_capacity_rows,
            geometry: request.geometry,
            rope_theta: request.rope_theta,
            epsilon: request.epsilon,
        })
    }

    pub fn enqueue_prompt_rows(
        &self,
        request: Qwen4ExpSparseIndexedAttentionRowsRequest,
    ) -> Result<Qwen4ExpSparseIndexedAttentionReceipt, String> {
        self.enqueue_prompt_rows_inner(request, true)
    }

    pub fn enqueue_prompt_select_rows(
        &self,
        request: Qwen4ExpSparseIndexedAttentionRowsRequest,
    ) -> Result<Qwen4ExpSparseIndexedAttentionReceipt, String> {
        self.enqueue_prompt_rows_inner(request, false)
    }

    fn enqueue_prompt_rows_inner(
        &self,
        request: Qwen4ExpSparseIndexedAttentionRowsRequest,
        execute_attention: bool,
    ) -> Result<Qwen4ExpSparseIndexedAttentionReceipt, String> {
        request.geometry.validate()?;
        let geometry = request.geometry;
        let selection_capacity = geometry.selection_capacity()?;
        let cache_rows_after = request
            .cache_rows_before
            .checked_add(request.rows)
            .ok_or_else(|| "qwen4exp_sparse_indexed_rows_position_overflow".to_string())?;
        let complete_block_count = cache_rows_after / geometry.block_size;
        let selected_complete_block_count = complete_block_count.min(geometry.block_top_k);
        let selected_token_count = selected_complete_block_count
            .checked_mul(geometry.block_size)
            .and_then(|count| count.checked_add(cache_rows_after % geometry.block_size))
            .ok_or_else(|| "qwen4exp_sparse_indexed_rows_selection_count_overflow".to_string())?;
        let block_key_cache_enabled = request.block_key_cache_f32_device_address != 0;
        let mut ring_mask = index_key_ring_mask(request.index_key_ring_rows,
            request.cached_complete_block_count, geometry.block_size,
            request.cache_rows_before, cache_rows_after, block_key_cache_enabled)?;
        let tensor_score_geometry = block_key_cache_enabled && geometry.index_heads == 4 && geometry.index_dim == 128;
        let bf16x3_scores = self.bf16x3_prompt_scores_enabled && tensor_score_geometry;
        let tf32x3_scores = !bf16x3_scores && self.tf32x3_prompt_scores_enabled && tensor_score_geometry;
        let tf32x3_tile = self.register_tf32x3_prompt_rows
            .unwrap_or(if self.wide_tf32x3_prompt_scores_enabled { 8 } else { 4 });
        let tf32x3_keys = if self.register_tf32x3_prompt_rows.is_some() { self.register_tf32x3_keys } else { 16 };
        let tf32x3_kernel = match (self.register_tf32x3_prompt_rows, tf32x3_keys) {
            (Some(8), 32) => self.handles.cached_scores_register8x32,
            (Some(16), 32) => self.handles.cached_scores_register16x32,
            (Some(8), _) => self.handles.cached_scores_register8,
            (Some(16), _) => self.handles.cached_scores_register16,
            _ if self.wide_tf32x3_prompt_scores_enabled => self.handles.cached_block_scores_rows_tf32x3_wide,
            _ => self.handles.cached_block_scores_rows_tf32x3,
        };
        let prepacked_scores = tf32x3_scores && self.prepacked_tf32x3_prompt_scores_enabled
            && complete_block_count > 0;
        let score_rows = self.score_scratch_rows(request.rows, geometry.index_heads,
            geometry.index_dim, block_key_cache_enabled);
        let sliced_scores = score_rows < request.rows;
        let warp_scores = !bf16x3_scores && !tf32x3_scores && block_key_cache_enabled
            && self.warp_prompt_scores_enabled && geometry.index_dim == 128;
        let tiled_scores = warp_scores && self.tiled_prompt_scores_enabled;
        if (!block_key_cache_enabled && request.cached_complete_block_count != 0)
            || request.cached_complete_block_count > complete_block_count
        {
            return Err(format!(
                "qwen4exp_sparse_indexed_rows_block_key_cache_invalid:{}:{}:{complete_block_count}",
                block_key_cache_enabled, request.cached_complete_block_count
            ));
        }
        let block_key_build_count = if block_key_cache_enabled {
            complete_block_count - request.cached_complete_block_count
        } else {
            0
        };
        if request.rows == 0
            || request.rows > request.scratch_row_capacity
            || score_rows > request.score_scratch_row_capacity
            || cache_rows_after > request.cache_capacity_rows
            || request.cache_capacity_rows > u32::MAX as usize
            || request.cache_rows_before > u32::MAX as usize
            || !request.rope_theta.is_finite()
            || request.rope_theta <= 0.0
            || !request.epsilon.is_finite()
            || request.epsilon <= 0.0
        {
            return Err("qwen4exp_sparse_indexed_invalid_rows_request".into());
        }
        let addresses = [
            request.packed_query_gate_f32_device_address,
            request.index_query_f32_device_address,
            request.index_key_f32_device_address,
            request.query_norm_f32_device_address,
            request.index_query_norm_f32_device_address,
            request.index_key_norm_f32_device_address,
            request.key_cache_f32_device_address,
            request.value_cache_f32_device_address,
            request.index_key_cache_f32_device_address,
            request.step_u32_device_address,
            request.query_rotated_f32_device_address,
            request.gate_f32_device_address,
            request.index_query_rotated_f32_device_address,
            request.block_scores_f32_device_address,
            request.selected_scores_f32_device_address,
            request.selected_blocks_u32_device_address,
            request.selected_ids_u32_device_address,
            request.selected_count_u32_device_address,
            request.output_f32_device_address,
        ];
        if addresses.iter().any(|address| *address == 0)
            || (execute_attention && request.logits_f32_device_address == 0)
        {
            return Err("qwen4exp_sparse_indexed_rows_null_device_address".into());
        }

        let started = Instant::now();
        let max_blocks = request.cache_capacity_rows.div_ceil(geometry.block_size);
        let score_blocks = if self.compact_prompt_score_grid_enabled {
            complete_block_count.max(1)
        } else {
            max_blocks
        };
        let row_blocks = request
            .rows
            .checked_mul(score_blocks)
            .ok_or_else(|| "qwen4exp_sparse_indexed_rows_block_grid_overflow".to_string())?;
        let row_heads = request
            .rows
            .checked_mul(geometry.heads)
            .ok_or_else(|| "qwen4exp_sparse_indexed_rows_head_grid_overflow".to_string())?;
        let row_index_heads = request
            .rows
            .checked_mul(geometry.index_heads)
            .ok_or_else(|| "qwen4exp_sparse_indexed_rows_index_grid_overflow".to_string())?;
        let row_blocks_u32 = u32::try_from(row_blocks)
            .map_err(|_| "qwen4exp_sparse_indexed_rows_block_grid_unrepresentable".to_string())?;
        let row_heads_u32 = u32::try_from(row_heads)
            .map_err(|_| "qwen4exp_sparse_indexed_rows_head_grid_unrepresentable".to_string())?;
        let row_index_heads_u32 = u32::try_from(row_index_heads)
            .map_err(|_| "qwen4exp_sparse_indexed_rows_index_grid_unrepresentable".to_string())?;
        let mut position_host = request.cache_rows_before as u64;
        let mut rows = request.rows as u64;
        let mut block_size = geometry.block_size as u64;
        let mut token_budget = geometry
            .block_top_k
            .checked_mul(geometry.block_size)
            .ok_or_else(|| "qwen4exp_sparse_indexed_rows_token_budget_overflow".to_string())?
            as u64;
        let mut step = request.step_u32_device_address as usize as *mut u32;
        let mut step_args = [
            (&mut position_host as *mut u64).cast(),
            (&mut rows as *mut u64).cast(),
            (&mut block_size as *mut u64).cast(),
            (&mut token_budget as *mut u64).cast(),
            (&mut step as *mut *mut u32).cast(),
        ];
        self.launch(
            self.handles.write_steps_rows,
            request.rows.div_ceil(256) as u32,
            256,
            0,
            &mut step_args,
            "write_steps_rows",
        )?;

        let mut index_key = request.index_key_f32_device_address as usize as *const f32;
        let mut index_key_cache = request.index_key_cache_f32_device_address as usize as *mut f32;
        let mut index_dim = geometry.index_dim as u64;
        let mut append_args = [
            (&mut index_key as *mut *const f32).cast(),
            (&mut index_key_cache as *mut *mut f32).cast(),
            (&mut position_host as *mut u64).cast(),
            (&mut rows as *mut u64).cast(),
            (&mut index_dim as *mut u64).cast(),
            (&mut ring_mask as *mut u64).cast(),
        ];
        let append_values = request
            .rows
            .checked_mul(geometry.index_dim)
            .ok_or_else(|| "qwen4exp_sparse_indexed_rows_append_overflow".to_string())?;
        self.launch(
            self.handles.append_index_key_rows,
            append_values.div_ceil(256).min(65_535) as u32,
            256,
            0,
            &mut append_args,
            "append_index_key_rows",
        )?;

        let mut packed_query_gate =
            request.packed_query_gate_f32_device_address as usize as *const f32;
        let mut query_norm = request.query_norm_f32_device_address as usize as *const f32;
        let mut query_rotated = request.query_rotated_f32_device_address as usize as *mut f32;
        let mut gate = request.gate_f32_device_address as usize as *mut f32;
        let mut heads = geometry.heads as u64;
        let mut head_dim = geometry.head_dim as u64;
        let mut rope_dim = geometry.rope_dim as u64;
        let mut rope_theta = request.rope_theta;
        let mut epsilon = request.epsilon;
        let mut query_args = [
            (&mut packed_query_gate as *mut *const f32).cast(),
            (&mut query_norm as *mut *const f32).cast(),
            (&mut step as *mut *mut u32).cast(),
            (&mut query_rotated as *mut *mut f32).cast(),
            (&mut gate as *mut *mut f32).cast(),
            (&mut rows as *mut u64).cast(),
            (&mut heads as *mut u64).cast(),
            (&mut head_dim as *mut u64).cast(),
            (&mut rope_dim as *mut u64).cast(),
            (&mut rope_theta as *mut f32).cast(),
            (&mut epsilon as *mut f32).cast(),
        ];
        self.launch(
            self.handles.prepare_query_gate_rows,
            row_heads_u32,
            geometry.head_dim as u32,
            0,
            &mut query_args,
            "prepare_query_gate_rows",
        )?;

        let mut index_query = request.index_query_f32_device_address as usize as *const f32;
        let mut index_query_norm =
            request.index_query_norm_f32_device_address as usize as *const f32;
        let mut index_query_rotated =
            request.index_query_rotated_f32_device_address as usize as *mut f32;
        let mut index_heads = geometry.index_heads as u64;
        let mut index_query_args = [
            (&mut index_query as *mut *const f32).cast(),
            (&mut index_query_norm as *mut *const f32).cast(),
            (&mut step as *mut *mut u32).cast(),
            (&mut index_query_rotated as *mut *mut f32).cast(),
            (&mut rows as *mut u64).cast(),
            (&mut index_heads as *mut u64).cast(),
            (&mut index_dim as *mut u64).cast(),
            (&mut rope_dim as *mut u64).cast(),
            (&mut rope_theta as *mut f32).cast(),
            (&mut epsilon as *mut f32).cast(),
        ];
        self.launch(
            self.handles.prepare_index_query_rows,
            row_index_heads_u32,
            geometry.index_dim as u32,
            0,
            &mut index_query_args,
            "prepare_index_query_rows",
        )?;

        let mut index_key_norm = request.index_key_norm_f32_device_address as usize as *const f32;
        let mut block_scores = request.block_scores_f32_device_address as usize as *mut f32;
        let mut max_blocks_u64 = max_blocks as u64;
        let mut score_blocks_u64 = score_blocks as u64;
        if block_key_cache_enabled {
            let mut block_key_cache =
                request.block_key_cache_f32_device_address as usize as *mut f32;
            if block_key_build_count > 0 {
                let mut block_start = request.cached_complete_block_count as u64;
                let mut build_count = block_key_build_count as u64;
                let mut build_args = [
                    (&mut index_key_cache as *mut *mut f32).cast(),
                    (&mut index_key_norm as *mut *const f32).cast(),
                    (&mut block_key_cache as *mut *mut f32).cast(),
                    (&mut block_start as *mut u64).cast(),
                    (&mut build_count as *mut u64).cast(),
                    (&mut index_dim as *mut u64).cast(),
                    (&mut rope_dim as *mut u64).cast(),
                    (&mut block_size as *mut u64).cast(),
                    (&mut rope_theta as *mut f32).cast(),
                    (&mut epsilon as *mut f32).cast(),
                    (&mut ring_mask as *mut u64).cast(),
                ];
                self.launch(
                    self.handles.build_block_keys,
                    u32::try_from(block_key_build_count).map_err(|_| {
                        "qwen4exp_sparse_indexed_rows_block_key_build_grid_overflow".to_string()
                    })?,
                    geometry.index_dim as u32,
                    0,
                    &mut build_args,
                    "build_block_keys_rows",
                )?;
            }
            let mut score_args = [
                (&mut index_query_rotated as *mut *mut f32).cast(),
                (&mut block_key_cache as *mut *mut f32).cast(),
                (&mut step as *mut *mut u32).cast(),
                (&mut block_scores as *mut *mut f32).cast(),
                (&mut rows as *mut u64).cast(),
                (&mut max_blocks_u64 as *mut u64).cast(),
                (&mut score_blocks_u64 as *mut u64).cast(),
                (&mut index_heads as *mut u64).cast(),
                (&mut index_dim as *mut u64).cast(),
            ];
            if !sliced_scores && prepacked_scores {
                self.enqueue_prepacked_tf32x3(index_query_rotated as u64, block_key_cache as u64,
                    step as u64, block_scores as u64, request.rows, max_blocks, score_blocks,
                    complete_block_count)?;
            } else if !sliced_scores {
                self.launch(
                    if bf16x3_scores { self.handles.cached_block_scores_rows_bf16x3 }
                    else if tf32x3_scores { tf32x3_kernel }
                    else if tiled_scores { self.handles.cached_block_scores_rows_tiled }
                    else if warp_scores { self.handles.cached_block_scores_rows_warp }
                    else { self.handles.cached_block_scores_rows },
                    if tf32x3_scores { prompt_grid_for_keys(request.rows, score_blocks, tf32x3_tile, tf32x3_keys)? }
                    else if bf16x3_scores { tf32x3_prompt_score_grid(request.rows, score_blocks)? }
                    else if tiled_scores { tiled_prompt_score_grid(request.rows, score_blocks)? }
                    else if warp_scores { row_blocks_u32.div_ceil(4) } else { row_blocks_u32 },
                    geometry.index_dim as u32,
                    0,
                    &mut score_args,
                    "cached_block_scores_rows",
                )?;
            }
        } else {
            let mut score_args = [
                (&mut index_query_rotated as *mut *mut f32).cast(),
                (&mut index_key_cache as *mut *mut f32).cast(),
                (&mut index_key_norm as *mut *const f32).cast(),
                (&mut step as *mut *mut u32).cast(),
                (&mut block_scores as *mut *mut f32).cast(),
                (&mut rows as *mut u64).cast(),
                (&mut max_blocks_u64 as *mut u64).cast(),
                (&mut score_blocks_u64 as *mut u64).cast(),
                (&mut index_heads as *mut u64).cast(),
                (&mut index_dim as *mut u64).cast(),
                (&mut rope_dim as *mut u64).cast(),
                (&mut block_size as *mut u64).cast(),
                (&mut rope_theta as *mut f32).cast(),
                (&mut epsilon as *mut f32).cast(),
            ];
            self.launch(
                self.handles.block_scores_rows,
                row_blocks_u32,
                geometry.index_dim as u32,
                0,
                &mut score_args,
                "block_scores_rows",
            )?;
        }

        let selected_scores = request.selected_scores_f32_device_address as usize as *mut f32;
        let selected_blocks = request.selected_blocks_u32_device_address as usize as *mut u32;
        let mut selected_ids = request.selected_ids_u32_device_address as usize as *mut u32;
        let mut selected_count = request.selected_count_u32_device_address as usize as *mut u32;
        let mut selection_capacity_u64 = selection_capacity as u64;
        let block_top_k = geometry.block_top_k as u64;
        let wide_radix_prompt_enabled = self.wide_radix_prompt_enabled;
        let (selector, selector_threads, selector_stage) = if self.compact_radix_prompt_enabled {
            (
                self.handles.select_blocks_rows_compact_radix,
                geometry.block_top_k.max(128),
                "select_blocks_rows_compact_radix",
            )
        } else if wide_radix_prompt_enabled {
            (
                self.handles.select_blocks_rows_wide_radix,
                geometry.block_top_k.max(32),
                "select_blocks_rows_wide_radix",
            )
        } else {
            (
                self.handles.select_blocks_rows,
                geometry.block_top_k,
                "select_blocks_rows",
            )
        };
        let mut score_launches = if sliced_scores { 0 } else { 1 + u32::from(prepacked_scores) };
        let mut select_launches = 0u32;
        let mut register_launches = u32::from(!sliced_scores && tf32x3_scores && !prepacked_scores);
        // The execution stream consumes each slice before reusing score scratch.
        for start in (0..request.rows).step_by(score_rows) {
            let count = score_rows.min(request.rows - start);
            let step_address = step.wrapping_add(start * 4) as u64;
            if sliced_scores {
                let last_rows = request.cache_rows_before + start + count;
                let live_blocks = last_rows / geometry.block_size;
                let launch_blocks = if self.compact_prompt_score_grid_enabled { live_blocks.max(1) } else { score_blocks };
                let query = index_query_rotated.wrapping_add(start * 4 * 128) as u64;
                let keys = request.block_key_cache_f32_device_address;
                if prepacked_scores && live_blocks > 0 {
                    self.enqueue_prepacked_tf32x3(query, keys, step_address, block_scores as u64,
                        count, max_blocks, launch_blocks, live_blocks)?;
                    score_launches += 2;
                } else {
                    let mut values = [query, keys, step_address, block_scores as u64, count as u64,
                        max_blocks as u64, launch_blocks as u64, 4, 128];
                    let mut args = values.each_mut().map(|value| (value as *mut u64).cast());
                    let scorer = if bf16x3_scores { self.handles.cached_block_scores_rows_bf16x3 }
                        else { tf32x3_kernel };
                    self.launch(scorer,
                        if tf32x3_scores { prompt_grid_for_keys(count, launch_blocks, tf32x3_tile, tf32x3_keys)? }
                        else { tf32x3_prompt_score_grid(count, launch_blocks)? },
                        128, 0, &mut args,
                        "cached_block_scores_slice")?;
                    register_launches += u32::from(tf32x3_scores);
                    score_launches += 1;
                }
            }
            let mut values = [
                block_scores as u64, step_address,
                selected_scores.wrapping_add(start * geometry.block_top_k) as u64,
                selected_blocks.wrapping_add(start * geometry.block_top_k) as u64,
                selected_ids.wrapping_add(start * selection_capacity) as u64,
                selected_count.wrapping_add(start) as u64, count as u64,
                max_blocks as u64, selection_capacity as u64, block_size, block_top_k,
            ];
            let mut args = values.each_mut().map(|value| (value as *mut u64).cast());
            self.launch(selector, count as u32, selector_threads as u32, 0, &mut args, selector_stage)?;
            select_launches += 1;
        }

        if execute_attention {
            let mut key_cache = request.key_cache_f32_device_address as usize as *const f32;
            let mut logits = request.logits_f32_device_address as usize as *mut f32;
            let mut kv_heads = geometry.kv_heads as u64;
            let mut logits_args = [
                (&mut query_rotated as *mut *mut f32).cast(),
                (&mut key_cache as *mut *const f32).cast(),
                (&mut selected_ids as *mut *mut u32).cast(),
                (&mut selected_count as *mut *mut u32).cast(),
                (&mut logits as *mut *mut f32).cast(),
                (&mut rows as *mut u64).cast(),
                (&mut heads as *mut u64).cast(),
                (&mut kv_heads as *mut u64).cast(),
                (&mut head_dim as *mut u64).cast(),
                (&mut selection_capacity_u64 as *mut u64).cast(),
            ];
            self.launch(
                self.handles.sparse_logits_rows,
                row_heads_u32,
                256,
                0,
                &mut logits_args,
                "sparse_logits_rows",
            )?;

            let mut value_cache = request.value_cache_f32_device_address as usize as *const f32;
            let mut output = request.output_f32_device_address as usize as *mut f32;
            let mut output_args = [
                (&mut logits as *mut *mut f32).cast(),
                (&mut value_cache as *mut *const f32).cast(),
                (&mut gate as *mut *mut f32).cast(),
                (&mut selected_ids as *mut *mut u32).cast(),
                (&mut selected_count as *mut *mut u32).cast(),
                (&mut output as *mut *mut f32).cast(),
                (&mut rows as *mut u64).cast(),
                (&mut heads as *mut u64).cast(),
                (&mut kv_heads as *mut u64).cast(),
                (&mut head_dim as *mut u64).cast(),
                (&mut selection_capacity_u64 as *mut u64).cast(),
            ];
            self.launch(
                self.handles.sparse_output_rows,
                row_heads_u32,
                geometry.head_dim as u32,
                0,
                &mut output_args,
                "sparse_output_rows",
            )?;
        }

        Ok(Qwen4ExpSparseIndexedAttentionReceipt {
            schema_version: "lokai.qwen4exp_sparse_indexed_attention_receipt.v1".into(),
            control_owner: "lokai_backend_cuda::qwen4exp_sparse_indexed_attention_runtime".into(),
            operation: if execute_attention {
                "qsa_prompt_rows_f32"
            } else {
                "qsa_prompt_select_rows"
            }
            .into(),
            launch_count: (if execute_attention { 6 } else { 4 })
                + u32::from(block_key_build_count > 0) + score_launches + select_launches,
            submission_elapsed_us: elapsed_us(started),
            completion_deferred_to_caller: true,
            cache_rows_after: cache_rows_after as u64,
            complete_block_count: complete_block_count as u64,
            selected_complete_block_count: selected_complete_block_count as u64,
            selected_token_count: selected_token_count as u64,
            selection_capacity: selection_capacity as u64,
            block_key_cache_enabled,
            block_key_build_count: block_key_build_count as u64,
            cached_complete_block_count_after: complete_block_count as u64,
            compact_prompt_score_grid_enabled: self.compact_prompt_score_grid_enabled,
            warp_prompt_scores_enabled: warp_scores,
            tiled_prompt_scores_enabled: tiled_scores,
            tf32x3_prompt_scores_enabled: tf32x3_scores,
            register8_prompt_launches: if self.register_tf32x3_prompt_rows == Some(8) { register_launches } else { 0 },
            register16_prompt_launches: if self.register_tf32x3_prompt_rows == Some(16) { register_launches } else { 0 },
            register32_keys_prompt_launches: if tf32x3_keys == 32 { register_launches } else { 0 },
            bf16x3_prompt_scores_enabled: bf16x3_scores,
            radix_select_enabled: false,
            wide_radix_decode_enabled: false,
            radix_decode_partitions: 0,
            wide_radix_prompt_enabled,
            kv_cache_precision: "f32".into(),
        })
    }

    fn launch<const N: usize>(
        &self,
        function: CudaFunction,
        grid_x: u32,
        block_x: u32,
        shared_bytes: usize,
        args: &mut [*mut c_void; N],
        operation: &str,
    ) -> Result<(), String> {
        let shared_bytes = u32::try_from(shared_bytes)
            .map_err(|_| format!("qwen4exp_sparse_indexed_shared_bytes_overflow:{operation}"))?;
        let status = unsafe {
            (self.driver.launch_kernel)(
                function,
                grid_x,
                1,
                1,
                block_x,
                1,
                1,
                shared_bytes,
                self.stream_address as usize as CudaStream,
                args.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        if status != 0 {
            return Err(format!(
                "qwen4exp_sparse_indexed_cuda_launch_failed:{}:{}:{}",
                self.label, operation, status
            ));
        }
        Ok(())
    }
}

fn elapsed_us(started: Instant) -> u64 {
    started.elapsed().as_micros().min(u64::MAX as u128) as u64
}

#[cfg(test)]
mod tests {
    use super::{populated_score_grid_blocks, Qwen4ExpSparseIndexedAttentionGeometry};

    #[test]
    fn automatic_partitioning_only_changes_long_flash_next_radix_decode_on_sm86() {
        use super::{DecodeRadix as Policy, FLASH_NEXT_GEOMETRY as flash};
        let auto = Policy::select(86, true, None, None);
        assert_eq!(auto, Policy::AutoSm86);
        assert!(!auto.wide(flash, 8192));
        assert!(auto.wide(flash, 8193));
        assert!(auto.wide(flash, 65536));
        assert!(!auto.wide(Qwen4ExpSparseIndexedAttentionGeometry { block_top_k: 256, ..flash }, 65536));
        assert_eq!(Policy::select(86, false, None, None), Policy::Standard);
        assert_eq!(Policy::select(89, true, None, None), Policy::Standard);
        assert_eq!(Policy::select(86, true, Some("off"), None), Policy::Standard);
        assert_eq!(Policy::select(86, true, None, Some("1")), Policy::Standard);
        assert_eq!(Policy::select(86, true, None, Some("0")), Policy::Standard);
        assert_eq!(Policy::select(86, true, Some("1"), None), Policy::Wide);
        assert_eq!(Policy::select(80, true, Some("on"), Some("1")), Policy::Partitioned);
        assert_eq!(Policy::select(61, true, Some("on"), Some("1")), Policy::Standard);
    }

    #[test]
    fn query_block_tiles_cover_uneven_edges_without_expanding_the_grid() {
        assert_eq!(super::tiled_prompt_score_grid(17, 259), Ok(165));
        assert_eq!(super::tiled_prompt_score_grid(512, 65536), Ok(1048576));
        assert!(super::tiled_prompt_score_grid(0, 8).is_err());
        assert!(super::tiled_prompt_score_grid(4, 0).is_err());
        assert!(super::tiled_prompt_score_grid(usize::MAX, usize::MAX).is_err());
        assert_eq!(super::tf32x3_prompt_score_grid(17, 259), Ok(25));
        assert_eq!(super::tf32x3_prompt_score_grid(512, 65536), Ok(131072));
        assert_eq!(super::tensor_prompt_score_grid(17, 259, 8), Ok(15));
        assert_eq!(super::tensor_prompt_score_grid(512, 65536, 8), Ok(65536));
        assert_eq!(super::prompt_grid_for_keys(17, 259, 8, 32), Ok(9));
        assert_eq!(super::prompt_grid_for_keys(512, 65536, 16, 32), Ok(16384));
        assert!(super::prompt_grid_for_keys(1, 1, 0, 32).is_err());
        assert!(super::prompt_grid_for_keys(1, 1, 16, 0).is_err());
        assert!(super::prompt_grid_for_keys(usize::MAX, usize::MAX, 16, 32).is_err());
        assert!(super::tf32x3_prompt_score_grid(0, 8).is_err());
        assert!(super::tf32x3_prompt_score_grid(4, 0).is_err());
        assert!(super::tf32x3_prompt_score_grid(usize::MAX, usize::MAX).is_err());
    }

    #[test]
    #[ignore = "requires isolated CUDA SM86 hardware"]
    fn compact_prompt_radix_preserves_selections_across_rows() {
        use crate::qwen35_block_tail_runtime::{
            allocate, copy_device_to_host, copy_host_to_device, synchronize_stream,
        };
        crate::cuda_session_stream::ensure_cuda_runtime_context(0).unwrap();
        let upload = |data: &[u32]| {
            let bytes = std::mem::size_of_val(data);
            let memory = allocate(bytes, "prompt_radix_probe").unwrap();
            copy_host_to_device(memory.pointer, data.as_ptr().cast(), bytes, "prompt_radix_probe").unwrap();
            memory
        };
        let session = super::Qwen4ExpSparseIndexedAttentionSession::create(
            "compute_86", 0, "prompt_radix_probe").unwrap();
        for (rows, blocks, top_k) in [(9usize, 259usize, 8usize), (128, 16384, 512), (512, 65536, 512)] {
            let steps: Vec<u32> = (0..rows).flat_map(|row| {
                let n = if rows == 9 {
                    [0, 1, 7, 8, 9, 63, 64, 256, blocks][row]
                } else {
                    blocks - (rows - 1 - row) / 4
                };
                [0, (n * 4 + row % 4) as u32, n as u32, 0]
            }).collect();
            let score_words: Vec<u32> = (0..rows * blocks).map(|i| {
                let row = i / blocks;
                let block = i % blocks;
                let score = if row % 7 == 0 || block % 13 == 0 { -0.0f32 }
                    else { ((block * 173 + row * 41) % 1003) as f32 / 171.0 - 3.0 };
                score.to_bits()
            }).collect();
            let score = upload(&score_words);
            let step = upload(&steps);
            let capacity = top_k * 4 + 3;
            let mut reference = None;
            for compact in [false, true] {
                let selected_scores = upload(&vec![0; rows * top_k]);
                let selected_blocks = upload(&vec![u32::MAX; rows * top_k]);
                let selected_ids = upload(&vec![u32::MAX; rows * capacity]);
                let count = upload(&vec![0; rows]);
                let mut values = [score.pointer as u64, step.pointer as u64,
                    selected_scores.pointer as u64, selected_blocks.pointer as u64,
                    selected_ids.pointer as u64, count.pointer as u64, rows as u64,
                    blocks as u64, capacity as u64, 4, top_k as u64];
                let mut args = values.each_mut().map(|v| (v as *mut u64).cast());
                let function = if compact { session.handles.select_blocks_rows_compact_radix }
                    else { session.handles.select_blocks_rows_wide_radix };
                let mut timings = Vec::new();
                for _ in 0..5 {
                    let started = std::time::Instant::now();
                    session.launch(function, rows as u32,
                        top_k.max(if compact { 128 } else { 32 }) as u32,
                        0, &mut args, "prompt_radix_probe").unwrap();
                    synchronize_stream(0, "prompt_radix_probe").unwrap();
                    timings.push(started.elapsed().as_micros());
                }
                let bytes = [&selected_scores, &selected_blocks, &selected_ids, &count]
                    .into_iter().map(|allocation| {
                        let mut data = vec![0; allocation.bytes];
                        copy_device_to_host(data.as_mut_ptr().cast(), allocation.pointer,
                            data.len(), "prompt_radix_probe").unwrap();
                        data
                    }).collect::<Vec<_>>();
                if let Some(expected) = reference.as_ref() {
                    assert!(bytes == *expected, "rows={rows} blocks={blocks} top_k={top_k}");
                } else {
                    reference = Some(bytes);
                }
                timings.sort_unstable();
                eprintln!("qsa_prompt_radix:rows={rows}:blocks={blocks}:top_k={top_k}:compact={compact}:median_us={}", timings[2]);
            }
        }
    }

    #[test]
    #[ignore = "requires isolated CUDA SM86 hardware"]
    fn tf32x3_prompt_index_scores_track_f32_and_preserve_causal_bounds() {
        use crate::qwen35_block_tail_runtime::{allocate, copy_host_to_device, copy_device_to_host, synchronize_stream};
        for (rows, blocks) in [(17usize, 259usize), (128, 16384), (512, 65536)] {
            let upload = |data: &[u8]| {
                let a = allocate(data.len(), "tf32x3_index_probe").unwrap();
                copy_host_to_device(a.pointer, data.as_ptr().cast(), data.len(), "tf32x3_index_probe").unwrap();
                a
            };
            let floats = |v: Vec<f32>| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
            let query = upload(&floats((0..rows * 4 * 128).map(|i| ((i * 17 % 997) as f32 - 498.0) / 193.0).collect()));
            let keys = upload(&floats((0..blocks * 128).map(|i| ((i * 23 % 991) as f32 - 495.0) / 191.0).collect()));
            let mut steps = vec![0u32; rows * 4];
            for row in 0..rows { steps[row * 4 + 2] = if rows == 17 {
                if row == rows - 1 { blocks as u32 } else { (row * 17).min(blocks) as u32 }
            } else { (blocks - (rows - row - 1) / 4) as u32 }; }
            let step = upload(&steps.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>());
            let session = super::Qwen4ExpSparseIndexedAttentionSession::create("compute_86", 0, "tf32x3_index_probe").unwrap();
            let mut reference = Vec::<f32>::new();
            let mut tf32_reference = None;
            for arithmetic in ["f32", "tf32x3", "tf32x3_wide", "reg8", "reg16", "reg8x32", "reg16x32", "bf16x3"] {
                let output = upload(&floats(vec![-77.125; rows * blocks]));
                let mut values = [query.pointer as u64, keys.pointer as u64, step.pointer as u64,
                    output.pointer as u64, rows as u64, blocks as u64, blocks as u64, 4, 128];
                let mut args = values.each_mut().map(|v| (v as *mut u64).cast());
                let function = match arithmetic {
                    "bf16x3" => session.handles.cached_block_scores_rows_bf16x3,
                    "tf32x3" => session.handles.cached_block_scores_rows_tf32x3,
                    "tf32x3_wide" => session.handles.cached_block_scores_rows_tf32x3_wide,
                    "reg8" => session.handles.cached_scores_register8,
                    "reg16" => session.handles.cached_scores_register16,
                    "reg8x32" => session.handles.cached_scores_register8x32,
                    "reg16x32" => session.handles.cached_scores_register16x32,
                    _ => session.handles.cached_block_scores_rows_tiled,
                };
                let grid = if arithmetic == "reg16x32" { super::prompt_grid_for_keys(rows, blocks, 16, 32).unwrap() }
                    else if arithmetic == "reg8x32" { super::prompt_grid_for_keys(rows, blocks, 8, 32).unwrap() }
                    else if arithmetic == "reg16" { super::tensor_prompt_score_grid(rows, blocks, 16).unwrap() }
                    else if matches!(arithmetic, "tf32x3_wide" | "reg8") { super::tensor_prompt_score_grid(rows, blocks, 8).unwrap() }
                    else if arithmetic != "f32" { super::tf32x3_prompt_score_grid(rows, blocks).unwrap() }
                    else { super::tiled_prompt_score_grid(rows, blocks).unwrap() };
                session.launch(function, grid, 128, 0, &mut args, "tf32x3_index_probe").unwrap();
                synchronize_stream(0, "tf32x3_index_probe").unwrap();
                let mut result = vec![0u8; output.bytes];
                copy_device_to_host(result.as_mut_ptr().cast(), output.pointer, output.bytes, "tf32x3_index_probe").unwrap();
                if arithmetic == "tf32x3" {
                    tf32_reference = Some(result.clone());
                } else if matches!(arithmetic, "tf32x3_wide" | "reg8" | "reg16" | "reg8x32" | "reg16x32") {
                    assert!(tf32_reference.as_ref() == Some(&result),
                        "widening TF32x3 altered scores at {rows} rows, {blocks} blocks");
                }
                let result: Vec<f32> = result.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
                if arithmetic != "f32" {
                    let mut max_abs = 0.0f32;
                    let mut changed = 0usize;
                    let tolerance = if arithmetic == "bf16x3" { 1.0e-4 } else { 2.0e-5 };
                    for (i, (&actual, &expected)) in result.iter().zip(&reference).enumerate() {
                        if i % blocks >= steps[(i / blocks) * 4 + 2] as usize {
                            assert_eq!(actual, -77.125, "causal tail was written at {i}");
                        } else {
                            let error = (actual - expected).abs();
                            assert!(actual.is_finite() && error <= tolerance * (1.0 + expected.abs()),
                                "arithmetic={arithmetic} row/block={i} actual={actual} expected={expected}");
                            max_abs = max_abs.max(error);
                            changed += usize::from(actual.to_bits() != expected.to_bits());
                        }
                    }
                    eprintln!("tensor_index_error:arithmetic={arithmetic}:rows={rows}:blocks={blocks}:max_abs={max_abs}:changed={changed}");
                } else { reference.clone_from(&result); }
                let mut timings = Vec::new();
                for _ in 0..5 {
                    let started = std::time::Instant::now();
                    session.launch(function, grid, 128, 0, &mut args, "tf32x3_index_timing").unwrap();
                    synchronize_stream(0, "tf32x3_index_timing").unwrap();
                    timings.push(started.elapsed().as_micros());
                }
                timings.sort();
                eprintln!("tensor_index_timing:arithmetic={arithmetic}:rows={rows}:blocks={blocks}:median_us={}", timings[2]);
                if arithmetic == "tf32x3" {
                    let packed = upload(&floats(vec![-77.125; rows * blocks]));
                    let run_packed = || session.enqueue_prepacked_tf32x3(query.pointer as u64,
                        keys.pointer as u64, step.pointer as u64, packed.pointer as u64,
                        rows, blocks, blocks, blocks).unwrap();
                    let mut packed_timings = Vec::new();
                    for _ in 0..5 {
                        let started = std::time::Instant::now();
                        run_packed();
                        synchronize_stream(0, "tf32x3_prepacked_index_probe").unwrap();
                        packed_timings.push(started.elapsed().as_micros());
                    }
                    let mut exact = vec![0u8; packed.bytes];
                    copy_device_to_host(exact.as_mut_ptr().cast(), packed.pointer, packed.bytes,
                        "tf32x3_prepacked_index_probe").unwrap();
                    assert_eq!(exact, floats(result));
                    packed_timings.sort();
                    eprintln!("tensor_index_timing:arithmetic=prepacked_tf32x3:rows={rows}:blocks={blocks}:median_us={}",
                        packed_timings[2]);
                }
            }
        }
    }

    #[test]
    #[ignore = "requires isolated CUDA SM86 hardware"]
    fn query_block_tiled_scores_match_original_warp_kernel() {
        use crate::qwen35_block_tail_runtime::{allocate, copy_host_to_device, copy_device_to_host, synchronize_stream};
        for (rows, blocks, heads) in [(17usize, 259usize, 8usize), (128, 16384, 4), (512, 65536, 4)] {
        let upload = |data: &[u8]| {
            let allocation = allocate(data.len(), "tiled_index_probe").unwrap();
            unsafe { copy_host_to_device(allocation.pointer, data.as_ptr().cast(), data.len(), "tiled_index_probe").unwrap(); }
            allocation
        };
        let floats = |values: Vec<f32>| values.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
        let query = upload(&floats((0..rows * heads * 128).map(|i| ((i * 17 % 997) as f32 - 498.0) / 193.0).collect()));
        let keys = upload(&floats((0..blocks * 128).map(|i| ((i * 23 % 991) as f32 - 495.0) / 191.0).collect()));
        let mut step_values = vec![0u32; rows * 4];
        for row in 0..rows { step_values[row * 4 + 2] = if rows == 17 {
            if row == rows - 1 { blocks as u32 } else { (row * 17) as u32 }
        } else { (blocks - (rows - row - 1) / 4) as u32 }; }
        let steps = upload(&step_values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
        let session = super::Qwen4ExpSparseIndexedAttentionSession::create("compute_86", 0, "tiled_index_probe").unwrap();
        let mut reference = Vec::new();
        for tiled in [false, true] {
            let output = upload(&floats(vec![-77.125; rows * blocks]));
            let mut values = [query.pointer as u64, keys.pointer as u64, steps.pointer as u64,
                output.pointer as u64, rows as u64, blocks as u64, blocks as u64, heads as u64, 128];
            let mut args = values.each_mut().map(|v| (v as *mut u64).cast());
            session.launch(if tiled { session.handles.cached_block_scores_rows_tiled } else { session.handles.cached_block_scores_rows_warp },
                if tiled { super::tiled_prompt_score_grid(rows, blocks).unwrap() } else { (rows * blocks).div_ceil(4) as u32 },
                128, 0, &mut args, "tiled_index_probe").unwrap();
            synchronize_stream(0, "tiled_index_probe").unwrap();
            let mut result = vec![0u8; output.bytes];
            unsafe { copy_device_to_host(result.as_mut_ptr().cast(), output.pointer, output.bytes, "tiled_index_probe").unwrap(); }
            if tiled { assert_eq!(result, reference); } else { reference = result; }
            let mut timings = Vec::new();
            for _ in 0..5 {
                let started = std::time::Instant::now();
                session.launch(if tiled { session.handles.cached_block_scores_rows_tiled } else { session.handles.cached_block_scores_rows_warp },
                    if tiled { super::tiled_prompt_score_grid(rows, blocks).unwrap() } else { (rows * blocks).div_ceil(4) as u32 },
                    128, 0, &mut args, "tiled_index_timing").unwrap();
                synchronize_stream(0, "tiled_index_timing").unwrap();
                timings.push(started.elapsed().as_micros());
            }
            timings.sort();
            eprintln!("qsa_index_tile_probe:rows={rows}:blocks={blocks}:heads={heads}:tiled={tiled}:median_us={}", timings[2]);
        }
        }
    }

    #[test]
    #[ignore = "requires isolated CUDA SM86 hardware"]
    fn radix_decode_selection_matches_serial_ids_on_device() {
        use crate::qwen35_block_tail_runtime::{allocate, copy_host_to_device, copy_device_to_host, synchronize_stream};
        crate::cuda_session_stream::ensure_cuda_runtime_context(0).unwrap();
        let upload = |data: &[u8]| {
            let a = allocate(data.len(), "radix_selection_probe").unwrap();
            copy_host_to_device(a.pointer, data.as_ptr().cast(), data.len(), "radix_selection_probe").unwrap();
            a
        };
        let session = super::Qwen4ExpSparseIndexedAttentionSession::create(
            "compute_86", 0, "radix_selection_probe").unwrap();
        let scratch = crate::cuda_session_stream::CudaSessionWorkspace::allocate(
            super::MAX_RADIX_PARTITIONS * super::MAX_PARTITIONED_TOP_K * size_of::<u32>(),
            "radix_selection_probe_partitions").unwrap();
        for blocks in [0usize, 1, 511, 512, 513, 8192, 32768, 65536, 262144] {
            for top_k in [8usize, 512] {
                // Repeated scores, negatives and signed zero exercise deterministic ties.
                let scores = (0..blocks.max(1)).map(|i| if i % 7 == 0 { -0.0 }
                    else { ((i * 17 % 97) as f32 - 48.0) / 23.0 }).collect::<Vec<_>>();
                let score = upload(&scores.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
                let cache_rows = blocks * 4 + 3;
                let step = upload(&[0u32, cache_rows as u32, blocks as u32, 0].iter()
                    .flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
                let mut reference = None;
                for (name, function, threads) in [
                    ("serial", session.handles.select_blocks, top_k),
                    ("radix", session.handles.select_blocks_radix, top_k.max(512)),
                    ("wide_radix", session.handles.select_blocks_wide_radix, top_k.max(512)),
                    ("partitioned", session.handles.select_blocks_partition, top_k.max(256)),
                    ("partitioned_compact", session.handles.select_blocks_partition, top_k.max(256)),
                    ("partitioned_register", session.handles.select_blocks_partition, top_k.max(256)),
                ] {
                    if (name == "serial" && blocks > 65536) || (name == "partitioned_register" && top_k != 512) {
                        continue;
                    }
                    let selected_scores = upload(&vec![0u8; top_k * 4]);
                    let selected_blocks = upload(&vec![0xffu8; top_k * 4]);
                    let ids = upload(&vec![0xffu8; (top_k * 4 + 3) * 4]);
                    let count = upload(&[0u8; 4]);
                    let mut values = [score.pointer as u64, step.pointer as u64,
                        selected_scores.pointer as u64, selected_blocks.pointer as u64,
                        ids.pointer as u64, count.pointer as u64, 4, top_k as u64];
                    let mut args = values.each_mut().map(|v| (v as *mut u64).cast());
                    let mut timings = Vec::new();
                    for _ in 0..5 {
                        let started = std::time::Instant::now();
                        if name.starts_with("partitioned") {
                            let partitions = blocks.div_ceil(2048).clamp(2, super::MAX_RADIX_PARTITIONS);
                            session.launch_partitioned_radix(&args, scratch.address(), partitions as u32,
                                threads as u32, name == "partitioned_compact",
                                name == "partitioned_register").unwrap();
                        } else {
                            session.launch(function, 1, threads as u32,
                                0, &mut args, "radix_selection_probe").unwrap();
                        }
                        synchronize_stream(0, "radix_selection_probe").unwrap();
                        timings.push(started.elapsed().as_micros());
                    }
                    timings.sort_unstable();
                    eprintln!("qsa_select_probe:blocks={blocks}:top_k={top_k}:kernel={name}:median_us={}", timings[2]);
                    let read = |a: &crate::qwen35_block_tail_runtime::DeviceAllocation| {
                        let mut result = vec![0u8; a.bytes];
                        copy_device_to_host(result.as_mut_ptr().cast(), a.pointer, a.bytes,
                            "radix_selection_probe").unwrap();
                        result.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect::<Vec<_>>()
                    };
                    let selected = read(&selected_blocks);
                    let count = read(&count)[0] as usize;
                    let ids = read(&ids);
                    assert_eq!(count, blocks.min(top_k) * 4 + 3);
                    let mut ranked = (0..blocks).collect::<Vec<_>>();
                    ranked.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap().then(a.cmp(&b)));
                    ranked.truncate(top_k);
                    ranked.sort_unstable();
                    assert_eq!(selected[..ranked.len()], ranked.iter().map(|&b| b as u32).collect::<Vec<_>>());
                    assert!(selected[ranked.len()..].iter().all(|&id| id == u32::MAX));
                    let expected_ids = ranked.iter().flat_map(|b| (b * 4..b * 4 + 4).map(|i| i as u32))
                        .chain((blocks * 4..cache_rows).map(|i| i as u32)).collect::<Vec<_>>();
                    assert_eq!(ids[..count], expected_ids);
                    if name != "serial" && !ranked.is_empty() {
                        let selected_score_bits = read(&selected_scores);
                        assert_eq!(
                            selected_score_bits[..ranked.len()],
                            ranked.iter().map(|&b| scores[b].to_bits()).collect::<Vec<_>>()
                        );
                        assert!(selected_score_bits[ranked.len()..].iter()
                            .all(|&bits| bits == (-f32::MAX).to_bits()));
                    }
                    let result = (selected, ids, count);
                    if let Some(expected) = &reference { assert_eq!(&result, expected, "blocks={blocks} top_k={top_k}"); }
                    else { reference = Some(result); }
                }
            }
        }
    }

    #[test]
    fn decode_score_grid_tracks_populated_blocks_not_context_allocation() {
        assert_eq!(populated_score_grid_blocks(0), Ok(1));
        assert_eq!(populated_score_grid_blocks(513), Ok(513));
        assert_eq!(populated_score_grid_blocks(65_536 / 4), Ok(16_384));
        assert_eq!(populated_score_grid_blocks(262_144 / 4), Ok(65_536));
        if usize::BITS > 32 {
            assert!(populated_score_grid_blocks(u32::MAX as usize + 1).is_err());
        }
    }

    #[test]
    fn warp_score_reduction_preserves_the_128_lane_arithmetic_tree() {
        let mut seed = 0xabc12345u32;
        for _ in 0..4096 {
            let mut products = [0.0f32; 128];
            for value in &mut products {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let left = (seed as i32 as f32) / 12345.0;
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let right = (seed as i32 as f32) / 98765.0;
                *value = left * right;
            }
            let mut baseline = products;
            for stride in [64, 32, 16, 8, 4, 2, 1] {
                for lane in 0..stride {
                    baseline[lane] += baseline[lane + stride];
                }
            }
            let mut warp = [0.0f32; 32];
            for lane in 0..32 {
                warp[lane] = (products[lane] + products[lane + 64])
                    + (products[lane + 32] + products[lane + 96]);
            }
            for stride in [16, 8, 4, 2, 1] {
                for lane in 0..stride {
                    warp[lane] += warp[lane + stride];
                }
            }
            assert_eq!(baseline[0].to_bits(), warp[0].to_bits());
        }
    }

    fn rank_key(score: f32, block: u32) -> u64 {
        let bits = if score == 0.0 { 0 } else { score.to_bits() };
        let ordered = if bits & 0x8000_0000 != 0 {
            !bits
        } else {
            bits ^ 0x8000_0000
        };
        (u64::from(ordered) << 32) | u64::from(!block)
    }

    fn radix_top_k(scores: &[f32], top_k: usize) -> Vec<u32> {
        let keep = scores.len().min(top_k);
        if keep == 0 {
            return Vec::new();
        }
        let mut prefix = 0u64;
        let mut prefix_mask = 0u64;
        let mut remaining = keep;
        let mut candidates = scores.len();
        for bit in (0..64).rev() {
            if candidates == remaining {
                break;
            }
            let bit_mask = 1u64 << bit;
            let ones = scores
                .iter()
                .enumerate()
                .filter(|(block, score)| {
                    let key = rank_key(**score, *block as u32);
                    key & prefix_mask == prefix && key & bit_mask != 0
                })
                .count();
            if ones >= remaining {
                prefix |= bit_mask;
                candidates = ones;
            } else {
                remaining -= ones;
                candidates -= ones;
            }
            prefix_mask |= bit_mask;
        }
        let mut selected = scores
            .iter()
            .enumerate()
            .filter_map(|(block, score)| {
                (rank_key(*score, block as u32) >= prefix).then_some(block as u32)
            })
            .collect::<Vec<_>>();
        selected.sort_unstable();
        selected
    }

    #[test]
    fn qwen38_geometry_preserves_the_incomplete_tail() {
        let geometry = Qwen4ExpSparseIndexedAttentionGeometry {
            heads: 24,
            kv_heads: 2,
            head_dim: 256,
            rope_dim: 64,
            index_heads: 4,
            index_dim: 128,
            block_size: 4,
            block_top_k: 512,
        };
        assert_eq!(geometry.validate(), Ok(()));
        assert_eq!(geometry.selection_capacity(), Ok(2051));
    }

    #[test]
    fn qwen38_first_sparse_step_selects_2048_of_2052_tokens() {
        let geometry = Qwen4ExpSparseIndexedAttentionGeometry {
            heads: 24,
            kv_heads: 2,
            head_dim: 256,
            rope_dim: 64,
            index_heads: 4,
            index_dim: 128,
            block_size: 4,
            block_top_k: 512,
        };
        let cache_rows_after = 2_052usize;
        let complete_blocks = cache_rows_after / geometry.block_size;
        let selected_blocks = complete_blocks.min(geometry.block_top_k);
        let selected_tokens =
            selected_blocks * geometry.block_size + cache_rows_after % geometry.block_size;
        assert_eq!(complete_blocks, 513);
        assert_eq!(selected_blocks, 512);
        assert_eq!(selected_tokens, 2_048);
    }

    #[test]
    fn index_ring_tracks_live_keys_not_total_context() {
        assert_eq!(super::index_key_ring_mask(0, 0, 4, 500_000, 1_000_000, false), Ok(u64::MAX));
        assert_eq!(super::index_key_ring_mask(8192, 0, 4, 2051, 6147, true), Ok(8191));
        assert_eq!(super::index_key_ring_mask(8192, 249_999, 4, 999_999, 1_004_095, true), Ok(8191));
        assert!(super::index_key_ring_mask(4096, 0, 4, 2051, 6147, true).is_err());
        assert!(super::index_key_ring_mask(4096, 100, 4, 399, 400, true).is_err());
        assert!(super::index_key_ring_mask(4096, 100, 4, 400, 401, false).is_err());
        assert!(super::index_key_ring_mask(4095, 100, 4, 400, 401, true).is_err());
        assert!(super::index_key_ring_mask(4096, usize::MAX, 4, 400, 401, true).is_err());
    }

    #[test]
    fn radix_prefix_population_exit_preserves_membership() {
        for count in [0, 1, 31, 513, 2049, 65_536] {
            for top_k in [1, 32, 512, 1024] {
                for pattern in 0..3 {
                    let scores = (0..count).map(|i| match pattern {
                        0 => if i % 2 == 0 { 0.0 } else { -0.0 },
                        1 => (i % 7) as f32 - 3.0,
                        _ => (i as u32).wrapping_mul(1664525) as f32,
                    }).collect::<Vec<_>>();
                    let mut ranked = (0..count as u32).collect::<Vec<_>>();
                    ranked.sort_unstable_by(|a, b| rank_key(scores[*b as usize], *b)
                        .cmp(&rank_key(scores[*a as usize], *a)));
                    ranked.truncate(top_k);
                    ranked.sort_unstable();
                    assert_eq!(radix_top_k(&scores, top_k), ranked,
                        "count={count} top_k={top_k} pattern={pattern}");
                }
            }
        }
    }

    #[test]
    fn radix_selector_matches_serial_top_k_with_ties() {
        let scores = (0..16_384)
            .map(|block| {
                let mixed = (block as u32)
                    .wrapping_mul(1_664_525)
                    .wrapping_add(1_013_904_223);
                ((mixed >> 8) % 257) as f32 / 16.0
            })
            .collect::<Vec<_>>();
        let mut serial = scores.iter().copied().enumerate().collect::<Vec<_>>();
        serial.sort_unstable_by(|left, right| {
            right
                .1
                .total_cmp(&left.1)
                .then_with(|| left.0.cmp(&right.0))
        });
        let mut serial = serial
            .into_iter()
            .take(512)
            .map(|(block, _)| block as u32)
            .collect::<Vec<_>>();
        serial.sort_unstable();
        assert_eq!(radix_top_k(&scores, 512), serial);
    }
}
