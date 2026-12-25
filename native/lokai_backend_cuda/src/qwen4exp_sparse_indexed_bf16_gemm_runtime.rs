//! BF16 tensor-core execution over Qwen3.8 Flash Next's selected QSA hot set.

use crate::bf16_projection_runtime::{
    CudaBf16ProjectionSession, CudaBf16StridedBatchedProjectionRequest,
};
use crate::cuda_nvrtc_module::{
    bind_bundled_cuda_module, source_identity, CudaNvrtcMathMode, CudaNvrtcModule,
    CudaNvrtcModuleIdentity,
};
use crate::qwen36_dense_ffn_upload::CudaPinnedHostBuffer;
use crate::qwen35_block_tail_runtime::{allocate, copy_host_to_device_async, zero_device_async, pointer_at, DeviceAllocation};
use libc::c_void;
use std::collections::HashMap;
use std::time::Instant;

#[cfg(not(feature = "vision-rows"))]
const SOURCE: &str = concat!(include_str!("qwen4exp_sparse_indexed_bf16_gemm_runtime.cu"),
    include_str!("qwen4exp_sparse_indexed_online_attention.cu"));
#[cfg(feature = "vision-rows")]
const SOURCE: &str = concat!(include_str!("image_rotary.cuh"), "\n", concat!(include_str!("qwen4exp_sparse_indexed_bf16_gemm_runtime.cu"),
    include_str!("qwen4exp_sparse_indexed_online_attention.cu")));
const CACHE_LABEL: &str = "qwen4exp_sparse_indexed_bf16_gemm_runtime_v2";
const SOURCE_NAME: &str = "qwen4exp_sparse_indexed_bf16_gemm_runtime.cu";
const PACK_QUERY: &str = "lokai_qwen4exp_qsa_pack_query_bf16";
const PACK_QUERY_MAP_DECODE_CACHE: &str = "lokai_qwen4exp_qsa_pack_query_map_decode_cache_bf16";
const GATHER_KV: &str = "lokai_qwen4exp_qsa_gather_selected_kv_bf16";
const GATHER_KV_DECODE_CACHE: &str = "lokai_qwen4exp_qsa_gather_selected_kv_cached_bf16";
const GATHER_KV_DECODE_CACHE_TILED: &str =
    "lokai_qwen4exp_qsa_gather_selected_kv_cached_tiled_bf16";
const GATHER_KV_DECODE_CACHE_VECTOR8: &str =
    "lokai_qwen4exp_qsa_gather_selected_kv_cached_vector8_bf16";
const GATHER_KV_DECODE_CACHE_HEAD: &str =
    "lokai_qwen4exp_qsa_gather_selected_kv_cached_head_bf16";
const FUSED_PB1_ATTENTION: &str = "lokai_qwen4exp_qsa_fused_pb1_attention_bf16";
const GATHER_KV_ROWS: &str = "lokai_qwen4exp_qsa_gather_selected_kv_rows_bf16";
const CLEAR_SELECTED_UNION: &str = "lokai_qwen4exp_qsa_clear_selected_union";
const BUILD_SELECTED_UNION: &str = "lokai_qwen4exp_qsa_build_selected_union";
const COMPACT_SELECTED_UNION: &str = "lokai_qwen4exp_qsa_compact_selected_union";
const REMAP_SELECTED_UNION: &str = "lokai_qwen4exp_qsa_remap_selected_union";
const CLEAR_TOKEN_UNION: &str = "lokai_qwen4exp_qsa_clear_token_union";
const ASSIGN_TOKEN_UNION: &str = "lokai_qwen4exp_qsa_assign_token_union";
const REMAP_TOKEN_UNION: &str = "lokai_qwen4exp_qsa_remap_token_union";
const STAGE_SELECTED_UNION: &str = "lokai_qwen4exp_qsa_stage_selected_union_bf16";
const STAGE_SELECTED_UNION_VECTOR8: &str = "lokai_qwen4exp_qsa_stage_selected_union_vector8_bf16";
const STAGE_SELECTED_UNION_WARP: &str = "lokai_qwen4exp_qsa_stage_selected_union_warp_bf16";
const STAGE_SELECTED_PREFIX: &str = "lokai_qwen4exp_qsa_stage_selected_prefix_bf16";
const GATHER_SELECTED_UNION_ROWS: &str = "lokai_qwen4exp_qsa_gather_selected_union_rows_bf16";
const GATHER_SELECTED_UNION_ROWS_TILED: &str =
    "lokai_qwen4exp_qsa_gather_selected_union_rows_tiled_bf16";
const INDEXED_WMMA_SCORES: &str = "lokai_qwen4exp_qsa_indexed_wmma_scores_rows_bf16";
const INDEXED_WMMA_VECTOR8_SCORES: &str = "lokai_qwen4exp_qsa_indexed_wmma_scores_vector8_rows_bf16";
const INDEXED_WMMA_STREAMED_SCORES: &str = "lokai_qwen4exp_qsa_indexed_wmma_scores_streamed_rows_bf16";
const INDEXED_WMMA_VALUES: &str = "lokai_qwen4exp_qsa_indexed_wmma_values_rows_bf16";
const ONLINE_ATTENTION: &str = "lokai_qwen4exp_qsa_online_rows_bf16";
const ONLINE_ATTENTION_WARP_LOCAL: &str = "lokai_qwen4exp_qsa_online_rows_warp_local_bf16";
const ONLINE_ATTENTION_ASYNC_VALUE: &str = "lokai_qwen4exp_qsa_online_rows_async_value_bf16";
const ONLINE_ATTENTION_EIGHT_HEADS: &str = "lokai_qwen4exp_qsa_online_rows_eight_heads_bf16";
const APPEND_TIERED_KV: &str = "lokai_qwen4exp_qsa_append_tiered_kv_f32";
const MIRROR_GPU_KV: &str = "lokai_qwen4exp_qsa_mirror_gpu_kv_to_host";
const MARK_TIERED_KV_PAGES: &str = "lokai_qwen4exp_qsa_mark_tiered_kv_pages";
const SOFTMAX: &str = "lokai_qwen4exp_qsa_softmax_bf16";
const SOFTMAX_ROWS: &str = "lokai_qwen4exp_qsa_softmax_rows_bf16";
const GATE_SCATTER: &str = "lokai_qwen4exp_qsa_gate_scatter_f32";
const THREADS: u32 = 256;
const REQUIRED_HEAD_DIM: usize = 256;
const MAX_SELECTION_CAPACITY: usize = 4_096;
const WORKSPACE_ALIGNMENT: usize = 256;
const MAX_GRID_BLOCKS: usize = 4_096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Qwen4ExpHostKvPrecision { F32, Bf16 }

impl Qwen4ExpHostKvPrecision {
    pub fn from_setting(value: Option<&str>) -> Result<Self, String> {
        match value.map(str::trim) {
            None | Some("f32") => Ok(Self::F32),
            Some("bf16") => Ok(Self::Bf16),
            other => Err(format!("unsupported_qwen4exp_host_kv_precision:{other:?}")),
        }
    }
    pub const fn bytes(self) -> usize { match self { Self::F32 => 4, Self::Bf16 => 2 } }
    pub const fn name(self) -> &'static str { match self { Self::F32 => "f32", Self::Bf16 => "bf16" } }
    pub fn storage_bytes_from_f32(self, bytes: usize) -> Result<usize, String> {
        if bytes % 4 != 0 { return Err("qwen4exp_host_kv_unaligned_f32_bytes".into()); }
        (bytes / 4).checked_mul(self.bytes()).ok_or_else(|| "qwen4exp_host_kv_storage_overflow".into())
    }
    fn kernel_source(self) -> String {
        match self {
            Self::F32 => SOURCE.to_owned(),
            Self::Bf16 => format!("#define LOKAI_HOST_KV_BF16 1\n{SOURCE}"),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Qwen4ExpHostKvMirrorRequest {
    pub key_cache_f32_device_address: u64,
    pub value_cache_f32_device_address: u64,
    pub host_key_cache_device_address: u64,
    pub host_value_cache_device_address: u64,
    pub offset_values: usize,
    pub values: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Qwen4ExpSparseIndexedBf16GemmRequest {
    pub query_f32_device_address: u64,
    pub gate_f32_device_address: u64,
    pub key_cache_f32_device_address: u64,
    pub value_cache_f32_device_address: u64,
    pub host_key_cache_device_address: u64,
    pub host_value_cache_device_address: u64,
    pub physical_page_generations_u64_device_address: u64,
    pub physical_page_rows: usize,
    pub gpu_hot_start_row: usize,
    pub gpu_cache_capacity_rows: usize,
    pub selected_ids_u32_device_address: u64,
    pub output_f32_device_address: u64,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub selected_token_count: usize,
    pub selection_capacity: usize,
    pub decode_hot_set_cache_key: u64,
    pub logical_cache_rows_after: usize,
    pub fused_pb1_attention: bool,
}

impl Qwen4ExpSparseIndexedBf16GemmRequest {
    fn validate(self) -> Result<(), String> {
        if [
            self.query_f32_device_address,
            self.gate_f32_device_address,
            self.key_cache_f32_device_address,
            self.value_cache_f32_device_address,
            self.selected_ids_u32_device_address,
            self.output_f32_device_address,
        ]
        .contains(&0)
        {
            return Err("qwen4exp_qsa_bf16_gemm_null_device_address".into());
        }
        if (self.host_key_cache_device_address == 0)
            != (self.host_value_cache_device_address == 0)
        {
            return Err("qwen4exp_qsa_bf16_gemm_partial_host_tail".into());
        }
        if (self.physical_page_generations_u64_device_address == 0)
            != (self.physical_page_rows == 0)
            || (self.physical_page_generations_u64_device_address != 0
                && (self.host_key_cache_device_address == 0
                    || self.gpu_cache_capacity_rows % self.physical_page_rows != 0))
        {
            return Err("qwen4exp_qsa_bf16_gemm_invalid_physical_page_table".into());
        }
        if self.heads == 0
            || self.kv_heads == 0
            || self.heads % self.kv_heads != 0
            || self.head_dim != REQUIRED_HEAD_DIM
            || self.gpu_cache_capacity_rows == 0
            || self.selected_token_count == 0
            || self.selected_token_count > self.selection_capacity
            || self.selection_capacity > MAX_SELECTION_CAPACITY
            || (self.decode_hot_set_cache_key != 0 && self.logical_cache_rows_after == 0)
        {
            return Err(format!(
                "qwen4exp_qsa_bf16_gemm_invalid_shape:heads={}:kv_heads={}:head_dim={}:selected={}:capacity={}",
                self.heads,
                self.kv_heads,
                self.head_dim,
                self.selected_token_count,
                self.selection_capacity,
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Qwen4ExpSparseIndexedBf16GemmRowsRequest {
    pub query_f32_device_address: u64,
    pub gate_f32_device_address: u64,
    pub key_cache_f32_device_address: u64,
    pub value_cache_f32_device_address: u64,
    pub host_key_cache_device_address: u64,
    pub host_value_cache_device_address: u64,
    pub host_key_cache_host_address: u64,
    pub host_value_cache_host_address: u64,
    pub logical_cache_rows_after: usize,
    /// Changes on every host-KV write; rows below `unchanged_rows` retain
    /// their contents across revisions. Independent work must rearm the session.
    pub host_prefix_revision: u64,
    pub host_prefix_unchanged_rows: usize,
    pub physical_page_generations_u64_device_address: u64,
    pub physical_page_rows: usize,
    pub gpu_hot_start_row: usize,
    pub selected_ids_u32_device_address: u64,
    pub selected_count_u32_device_address: u64,
    pub output_f32_device_address: u64,
    pub rows: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub selection_capacity: usize,
    pub gpu_cache_capacity_rows: usize,
    pub logical_cache_capacity_rows: usize,
    pub host_tail_union_staging: bool,
}

impl Qwen4ExpSparseIndexedBf16GemmRowsRequest {
    fn validate(self) -> Result<(), String> {
        if [
            self.query_f32_device_address,
            self.gate_f32_device_address,
            self.key_cache_f32_device_address,
            self.value_cache_f32_device_address,
            self.selected_ids_u32_device_address,
            self.selected_count_u32_device_address,
            self.output_f32_device_address,
        ]
        .contains(&0)
        {
            return Err("qwen4exp_qsa_bf16_gemm_rows_null_device_address".into());
        }
        if (self.host_key_cache_device_address == 0)
            != (self.host_value_cache_device_address == 0)
            || (self.physical_page_generations_u64_device_address == 0)
                != (self.physical_page_rows == 0)
            || (self.physical_page_generations_u64_device_address != 0
                && (self.host_key_cache_device_address == 0
                    || self.gpu_cache_capacity_rows % self.physical_page_rows != 0))
        {
            return Err("qwen4exp_qsa_bf16_gemm_rows_invalid_host_tail".into());
        }
        if self.host_tail_union_staging && self.host_key_cache_device_address == 0 {
            return Err("qwen4exp_qsa_bf16_gemm_rows_union_requires_host_tail".into());
        }
        if self.rows == 0
            || self.heads == 0
            || self.kv_heads == 0
            || self.heads % self.kv_heads != 0
            || self.head_dim != REQUIRED_HEAD_DIM
            || self.selection_capacity == 0
            || self.selection_capacity > MAX_SELECTION_CAPACITY
            || self.gpu_cache_capacity_rows == 0
            || self.logical_cache_capacity_rows < self.rows
            || self.logical_cache_capacity_rows > u32::MAX as usize
            || self.rows.checked_mul(self.kv_heads).is_none()
        {
            return Err(format!(
                "qwen4exp_qsa_bf16_gemm_rows_invalid_shape:rows={}:heads={}:kv_heads={}:head_dim={}:capacity={}",
                self.rows,
                self.heads,
                self.kv_heads,
                self.head_dim,
                self.selection_capacity,
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen4ExpSparseIndexedBf16GemmReceipt {
    pub selected_token_count: usize,
    pub kernel_launch_count: u64,
    pub gemm_launch_count: u64,
    pub workspace_bytes: u64,
    pub workspace_allocated: bool,
    pub decode_hot_set_cache_enabled: bool,
    pub decode_hot_set_cache_warm: bool,
    pub decode_hot_set_cache_bytes: u64,
    pub tiled_decode_cache_gather: bool,
    pub head_decode_cache_gather: bool,
    pub fused_pb1_attention: bool,
    pub exact_host_tail_enabled: bool,
    pub physical_page_table_enabled: bool,
    pub physical_page_rows: usize,
    pub gpu_hot_start_row: usize,
    pub submission_elapsed_us: u64,
    pub source_sha256: [u8; 32],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen4ExpSparseIndexedBf16GemmRowsReceipt {
    pub rows: usize,
    pub selection_capacity: usize,
    pub kernel_launch_count: u64,
    pub gemm_launch_count: u64,
    pub workspace_bytes: u64,
    pub workspace_allocated: bool,
    pub host_tail_union_staging: bool,
    pub vectorized_union_staging: bool,
    pub direct_token_union: bool,
    pub warp_union_staging: bool,
    pub tiled_union_gather: bool,
    pub indexed_wmma: bool,
    pub online_attention: bool,
    pub online_attention_eight_heads: bool,
    pub bulk_host_prefix_staging: bool,
    pub selected_prefix_cache: bool,
    pub host_prefix_bytes_copied: u64,
    pub union_workspace_bytes: u64,
    pub union_kernel_launch_count: u64,
    pub submission_elapsed_us: u64,
    pub source_sha256: [u8; 32],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Qwen4ExpTieredKvAppendRequest {
    pub projected_key_f32_device_address: u64,
    pub projected_value_f32_device_address: u64,
    pub key_norm_f32_device_address: u64,
    pub gpu_key_cache_f32_device_address: u64,
    pub gpu_value_cache_f32_device_address: u64,
    pub host_key_cache_device_address: u64,
    pub host_value_cache_device_address: u64,
    pub physical_page_generations_u64_device_address: u64,
    pub physical_page_rows: usize,
    pub cache_rows_before: usize,
    pub logical_cache_capacity_rows: usize,
    pub gpu_cache_capacity_rows: usize,
    pub rows: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_theta: f32,
    pub epsilon: f32,
}

impl Qwen4ExpTieredKvAppendRequest {
    fn validate(self) -> Result<(), String> {
        if [
            self.projected_key_f32_device_address,
            self.projected_value_f32_device_address,
            self.key_norm_f32_device_address,
            self.gpu_key_cache_f32_device_address,
            self.gpu_value_cache_f32_device_address,
            self.host_key_cache_device_address,
            self.host_value_cache_device_address,
        ]
        .contains(&0)
        {
            return Err("qwen4exp_qsa_tiered_kv_append_null_address".into());
        }
        if (self.physical_page_generations_u64_device_address == 0)
            != (self.physical_page_rows == 0)
            || (self.physical_page_generations_u64_device_address != 0
                && (self.gpu_cache_capacity_rows % self.physical_page_rows != 0
                    || self.rows > self.gpu_cache_capacity_rows))
        {
            return Err("qwen4exp_qsa_tiered_kv_append_invalid_physical_page_table".into());
        }
        let cache_rows_after = self
            .cache_rows_before
            .checked_add(self.rows)
            .ok_or_else(|| "qwen4exp_qsa_tiered_kv_append_rows_overflow".to_string())?;
        if self.rows == 0
            || self.kv_heads == 0
            || self.head_dim != REQUIRED_HEAD_DIM
            || self.rope_dim == 0
            || self.rope_dim > self.head_dim
            || self.rope_dim % 2 != 0
            || self.gpu_cache_capacity_rows == 0
            || self.gpu_cache_capacity_rows > self.logical_cache_capacity_rows
            || cache_rows_after > self.logical_cache_capacity_rows
            || self.rows.saturating_mul(self.kv_heads) > 65_535
            || !self.rope_theta.is_finite()
            || self.rope_theta <= 0.0
            || !self.epsilon.is_finite()
            || self.epsilon <= 0.0
        {
            return Err("qwen4exp_qsa_tiered_kv_append_invalid_shape".into());
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Qwen4ExpTieredKvAppendReceipt {
    pub cache_rows_after: usize,
    pub gpu_cache_capacity_rows: usize,
    pub exact_host_bytes_written: u64,
    pub physical_page_table_enabled: bool,
    pub physical_page_rows: usize,
    pub kernel_launch_count: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Qwen4ExpTieredKvPageMarkRequest {
    pub physical_page_generations_u64_device_address: u64,
    pub cache_rows_before: usize,
    pub gpu_cache_capacity_rows: usize,
    pub physical_page_rows: usize,
    pub rows: usize,
}

impl Qwen4ExpTieredKvPageMarkRequest {
    fn validate(self) -> Result<(), String> {
        if self.physical_page_generations_u64_device_address == 0
            || self.rows == 0
            || self.gpu_cache_capacity_rows == 0
            || self.physical_page_rows == 0
            || self.gpu_cache_capacity_rows % self.physical_page_rows != 0
            || self.rows > self.gpu_cache_capacity_rows
            || self.cache_rows_before.checked_add(self.rows).is_none()
        {
            return Err("qwen4exp_qsa_tiered_kv_page_mark_invalid_shape".into());
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Qwen4ExpTieredKvPageMarkReceipt {
    pub marked_rows: usize,
    pub physical_page_rows: usize,
    pub physical_page_count: usize,
    pub kernel_launch_count: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct WorkspaceLayout {
    query_bf16: usize,
    packed_key_bf16: usize,
    packed_value_transposed_bf16: usize,
    scores_f32: usize,
    probabilities_bf16: usize,
    grouped_output_f32: usize,
    bytes: usize,
}

impl WorkspaceLayout {
    fn plan_online(rows: usize, heads: usize) -> Result<Self, String> {
        let row_heads = rows.checked_mul(heads).filter(|n| *n > 0)
            .ok_or("cuda_online_qsa_workspace_shape_invalid")?;
        let mut cursor = 0;
        let query_bf16 = take_region(&mut cursor, bytes(row_heads, REQUIRED_HEAD_DIM, 2, "online_query")?)?;
        let grouped_output_f32 = take_region(&mut cursor, bytes(row_heads, REQUIRED_HEAD_DIM, 4, "online_output")?)?;
        Ok(Self { query_bf16, grouped_output_f32, packed_key_bf16: 0,
            packed_value_transposed_bf16: 0, scores_f32: 0, probabilities_bf16: 0, bytes: cursor })
    }

    fn plan(
        rows: usize,
        heads: usize,
        kv_heads: usize,
        selection_capacity: usize,
    ) -> Result<Self, String> {
        Self::plan_with_indirection(rows, heads, kv_heads, selection_capacity, false)
    }

    fn plan_with_indirection(
        rows: usize,
        heads: usize,
        kv_heads: usize,
        selection_capacity: usize,
        indexed: bool,
    ) -> Result<Self, String> {
        if rows == 0
            || heads == 0
            || kv_heads == 0
            || heads % kv_heads != 0
            || selection_capacity == 0
            || selection_capacity > MAX_SELECTION_CAPACITY
        {
            return Err("qwen4exp_qsa_bf16_gemm_workspace_shape_invalid".into());
        }
        let row_heads = rows
            .checked_mul(heads)
            .ok_or_else(|| "qwen4exp_qsa_bf16_gemm_query_rows_overflow".to_string())?;
        let row_kv_heads = rows
            .checked_mul(kv_heads)
            .ok_or_else(|| "qwen4exp_qsa_bf16_gemm_kv_rows_overflow".to_string())?;
        let row_kv_heads = if indexed { 0 } else { row_kv_heads };
        let mut cursor = 0usize;
        let query_bf16 = take_region(
            &mut cursor,
            bytes(row_heads, REQUIRED_HEAD_DIM, 2, "query")?,
        )?;
        let packed_key_bf16 = take_region(
            &mut cursor,
            bytes(
                row_kv_heads
                    .checked_mul(selection_capacity)
                    .ok_or_else(|| "qwen4exp_qsa_bf16_gemm_key_rows_overflow".to_string())?,
                REQUIRED_HEAD_DIM,
                2,
                "packed_key",
            )?,
        )?;
        let packed_value_transposed_bf16 = take_region(
            &mut cursor,
            bytes(
                row_kv_heads
                    .checked_mul(selection_capacity)
                    .ok_or_else(|| "qwen4exp_qsa_bf16_gemm_value_rows_overflow".to_string())?,
                REQUIRED_HEAD_DIM,
                2,
                "packed_value",
            )?,
        )?;
        let scores_f32 = take_region(
            &mut cursor,
            bytes(row_heads, selection_capacity, 4, "scores")?,
        )?;
        let probabilities_bf16 = take_region(
            &mut cursor,
            bytes(row_heads, selection_capacity, 2, "probabilities")?,
        )?;
        let grouped_output_f32 = take_region(
            &mut cursor,
            bytes(row_heads, REQUIRED_HEAD_DIM, 4, "grouped_output")?,
        )?;
        Ok(Self {
            query_bf16,
            packed_key_bf16,
            packed_value_transposed_bf16,
            scores_f32,
            probabilities_bf16,
            grouped_output_f32,
            bytes: cursor,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PrefixWorkspaceLayout {
    key: usize,
    value: usize,
    valid: Option<usize>,
    bytes: usize,
}

impl PrefixWorkspaceLayout {
    fn plan(capacity: usize, kv_heads: usize) -> Result<Self, String> {
        Self::plan_with_flags(capacity, kv_heads, false)
    }

    fn plan_with_flags(capacity: usize, kv_heads: usize, selected: bool) -> Result<Self, String> {
        if capacity == 0 || kv_heads == 0 || capacity > u32::MAX as usize {
            return Err("qwen4exp_qsa_bulk_prefix_invalid_shape".into());
        }
        let rows = capacity.checked_mul(kv_heads)
            .ok_or_else(|| "qwen4exp_qsa_bulk_prefix_rows_overflow".to_string())?;
        let matrix = bytes(rows, REQUIRED_HEAD_DIM, 2, "bulk_prefix")?;
        let mut cursor = 0;
        let key = take_region(&mut cursor, matrix)?;
        let value = take_region(&mut cursor, matrix)?;
        let valid = if selected { Some(take_region(&mut cursor, bytes(capacity, 1, 4, "prefix_valid")?)?) } else { None };
        Ok(Self { key, value, valid, bytes: cursor })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct UnionWorkspaceLayout {
    token_to_slot_u32: usize,
    hash_entries_u64: usize,
    owner_tokens_u32: usize,
    selected_owners_u32: usize,
    owner_to_unique_u32: usize,
    unique_tokens_u32: usize,
    unique_count_u32: usize,
    selected_slots_u32: usize,
    staged_key_bf16: usize,
    staged_value_bf16: usize,
    occurrence_capacity: usize,
    unique_capacity: usize,
    hash_capacity: usize,
    bytes: usize,
}

impl UnionWorkspaceLayout {
    fn capacity_for_populated_rows(rows: usize, capacity: usize) -> Option<usize> {
        if rows == 0 || rows > capacity {
            return None;
        }
        // Keep spare room for appends without paying for the model's maximum context up front.
        Some(rows.max(4096).checked_next_power_of_two().unwrap_or(capacity).min(capacity))
    }

    #[cfg(test)]
    fn plan(
        rows: usize,
        kv_heads: usize,
        selection_capacity: usize,
        logical_cache_capacity_rows: usize,
    ) -> Result<Self, String> {
        Self::plan_with_token_map(rows, kv_heads, selection_capacity, logical_cache_capacity_rows, false)
    }

    fn plan_with_token_map(
        rows: usize,
        kv_heads: usize,
        selection_capacity: usize,
        logical_cache_capacity_rows: usize,
        direct_token_union: bool,
    ) -> Result<Self, String> {
        if rows == 0
            || kv_heads == 0
            || selection_capacity == 0
            || logical_cache_capacity_rows < rows
            || logical_cache_capacity_rows > u32::MAX as usize
        {
            return Err("qwen4exp_qsa_bf16_union_invalid_shape".into());
        }
        let occurrence_capacity = rows
            .checked_mul(selection_capacity)
            .ok_or_else(|| "qwen4exp_qsa_bf16_union_occurrence_overflow".to_string())?;
        if occurrence_capacity > u32::MAX as usize {
            return Err("qwen4exp_qsa_bf16_union_occurrence_index_overflow".into());
        }
        // Selections are causal logical token IDs. Repeated occurrences need
        // separate remap slots, but their union cannot exceed logical capacity.
        // Use capacity rather than tokens-seen to reuse the allocation as the
        // prompt grows instead of reallocating at every attention batch.
        let unique_capacity = occurrence_capacity.min(logical_cache_capacity_rows);
        let mut cursor = 0usize;
        let (token_to_slot_u32, hash_capacity, hash_entries_u64, owner_tokens_u32,
            selected_owners_u32, owner_to_unique_u32) = if direct_token_union {
            (take_region(&mut cursor, bytes(logical_cache_capacity_rows, 1, 4, "union_token_slots")?)?,
             0, 0, 0, 0, 0)
        } else {
            let hash_capacity = occurrence_capacity.checked_next_power_of_two()
                .ok_or_else(|| "qwen4exp_qsa_bf16_union_hash_capacity_overflow".to_string())?;
            let hash = take_region(&mut cursor, bytes(hash_capacity, 1, 8, "union_hash_entries")?)?;
            let owners = bytes(occurrence_capacity, 1, 4, "union_owners")?;
            (0, hash_capacity, hash, take_region(&mut cursor, owners)?,
                take_region(&mut cursor, owners)?, take_region(&mut cursor, owners)?)
        };
        let unique_tokens_u32 = take_region(
            &mut cursor,
            bytes(unique_capacity, 1, 4, "union_unique_tokens")?,
        )?;
        let unique_count_u32 = take_region(&mut cursor, 4)?;
        let selected_slots_u32 = take_region(
            &mut cursor,
            bytes(occurrence_capacity, 1, 4, "union_selected_slots")?,
        )?;
        let staged_rows = unique_capacity
            .checked_mul(kv_heads)
            .ok_or_else(|| "qwen4exp_qsa_bf16_union_staged_rows_overflow".to_string())?;
        let staged_key_bf16 = take_region(
            &mut cursor,
            bytes(staged_rows, REQUIRED_HEAD_DIM, 2, "union_staged_key")?,
        )?;
        let staged_value_bf16 = take_region(
            &mut cursor,
            bytes(staged_rows, REQUIRED_HEAD_DIM, 2, "union_staged_value")?,
        )?;
        Ok(Self {
            token_to_slot_u32,
            hash_entries_u64,
            owner_tokens_u32,
            selected_owners_u32,
            owner_to_unique_u32,
            unique_tokens_u32,
            unique_count_u32,
            selected_slots_u32,
            staged_key_bf16,
            staged_value_bf16,
            occurrence_capacity,
            unique_capacity,
            hash_capacity,
            bytes: cursor,
        })
    }
}

fn bytes(rows: usize, cols: usize, scalar_bytes: usize, label: &str) -> Result<usize, String> {
    rows.checked_mul(cols)
        .and_then(|values| values.checked_mul(scalar_bytes))
        .ok_or_else(|| format!("qwen4exp_qsa_bf16_gemm_{label}_bytes_overflow"))
}

fn align_up(value: usize) -> Result<usize, String> {
    value
        .checked_add(WORKSPACE_ALIGNMENT - 1)
        .map(|candidate| candidate & !(WORKSPACE_ALIGNMENT - 1))
        .ok_or_else(|| "qwen4exp_qsa_bf16_gemm_alignment_overflow".to_string())
}

fn take_region(cursor: &mut usize, bytes: usize) -> Result<usize, String> {
    let offset = align_up(*cursor)?;
    *cursor = offset
        .checked_add(bytes)
        .ok_or_else(|| "qwen4exp_qsa_bf16_gemm_workspace_overflow".to_string())?;
    Ok(offset)
}

#[derive(Clone, Copy)]
struct Functions {
    pack_query: usize,
    pack_query_map_decode_cache: usize,
    gather_kv: usize,
    gather_kv_decode_cache: usize,
    gather_kv_decode_cache_tiled: usize,
    gather_kv_decode_cache_vector8: usize,
    gather_kv_decode_cache_head: usize,
    gather_kv_decode_cache_revisit: usize,
    fused_pb1_attention: usize,
    gather_kv_rows: usize,
    clear_selected_union: usize,
    build_selected_union: usize,
    compact_selected_union: usize,
    remap_selected_union: usize,
    clear_token_union: usize,
    assign_token_union: usize,
    remap_token_union: usize,
    stage_selected_union: usize,
    stage_selected_union_warp: usize,
    stage_selected_prefix: usize,
    gather_selected_union_rows: usize,
    gather_selected_union_rows_tiled: usize,
    indexed_wmma_scores: usize,
    indexed_wmma_vector8_scores: usize,
    indexed_wmma_streamed_scores: usize,
    indexed_wmma_values: usize,
    online_attention: usize,
    online_attention_eight_heads: usize,
    append_tiered_kv: usize,
    mirror_gpu_kv: usize,
    mark_tiered_kv_pages: usize,
    softmax: usize,
    softmax_rows: usize,
    gate_scatter: usize,
}

struct RevisitCache {
    slots: u32,
    valid_after: usize,
    tags: DeviceAllocation,
    winners: DeviceAllocation,
    pairs: DeviceAllocation,
}

impl RevisitCache {
    fn allocate(slots: usize, heads: usize) -> Result<Self, String> {
        let lines = slots.checked_mul(heads).and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| "qsa_revisit_slot_overflow".to_string())? as usize;
        Ok(Self {
            slots: slots as u32,
            valid_after: 0,
            tags: allocate(bytes(lines, 1, 4, "revisit_tags")?, "qsa_revisit_tags")?,
            winners: allocate(bytes(slots, 1, 8, "revisit_winners")?, "qsa_revisit_winners")?,
            pairs: allocate(bytes(lines, REQUIRED_HEAD_DIM, 4, "revisit_kv")?, "qsa_revisit_kv")?,
        })
    }

    fn bytes(&self) -> usize {
        self.tags.bytes + self.winners.bytes + self.pairs.bytes
    }
}

fn revisit_slots(value: Option<&str>) -> Result<usize, String> {
    let n = value.unwrap_or("0").parse::<u32>()
        .map_err(|_| "invalid_qsa_revisit_slots".to_string())?;
    if n != 0 && !n.is_power_of_two() {
        return Err("qsa_revisit_slots_not_power_of_two".into());
    }
    Ok(n as usize)
}


struct DecodeHotSetCache {
    selection_capacity: usize,
    kv_heads: usize,
    previous_selected_count: usize,
    previous_cache_rows_after: usize,
    previous_selected_ids: DeviceAllocation,
    next_selected_ids: DeviceAllocation,
    selected_previous_slots: DeviceAllocation,
    previous_packed_key: DeviceAllocation,
    next_packed_key: DeviceAllocation,
    previous_packed_value: DeviceAllocation,
    next_packed_value: DeviceAllocation,
    revisit: Option<RevisitCache>,
    bytes: usize,
}

impl DecodeHotSetCache {
    fn allocate(selection_capacity: usize, kv_heads: usize) -> Result<Self, String> {
        let selected_bytes = bytes(selection_capacity, 1, 4, "decode_cache_selected")?;
        let packed_bytes = bytes(
            kv_heads
                .checked_mul(selection_capacity)
                .ok_or_else(|| "qwen4exp_qsa_decode_cache_rows_overflow".to_string())?,
            REQUIRED_HEAD_DIM,
            2,
            "decode_cache_packed",
        )?;
        let total_bytes = selected_bytes
            .checked_mul(3)
            .and_then(|value| {
                packed_bytes
                    .checked_mul(4)
                    .and_then(|packed| value.checked_add(packed))
            })
            .ok_or_else(|| "qwen4exp_qsa_decode_cache_bytes_overflow".to_string())?;
        Ok(Self {
            selection_capacity,
            kv_heads,
            previous_selected_count: 0,
            previous_cache_rows_after: 0,
            previous_selected_ids: allocate(selected_bytes, "qwen4exp_qsa_decode_prev_ids")?,
            next_selected_ids: allocate(selected_bytes, "qwen4exp_qsa_decode_next_ids")?,
            selected_previous_slots: allocate(selected_bytes, "qwen4exp_qsa_decode_prev_slots")?,
            previous_packed_key: allocate(packed_bytes, "qwen4exp_qsa_decode_prev_key")?,
            next_packed_key: allocate(packed_bytes, "qwen4exp_qsa_decode_next_key")?,
            previous_packed_value: allocate(packed_bytes, "qwen4exp_qsa_decode_prev_value")?,
            next_packed_value: allocate(packed_bytes, "qwen4exp_qsa_decode_next_value")?,
            bytes: total_bytes,
            revisit: None,
        })
    }
}

#[derive(Clone, Copy)]
struct StagedHostPrefix {
    key: u64,
    value: u64,
    kv_heads: usize,
    capacity: usize,
    storage_rows: usize,
    revision: u64,
    rows: usize,
}

impl StagedHostPrefix {
    fn reusable_rows(self, request: Qwen4ExpSparseIndexedBf16GemmRowsRequest, storage_rows: usize) -> usize {
        if self.key != request.host_key_cache_host_address
            || self.value != request.host_value_cache_host_address
            || self.kv_heads != request.kv_heads
            || self.capacity != request.logical_cache_capacity_rows
            || self.storage_rows != storage_rows
            || self.revision > request.host_prefix_revision
        {
            return 0;
        }
        let rows = if self.revision == request.host_prefix_revision { self.rows }
            else { self.rows.min(request.host_prefix_unchanged_rows) };
        rows.min(request.logical_cache_rows_after)
    }
}

fn bulk_prefix_within_selected_row_bound(
    request: Qwen4ExpSparseIndexedBf16GemmRowsRequest,
    reusable_rows: usize,
) -> bool {
    let unstaged_rows = request.logical_cache_rows_after.saturating_sub(reusable_rows);
    unstaged_rows <= request.rows.saturating_mul(request.selection_capacity)
}

pub struct Qwen4ExpSparseIndexedBf16GemmSession {
    stream_address: u64,
    identity: CudaNvrtcModuleIdentity,
    module: CudaNvrtcModule,
    functions: Functions,
    projection: CudaBf16ProjectionSession,
    workspace: Option<DeviceAllocation>,
    workspace_capacity_bytes: usize,
    union_workspace: Option<DeviceAllocation>,
    union_workspace_capacity_bytes: usize,
    decode_hot_set_caches: HashMap<u64, DecodeHotSetCache>,
    tiled_decode_cache_gather_enabled: bool,
    vector8_decode_cache_gather_enabled: bool,
    head_decode_cache_gather_enabled: bool,
    revisit_slots: usize,
    tiled_union_gather_enabled: bool,
    indexed_wmma_rows_enabled: bool,
    bulk_host_prefix_enabled: bool,
    adaptive_bulk_host_prefix_enabled: bool,
    selected_prefix_cache_enabled: bool,
    vectorized_union_staging_enabled: bool,
    warp_union_staging_enabled: bool,
    direct_token_union_enabled: bool,
    growing_union_workspace_enabled: bool,
    staged_host_prefix: Option<StagedHostPrefix>,
    staged_prefix_selected: bool,
    indexed_wmma_streamed_scores_enabled: bool,
    indexed_wmma_vector8_scores_enabled: bool,
    online_attention_enabled: bool,
    online_attention_eight_heads_enabled: bool,
    host_kv_precision: Qwen4ExpHostKvPrecision,
}

unsafe impl Send for Qwen4ExpSparseIndexedBf16GemmSession {}

impl Qwen4ExpSparseIndexedBf16GemmSession {
    #[cfg(all(feature = "vision-rows", target_os = "linux"))]
    pub fn set_image_layout(&self, shape: [usize; 3]) -> Result<(), String> {
        self.module.set_image_layout(self.stream_address, shape)
    }

    /// Caller has synchronized all consumers. These buffers contain temporary
    /// projections, not persistent KV or the per-layer gathered decode cache.
    pub fn release_prompt_workspaces_after_stream_sync(&mut self) -> usize {
        let released = self
            .workspace_capacity_bytes
            .saturating_add(self.union_workspace_capacity_bytes);
        self.workspace = None;
        self.workspace_capacity_bytes = 0;
        self.union_workspace = None;
        self.union_workspace_capacity_bytes = 0;
        self.staged_host_prefix = None;
        released
    }

    pub fn revisit_bytes(&self) -> usize {
        self.decode_hot_set_caches.values().filter_map(|c| c.revisit.as_ref())
            .map(RevisitCache::bytes).sum()
    }

    /// Only at a synchronized independent-work boundary, never an append.
    /// Cached gathered KV contains data from the old sequence, not model weights.
    pub fn rearm_independent_work_after_stream_sync(&mut self) {
        self.decode_hot_set_caches.clear();
        self.release_prompt_workspaces_after_stream_sync();
    }

    pub fn bind(architecture: &str, stream_address: u64) -> Result<Self, String> {
        Self::bind_with_host_precision(architecture, stream_address, Qwen4ExpHostKvPrecision::F32)
    }

    pub fn bind_with_host_precision(architecture: &str, stream_address: u64,
        host_kv_precision: Qwen4ExpHostKvPrecision) -> Result<Self, String> {
        // CUDA uses address zero for the process default stream. QSA must
        // accept it when the surrounding model session intentionally disables
        // the optional linear-layer stream; cuBLAS and driver launches both
        // preserve legacy-default-stream ordering for this representation.
        let capability = architecture
            .strip_prefix("compute_")
            .and_then(|value| value.parse::<u32>().ok())
            .ok_or_else(|| format!("qwen4exp_qsa_bf16_gemm_architecture_invalid:{architecture}"))?;
        if capability < 80 {
            return Err(format!("qwen4exp_qsa_bf16_gemm_unsupported:{architecture}"));
        }
        let source = host_kv_precision.kernel_source();
        let identity = source_identity(CACHE_LABEL, architecture, &source)?;
        let module = bind_bundled_cuda_module(
            CACHE_LABEL,
            SOURCE_NAME,
            architecture,
            &source,
            CudaNvrtcMathMode::Default,
        )?;
        let vectorized_union_staging_enabled = matches!(
            std::env::var("LOKAI_QWEN4EXP_CUDA_QSA_VECTOR8_UNION_STAGE_CANARY"),
            Ok(value) if matches!(value.trim(), "1" | "true" | "on")
        );
        let warp_union_staging_enabled = matches!(
            std::env::var("LOKAI_QWEN4EXP_CUDA_QSA_WARP_UNION_STAGE_CANARY"),
            Ok(value) if matches!(value.trim(), "1" | "true" | "on")
        );
        let functions = Functions {
            pack_query: module.required_function(PACK_QUERY)?,
            pack_query_map_decode_cache: module.required_function(PACK_QUERY_MAP_DECODE_CACHE)?,
            gather_kv: module.required_function(GATHER_KV)?,
            gather_kv_decode_cache: module.required_function(GATHER_KV_DECODE_CACHE)?,
            gather_kv_decode_cache_tiled: module.required_function(GATHER_KV_DECODE_CACHE_TILED)?,
            gather_kv_decode_cache_vector8: module.required_function(GATHER_KV_DECODE_CACHE_VECTOR8)?,
            gather_kv_decode_cache_head: module.required_function(GATHER_KV_DECODE_CACHE_HEAD)?,
            gather_kv_decode_cache_revisit: module.required_function(
                "lokai_qwen4exp_qsa_gather_selected_kv_cached_revisit_bf16")?,
            fused_pb1_attention: module.required_function(FUSED_PB1_ATTENTION)?,
            gather_kv_rows: module.required_function(GATHER_KV_ROWS)?,
            clear_selected_union: module.required_function(CLEAR_SELECTED_UNION)?,
            build_selected_union: module.required_function(BUILD_SELECTED_UNION)?,
            compact_selected_union: module.required_function(COMPACT_SELECTED_UNION)?,
            remap_selected_union: module.required_function(REMAP_SELECTED_UNION)?,
            clear_token_union: module.required_function(CLEAR_TOKEN_UNION)?,
            assign_token_union: module.required_function(ASSIGN_TOKEN_UNION)?,
            remap_token_union: module.required_function(REMAP_TOKEN_UNION)?,
            stage_selected_union: module.required_function(if vectorized_union_staging_enabled {
                STAGE_SELECTED_UNION_VECTOR8
            } else { STAGE_SELECTED_UNION })?,
            stage_selected_union_warp: module.required_function(STAGE_SELECTED_UNION_WARP)?,
            stage_selected_prefix: module.required_function(STAGE_SELECTED_PREFIX)?,
            gather_selected_union_rows: module.required_function(GATHER_SELECTED_UNION_ROWS)?,
            gather_selected_union_rows_tiled: module
                .required_function(GATHER_SELECTED_UNION_ROWS_TILED)?,
            indexed_wmma_scores: module.required_function(INDEXED_WMMA_SCORES)?,
            indexed_wmma_vector8_scores: module.required_function(INDEXED_WMMA_VECTOR8_SCORES)?,
            indexed_wmma_streamed_scores: module.required_function(INDEXED_WMMA_STREAMED_SCORES)?,
            indexed_wmma_values: module.required_function(INDEXED_WMMA_VALUES)?,
            online_attention: module.required_function(if matches!(
                std::env::var("LOKAI_QWEN4EXP_CUDA_QSA_ONLINE_ASYNC_VALUE").as_deref(),
                Ok("1" | "true" | "on")) { ONLINE_ATTENTION_ASYNC_VALUE } else if matches!(
                std::env::var("LOKAI_QWEN4EXP_CUDA_QSA_ONLINE_WARP_LOCAL_CANARY").as_deref(),
                Ok("1" | "true" | "on")) { ONLINE_ATTENTION_WARP_LOCAL } else { ONLINE_ATTENTION })?,
            append_tiered_kv: module.required_function(APPEND_TIERED_KV)?,
            online_attention_eight_heads: module.required_function(ONLINE_ATTENTION_EIGHT_HEADS)?,
            mirror_gpu_kv: module.required_function(MIRROR_GPU_KV)?,
            mark_tiered_kv_pages: module.required_function(MARK_TIERED_KV_PAGES)?,
            softmax: module.required_function(SOFTMAX)?,
            softmax_rows: module.required_function(SOFTMAX_ROWS)?,
            gate_scatter: module.required_function(GATE_SCATTER)?,
        };
        let projection =
            CudaBf16ProjectionSession::create(stream_address, "qwen4exp_qsa_bf16_gemm")?;
        Ok(Self {
            stream_address,
            identity,
            module,
            functions,
            projection,
            workspace: None,
            workspace_capacity_bytes: 0,
            union_workspace: None,
            union_workspace_capacity_bytes: 0,
            decode_hot_set_caches: HashMap::new(),
            tiled_decode_cache_gather_enabled: matches!(
                std::env::var("LOKAI_QWEN4EXP_CUDA_QSA_TILED_DECODE_GATHER"),
                Ok(value) if matches!(value.trim(), "1" | "true" | "on")
            ),
            vector8_decode_cache_gather_enabled: matches!(
                std::env::var("LOKAI_QWEN4EXP_CUDA_QSA_VECTOR8_DECODE_CACHE_GATHER").as_deref(),
                Ok("1" | "true" | "on")
            ),
            revisit_slots: revisit_slots(std::env::var(
                "LOKAI_QWEN4EXP_CUDA_QSA_REVISIT_SLOTS").ok().as_deref())?,
            head_decode_cache_gather_enabled: matches!(
                std::env::var("LOKAI_QWEN4EXP_CUDA_QSA_HEAD_DECODE_CACHE_GATHER").as_deref(),
                Ok("1" | "true" | "on")
            ),
            online_attention_enabled: matches!(
                std::env::var("LOKAI_QWEN4EXP_CUDA_QSA_ONLINE_ATTENTION_CANARY").as_deref(),
                Ok("1" | "true" | "on")),
            online_attention_eight_heads_enabled: matches!(
                std::env::var("LOKAI_QWEN4EXP_CUDA_QSA_ONLINE_EIGHT_HEADS").as_deref(),
                Ok("1" | "true" | "on")),
            tiled_union_gather_enabled: matches!(
                std::env::var("LOKAI_QWEN4EXP_CUDA_QSA_TILED_UNION_GATHER_CANARY"),
                Ok(value) if matches!(value.trim(), "1" | "true" | "on")
            ),
            indexed_wmma_rows_enabled: matches!(
                std::env::var("LOKAI_QWEN4EXP_CUDA_QSA_INDEXED_WMMA_ROWS_CANARY"),
                Ok(value) if matches!(value.trim(), "1" | "true" | "on")
            ),
            bulk_host_prefix_enabled: matches!(
                std::env::var("LOKAI_QWEN4EXP_CUDA_QSA_BULK_HOST_PREFIX_CANARY"),
                Ok(value) if matches!(value.trim(), "1" | "true" | "on")
            ),
            adaptive_bulk_host_prefix_enabled: matches!(
                std::env::var("LOKAI_QWEN4EXP_CUDA_QSA_ADAPTIVE_BULK_PREFIX").as_deref(),
                Ok("1" | "true" | "on")
            ),
            staged_host_prefix: None,
            staged_prefix_selected: false,
            vectorized_union_staging_enabled,
            warp_union_staging_enabled,
            direct_token_union_enabled: matches!(
                std::env::var("LOKAI_QWEN4EXP_CUDA_QSA_DIRECT_TOKEN_UNION_CANARY").as_deref(),
                Ok("1" | "true" | "on")),
            growing_union_workspace_enabled: matches!(
                std::env::var("LOKAI_QWEN4EXP_CUDA_QSA_GROWING_UNION_WORKSPACE_CANARY").as_deref(),
                Ok("1" | "true" | "on")),
            selected_prefix_cache_enabled: matches!(
                std::env::var("LOKAI_QWEN4EXP_CUDA_QSA_SELECTED_PREFIX_CACHE_CANARY"),
                Ok(value) if matches!(value.trim(), "1" | "true" | "on")
            ),
            indexed_wmma_streamed_scores_enabled: matches!(
                std::env::var("LOKAI_QWEN4EXP_CUDA_QSA_STREAMED_SCORE_TILES_CANARY"),
                Ok(value) if matches!(value.trim(), "1" | "true" | "on")
            ),
            indexed_wmma_vector8_scores_enabled: matches!(
                std::env::var("LOKAI_QWEN4EXP_CUDA_QSA_VECTOR8_SCORE_LOADS_CANARY"),
                Ok(value) if matches!(value.trim(), "1" | "true" | "on")
            ),
            host_kv_precision,
        })
    }

    /// All prefix readers/writers use this session's stream; no host staging
    /// or synchronization is introduced before the first ring overwrite.
    pub fn enqueue_host_kv_mirror(&self, request: Qwen4ExpHostKvMirrorRequest,
        stream_address: u64) -> Result<u64, String> {
        if stream_address != self.stream_address { return Err("qwen4exp_host_kv_mirror_stream_mismatch".into()); }
        if request.values == 0 || [request.key_cache_f32_device_address,
            request.value_cache_f32_device_address, request.host_key_cache_device_address,
            request.host_value_cache_device_address].contains(&0) {
            return Err("qwen4exp_host_kv_mirror_invalid_request".into());
        }
        let end = request.offset_values.checked_add(request.values)
            .ok_or("qwen4exp_host_kv_mirror_offset_overflow")?;
        end.checked_mul(4).ok_or("qwen4exp_host_kv_mirror_byte_overflow")?;
        let written_bytes = request.values.checked_mul(2 * self.host_kv_precision.bytes())
            .ok_or("qwen4exp_host_kv_mirror_byte_overflow")?;
        let mut key = request.key_cache_f32_device_address as usize as *const c_void;
        let mut value = request.value_cache_f32_device_address as usize as *const c_void;
        let mut host_key = request.host_key_cache_device_address as usize as *mut c_void;
        let mut host_value = request.host_value_cache_device_address as usize as *mut c_void;
        let mut offset = request.offset_values as u64;
        let mut values = request.values as u64;
        let mut args = [(&mut key as *mut *const c_void).cast(), (&mut value as *mut *const c_void).cast(),
            (&mut host_key as *mut *mut c_void).cast(), (&mut host_value as *mut *mut c_void).cast(),
            (&mut offset as *mut u64).cast(), (&mut values as *mut u64).cast()];
        unsafe { self.module.launch_function(self.functions.mirror_gpu_kv,
            [request.values.div_ceil(THREADS as usize).min(MAX_GRID_BLOCKS) as u32, 1, 1],
            [THREADS, 1, 1], 0, self.stream_address, &mut args)?; }
        Ok(written_bytes as u64)
    }

    pub fn execute(
        &mut self,
        request: Qwen4ExpSparseIndexedBf16GemmRequest,
    ) -> Result<Qwen4ExpSparseIndexedBf16GemmReceipt, String> {
        request.validate()?;
        let started = Instant::now();
        let layout = WorkspaceLayout::plan(
            1,
            request.heads,
            request.kv_heads,
            request.selection_capacity,
        )?;
        let workspace_allocated = self.ensure_workspace(layout.bytes)?;
        let workspace = self
            .workspace
            .as_ref()
            .ok_or_else(|| "qwen4exp_qsa_bf16_gemm_workspace_missing".to_string())?;
        let query_bf16 = pointer_at(workspace, layout.query_bf16)?;
        let workspace_packed_key_bf16 = pointer_at(workspace, layout.packed_key_bf16)?;
        let workspace_packed_value_bf16 =
            pointer_at(workspace, layout.packed_value_transposed_bf16)?;
        let scores_f32 = pointer_at(workspace, layout.scores_f32)?;
        let probabilities_bf16 = pointer_at(workspace, layout.probabilities_bf16)?;
        let grouped_output_f32 = pointer_at(workspace, layout.grouped_output_f32)?;

        let decode_hot_set_cache_enabled = request.decode_hot_set_cache_key != 0;
        if decode_hot_set_cache_enabled {
            match self
                .decode_hot_set_caches
                .get(&request.decode_hot_set_cache_key)
            {
                Some(cache)
                    if cache.selection_capacity != request.selection_capacity
                        || cache.kv_heads != request.kv_heads =>
                {
                    return Err("qwen4exp_qsa_decode_hot_set_cache_shape_changed".into());
                }
                Some(_) => {}
                None => {
                    self.decode_hot_set_caches.insert(
                        request.decode_hot_set_cache_key,
                        DecodeHotSetCache::allocate(request.selection_capacity, request.kv_heads)?,
                    );
                }
            }
        }
        let (
            decode_hot_set_cache_warm,
            previous_selected_count,
            previous_selected_ids,
            next_selected_ids,
            selected_previous_slots,
            previous_packed_key,
            previous_packed_value,
            packed_key_bf16,
            packed_value_bf16,
            decode_hot_set_cache_bytes,
        ) = if decode_hot_set_cache_enabled {
            let cache = self
                .decode_hot_set_caches
                .get(&request.decode_hot_set_cache_key)
                .expect("validated decode hot-set cache must remain present");
            let warm = cache.previous_selected_count != 0
                && cache
                    .previous_cache_rows_after
                    .checked_add(1)
                    .is_some_and(|rows| rows == request.logical_cache_rows_after);
            (
                warm,
                if warm {
                    cache.previous_selected_count
                } else {
                    0
                },
                cache.previous_selected_ids.pointer,
                cache.next_selected_ids.pointer,
                cache.selected_previous_slots.pointer,
                cache.previous_packed_key.pointer,
                cache.previous_packed_value.pointer,
                cache.next_packed_key.pointer,
                cache.next_packed_value.pointer,
                cache.bytes,
            )
        } else {
            (
                false,
                0,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                workspace_packed_key_bf16,
                workspace_packed_value_bf16,
                0,
            )
        };

        let tiled_decode_cache_gather =
            decode_hot_set_cache_enabled && self.tiled_decode_cache_gather_enabled
                && u32::try_from(request.kv_heads).is_ok_and(|heads| heads <= 65535);
        let head_decode_cache_gather = tiled_decode_cache_gather && self.head_decode_cache_gather_enabled
            && [previous_packed_key as usize, packed_key_bf16 as usize,
                request.host_key_cache_device_address as usize, request.host_value_cache_device_address as usize]
                .iter().all(|&addr| addr % 16 == 0);
        // Short sessions may grow past the GPU window. Materialize this
        // optional tier on the first eligible miss, not the first decode.
        let revisit_active = head_decode_cache_gather && self.revisit_slots > 0
            && self.host_kv_precision == Qwen4ExpHostKvPrecision::Bf16
            && request.host_key_cache_device_address != 0 && request.gpu_hot_start_row != 0
            && request.logical_cache_rows_after > self.revisit_slots
            && u32::try_from(request.logical_cache_rows_after).is_ok();
        let revisit = if revisit_active {
            let cache = self.decode_hot_set_caches.get_mut(&request.decode_hot_set_cache_key)
                .expect("head cache was allocated for this request");
            if cache.revisit.is_none() {
                cache.revisit = Some(RevisitCache::allocate(self.revisit_slots, request.kv_heads)?);
            }
            cache.revisit.as_ref()
        } else { None };
        let decode_hot_set_cache_bytes = decode_hot_set_cache_bytes
            .checked_add(revisit.map_or(0, RevisitCache::bytes))
            .ok_or_else(|| "qsa_revisit_size_overflow".to_string())?;
        let mut tags = std::ptr::null_mut::<c_void>();
        let mut winners = std::ptr::null_mut::<c_void>();
        let mut pairs = std::ptr::null_mut::<c_void>();
        let mut slots = 0u32;
        if let Some(cache) = revisit {
            tags = cache.tags.pointer;
            winners = cache.winners.pointer;
            pairs = cache.pairs.pointer;
            slots = cache.slots;
            if !decode_hot_set_cache_warm || cache.valid_after != request.logical_cache_rows_after - 1 {
                let stream = self.stream_address as usize as *mut c_void;
                unsafe {
                    zero_device_async(tags, cache.tags.bytes, stream, "qsa_revisit_cold")?;
                    zero_device_async(winners, cache.winners.bytes, stream, "qsa_revisit_nominations")?;
                }
            }
        }

        let query_values = request
            .heads
            .checked_mul(request.head_dim)
            .ok_or_else(|| "qwen4exp_qsa_bf16_gemm_query_values_overflow".to_string())?;
        let mut query = request.query_f32_device_address as usize as *const c_void;
        let mut packed_query = query_bf16;
        let mut query_values_u64 = query_values as u64;
        if decode_hot_set_cache_enabled {
            let mut selected_ids =
                request.selected_ids_u32_device_address as usize as *const c_void;
            let mut previous_ids = previous_selected_ids as *const c_void;
            let mut next_ids = next_selected_ids;
            let mut previous_slots = selected_previous_slots;
            let mut selected_count = request.selected_token_count as u64;
            let mut previous_count = previous_selected_count as u64;
            let mut hot_start = request.gpu_hot_start_row as u64;
            let mut generation = request.logical_cache_rows_after as u64;
            let mut query_args = [
                (&mut query as *mut *const c_void).cast::<c_void>(),
                (&mut packed_query as *mut *mut c_void).cast::<c_void>(),
                (&mut selected_ids as *mut *const c_void).cast::<c_void>(),
                (&mut previous_ids as *mut *const c_void).cast::<c_void>(),
                (&mut next_ids as *mut *mut c_void).cast::<c_void>(),
                (&mut previous_slots as *mut *mut c_void).cast::<c_void>(),
                (&mut query_values_u64 as *mut u64).cast::<c_void>(),
                (&mut selected_count as *mut u64).cast::<c_void>(),
                (&mut previous_count as *mut u64).cast::<c_void>(),
                (&mut winners as *mut *mut c_void).cast::<c_void>(),
                (&mut slots as *mut u32).cast::<c_void>(),
                (&mut hot_start as *mut u64).cast::<c_void>(),
                (&mut generation as *mut u64).cast::<c_void>(),
            ];
            let work = query_values.max(request.selected_token_count);
            unsafe {
                self.module.launch_function(
                    self.functions.pack_query_map_decode_cache,
                    [work.div_ceil(THREADS as usize) as u32, 1, 1],
                    [THREADS, 1, 1],
                    0,
                    self.stream_address,
                    &mut query_args,
                )?;
            }
        } else {
            let mut query_args = [
                (&mut query as *mut *const c_void).cast::<c_void>(),
                (&mut packed_query as *mut *mut c_void).cast::<c_void>(),
                (&mut query_values_u64 as *mut u64).cast::<c_void>(),
            ];
            unsafe {
                self.module.launch_function(
                    self.functions.pack_query,
                    [query_values.div_ceil(THREADS as usize) as u32, 1, 1],
                    [THREADS, 1, 1],
                    0,
                    self.stream_address,
                    &mut query_args,
                )?;
            }
        }

        let query_heads = request.heads / request.kv_heads;
        let mut key_cache = request.key_cache_f32_device_address as usize as *const c_void;
        let mut value_cache = request.value_cache_f32_device_address as usize as *const c_void;
        let mut host_key_cache =
            request.host_key_cache_device_address as usize as *const c_void;
        let mut host_value_cache =
            request.host_value_cache_device_address as usize as *const c_void;
        let mut physical_page_generations =
            request.physical_page_generations_u64_device_address as usize as *const c_void;
        let mut selected_ids = request.selected_ids_u32_device_address as usize as *const c_void;
        let mut packed_key = packed_key_bf16;
        let mut packed_value = packed_value_bf16;
        let mut selected_count = request.selected_token_count as u64;
        let mut heads = request.heads as u64;
        let mut kv_heads = request.kv_heads as u64;
        let mut head_dim = request.head_dim as u64;
        let mut gpu_hot_start_row = request.gpu_hot_start_row as u64;
        let mut gpu_cache_capacity_rows = request.gpu_cache_capacity_rows as u64;
        let mut physical_page_rows = request.physical_page_rows as u64;
        let gathered_values = request
            .kv_heads
            .checked_mul(request.selected_token_count)
            .and_then(|values| values.checked_mul(request.head_dim))
            .ok_or_else(|| "qwen4exp_qsa_bf16_gemm_gather_values_overflow".to_string())?;

        if decode_hot_set_cache_enabled {
            let mut previous_slots = selected_previous_slots as *const c_void;
            let mut previous_key = previous_packed_key as *const c_void;
            let mut previous_value = previous_packed_value as *const c_void;
            let mut previous_count = previous_selected_count as u64;
            let mut gather_args = [
                (&mut key_cache as *mut *const c_void).cast::<c_void>(),
                (&mut value_cache as *mut *const c_void).cast::<c_void>(),
                (&mut host_key_cache as *mut *const c_void).cast::<c_void>(),
                (&mut host_value_cache as *mut *const c_void).cast::<c_void>(),
                (&mut physical_page_generations as *mut *const c_void).cast::<c_void>(),
                (&mut selected_ids as *mut *const c_void).cast::<c_void>(),
                (&mut previous_slots as *mut *const c_void).cast::<c_void>(),
                (&mut previous_key as *mut *const c_void).cast::<c_void>(),
                (&mut previous_value as *mut *const c_void).cast::<c_void>(),
                (&mut packed_key as *mut *mut c_void).cast::<c_void>(),
                (&mut packed_value as *mut *mut c_void).cast::<c_void>(),
                (&mut selected_count as *mut u64).cast::<c_void>(),
                (&mut previous_count as *mut u64).cast::<c_void>(),
                (&mut kv_heads as *mut u64).cast::<c_void>(),
                (&mut head_dim as *mut u64).cast::<c_void>(),
                (&mut gpu_hot_start_row as *mut u64).cast::<c_void>(),
                (&mut gpu_cache_capacity_rows as *mut u64).cast::<c_void>(),
                (&mut physical_page_rows as *mut u64).cast::<c_void>(),
                (&mut tags as *mut *mut c_void).cast::<c_void>(),
                (&mut winners as *mut *mut c_void).cast::<c_void>(),
                (&mut pairs as *mut *mut c_void).cast::<c_void>(),
                (&mut slots as *mut u32).cast::<c_void>(),
            ];
            let (gather_function, gather_grid) = if head_decode_cache_gather
            {
                (if slots != 0 { self.functions.gather_kv_decode_cache_revisit }
                    else { self.functions.gather_kv_decode_cache_head },
                    [request.selected_token_count.div_ceil(32) as u32, 1, request.kv_heads as u32])
            } else if tiled_decode_cache_gather {
                (
                    if self.vector8_decode_cache_gather_enabled
                        && [previous_packed_key as usize, packed_key_bf16 as usize].iter().all(|&addr| addr % 16 == 0)
                    {
                        self.functions.gather_kv_decode_cache_vector8
                    } else {
                        self.functions.gather_kv_decode_cache_tiled
                    },
                    [
                        request.selected_token_count.div_ceil(32) as u32,
                        request.head_dim.div_ceil(32) as u32,
                        request.kv_heads as u32,
                    ],
                )
            } else {
                (
                    self.functions.gather_kv_decode_cache,
                    [gathered_values.div_ceil(THREADS as usize) as u32, 1, 1],
                )
            };
            unsafe {
                self.module.launch_function(
                    gather_function,
                    gather_grid,
                    [THREADS, 1, 1],
                    0,
                    self.stream_address,
                    if slots != 0 { &mut gather_args[..] } else { &mut gather_args[..18] },
                )?;
            }
        } else {
            let mut gather_args = [
                (&mut key_cache as *mut *const c_void).cast::<c_void>(),
                (&mut value_cache as *mut *const c_void).cast::<c_void>(),
                (&mut host_key_cache as *mut *const c_void).cast::<c_void>(),
                (&mut host_value_cache as *mut *const c_void).cast::<c_void>(),
                (&mut physical_page_generations as *mut *const c_void).cast::<c_void>(),
                (&mut selected_ids as *mut *const c_void).cast::<c_void>(),
                (&mut packed_key as *mut *mut c_void).cast::<c_void>(),
                (&mut packed_value as *mut *mut c_void).cast::<c_void>(),
                (&mut selected_count as *mut u64).cast::<c_void>(),
                (&mut kv_heads as *mut u64).cast::<c_void>(),
                (&mut head_dim as *mut u64).cast::<c_void>(),
                (&mut gpu_hot_start_row as *mut u64).cast::<c_void>(),
                (&mut gpu_cache_capacity_rows as *mut u64).cast::<c_void>(),
                (&mut physical_page_rows as *mut u64).cast::<c_void>(),
            ];
            unsafe {
                self.module.launch_function(
                    self.functions.gather_kv,
                    [gathered_values.div_ceil(THREADS as usize) as u32, 1, 1],
                    [THREADS, 1, 1],
                    0,
                    self.stream_address,
                    &mut gather_args,
                )?;
            }
        }

        if request.fused_pb1_attention {
            let mut fused_query = query_bf16 as *const c_void;
            let mut fused_key = packed_key_bf16 as *const c_void;
            let mut fused_value = packed_value_bf16 as *const c_void;
            let mut gate = request.gate_f32_device_address as usize as *const c_void;
            let mut output = request.output_f32_device_address as usize as *mut c_void;
            let mut fused_args = [
                (&mut fused_query as *mut *const c_void).cast::<c_void>(),
                (&mut fused_key as *mut *const c_void).cast::<c_void>(),
                (&mut fused_value as *mut *const c_void).cast::<c_void>(),
                (&mut gate as *mut *const c_void).cast::<c_void>(),
                (&mut output as *mut *mut c_void).cast::<c_void>(),
                (&mut heads as *mut u64).cast::<c_void>(),
                (&mut kv_heads as *mut u64).cast::<c_void>(),
                (&mut head_dim as *mut u64).cast::<c_void>(),
                (&mut selected_count as *mut u64).cast::<c_void>(),
            ];
            unsafe {
                self.module.launch_function(
                    self.functions.fused_pb1_attention,
                    [request.heads as u32, 1, 1],
                    [THREADS, 1, 1],
                    0,
                    self.stream_address,
                    &mut fused_args,
                )?;
            }
        } else {
            let query_stride = query_heads
                .checked_mul(request.head_dim)
                .ok_or_else(|| "qwen4exp_qsa_bf16_gemm_query_stride_overflow".to_string())?;
            let key_stride = request
                .selected_token_count
                .checked_mul(request.head_dim)
                .ok_or_else(|| "qwen4exp_qsa_bf16_gemm_key_stride_overflow".to_string())?;
            let scores_stride = query_heads
                .checked_mul(request.selected_token_count)
                .ok_or_else(|| "qwen4exp_qsa_bf16_gemm_scores_stride_overflow".to_string())?;
            self.projection
                .enqueue_strided_batched(CudaBf16StridedBatchedProjectionRequest {
                    input_bf16_device_address: query_bf16 as usize as u64,
                    weight_bf16_device_address: packed_key_bf16 as usize as u64,
                    output_f32_device_address: scores_f32 as usize as u64,
                    rows: query_heads,
                    input_size: request.head_dim,
                    output_size: request.selected_token_count,
                    input_stride_values: query_stride,
                    weight_stride_values: key_stride,
                    output_stride_values: scores_stride,
                    batch_count: request.kv_heads,
                })?;

            let mut scores = scores_f32;
            let mut probabilities = probabilities_bf16;
            let mut heads = request.heads as u64;
            let mut softmax_args = [
                (&mut scores as *mut *mut c_void).cast::<c_void>(),
                (&mut probabilities as *mut *mut c_void).cast::<c_void>(),
                (&mut heads as *mut u64).cast::<c_void>(),
                (&mut selected_count as *mut u64).cast::<c_void>(),
                (&mut head_dim as *mut u64).cast::<c_void>(),
            ];
            unsafe {
                self.module.launch_function(
                    self.functions.softmax,
                    [request.heads as u32, 1, 1],
                    [THREADS, 1, 1],
                    0,
                    self.stream_address,
                    &mut softmax_args,
                )?;
            }

            let value_stride = request
                .head_dim
                .checked_mul(request.selected_token_count)
                .ok_or_else(|| "qwen4exp_qsa_bf16_gemm_value_stride_overflow".to_string())?;
            let output_stride = query_heads
                .checked_mul(request.head_dim)
                .ok_or_else(|| "qwen4exp_qsa_bf16_gemm_output_stride_overflow".to_string())?;
            self.projection
                .enqueue_strided_batched(CudaBf16StridedBatchedProjectionRequest {
                    input_bf16_device_address: probabilities_bf16 as usize as u64,
                    weight_bf16_device_address: packed_value_bf16 as usize as u64,
                    output_f32_device_address: grouped_output_f32 as usize as u64,
                    rows: query_heads,
                    input_size: request.selected_token_count,
                    output_size: request.head_dim,
                    input_stride_values: scores_stride,
                    weight_stride_values: value_stride,
                    output_stride_values: output_stride,
                    batch_count: request.kv_heads,
                })?;

            let mut grouped_output = grouped_output_f32;
            let mut gate = request.gate_f32_device_address as usize as *const c_void;
            let mut output = request.output_f32_device_address as usize as *mut c_void;
            let mut scatter_args = [
                (&mut grouped_output as *mut *mut c_void).cast::<c_void>(),
                (&mut gate as *mut *const c_void).cast::<c_void>(),
                (&mut output as *mut *mut c_void).cast::<c_void>(),
                (&mut heads as *mut u64).cast::<c_void>(),
                (&mut kv_heads as *mut u64).cast::<c_void>(),
                (&mut head_dim as *mut u64).cast::<c_void>(),
            ];
            let output_values = request
                .heads
                .checked_mul(request.head_dim)
                .ok_or_else(|| "qwen4exp_qsa_bf16_gemm_output_values_overflow".to_string())?;
            unsafe {
                self.module.launch_function(
                    self.functions.gate_scatter,
                    [output_values.div_ceil(THREADS as usize) as u32, 1, 1],
                    [THREADS, 1, 1],
                    0,
                    self.stream_address,
                    &mut scatter_args,
                )?;
            }
        }
        if decode_hot_set_cache_enabled {
            let cache = self
                .decode_hot_set_caches
                .get_mut(&request.decode_hot_set_cache_key)
                .expect("validated decode hot-set cache must remain present");
            std::mem::swap(
                &mut cache.previous_selected_ids,
                &mut cache.next_selected_ids,
            );
            std::mem::swap(&mut cache.previous_packed_key, &mut cache.next_packed_key);
            std::mem::swap(
                &mut cache.previous_packed_value,
                &mut cache.next_packed_value,
            );
            cache.previous_selected_count = request.selected_token_count;
            cache.previous_cache_rows_after = request.logical_cache_rows_after;
            if let Some(tier) = cache.revisit.as_mut() {
                tier.valid_after = if revisit_active { request.logical_cache_rows_after } else { 0 };
            }
        }
        let kernel_launch_count = if request.fused_pb1_attention { 3 } else { 4 };
        let gemm_launch_count = if request.fused_pb1_attention { 0 } else { 2 };

        Ok(Qwen4ExpSparseIndexedBf16GemmReceipt {
            selected_token_count: request.selected_token_count,
            kernel_launch_count,
            gemm_launch_count,
            workspace_bytes: self.workspace_capacity_bytes as u64,
            workspace_allocated,
            decode_hot_set_cache_enabled,
            decode_hot_set_cache_warm,
            decode_hot_set_cache_bytes: decode_hot_set_cache_bytes as u64,
            tiled_decode_cache_gather,
            head_decode_cache_gather,
            fused_pb1_attention: request.fused_pb1_attention,
            exact_host_tail_enabled: request.host_key_cache_device_address != 0,
            physical_page_table_enabled: request.physical_page_generations_u64_device_address != 0,
            physical_page_rows: request.physical_page_rows,
            gpu_hot_start_row: request.gpu_hot_start_row,
            submission_elapsed_us: started.elapsed().as_micros().min(u64::MAX as u128) as u64,
            source_sha256: self.identity.source_sha256,
        })
    }

    pub fn execute_rows(
        &mut self,
        request: Qwen4ExpSparseIndexedBf16GemmRowsRequest,
    ) -> Result<Qwen4ExpSparseIndexedBf16GemmRowsReceipt, String> {
        self.execute_rows_with_host_kv(request, None)
    }

    pub fn execute_rows_with_host_kv(
        &mut self,
        request: Qwen4ExpSparseIndexedBf16GemmRowsRequest,
        host_kv: Option<(&CudaPinnedHostBuffer, &CudaPinnedHostBuffer)>,
    ) -> Result<Qwen4ExpSparseIndexedBf16GemmRowsReceipt, String> {
        if let Some((key, value)) = host_kv {
            if key.host_address() != request.host_key_cache_host_address
                || value.host_address() != request.host_value_cache_host_address
            {
                return Err("qwen4exp_qsa_host_prefix_owner_mismatch".into());
            }
        }
        request.validate()?;
        let started = Instant::now();
        let indexed_wmma = self.indexed_wmma_rows_enabled && request.host_tail_union_staging;
        let online_attention = self.online_attention_enabled && indexed_wmma;
        let selected_prefix = self.selected_prefix_cache_enabled && indexed_wmma;
        let populated_rows_valid = (request.rows..=request.logical_cache_capacity_rows)
            .contains(&request.logical_cache_rows_after);
        let union_capacity = if self.growing_union_workspace_enabled && populated_rows_valid {
            UnionWorkspaceLayout::capacity_for_populated_rows(request.logical_cache_rows_after,
                request.logical_cache_capacity_rows).unwrap_or(request.logical_cache_capacity_rows)
        } else {
            request.logical_cache_capacity_rows
        };
        let bulk_prefix = self.bulk_host_prefix_enabled && indexed_wmma && !selected_prefix
            && (!self.adaptive_bulk_host_prefix_enabled || {
                let reusable_rows = if self.staged_prefix_selected { 0 } else {
                    self.staged_host_prefix.map(|cached| cached.reusable_rows(request, union_capacity))
                        .unwrap_or(0)
                };
                bulk_prefix_within_selected_row_bound(request, reusable_rows)
            });
        let direct_prefix = bulk_prefix || selected_prefix;
        if direct_prefix && (self.host_kv_precision != Qwen4ExpHostKvPrecision::Bf16
            || request.host_key_cache_host_address == 0
            || request.host_value_cache_host_address == 0
            || request.logical_cache_rows_after < request.rows
            || request.logical_cache_rows_after > request.logical_cache_capacity_rows
            || request.host_prefix_revision == 0
            || request.host_prefix_unchanged_rows > request.logical_cache_rows_after)
        {
            return Err("qwen4exp_qsa_bulk_prefix_requires_valid_bf16_host_prefix".into());
        }
        let layout = if online_attention { WorkspaceLayout::plan_online(request.rows, request.heads)? }
        else { WorkspaceLayout::plan_with_indirection(
            request.rows,
            request.heads,
            request.kv_heads,
            request.selection_capacity,
            indexed_wmma,
        )? };
        let workspace_allocated = self.ensure_workspace(layout.bytes)?;
        let prefix_layout = direct_prefix.then(|| PrefixWorkspaceLayout::plan_with_flags(
            union_capacity, request.kv_heads, selected_prefix)).transpose()?;
        let direct_token_union = self.direct_token_union_enabled && !direct_prefix
            && request.host_tail_union_staging
            && populated_rows_valid
            && union_capacity <= request.rows.saturating_mul(request.selection_capacity);
        let union_layout = (request.host_tail_union_staging && !direct_prefix)
            .then(|| {
                UnionWorkspaceLayout::plan_with_token_map(
                    request.rows,
                    request.kv_heads,
                    request.selection_capacity,
                    union_capacity,
                    direct_token_union,
                )
            })
            .transpose()?;
        let union_workspace_allocated = if let Some(prefix_layout) = prefix_layout {
            self.ensure_union_workspace(prefix_layout.bytes)?
        } else if let Some(union_layout) = union_layout {
            self.ensure_union_workspace(union_layout.bytes)?
        } else {
            false
        };
        let workspace = self
            .workspace
            .as_ref()
            .ok_or_else(|| "qwen4exp_qsa_bf16_gemm_rows_workspace_missing".to_string())?;
        let query_bf16 = pointer_at(workspace, layout.query_bf16)?;
        let packed_key_bf16 = pointer_at(workspace, layout.packed_key_bf16)?;
        let packed_value_bf16 = pointer_at(workspace, layout.packed_value_transposed_bf16)?;
        let scores_f32 = pointer_at(workspace, layout.scores_f32)?;
        let probabilities_bf16 = pointer_at(workspace, layout.probabilities_bf16)?;
        let grouped_output_f32 = pointer_at(workspace, layout.grouped_output_f32)?;

        let row_heads = request
            .rows
            .checked_mul(request.heads)
            .ok_or_else(|| "qwen4exp_qsa_bf16_gemm_rows_head_count_overflow".to_string())?;
        let query_values = row_heads
            .checked_mul(request.head_dim)
            .ok_or_else(|| "qwen4exp_qsa_bf16_gemm_rows_query_values_overflow".to_string())?;
        let mut query = request.query_f32_device_address as usize as *const c_void;
        let mut packed_query = query_bf16;
        let mut query_values_u64 = query_values as u64;
        let mut query_args = [
            (&mut query as *mut *const c_void).cast::<c_void>(),
            (&mut packed_query as *mut *mut c_void).cast::<c_void>(),
            (&mut query_values_u64 as *mut u64).cast::<c_void>(),
        ];
        unsafe {
            self.module.launch_function(
                self.functions.pack_query,
                [query_values.div_ceil(THREADS as usize) as u32, 1, 1],
                [THREADS, 1, 1],
                0,
                self.stream_address,
                &mut query_args,
            )?;
        }

        let mut rows = request.rows as u64;
        let mut selection_capacity = request.selection_capacity as u64;
        let mut kv_heads = request.kv_heads as u64;
        let mut head_dim = request.head_dim as u64;
        let gathered_values = request
            .rows
            .checked_mul(request.kv_heads)
            .and_then(|values| values.checked_mul(request.selection_capacity))
            .and_then(|values| values.checked_mul(request.head_dim))
            .ok_or_else(|| "qwen4exp_qsa_bf16_gemm_rows_gather_values_overflow".to_string())?;
        let mut selected_counts =
            request.selected_count_u32_device_address as usize as *const c_void;
        let mut union_kernel_launch_count = 0u64;
        let mut selected_prefix_launch_count = 0u64;
        let mut indexed_sources = None;
        let mut host_prefix_bytes_copied = 0;
        if let Some(prefix_layout) = prefix_layout {
            let staging = self.union_workspace.as_ref()
                .ok_or_else(|| "qwen4exp_qsa_bulk_prefix_workspace_missing".to_string())?;
            let key = pointer_at(staging, prefix_layout.key)?;
            let value = pointer_at(staging, prefix_layout.value)?;
            let previous_rows = if self.staged_prefix_selected == selected_prefix {
                self.staged_host_prefix.map(|cached| cached.reusable_rows(request, union_capacity)).unwrap_or(0)
            } else { 0 };
            let offset = bytes(previous_rows, request.kv_heads * REQUIRED_HEAD_DIM, 2, "bulk_prefix_offset")?;
            let matrix_bytes = bytes(request.logical_cache_rows_after - previous_rows,
                request.kv_heads * REQUIRED_HEAD_DIM, 2, "bulk_prefix_copy")?;
            // The owning stream orders tiered KV writers before DMA and consumers.
            // CPU and mapped-device addresses are deliberately distinct contracts.
            self.staged_host_prefix = None;
            if selected_prefix {
                let valid_offset = prefix_layout.valid.expect("selected prefix flags must exist");
                let valid = pointer_at(staging, valid_offset)?;
                let invalid_bytes = (request.logical_cache_rows_after - previous_rows) * 4;
                if invalid_bytes != 0 { unsafe {
                    zero_device_async(valid.cast::<u8>().add(previous_rows * 4).cast(), invalid_bytes,
                        self.stream_address as usize as *mut c_void, "qsa_prefix_invalidate")?;
                } }
                self.enqueue_selected_prefix(request, valid, key, value)?;
                selected_prefix_launch_count = 1;
            } else if matrix_bytes != 0 {
                let stream = self.stream_address as usize as *mut c_void;
                if let Some((host_key, host_value)) = host_kv {
                    for (destination, source) in [(key, host_key), (value, host_value)] {
                        unsafe {
                            source.enqueue_device_range(destination, offset, matrix_bytes,
                                stream, "qsa_bulk_host_prefix")?;
                        }
                    }
                } else {
                    // The raw-address API is for singly registered ranges.
                    for (destination, source) in [(key, request.host_key_cache_host_address),
                        (value, request.host_value_cache_host_address)] {
                        unsafe {
                            copy_host_to_device_async(destination.cast::<u8>().add(offset).cast(),
                                (source as usize as *const u8).add(offset).cast(),
                                matrix_bytes, stream, "qsa_bulk_host_prefix")?;
                        }
                    }
                }
            }
            self.staged_host_prefix = Some(StagedHostPrefix {
                key: request.host_key_cache_host_address,
                value: request.host_value_cache_host_address, kv_heads: request.kv_heads,
                capacity: request.logical_cache_capacity_rows, revision: request.host_prefix_revision,
                storage_rows: union_capacity,
                rows: request.logical_cache_rows_after,
            });
            self.staged_prefix_selected = selected_prefix;
            host_prefix_bytes_copied = if selected_prefix { 0 } else { (matrix_bytes as u64).saturating_mul(2) };
            indexed_sources = Some((key, value,
                request.selected_ids_u32_device_address as usize as *mut c_void));
        } else if let Some(union_layout) = union_layout {
            self.staged_host_prefix = None;
            let union_workspace = self
                .union_workspace
                .as_ref()
                .ok_or_else(|| "qwen4exp_qsa_bf16_gemm_rows_union_workspace_missing".to_string())?;
            let unique_tokens = pointer_at(union_workspace, union_layout.unique_tokens_u32)?;
            let unique_count = pointer_at(union_workspace, union_layout.unique_count_u32)?;
            let selected_slots = pointer_at(union_workspace, union_layout.selected_slots_u32)?;
            let staged_key = pointer_at(union_workspace, union_layout.staged_key_bf16)?;
            let staged_value = pointer_at(union_workspace, union_layout.staged_value_bf16)?;
            if direct_token_union {
                self.launch_token_union(request, union_layout, union_workspace)?;
            } else {
                self.launch_hashed_union(request, union_layout, union_workspace)?;
            }

            let mut selected_slots_arg = selected_slots;
            let mut unique_tokens_arg = unique_tokens;
            let mut unique_count_arg = unique_count;

            let mut key_cache = request.key_cache_f32_device_address as usize as *const c_void;
            let mut value_cache = request.value_cache_f32_device_address as usize as *const c_void;
            let mut host_key_cache =
                request.host_key_cache_device_address as usize as *const c_void;
            let mut host_value_cache =
                request.host_value_cache_device_address as usize as *const c_void;
            let mut physical_page_generations =
                request.physical_page_generations_u64_device_address as usize as *const c_void;
            let mut staged_key_arg = staged_key;
            let mut staged_value_arg = staged_value;
            let mut gpu_hot_start_row = request.gpu_hot_start_row as u64;
            let mut gpu_cache_capacity_rows = request.gpu_cache_capacity_rows as u64;
            let mut physical_page_rows = request.physical_page_rows as u64;
            let mut stage_args = [
                (&mut key_cache as *mut *const c_void).cast::<c_void>(),
                (&mut value_cache as *mut *const c_void).cast::<c_void>(),
                (&mut host_key_cache as *mut *const c_void).cast::<c_void>(),
                (&mut host_value_cache as *mut *const c_void).cast::<c_void>(),
                (&mut physical_page_generations as *mut *const c_void).cast::<c_void>(),
                (&mut unique_tokens_arg as *mut *mut c_void).cast::<c_void>(),
                (&mut unique_count_arg as *mut *mut c_void).cast::<c_void>(),
                (&mut staged_key_arg as *mut *mut c_void).cast::<c_void>(),
                (&mut staged_value_arg as *mut *mut c_void).cast::<c_void>(),
                (&mut kv_heads as *mut u64).cast::<c_void>(),
                (&mut head_dim as *mut u64).cast::<c_void>(),
                (&mut gpu_hot_start_row as *mut u64).cast::<c_void>(),
                (&mut gpu_cache_capacity_rows as *mut u64).cast::<c_void>(),
                (&mut physical_page_rows as *mut u64).cast::<c_void>(),
            ];
            unsafe {
                self.module.launch_function(
                    if self.warp_union_staging_enabled && request.kv_heads == 2 {
                        self.functions.stage_selected_union_warp
                    } else { self.functions.stage_selected_union },
                    [MAX_GRID_BLOCKS as u32, 1, 1],
                    [THREADS, 1, 1],
                    0,
                    self.stream_address,
                    &mut stage_args,
                )?;
            }

            let mut packed_key = packed_key_bf16;
            let mut packed_value = packed_value_bf16;
            let mut gather_args = [
                (&mut staged_key_arg as *mut *mut c_void).cast::<c_void>(),
                (&mut staged_value_arg as *mut *mut c_void).cast::<c_void>(),
                (&mut selected_counts as *mut *const c_void).cast::<c_void>(),
                (&mut selected_slots_arg as *mut *mut c_void).cast::<c_void>(),
                (&mut packed_key as *mut *mut c_void).cast::<c_void>(),
                (&mut packed_value as *mut *mut c_void).cast::<c_void>(),
                (&mut rows as *mut u64).cast::<c_void>(),
                (&mut selection_capacity as *mut u64).cast::<c_void>(),
                (&mut kv_heads as *mut u64).cast::<c_void>(),
                (&mut head_dim as *mut u64).cast::<c_void>(),
            ];
            if indexed_wmma {
                indexed_sources = Some((staged_key, staged_value, selected_slots));
            } else {
                let tiled_union_gather = self.tiled_union_gather_enabled && request.rows >= 16;
                unsafe {
                    if tiled_union_gather {
                        let selected_tiles = request.selection_capacity.div_ceil(128);
                        let dim_tiles = request.head_dim.div_ceil(32);
                        let batches =
                            request.rows.checked_mul(request.kv_heads).ok_or_else(|| {
                                "qwen4exp_qsa_bf16_gemm_tiled_union_batches_overflow".to_string()
                            })?;
                        self.module.launch_function(
                            self.functions.gather_selected_union_rows_tiled,
                            [
                                u32::try_from(selected_tiles).map_err(|_| {
                                    "qwen4exp_qsa_bf16_gemm_tiled_union_selected_grid_overflow"
                                        .to_string()
                                })?,
                                u32::try_from(dim_tiles).map_err(|_| {
                                    "qwen4exp_qsa_bf16_gemm_tiled_union_dim_grid_overflow"
                                        .to_string()
                                })?,
                                u32::try_from(batches).map_err(|_| {
                                    "qwen4exp_qsa_bf16_gemm_tiled_union_batch_grid_overflow"
                                        .to_string()
                                })?,
                            ],
                            [THREADS, 1, 1],
                            0,
                            self.stream_address,
                            &mut gather_args,
                        )?;
                    } else {
                        self.module.launch_function(
                            self.functions.gather_selected_union_rows,
                            [
                                gathered_values
                                    .div_ceil(THREADS as usize)
                                    .min(MAX_GRID_BLOCKS) as u32,
                                1,
                                1,
                            ],
                            [THREADS, 1, 1],
                            0,
                            self.stream_address,
                            &mut gather_args,
                        )?;
                    }
                }
            }
            union_kernel_launch_count = (if direct_token_union { 4 } else { 5 }) + u64::from(!indexed_wmma);
        } else {
            let mut key_cache = request.key_cache_f32_device_address as usize as *const c_void;
            let mut value_cache = request.value_cache_f32_device_address as usize as *const c_void;
            let mut host_key_cache =
                request.host_key_cache_device_address as usize as *const c_void;
            let mut host_value_cache =
                request.host_value_cache_device_address as usize as *const c_void;
            let mut physical_page_generations =
                request.physical_page_generations_u64_device_address as usize as *const c_void;
            let mut selected_ids =
                request.selected_ids_u32_device_address as usize as *const c_void;
            let mut packed_key = packed_key_bf16;
            let mut packed_value = packed_value_bf16;
            let mut gpu_hot_start_row = request.gpu_hot_start_row as u64;
            let mut gpu_cache_capacity_rows = request.gpu_cache_capacity_rows as u64;
            let mut physical_page_rows = request.physical_page_rows as u64;
            let mut gather_args = [
                (&mut key_cache as *mut *const c_void).cast::<c_void>(),
                (&mut value_cache as *mut *const c_void).cast::<c_void>(),
                (&mut host_key_cache as *mut *const c_void).cast::<c_void>(),
                (&mut host_value_cache as *mut *const c_void).cast::<c_void>(),
                (&mut physical_page_generations as *mut *const c_void).cast::<c_void>(),
                (&mut selected_ids as *mut *const c_void).cast::<c_void>(),
                (&mut selected_counts as *mut *const c_void).cast::<c_void>(),
                (&mut packed_key as *mut *mut c_void).cast::<c_void>(),
                (&mut packed_value as *mut *mut c_void).cast::<c_void>(),
                (&mut rows as *mut u64).cast::<c_void>(),
                (&mut selection_capacity as *mut u64).cast::<c_void>(),
                (&mut kv_heads as *mut u64).cast::<c_void>(),
                (&mut head_dim as *mut u64).cast::<c_void>(),
                (&mut gpu_hot_start_row as *mut u64).cast::<c_void>(),
                (&mut gpu_cache_capacity_rows as *mut u64).cast::<c_void>(),
                (&mut physical_page_rows as *mut u64).cast::<c_void>(),
            ];
            unsafe {
                self.module.launch_function(
                    self.functions.gather_kv_rows,
                    [
                        gathered_values
                            .div_ceil(THREADS as usize)
                            .min(u32::MAX as usize) as u32,
                        1,
                        1,
                    ],
                    [THREADS, 1, 1],
                    0,
                    self.stream_address,
                    &mut gather_args,
                )?;
            }
        }

        if online_attention {
            let (key, value, slots) = indexed_sources.ok_or("cuda_online_qsa_indexed_sources_missing")?;
            let mut arguments = [query_bf16 as usize as u64, key as usize as u64,
                value as usize as u64, request.selected_count_u32_device_address, slots as usize as u64,
                grouped_output_f32 as usize as u64, request.rows as u64, request.heads as u64,
                request.kv_heads as u64, request.selection_capacity as u64, request.head_dim as u64];
            let mut args = arguments.each_mut().map(|v| (v as *mut u64).cast::<c_void>());
            let function = if self.online_attention_eight_heads_enabled && request.heads / request.kv_heads == 8 {
                self.functions.online_attention_eight_heads
            } else { self.functions.online_attention };
            unsafe { self.module.launch_function(function,
                [1,(request.heads/request.kv_heads).div_ceil(16) as u32,
                    (request.rows*request.kv_heads) as u32], [128,1,1],0,self.stream_address,&mut args)?; }
        } else {
        let query_heads = request.heads / request.kv_heads;
        let query_stride = query_heads
            .checked_mul(request.head_dim)
            .ok_or_else(|| "qwen4exp_qsa_bf16_gemm_rows_query_stride_overflow".to_string())?;
        let key_stride = request
            .selection_capacity
            .checked_mul(request.head_dim)
            .ok_or_else(|| "qwen4exp_qsa_bf16_gemm_rows_key_stride_overflow".to_string())?;
        let scores_stride = query_heads
            .checked_mul(request.selection_capacity)
            .ok_or_else(|| "qwen4exp_qsa_bf16_gemm_rows_scores_stride_overflow".to_string())?;
        let batch_count = request
            .rows
            .checked_mul(request.kv_heads)
            .ok_or_else(|| "qwen4exp_qsa_bf16_gemm_rows_batch_overflow".to_string())?;
        if let Some((staged_key, _, selected_slots)) = indexed_sources {
            self.enqueue_indexed_wmma_rows(
                request,
                query_bf16 as usize as u64,
                staged_key as usize as u64,
                selected_slots as usize as u64,
                scores_f32 as usize as u64,
                false,
            )?;
        } else {
            self.projection
                .enqueue_strided_batched(CudaBf16StridedBatchedProjectionRequest {
                    input_bf16_device_address: query_bf16 as usize as u64,
                    weight_bf16_device_address: packed_key_bf16 as usize as u64,
                    output_f32_device_address: scores_f32 as usize as u64,
                    rows: query_heads,
                    input_size: request.head_dim,
                    output_size: request.selection_capacity,
                    input_stride_values: query_stride,
                    weight_stride_values: key_stride,
                    output_stride_values: scores_stride,
                    batch_count,
                })?;
        }

        let mut scores = scores_f32;
        let mut probabilities = probabilities_bf16;
        let mut heads = request.heads as u64;
        let mut softmax_args = [
            (&mut scores as *mut *mut c_void).cast::<c_void>(),
            (&mut selected_counts as *mut *const c_void).cast::<c_void>(),
            (&mut probabilities as *mut *mut c_void).cast::<c_void>(),
            (&mut rows as *mut u64).cast::<c_void>(),
            (&mut heads as *mut u64).cast::<c_void>(),
            (&mut selection_capacity as *mut u64).cast::<c_void>(),
            (&mut head_dim as *mut u64).cast::<c_void>(),
        ];
        unsafe {
            self.module.launch_function(
                self.functions.softmax_rows,
                [row_heads as u32, 1, 1],
                [THREADS, 1, 1],
                0,
                self.stream_address,
                &mut softmax_args,
            )?;
        }

        let value_stride = request
            .head_dim
            .checked_mul(request.selection_capacity)
            .ok_or_else(|| "qwen4exp_qsa_bf16_gemm_rows_value_stride_overflow".to_string())?;
        let output_stride = query_heads
            .checked_mul(request.head_dim)
            .ok_or_else(|| "qwen4exp_qsa_bf16_gemm_rows_output_stride_overflow".to_string())?;
        if let Some((_, staged_value, selected_slots)) = indexed_sources {
            self.enqueue_indexed_wmma_rows(
                request,
                probabilities_bf16 as usize as u64,
                staged_value as usize as u64,
                selected_slots as usize as u64,
                grouped_output_f32 as usize as u64,
                true,
            )?;
        } else {
            self.projection
                .enqueue_strided_batched(CudaBf16StridedBatchedProjectionRequest {
                    input_bf16_device_address: probabilities_bf16 as usize as u64,
                    weight_bf16_device_address: packed_value_bf16 as usize as u64,
                    output_f32_device_address: grouped_output_f32 as usize as u64,
                    rows: query_heads,
                    input_size: request.selection_capacity,
                    output_size: request.head_dim,
                    input_stride_values: scores_stride,
                    weight_stride_values: value_stride,
                    output_stride_values: output_stride,
                    batch_count,
                })?;
        }

        }
        let mut grouped_output = grouped_output_f32;
        let mut gate = request.gate_f32_device_address as usize as *const c_void;
        let mut output = request.output_f32_device_address as usize as *mut c_void;
        let mut total_heads = row_heads as u64;
        let mut scatter_args = [
            (&mut grouped_output as *mut *mut c_void).cast::<c_void>(),
            (&mut gate as *mut *const c_void).cast::<c_void>(),
            (&mut output as *mut *mut c_void).cast::<c_void>(),
            (&mut total_heads as *mut u64).cast::<c_void>(),
            (&mut kv_heads as *mut u64).cast::<c_void>(),
            (&mut head_dim as *mut u64).cast::<c_void>(),
        ];
        let output_values = row_heads
            .checked_mul(request.head_dim)
            .ok_or_else(|| "qwen4exp_qsa_bf16_gemm_rows_output_values_overflow".to_string())?;
        unsafe {
            self.module.launch_function(
                self.functions.gate_scatter,
                [output_values.div_ceil(THREADS as usize) as u32, 1, 1],
                [THREADS, 1, 1],
                0,
                self.stream_address,
                &mut scatter_args,
            )?;
        }

        Ok(Qwen4ExpSparseIndexedBf16GemmRowsReceipt {
            rows: request.rows,
            selection_capacity: request.selection_capacity,
            kernel_launch_count: (if online_attention { 3 } else if indexed_wmma { 5 } else { 4 }) + union_kernel_launch_count + selected_prefix_launch_count,
            gemm_launch_count: if indexed_wmma { 0 } else { 2 },
            workspace_bytes: self
                .workspace_capacity_bytes
                .saturating_add(self.union_workspace_capacity_bytes)
                as u64,
            workspace_allocated: workspace_allocated || union_workspace_allocated,
            host_tail_union_staging: request.host_tail_union_staging && !direct_prefix,
            vectorized_union_staging: self.vectorized_union_staging_enabled
                && !(self.warp_union_staging_enabled && request.kv_heads == 2)
                && request.host_tail_union_staging && !direct_prefix,
            direct_token_union,
            warp_union_staging: self.warp_union_staging_enabled && request.kv_heads == 2
                && request.host_tail_union_staging && !direct_prefix,
            tiled_union_gather: self.tiled_union_gather_enabled
                && request.host_tail_union_staging
                && request.rows >= 16
                && !indexed_wmma,
            indexed_wmma,
            online_attention,
            online_attention_eight_heads: online_attention && self.online_attention_eight_heads_enabled
                && request.heads / request.kv_heads == 8,
            bulk_host_prefix_staging: bulk_prefix,
            selected_prefix_cache: selected_prefix,
            host_prefix_bytes_copied,
            union_workspace_bytes: self.union_workspace_capacity_bytes as u64,
            union_kernel_launch_count,
            submission_elapsed_us: started.elapsed().as_micros().min(u64::MAX as u128) as u64,
            source_sha256: self.identity.source_sha256,
        })
    }

    fn enqueue_selected_prefix(
        &self, request: Qwen4ExpSparseIndexedBf16GemmRowsRequest,
        valid: *mut c_void, key: *mut c_void, value: *mut c_void,
    ) -> Result<(), String> {
        let mut values = [request.key_cache_f32_device_address, request.value_cache_f32_device_address,
            request.host_key_cache_device_address, request.host_value_cache_device_address,
            request.physical_page_generations_u64_device_address, request.selected_ids_u32_device_address,
            request.selected_count_u32_device_address, valid as usize as u64,
            key as usize as u64, value as usize as u64, request.rows as u64,
            request.selection_capacity as u64, request.kv_heads as u64, request.head_dim as u64,
            request.gpu_hot_start_row as u64, request.gpu_cache_capacity_rows as u64,
            request.physical_page_rows as u64, request.logical_cache_rows_after as u64];
        let mut args = values.each_mut().map(|value| (value as *mut u64).cast::<c_void>());
        let occurrences = request.rows.checked_mul(request.selection_capacity)
            .ok_or_else(|| "qwen4exp_selected_prefix_occurrence_overflow".to_string())?;
        unsafe { self.module.launch_function(self.functions.stage_selected_prefix,
            [occurrences.div_ceil(4).min(MAX_GRID_BLOCKS) as u32, 1, 1], [128, 1, 1],
            0, self.stream_address, &mut args) }
    }

    fn enqueue_indexed_wmma_rows(
        &self,
        request: Qwen4ExpSparseIndexedBf16GemmRowsRequest,
        input: u64,
        staged: u64,
        slots: u64,
        output: u64,
        values: bool,
    ) -> Result<(), String> {
        let mut input = input;
        let mut staged = staged;
        let mut counts = request.selected_count_u32_device_address;
        let mut slots = slots;
        let mut output = output;
        let mut dimensions = [
            request.rows as u64,
            request.heads as u64,
            request.kv_heads as u64,
            request.selection_capacity as u64,
            request.head_dim as u64,
        ];
        let mut args = vec![
            (&mut input as *mut u64).cast::<c_void>(),
            (&mut staged as *mut u64).cast::<c_void>(),
            (&mut counts as *mut u64).cast::<c_void>(),
            (&mut slots as *mut u64).cast::<c_void>(),
            (&mut output as *mut u64).cast::<c_void>(),
        ];
        args.extend(
            dimensions
                .iter_mut()
                .map(|value| (value as *mut u64).cast::<c_void>()),
        );
        let grid = [
            u32::try_from(
                (if values {
                    request.head_dim
                } else {
                    request.selection_capacity
                })
                .div_ceil(64),
            )
            .map_err(|_| "qwen4exp_indexed_wmma_grid_x_overflow")?,
            u32::try_from((request.heads / request.kv_heads).div_ceil(16))
                .map_err(|_| "qwen4exp_indexed_wmma_grid_y_overflow")?,
            u32::try_from(
                request
                    .rows
                    .checked_mul(request.kv_heads)
                    .ok_or("qwen4exp_indexed_wmma_grid_z_overflow")?,
            )
            .map_err(|_| "qwen4exp_indexed_wmma_grid_z_overflow")?,
        ];
        unsafe {
            self.module.launch_function(
                if values {
                    self.functions.indexed_wmma_values
                } else if self.indexed_wmma_vector8_scores_enabled {
                    self.functions.indexed_wmma_vector8_scores
                } else if self.indexed_wmma_streamed_scores_enabled {
                    self.functions.indexed_wmma_streamed_scores
                } else {
                    self.functions.indexed_wmma_scores
                },
                grid,
                [128, 1, 1],
                0,
                self.stream_address,
                &mut args,
            )?;
        }
        Ok(())
    }

    pub fn enqueue_tiered_kv_append(
        &self,
        request: Qwen4ExpTieredKvAppendRequest,
    ) -> Result<Qwen4ExpTieredKvAppendReceipt, String> {
        request.validate()?;
        let mut projected_key = request.projected_key_f32_device_address as usize as *const c_void;
        let mut projected_value =
            request.projected_value_f32_device_address as usize as *const c_void;
        let mut key_norm = request.key_norm_f32_device_address as usize as *const c_void;
        let mut gpu_key_cache = request.gpu_key_cache_f32_device_address as usize as *mut c_void;
        let mut gpu_value_cache =
            request.gpu_value_cache_f32_device_address as usize as *mut c_void;
        let mut host_key_cache = request.host_key_cache_device_address as usize as *mut c_void;
        let mut host_value_cache =
            request.host_value_cache_device_address as usize as *mut c_void;
        let mut physical_page_generations =
            request.physical_page_generations_u64_device_address as usize as *mut c_void;
        let mut cache_rows_before = request.cache_rows_before as u64;
        let mut rows = request.rows as u64;
        let mut kv_heads = request.kv_heads as u64;
        let mut head_dim = request.head_dim as u64;
        let mut rope_dim = request.rope_dim as u64;
        let mut gpu_cache_capacity_rows = request.gpu_cache_capacity_rows as u64;
        let mut physical_page_rows = request.physical_page_rows as u64;
        let mut rope_theta = request.rope_theta;
        let mut epsilon = request.epsilon;
        let mut args = [
            (&mut projected_key as *mut *const c_void).cast::<c_void>(),
            (&mut projected_value as *mut *const c_void).cast::<c_void>(),
            (&mut key_norm as *mut *const c_void).cast::<c_void>(),
            (&mut gpu_key_cache as *mut *mut c_void).cast::<c_void>(),
            (&mut gpu_value_cache as *mut *mut c_void).cast::<c_void>(),
            (&mut host_key_cache as *mut *mut c_void).cast::<c_void>(),
            (&mut host_value_cache as *mut *mut c_void).cast::<c_void>(),
            (&mut physical_page_generations as *mut *mut c_void).cast::<c_void>(),
            (&mut cache_rows_before as *mut u64).cast::<c_void>(),
            (&mut rows as *mut u64).cast::<c_void>(),
            (&mut kv_heads as *mut u64).cast::<c_void>(),
            (&mut head_dim as *mut u64).cast::<c_void>(),
            (&mut rope_dim as *mut u64).cast::<c_void>(),
            (&mut gpu_cache_capacity_rows as *mut u64).cast::<c_void>(),
            (&mut physical_page_rows as *mut u64).cast::<c_void>(),
            (&mut rope_theta as *mut f32).cast::<c_void>(),
            (&mut epsilon as *mut f32).cast::<c_void>(),
        ];
        unsafe {
            self.module.launch_function(
                self.functions.append_tiered_kv,
                [(request.rows * request.kv_heads) as u32, 1, 1],
                [request.head_dim as u32, 1, 1],
                u32::try_from(request.head_dim * std::mem::size_of::<f32>())
                    .map_err(|_| "qwen4exp_qsa_tiered_kv_append_shared_bytes_overflow")?,
                self.stream_address,
                &mut args,
            )?;
        }
        let exact_host_bytes_written = request
            .rows
            .checked_mul(request.kv_heads)
            .and_then(|values| values.checked_mul(request.head_dim))
            .and_then(|values| values.checked_mul(2))
            .and_then(|values| values.checked_mul(self.host_kv_precision.bytes()))
            .ok_or_else(|| "qwen4exp_qsa_tiered_kv_append_byte_count_overflow".to_string())?;
        Ok(Qwen4ExpTieredKvAppendReceipt {
            cache_rows_after: request.cache_rows_before + request.rows,
            gpu_cache_capacity_rows: request.gpu_cache_capacity_rows,
            exact_host_bytes_written: exact_host_bytes_written as u64,
            physical_page_table_enabled: request.physical_page_generations_u64_device_address != 0,
            physical_page_rows: request.physical_page_rows,
            kernel_launch_count: 1,
        })
    }

    pub fn enqueue_mark_tiered_kv_pages(
        &self,
        request: Qwen4ExpTieredKvPageMarkRequest,
    ) -> Result<Qwen4ExpTieredKvPageMarkReceipt, String> {
        request.validate()?;
        let mut physical_page_generations =
            request.physical_page_generations_u64_device_address as usize as *mut c_void;
        let mut cache_rows_before = request.cache_rows_before as u64;
        let mut gpu_cache_capacity_rows = request.gpu_cache_capacity_rows as u64;
        let mut physical_page_rows = request.physical_page_rows as u64;
        let mut rows = request.rows as u64;
        let mut args = [
            (&mut physical_page_generations as *mut *mut c_void).cast::<c_void>(),
            (&mut cache_rows_before as *mut u64).cast::<c_void>(),
            (&mut gpu_cache_capacity_rows as *mut u64).cast::<c_void>(),
            (&mut physical_page_rows as *mut u64).cast::<c_void>(),
            (&mut rows as *mut u64).cast::<c_void>(),
        ];
        unsafe {
            self.module.launch_function(
                self.functions.mark_tiered_kv_pages,
                [request.rows.div_ceil(THREADS as usize) as u32, 1, 1],
                [THREADS, 1, 1],
                0,
                self.stream_address,
                &mut args,
            )?;
        }
        Ok(Qwen4ExpTieredKvPageMarkReceipt {
            marked_rows: request.rows,
            physical_page_rows: request.physical_page_rows,
            physical_page_count: request.gpu_cache_capacity_rows / request.physical_page_rows,
            kernel_launch_count: 1,
        })
    }

    fn ensure_workspace(&mut self, required_bytes: usize) -> Result<bool, String> {
        if self.workspace_capacity_bytes >= required_bytes && self.workspace.is_some() {
            return Ok(false);
        }
        if self.workspace.is_some() {
            // This scratch is overwritten by the next call, not persistent KV.
            // Retire its consumers before growth rather than requiring both
            // old and new large allocations to fit simultaneously.
            crate::qwen35_block_tail_runtime::synchronize_stream(self.stream_address,
                "qwen4exp_qsa_workspace_retire_before_growth")?;
            self.workspace = None;
            self.workspace_capacity_bytes = 0;
        }
        self.workspace = Some(allocate(required_bytes, "qwen4exp_qsa_bf16_gemm")?);
        self.workspace_capacity_bytes = required_bytes;
        Ok(true)
    }

    fn launch_token_union(&self, request: Qwen4ExpSparseIndexedBf16GemmRowsRequest,
        layout: UnionWorkspaceLayout, workspace: &DeviceAllocation) -> Result<(), String> {
        let mut token_to_slot = pointer_at(workspace, layout.token_to_slot_u32)?;
        let mut unique_tokens = pointer_at(workspace, layout.unique_tokens_u32)?;
        let mut unique_count = pointer_at(workspace, layout.unique_count_u32)?;
        let mut selected_slots = pointer_at(workspace, layout.selected_slots_u32)?;
        let mut selected_ids = request.selected_ids_u32_device_address as usize as *const c_void;
        let mut counts = request.selected_count_u32_device_address as usize as *const c_void;
        let mut rows = request.rows as u64;
        let mut selection_capacity = request.selection_capacity as u64;
        let mut token_capacity = request.logical_cache_rows_after as u64;
        let clear_blocks = request.logical_cache_rows_after.div_ceil(THREADS as usize).min(MAX_GRID_BLOCKS) as u32;
        let rows_blocks = layout.occurrence_capacity.div_ceil(THREADS as usize).min(MAX_GRID_BLOCKS) as u32;
        use std::ptr::from_mut as arg;
        unsafe {
            self.module.launch_function(self.functions.clear_token_union, [clear_blocks, 1, 1],
                [THREADS, 1, 1], 0, self.stream_address, &mut [
                    arg(&mut token_to_slot).cast(), arg(&mut unique_count).cast(), arg(&mut token_capacity).cast(),
                ])?;
            self.module.launch_function(self.functions.assign_token_union, [rows_blocks, 1, 1],
                [THREADS, 1, 1], 0, self.stream_address, &mut [
                    arg(&mut selected_ids).cast(), arg(&mut counts).cast(), arg(&mut token_to_slot).cast(),
                    arg(&mut unique_tokens).cast(), arg(&mut unique_count).cast(), arg(&mut rows).cast(),
                    arg(&mut selection_capacity).cast(), arg(&mut token_capacity).cast(),
                ])?;
            self.module.launch_function(self.functions.remap_token_union, [rows_blocks, 1, 1],
                [THREADS, 1, 1], 0, self.stream_address, &mut [
                    arg(&mut selected_ids).cast(), arg(&mut counts).cast(), arg(&mut token_to_slot).cast(),
                    arg(&mut selected_slots).cast(), arg(&mut rows).cast(), arg(&mut selection_capacity).cast(),
                    arg(&mut token_capacity).cast(),
                ])?;
        }
        Ok(())
    }

    fn launch_hashed_union(&self, request: Qwen4ExpSparseIndexedBf16GemmRowsRequest,
        layout: UnionWorkspaceLayout, workspace: &DeviceAllocation) -> Result<(), String> {
        let mut hash = pointer_at(workspace, layout.hash_entries_u64)?;
        let mut owner_tokens = pointer_at(workspace, layout.owner_tokens_u32)?;
        let mut selected_owners = pointer_at(workspace, layout.selected_owners_u32)?;
        let mut owner_to_unique = pointer_at(workspace, layout.owner_to_unique_u32)?;
        let mut unique_tokens = pointer_at(workspace, layout.unique_tokens_u32)?;
        let mut unique_count = pointer_at(workspace, layout.unique_count_u32)?;
        let mut selected_slots = pointer_at(workspace, layout.selected_slots_u32)?;
        let mut selected_ids = request.selected_ids_u32_device_address as usize as *const c_void;
        let mut counts = request.selected_count_u32_device_address as usize as *const c_void;
        let mut rows = request.rows as u64;
        let mut selection_capacity = request.selection_capacity as u64;
        let mut hash_capacity = layout.hash_capacity as u64;
        let mut occurrences = layout.occurrence_capacity as u64;
        let clear_blocks = layout.hash_capacity.max(layout.occurrence_capacity)
            .div_ceil(THREADS as usize).min(MAX_GRID_BLOCKS) as u32;
        let rows_blocks = layout.occurrence_capacity.div_ceil(THREADS as usize).min(MAX_GRID_BLOCKS) as u32;
        use std::ptr::from_mut as arg;
        unsafe {
            self.module.launch_function(self.functions.clear_selected_union, [clear_blocks, 1, 1],
                [THREADS, 1, 1], 0, self.stream_address, &mut [
                    arg(&mut hash).cast(), arg(&mut owner_tokens).cast(), arg(&mut unique_count).cast(),
                    arg(&mut hash_capacity).cast(), arg(&mut occurrences).cast(),
                ])?;
            self.module.launch_function(self.functions.build_selected_union, [rows_blocks, 1, 1],
                [THREADS, 1, 1], 0, self.stream_address, &mut [
                    arg(&mut selected_ids).cast(), arg(&mut counts).cast(), arg(&mut hash).cast(),
                    arg(&mut owner_tokens).cast(), arg(&mut selected_owners).cast(), arg(&mut rows).cast(),
                    arg(&mut selection_capacity).cast(), arg(&mut hash_capacity).cast(),
                ])?;
            self.module.launch_function(self.functions.compact_selected_union, [rows_blocks, 1, 1],
                [THREADS, 1, 1], 0, self.stream_address, &mut [
                    arg(&mut owner_tokens).cast(), arg(&mut owner_to_unique).cast(), arg(&mut unique_tokens).cast(),
                    arg(&mut unique_count).cast(), arg(&mut occurrences).cast(),
                ])?;
            self.module.launch_function(self.functions.remap_selected_union, [rows_blocks, 1, 1],
                [THREADS, 1, 1], 0, self.stream_address, &mut [
                    arg(&mut counts).cast(), arg(&mut selected_owners).cast(), arg(&mut owner_to_unique).cast(),
                    arg(&mut selected_slots).cast(), arg(&mut rows).cast(), arg(&mut selection_capacity).cast(),
                ])?;
        }
        Ok(())
    }

    fn ensure_union_workspace(&mut self, required_bytes: usize) -> Result<bool, String> {
        if self.union_workspace_capacity_bytes >= required_bytes && self.union_workspace.is_some() {
            return Ok(false);
        }
        if self.union_workspace.is_some() {
            crate::qwen35_block_tail_runtime::synchronize_stream(self.stream_address,
                "qwen4exp_qsa_union_retire_before_growth")?;
            self.union_workspace = None;
            self.union_workspace_capacity_bytes = 0;
            self.staged_host_prefix = None;
        }
        self.union_workspace = Some(allocate(required_bytes, "qwen4exp_qsa_bf16_gemm_union")?);
        self.staged_host_prefix = None;
        self.union_workspace_capacity_bytes = required_bytes;
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    #[cfg(target_os = "linux")]
    #[ignore = "requires exclusive CUDA device and NVRTC"]
    fn online_selected_attention_preserves_finite_outputs_and_tracks_reference() {
        use super::*;
        use crate::qwen35_block_tail_runtime::{copy_device_to_host, copy_host_to_device, synchronize_stream};
        fn upload<T>(values: &[T]) -> DeviceAllocation {
            let a = allocate(std::mem::size_of_val(values), "online_qsa_test").unwrap();
            copy_host_to_device(a.pointer, values.as_ptr().cast(), a.bytes, "online_qsa_upload").unwrap();
            a
        }
        fn data(count: usize, seed: usize, scale: f32) -> Vec<u16> {
            (0..count).map(|i| ((((i * seed % 521) as f32 - 260.0) * scale).to_bits() >> 16) as u16).collect()
        }
        let _context = upload(&[0f32]);
        let module = bind_bundled_cuda_module(CACHE_LABEL, SOURCE_NAME, "compute_86", SOURCE,
            CudaNvrtcMathMode::Default).unwrap();
        let unique = 3073;
        let key = upload(&data(unique * 2 * 256, 17, 0.001));
        let value = upload(&data(unique * 2 * 256, 59, 0.001));
        for (rows, heads, cap, scale) in [(1usize,16usize,65usize,0.001f32),
            (17,24,2051,0.008), (128,16,2051,0.001), (1024,16,2051,0.001), (4096,16,2051,0.001)] {
            let query = upload(&data(rows * heads * 256, 37, scale));
            let counts = upload(&(0..rows).map(|i| match i%7 {1=>0u32,2=>1,3=>cap as u32-1,_=>cap as u32}).collect::<Vec<_>>());
            let slots = upload(&(0..rows*cap).map(|i| ((i*127+19)%unique) as u32).collect::<Vec<_>>());
            let scores = upload(&vec![0f32;rows*heads*cap]);
            let probs = upload(&vec![0u16;rows*heads*cap]);
            let n = rows*heads*256;
            let mut reference = Vec::new();
            let mut online = Vec::new();
            let mut functions = vec![None, Some(ONLINE_ATTENTION), Some(ONLINE_ATTENTION_WARP_LOCAL),
                Some(ONLINE_ATTENTION_ASYNC_VALUE)];
            if heads / 2 == 8 { functions.push(Some(ONLINE_ATTENTION_EIGHT_HEADS)); }
            for function in functions {
                let output = upload(&vec![12345f32;n+16]);
                let mut times = Vec::new();
                for iteration in 0..8 {
                    let started = Instant::now();
                    if let Some(function) = function {
                        let mut args = [query.pointer as u64,key.pointer as u64,value.pointer as u64,
                            counts.pointer as u64,slots.pointer as u64,output.pointer as u64,
                            rows as u64,heads as u64,2,cap as u64,256];
                        let mut pointers = args.each_mut().map(|v| (v as *mut u64).cast::<c_void>());
                        unsafe { module.launch_function(module.required_function(function).unwrap(),
                            [1,(heads/2).div_ceil(16) as u32,(rows*2) as u32],[128,1,1],0,0,&mut pointers).unwrap(); }
                    } else {
                        for (function,input,weights,target,grid,threads) in [
                            (INDEXED_WMMA_VECTOR8_SCORES,query.pointer,key.pointer,scores.pointer,
                                [cap.div_ceil(64) as u32,(heads/2).div_ceil(16) as u32,(rows*2) as u32],128),
                            (INDEXED_WMMA_VALUES,probs.pointer,value.pointer,output.pointer,
                                [4,(heads/2).div_ceil(16) as u32,(rows*2) as u32],128)] {
                            if function==INDEXED_WMMA_VALUES {
                                let mut args = [scores.pointer as u64,counts.pointer as u64,probs.pointer as u64,
                                    rows as u64,heads as u64,cap as u64,256];
                                let mut pointers = args.each_mut().map(|v| (v as *mut u64).cast::<c_void>());
                                unsafe { module.launch_function(module.required_function(SOFTMAX_ROWS).unwrap(),
                                    [(rows*heads) as u32,1,1],[256,1,1],0,0,&mut pointers).unwrap(); }
                            }
                            let mut args = [input as u64,weights as u64,counts.pointer as u64,slots.pointer as u64,
                                target as u64,rows as u64,heads as u64,2,cap as u64,256];
                            let mut pointers = args.each_mut().map(|v| (v as *mut u64).cast::<c_void>());
                            unsafe { module.launch_function(module.required_function(function).unwrap(),
                                grid,[threads,1,1],0,0,&mut pointers).unwrap(); }
                        }
                    }
                    synchronize_stream(0,"online_qsa_test").unwrap();
                    if iteration>0 { times.push(started.elapsed().as_micros()); }
                }
                times.sort_unstable();
                let mut observed = vec![0f32;n+16];
                copy_device_to_host(observed.as_mut_ptr().cast(),output.pointer,output.bytes,"online_qsa_result").unwrap();
                assert!(observed[..n].iter().all(|v| v.is_finite() && *v!=12345.));
                assert!(observed[n..].iter().all(|v| *v==12345.));
                println!("online rows={rows} heads={heads} cap={cap} function={function:?} median_us={}",times[3]);
                if function == Some(ONLINE_ATTENTION_EIGHT_HEADS) {
                    for (index, actual) in observed[..n].iter().enumerate() {
                        let expected = f32::from_bits(online[index]);
                        assert!((actual - expected).abs() <= 2e-5 * (1.0 + expected.abs()),
                            "row/head/value {index}: {actual} != {expected}");
                    }
                } else if matches!(function, Some(ONLINE_ATTENTION_WARP_LOCAL | ONLINE_ATTENTION_ASYNC_VALUE)) {
                    assert!(observed.iter().map(|v| v.to_bits()).eq(online.iter().copied()));
                } else if function == Some(ONLINE_ATTENTION) {
                    online = observed.iter().map(|v| v.to_bits()).collect();
                    let (mut err,mut norm,mut max)=(0f64,0f64,0f32);
                    for (a,b) in observed[..n].iter().zip(&reference) {
                        let delta=(a-b).abs();err+=f64::from(delta).powi(2);norm+=f64::from(*b).powi(2);max=max.max(delta);
                    }
                    let relative=(err/norm.max(1e-30)).sqrt();
                    println!("online max_abs={max} relative_l2={relative}");
                    assert!(max<0.003 && relative<0.01);
                } else { reference=observed[..n].to_vec(); }
            }
        }
    }

    #[test]
    #[cfg(target_os = "linux")]
    #[ignore = "requires CUDA device and NVRTC"]
    fn vector8_loads_preserve_entire_score_and_value_buffers() {
        use super::*;
        use crate::qwen35_block_tail_runtime::{copy_device_to_host, copy_host_to_device, synchronize_stream};

        fn upload<T>(values: &[T]) -> DeviceAllocation {
            let allocation = allocate(std::mem::size_of_val(values), "vector8_scores_probe").unwrap();
            copy_host_to_device(allocation.pointer, values.as_ptr().cast(), allocation.bytes,
                "vector8_scores_upload").unwrap();
            allocation
        }
        fn bf16_values(count: usize, seed: usize) -> Vec<u16> {
            (0..count).map(|i| {
                let value = ((i * seed % 521) as f32 - 260.0) * 0.001;
                (value.to_bits() >> 16) as u16
            }).collect()
        }
        let _context = upload(&[0f32]);
        let module = bind_bundled_cuda_module(CACHE_LABEL, SOURCE_NAME, "compute_86", SOURCE,
            CudaNvrtcMathMode::Default).unwrap();
        let unique = 3073usize;
        let keys = upload(&bf16_values(unique * 2 * 256, 17));
        for (rows, heads, capacity) in [(1usize, 16usize, 65usize), (17, 24, 2051),
            (128, 16, 2051), (1024, 16, 2051)] {
            for values in [false, true] {
            let query = upload(&bf16_values(rows * heads * if values { capacity } else { 256 }, 37));
            let counts: Vec<u32> = (0..rows).map(|row| match row % 7 {
                1 => 0, 2 => 1, 3 => capacity as u32 - 1, _ => capacity as u32,
            }).collect();
            let counts = upload(&counts);
            let slots: Vec<u32> = (0..rows * capacity)
                .map(|index| ((index * 127 + 19) % unique) as u32).collect();
            let slots = upload(&slots);
            let output_values = rows * heads * if values { 256 } else { capacity };
            let sentinel = 12345.0f32;
            let mut reference = Vec::new();
            let functions = if values { [INDEXED_WMMA_VALUES,
                "lokai_qwen4exp_qsa_indexed_wmma_values_vector8_rows_bf16"] }
                else { [INDEXED_WMMA_SCORES, INDEXED_WMMA_VECTOR8_SCORES] };
            for function in functions {
                let output = upload(&vec![sentinel; output_values + 16]);
                let function_handle = module.required_function(function).unwrap();
                let mut arguments = [query.pointer as u64, keys.pointer as u64,
                    counts.pointer as u64, slots.pointer as u64, output.pointer as u64,
                    rows as u64, heads as u64, 2, capacity as u64, 256];
                let mut args = arguments.each_mut().map(|value| (value as *mut u64).cast::<c_void>());
                let mut timings = Vec::new();
                for iteration in 0..8 {
                    let started = Instant::now();
                    unsafe { module.launch_function(function_handle,
                        [(if values { 256usize } else { capacity }).div_ceil(64) as u32, (heads / 2).div_ceil(16) as u32,
                            (rows * 2) as u32], [128, 1, 1], 0, 0, &mut args).unwrap(); }
                    synchronize_stream(0, "vector8_scores_probe").unwrap();
                    if iteration > 0 { timings.push(started.elapsed().as_micros()); }
                }
                timings.sort_unstable();
                println!("rows={rows} heads={heads} capacity={capacity} function={function} median_us={}", timings[3]);
                let mut observed = vec![0f32; output_values + 16];
                copy_device_to_host(observed.as_mut_ptr().cast(), output.pointer, output.bytes,
                    "vector8_scores_result").unwrap();
                assert!(observed[..output_values].iter().all(|value| value.is_finite() && *value != sentinel));
                assert!(observed[output_values..].iter().all(|value| *value == sentinel));
                let bits: Vec<u32> = observed.into_iter().map(f32::to_bits).collect();
                if reference.is_empty() { reference = bits; } else { assert_eq!(bits, reference); }
            }
            }
        }
    }

    use super::{
        Qwen4ExpSparseIndexedBf16GemmRequest, Qwen4ExpSparseIndexedBf16GemmRowsRequest,
        Qwen4ExpTieredKvAppendRequest, Qwen4ExpTieredKvPageMarkRequest, UnionWorkspaceLayout,
        WorkspaceLayout,
    };

    #[test]
    fn host_kv_precision_is_explicit_and_has_a_distinct_program_identity() {
        use super::Qwen4ExpHostKvPrecision as P;
        assert_eq!(P::from_setting(None).unwrap(), P::F32);
        assert_eq!(P::from_setting(Some(" bf16 ")).unwrap(), P::Bf16);
        for value in ["", "q8", "q4", "fp16", "unknown"] {
            assert!(P::from_setting(Some(value)).is_err());
        }
        assert_eq!(P::F32.storage_bytes_from_f32(12_884_901_888).unwrap(), 12_884_901_888);
        assert_eq!(P::Bf16.storage_bytes_from_f32(12_884_901_888).unwrap(), 6_442_450_944);
        assert!(P::Bf16.storage_bytes_from_f32(7).is_err());
        assert_ne!(P::F32.kernel_source(), P::Bf16.kernel_source());
    }

    #[test]
    #[ignore = "requires an isolated CUDA device and NVRTC"]
    fn union_staging_large_mapped_bandwidth() {
        use super::*;
        use crate::qwen35_block_tail_runtime::{copy_device_to_host, copy_host_to_device, synchronize_stream};
        use crate::qwen36_dense_ffn_upload::CudaPinnedHostBuffer;
        const CAP: usize = 131_072;
        const GPU: usize = 32_768;
        const VALUES: usize = 512;
        const ROW_BYTES: usize = VALUES * 2;
        fn sample(i: usize, seed: usize) -> f32 { ((i * seed % 997) as f32 - 498.0) / 193.0 }
        fn bf16(x: f32) -> [u8; 2] {
            let bits = x.to_bits();
            ((bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) >> 16) as u16).to_le_bytes()
        }
        let mut host_key = CudaPinnedHostBuffer::allocate_mapped(CAP * ROW_BYTES).unwrap();
        let mut host_value = CudaPinnedHostBuffer::allocate_mapped(CAP * ROW_BYTES).unwrap();
        for (buffer, seed) in [(&mut host_key, 13), (&mut host_value, 17)] {
            for (i, value) in buffer.as_mut_slice().chunks_exact_mut(2).enumerate() {
                value.copy_from_slice(&bf16(sample(i, seed)));
            }
        }
        let upload = |bytes: &[u8]| {
            let allocation = allocate(bytes.len(), "union_bandwidth_source").unwrap();
            copy_host_to_device(allocation.pointer, bytes.as_ptr().cast(), bytes.len(), "union_bandwidth_upload").unwrap();
            allocation
        };
        let gpu_key = upload(&(VALUES * (CAP - GPU)..VALUES * CAP)
            .flat_map(|i| sample(i, 13).to_le_bytes()).collect::<Vec<_>>());
        let gpu_value = upload(&(VALUES * (CAP - GPU)..VALUES * CAP)
            .flat_map(|i| sample(i, 17).to_le_bytes()).collect::<Vec<_>>());
        let generations = upload(&(CAP - GPU..CAP).flat_map(|i| (i as u64).to_le_bytes()).collect::<Vec<_>>());
        let session = Qwen4ExpSparseIndexedBf16GemmSession::bind_with_host_precision(
            "compute_86", 0, Qwen4ExpHostKvPrecision::Bf16,
        ).unwrap();
        for count in [8_193usize, 65_537, 131_071] {
            let selected: Vec<u32> = (0..count).map(|i| ((i * 503) % CAP) as u32).collect();
            let ids = upload(&selected.iter().flat_map(|i| i.to_le_bytes()).collect::<Vec<_>>());
            let count_device = upload(&(count as u32).to_le_bytes());
            let bytes = count * ROW_BYTES;
            let staged_key = allocate(bytes, "union_bandwidth_key").unwrap();
            let staged_value = allocate(bytes, "union_bandwidth_value").unwrap();
            let mut expected = vec![0u8; bytes * 2];
            for (slot, &token) in selected.iter().enumerate() {
                let source = token as usize * ROW_BYTES;
                expected[slot * ROW_BYTES..(slot + 1) * ROW_BYTES]
                    .copy_from_slice(&host_key.as_slice()[source..source + ROW_BYTES]);
                expected[bytes + slot * ROW_BYTES..bytes + (slot + 1) * ROW_BYTES]
                    .copy_from_slice(&host_value.as_slice()[source..source + ROW_BYTES]);
            }
            for kernel in [STAGE_SELECTED_UNION, STAGE_SELECTED_UNION_VECTOR8, STAGE_SELECTED_UNION_WARP] {
                let mut addresses = [gpu_key.pointer as u64, gpu_value.pointer as u64,
                    host_key.mapped_device_address().unwrap(), host_value.mapped_device_address().unwrap(),
                    generations.pointer as u64, ids.pointer as u64, count_device.pointer as u64,
                    staged_key.pointer as u64, staged_value.pointer as u64];
                let mut geometry = [2u64, 256, (CAP - GPU) as u64, GPU as u64, 4];
                let mut args: Vec<*mut c_void> = addresses.iter_mut().chain(geometry.iter_mut())
                    .map(|value| (value as *mut u64).cast()).collect();
                let function = session.module.required_function(kernel).unwrap();
                let mut timings = Vec::new();
                for repeat in 0..6 {
                    let started = Instant::now();
                    unsafe { session.module.launch_function(function, [MAX_GRID_BLOCKS as u32, 1, 1],
                        [256, 1, 1], 0, 0, &mut args).unwrap(); }
                    synchronize_stream(0, "union_bandwidth_complete").unwrap();
                    if repeat > 0 { timings.push(started.elapsed().as_micros()); }
                }
                timings.sort_unstable();
                let mut actual = vec![0u8; bytes * 2];
                for (index, source) in [staged_key.pointer, staged_value.pointer].into_iter().enumerate() {
                    copy_device_to_host(actual[index * bytes..].as_mut_ptr().cast(), source,
                        bytes, "union_bandwidth_read").unwrap();
                }
                assert!(actual == expected, "full staged byte mismatch: {kernel}/{count}");
                let host_rows = selected.iter().filter(|&&token| (token as usize) < CAP - GPU).count();
                println!("union_stage_component count={count} kernel={kernel} median_us={} staged_bytes={} fixture_host_source_bytes={} exact_bytes=true",
                         timings[timings.len() / 2], bytes * 2, host_rows * ROW_BYTES * 2);
            }
        }
    }

    #[test]
    #[ignore = "requires an isolated CUDA device and NVRTC"]
    fn bf16_host_kv_matches_f32_attention_operands_and_outputs() {
        use super::*;
        use crate::qwen35_block_tail_runtime::{copy_device_to_host, copy_host_to_device, synchronize_stream};
        use crate::qwen36_dense_ffn_upload::CudaPinnedHostBuffer;
        const CAP: usize = 128;
        const VALID: usize = 97;
        const GPU: usize = 32;
        const KV: usize = 2;
        const DIM: usize = 256;
        const PREFIX: usize = 17;
        const HEADS: usize = 4;
        let upload = |bytes: &[u8]| {
            let allocation = allocate(bytes.len(), "host_kv_probe_source").unwrap();
            copy_host_to_device(allocation.pointer, bytes.as_ptr().cast(), bytes.len(), "host_kv_probe_upload").unwrap();
            allocation
        };
        let as_bytes = |values: &[f32]| values.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
        let keys: Vec<f32> = (0..VALID * KV * DIM).map(|i| ((i * 13 % 997) as f32 - 498.0) / 193.0).collect();
        let vals: Vec<f32> = (0..VALID * KV * DIM).map(|i| ((i * 17 % 991) as f32 - 495.0) / 191.0).collect();
        let key = upload(&as_bytes(&keys));
        let value = upload(&as_bytes(&vals));
        let norm = upload(&as_bytes(&vec![1.0; DIM]));
        let query = upload(&as_bytes(&(0..HEADS * DIM).map(|i| (i % 31) as f32 / 97.0).collect::<Vec<_>>()));
        let gate = upload(&as_bytes(&vec![0.0; HEADS * DIM]));
        let selected: Vec<u32> = vec![1, 2, 15, 17, 18, 32, 48, 64, 65, 72, 80, 90, 96];
        let ids = upload(&selected.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>());
        let mut cases = Vec::new();
        for precision in [Qwen4ExpHostKvPrecision::F32, Qwen4ExpHostKvPrecision::Bf16] {
            let session = Qwen4ExpSparseIndexedBf16GemmSession::bind_with_host_precision("compute_86", 0, precision).unwrap();
            let gpu_key = allocate(GPU * KV * DIM * 4, "host_kv_probe_gpu_key").unwrap();
            let gpu_value = allocate(GPU * KV * DIM * 4, "host_kv_probe_gpu_value").unwrap();
            for (allocation, data) in [(&gpu_key, &keys), (&gpu_value, &vals)] {
                copy_host_to_device(allocation.pointer, data.as_ptr().cast(), PREFIX * KV * DIM * 4,
                    "host_kv_probe_prefix").unwrap();
            }
            let host_key = CudaPinnedHostBuffer::allocate_mapped(CAP * KV * DIM * precision.bytes()).unwrap();
            let host_value = CudaPinnedHostBuffer::allocate_mapped(CAP * KV * DIM * precision.bytes()).unwrap();
            let generations = upload(&vec![255u8; GPU * 8]);
            let mirror = Qwen4ExpHostKvMirrorRequest {
                key_cache_f32_device_address: gpu_key.pointer as u64,
                value_cache_f32_device_address: gpu_value.pointer as u64,
                host_key_cache_device_address: host_key.mapped_device_address().unwrap(),
                host_value_cache_device_address: host_value.mapped_device_address().unwrap(),
                offset_values: 0, values: PREFIX * KV * DIM,
            };
            assert!(session.enqueue_host_kv_mirror(mirror, 1).is_err());
            assert_eq!(session.enqueue_host_kv_mirror(mirror, 0).unwrap(),
                (PREFIX * KV * DIM * 2 * precision.bytes()) as u64);
            session.enqueue_host_kv_mirror(Qwen4ExpHostKvMirrorRequest {
                offset_values: 3 * KV * DIM, values: 7 * KV * DIM, ..mirror
            }, 0).unwrap();
            for pos in (PREFIX..VALID).step_by(16) {
                let rows = 16.min(VALID - pos);
                let receipt = session.enqueue_tiered_kv_append(Qwen4ExpTieredKvAppendRequest {
                    projected_key_f32_device_address: key.pointer as u64 + (pos * KV * DIM * 4) as u64,
                    projected_value_f32_device_address: value.pointer as u64 + (pos * KV * DIM * 4) as u64,
                    key_norm_f32_device_address: norm.pointer as u64,
                    gpu_key_cache_f32_device_address: gpu_key.pointer as u64,
                    gpu_value_cache_f32_device_address: gpu_value.pointer as u64,
                    host_key_cache_device_address: host_key.mapped_device_address().unwrap(),
                    host_value_cache_device_address: host_value.mapped_device_address().unwrap(),
                    physical_page_generations_u64_device_address: generations.pointer as u64,
                    physical_page_rows: 4, cache_rows_before: pos, logical_cache_capacity_rows: CAP,
                    gpu_cache_capacity_rows: GPU, rows, kv_heads: KV, head_dim: DIM,
                    rope_dim: 64, rope_theta: 1_000_000.0, epsilon: 1e-6,
                }).unwrap();
                assert_eq!(receipt.exact_host_bytes_written, (rows * KV * DIM * 2 * precision.bytes()) as u64);
            }
            cases.push((session, gpu_key, gpu_value, host_key, host_value, generations));
        }
        synchronize_stream(0, "host_kv_probe_appended").unwrap();
        let unique_count = upload(&(selected.len() as u32).to_le_bytes());
        let union_bytes = selected.len() * KV * DIM * 2;
        for (session, gpu_key, gpu_value, host_key, host_value, generations) in &cases {
            let mut reference = None;
            for kernel in [STAGE_SELECTED_UNION, STAGE_SELECTED_UNION_VECTOR8, STAGE_SELECTED_UNION_WARP] {
                let staged_key = allocate(union_bytes, "union_stage_probe_key").unwrap();
                let staged_value = allocate(union_bytes, "union_stage_probe_value").unwrap();
                let mut addresses = [gpu_key.pointer as u64, gpu_value.pointer as u64,
                    host_key.mapped_device_address().unwrap(), host_value.mapped_device_address().unwrap(),
                    generations.pointer as u64, ids.pointer as u64, unique_count.pointer as u64,
                    staged_key.pointer as u64, staged_value.pointer as u64];
                let mut geometry = [KV as u64, DIM as u64, (VALID - GPU) as u64, GPU as u64, 4];
                let mut args: Vec<*mut c_void> = addresses.iter_mut().chain(geometry.iter_mut())
                    .map(|value| (value as *mut u64).cast()).collect();
                unsafe { session.module.launch_function(session.module.required_function(kernel).unwrap(),
                    [4, 1, 1], [256, 1, 1], 0, 0, &mut args).unwrap(); }
                synchronize_stream(0, "union_stage_probe").unwrap();
                let mut actual = vec![0u8; union_bytes * 2];
                for (index, source) in [staged_key.pointer, staged_value.pointer].into_iter().enumerate() {
                    copy_device_to_host(actual[index * union_bytes..].as_mut_ptr().cast(), source,
                        union_bytes, "union_stage_probe_read").unwrap();
                }
                if let Some(reference) = &reference { assert_eq!(&actual, reference, "{kernel}"); }
                else { reference = Some(actual); }
            }
        }
        for (session, gpu_key, gpu_value, host_key, host_value, generations) in &cases {
            const PREVIOUS: usize = 31;
            let previous = upload(&(0..KV * PREVIOUS * DIM)
                .flat_map(|i| ((i * 19 % 65536) as u16).to_le_bytes()).collect::<Vec<_>>());
            for count in [1usize, 31, 32, 33, 65, VALID] {
                let selection = upload(&(0..count).flat_map(|i| (i as u32).to_le_bytes()).collect::<Vec<_>>());
                let slots = upload(&(0..count).flat_map(|i| if i % 3 == 0 { u32::MAX }
                    else { (i % PREVIOUS) as u32 }.to_le_bytes()).collect::<Vec<_>>());
                let bytes = KV * count * DIM * 2;
                let next_key = allocate(bytes, "head_gather_test_key").unwrap();
                let next_value = allocate(bytes, "head_gather_test_value").unwrap();
                let mut reference = None;
                for kernel in [GATHER_KV_DECODE_CACHE, GATHER_KV_DECODE_CACHE_HEAD] {
                    let mut addresses = [gpu_key.pointer as u64, gpu_value.pointer as u64,
                        host_key.mapped_device_address().unwrap(), host_value.mapped_device_address().unwrap(),
                        generations.pointer as u64, selection.pointer as u64, slots.pointer as u64,
                        previous.pointer as u64, previous.pointer as u64,
                        next_key.pointer as u64, next_value.pointer as u64];
                    let mut geometry = [count as u64, PREVIOUS as u64, KV as u64, DIM as u64,
                        (VALID - GPU) as u64, GPU as u64, 4];
                    let mut args: Vec<*mut c_void> = addresses.iter_mut().chain(geometry.iter_mut())
                        .map(|value| (value as *mut u64).cast()).collect();
                    let grid = if kernel == GATHER_KV_DECODE_CACHE_HEAD {
                        [count.div_ceil(32) as u32, 1, KV as u32]
                    } else { [(KV * count * DIM).div_ceil(256) as u32, 1, 1] };
                    unsafe { session.module.launch_function(session.module.required_function(kernel).unwrap(),
                        grid, [256, 1, 1], 0, 0, &mut args).unwrap(); }
                    synchronize_stream(0, "head_gather_test_ready").unwrap();
                    let mut actual = vec![0u8; bytes * 2];
                    for (index, source) in [next_key.pointer, next_value.pointer].into_iter().enumerate() {
                        copy_device_to_host(actual[index * bytes..].as_mut_ptr().cast(), source,
                            bytes, "head_gather_test_read").unwrap();
                    }
                    if let Some(reference) = &reference { assert_eq!(&actual, reference, "count={count}"); }
                    else { reference = Some(actual); }
                }
            }
        }
        for field in [3, 4] {
            let f32 = if field == 3 { cases[0].3.as_slice() } else { cases[0].4.as_slice() };
            let bf16 = if field == 3 { cases[1].3.as_slice() } else { cases[1].4.as_slice() };
            for i in 0..VALID * KV * DIM {
                let bits = u32::from_le_bytes(f32[i * 4..i * 4 + 4].try_into().unwrap());
                let expected = (bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) >> 16) as u16;
                assert_eq!(u16::from_le_bytes(bf16[i * 2..i * 2 + 2].try_into().unwrap()), expected);
            }
        }
        let mut baseline = Vec::new();
        let next_selected: Vec<u32> = vec![1, 2, 5, 15, 17, 18, 32, 48, 64, 65, 72, 80, 90, 96];
        let next_ids = upload(&next_selected.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>());
        let mut warm_baseline = Vec::new();
        for (index, (session, gpu_key, gpu_value, host_key, host_value, generations)) in cases.iter_mut().enumerate() {
            for (round, (tiled, vector, head, cache_key, next)) in [(false, false, false, 0, false), (false, false, false, 0, true),
                (false, false, false, 42, false), (false, false, false, 42, true), (true, false, false, 43, false), (true, false, false, 43, true),
                (true, true, false, 44, false), (true, true, false, 44, true),
                (true, false, true, 45, false), (true, false, true, 45, true),
                (true, false, true, 46, false), (true, false, true, 46, true),
                (true, false, true, 46, false), (true, false, true, 46, true),
                (true, false, true, 47, false), (true, false, true, 47, true),
                (true, false, true, 47, false), (true, false, true, 47, true),
                (true, false, true, 47, false)]
                .into_iter().enumerate()
            {
                session.tiled_decode_cache_gather_enabled = tiled;
                session.vector8_decode_cache_gather_enabled = vector;
                session.head_decode_cache_gather_enabled = head;
                if cache_key == 46 {
                    // The first call is below the selected-cache threshold.
                    // The next call must arm it even on an already warm owner.
                    session.revisit_slots = if round == 10 { 128 } else { 8 };
                }
                if cache_key == 47 { session.revisit_slots = 64; }
                let output = allocate(HEADS * DIM * 4, "host_kv_probe_decode_output").unwrap();
                let receipt = session.execute(Qwen4ExpSparseIndexedBf16GemmRequest {
                    query_f32_device_address: query.pointer as u64, gate_f32_device_address: gate.pointer as u64,
                    key_cache_f32_device_address: gpu_key.pointer as u64, value_cache_f32_device_address: gpu_value.pointer as u64,
                    host_key_cache_device_address: host_key.mapped_device_address().unwrap(),
                    host_value_cache_device_address: host_value.mapped_device_address().unwrap(),
                    physical_page_generations_u64_device_address: generations.pointer as u64, physical_page_rows: 4,
                    gpu_hot_start_row: VALID - GPU, gpu_cache_capacity_rows: GPU,
                    selected_ids_u32_device_address: if next { next_ids.pointer } else { ids.pointer } as u64,
                    output_f32_device_address: output.pointer as u64,
                    heads: HEADS, kv_heads: KV, head_dim: DIM,
                    selected_token_count: if next { next_selected.len() } else { selected.len() },
                    selection_capacity: 19, decode_hot_set_cache_key: cache_key,
                    logical_cache_rows_after: VALID + if cache_key == 46 { round - 10 }
                        else if cache_key == 47 && round < 18 { round - 14 }
                        else { usize::from(next) },
                    fused_pb1_attention: false,
                }).unwrap();
                assert_eq!(receipt.tiled_decode_cache_gather, tiled);
                assert_eq!(receipt.head_decode_cache_gather, tiled && head);
                let continuous = matches!(round, 11..=13 | 15..=17);
                assert_eq!(receipt.decode_hot_set_cache_warm, (next && cache_key != 0) || continuous);
                if cache_key >= 46 {
                    let expected_active = index == 1 && round != 10;
                    assert_eq!(session.revisit_bytes() > 0, expected_active);
                    let cache = &session.decode_hot_set_caches[&cache_key];
                    assert_eq!(cache.revisit.is_some(), expected_active);
                    if let Some(tier) = &cache.revisit {
                        assert_eq!(tier.valid_after, cache.previous_cache_rows_after);
                    }
                }
                synchronize_stream(0, "host_kv_probe_decode").unwrap();
                let mut observed = vec![0u8; output.bytes];
                copy_device_to_host(observed.as_mut_ptr().cast(), output.pointer, output.bytes, "host_kv_probe_result").unwrap();
                let expected = if next { &mut warm_baseline } else { &mut baseline };
                if round < 2 && index == 0 { *expected = observed; }
                else { assert_eq!(&observed, expected); }
            }
        }
        let rows = 17;
        let capacity = 19;
        let counts: Vec<u32> = (0..rows).map(|row| (selected.len() - row % 4) as u32).collect();
        let mut padded_ids = vec![0u32; rows * capacity];
        for row in 0..rows {
            let count = counts[row] as usize;
            padded_ids[row * capacity..row * capacity + count].copy_from_slice(&selected[..count]);
        }
        let row_ids = upload(&padded_ids.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>());
        let row_counts = upload(&counts.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>());
        let row_query = upload(&as_bytes(&(0..rows * HEADS * DIM).map(|i| (i % 43) as f32 / 107.0).collect::<Vec<_>>()));
        let row_gate = upload(&as_bytes(&vec![0.0; rows * HEADS * DIM]));
        for (mode, (union, tiled, indexed, bulk)) in [(false, false, false, false), (true, false, false, false),
            (true, true, false, false), (true, false, true, false), (true, false, true, true),
            (true, false, true, true), (true, false, true, true),
            (true, false, true, true)].into_iter().enumerate() {
            let mut reference = Vec::new();
            for (index, (session, gpu_key, gpu_value, host_key, host_value, generations)) in cases.iter_mut().enumerate() {
                session.tiled_union_gather_enabled = tiled;
                session.indexed_wmma_rows_enabled = indexed;
                session.direct_token_union_enabled = union && !bulk && index == 1;
                session.bulk_host_prefix_enabled = bulk && index == 1;
                session.selected_prefix_cache_enabled = mode >= 6 && index == 1;
                let output = allocate(rows * HEADS * DIM * 4, "host_kv_probe_prompt_output").unwrap();
                if bulk {
                    let pos = VALID - 1;
                    let changed = vec![3.25f32 + mode as f32; KV * DIM];
                    copy_host_to_device(unsafe { value.pointer.cast::<u8>().add(pos * KV * DIM * 4) }.cast(),
                        changed.as_ptr().cast(), changed.len() * 4, "host_kv_probe_change").unwrap();
                    // Deliberately no CPU synchronization between the mapped-host
                    // producer and the DMA consumer on the owning stream.
                    session.enqueue_tiered_kv_append(Qwen4ExpTieredKvAppendRequest {
                        projected_key_f32_device_address: key.pointer as u64 + (pos * KV * DIM * 4) as u64,
                        projected_value_f32_device_address: value.pointer as u64 + (pos * KV * DIM * 4) as u64,
                        key_norm_f32_device_address: norm.pointer as u64,
                        gpu_key_cache_f32_device_address: gpu_key.pointer as u64,
                        gpu_value_cache_f32_device_address: gpu_value.pointer as u64,
                        host_key_cache_device_address: host_key.mapped_device_address().unwrap(),
                        host_value_cache_device_address: host_value.mapped_device_address().unwrap(),
                        physical_page_generations_u64_device_address: generations.pointer as u64,
                        physical_page_rows: 4, cache_rows_before: pos, logical_cache_capacity_rows: CAP,
                        gpu_cache_capacity_rows: GPU, rows: 1, kv_heads: KV, head_dim: DIM,
                        rope_dim: 64, rope_theta: 1_000_000.0, epsilon: 1e-6,
                    }).unwrap();
                }
                let request = Qwen4ExpSparseIndexedBf16GemmRowsRequest {
                    query_f32_device_address: row_query.pointer as u64, gate_f32_device_address: row_gate.pointer as u64,
                    key_cache_f32_device_address: gpu_key.pointer as u64, value_cache_f32_device_address: gpu_value.pointer as u64,
                    host_key_cache_device_address: host_key.mapped_device_address().unwrap(),
                    host_value_cache_device_address: host_value.mapped_device_address().unwrap(),
                    host_key_cache_host_address: host_key.host_address() as usize as u64,
                    host_value_cache_host_address: host_value.host_address() as usize as u64,
                    logical_cache_rows_after: VALID,
                    host_prefix_revision: mode as u64 + 1,
                    host_prefix_unchanged_rows: VALID - 1,
                    physical_page_generations_u64_device_address: generations.pointer as u64, physical_page_rows: 4,
                    gpu_hot_start_row: VALID - GPU, gpu_cache_capacity_rows: GPU,
                    selected_ids_u32_device_address: row_ids.pointer as u64,
                    selected_count_u32_device_address: row_counts.pointer as u64,
                    output_f32_device_address: output.pointer as u64,
                    rows, heads: HEADS, kv_heads: KV, head_dim: DIM, selection_capacity: capacity,
                    logical_cache_capacity_rows: CAP, host_tail_union_staging: union,
                };
                let receipt = session.execute_rows(request).unwrap();
                assert_eq!(receipt.direct_token_union, union && !bulk && index == 1);
                if receipt.direct_token_union {
                    assert_eq!(receipt.union_kernel_launch_count, if indexed { 4 } else { 5 });
                    let layout = super::UnionWorkspaceLayout::plan_with_token_map(rows, KV, capacity, CAP, true).unwrap();
                    let workspace = session.union_workspace.as_ref().unwrap();
                    synchronize_stream(0, "token_union_probe").unwrap();
                    let mut unique_count = 0u32;
                    copy_device_to_host((&mut unique_count as *mut u32).cast(),
                        super::pointer_at(workspace, layout.unique_count_u32).unwrap(), 4, "token_union_count").unwrap();
                    assert_eq!(unique_count as usize, selected.len());
                }
                assert_eq!(receipt.bulk_host_prefix_staging, bulk && index == 1 && mode < 6);
                assert_eq!(receipt.selected_prefix_cache, mode >= 6 && index == 1);
                assert_eq!(receipt.host_prefix_bytes_copied,
                    if bulk && index == 1 && mode < 6 { (if mode == 4 { VALID } else { 1 } * KV * DIM * 4) as u64 } else { 0 });
                if bulk && index == 1 {
                    assert!(session.execute_rows(Qwen4ExpSparseIndexedBf16GemmRowsRequest {
                        host_key_cache_host_address: 0, ..request
                    }).is_err());
                    assert!(session.execute_rows(Qwen4ExpSparseIndexedBf16GemmRowsRequest {
                        logical_cache_rows_after: CAP + 1, ..request
                    }).is_err());
                    assert_eq!(session.execute_rows(request).unwrap().host_prefix_bytes_copied, 0);
                }
                synchronize_stream(0, "host_kv_probe_prompt").unwrap();
                let mut observed = vec![0u8; output.bytes];
                copy_device_to_host(observed.as_mut_ptr().cast(), output.pointer, output.bytes, "host_kv_probe_prompt_result").unwrap();
                if mode >= 6 && index == 1 {
                    let layout = super::PrefixWorkspaceLayout::plan_with_flags(CAP, KV, true).unwrap();
                    let pointer = super::pointer_at(session.union_workspace.as_ref().unwrap(), layout.valid.unwrap()).unwrap();
                    let mut flags = vec![0u32; VALID];
                    copy_device_to_host(flags.as_mut_ptr().cast(), pointer, VALID * 4, "selected_prefix_validity").unwrap();
                    for (token, flag) in flags.into_iter().enumerate() {
                        assert_eq!(flag, u32::from(selected.contains(&(token as u32))));
                    }
                }
                if index == 0 { reference = observed; } else {
                    assert_eq!(observed, reference, "union={union},tiled={tiled},indexed={indexed},bulk={bulk}");
                }
                if (mode == 5 || mode == 7) && index == 1 {
                    session.rearm_independent_work_after_stream_sync();
                    assert_eq!(session.execute_rows(request).unwrap().host_prefix_bytes_copied,
                        if mode == 5 { (VALID * KV * DIM * 4) as u64 } else { 0 });
                    synchronize_stream(0, "host_kv_probe_rearmed").unwrap();
                }
            }
        }
    }

    fn request() -> Qwen4ExpSparseIndexedBf16GemmRequest {
        Qwen4ExpSparseIndexedBf16GemmRequest {
            query_f32_device_address: 1,
            gate_f32_device_address: 2,
            key_cache_f32_device_address: 3,
            value_cache_f32_device_address: 4,
            host_key_cache_device_address: 0,
            host_value_cache_device_address: 0,
            physical_page_generations_u64_device_address: 0,
            physical_page_rows: 0,
            gpu_hot_start_row: 0,
            gpu_cache_capacity_rows: 4_096,
            selected_ids_u32_device_address: 5,
            output_f32_device_address: 6,
            heads: 24,
            kv_heads: 2,
            head_dim: 256,
            selected_token_count: 2_048,
            selection_capacity: 2_051,
            decode_hot_set_cache_key: 0,
            logical_cache_rows_after: 0,
            fused_pb1_attention: false,
        }
    }

    #[test]
    fn revisit_geometry_is_explicit_and_power_of_two() {
        assert_eq!(super::revisit_slots(None), Ok(0));
        assert_eq!(super::revisit_slots(Some("0")), Ok(0));
        assert_eq!(super::revisit_slots(Some("4096")), Ok(4096));
        for bad in ["7", "-2", "2147483649", "invalid"] {
            assert!(super::revisit_slots(Some(bad)).is_err());
        }
    }

    #[test]
    fn workspace_is_bounded_by_selected_hot_set() {
        let layout = WorkspaceLayout::plan(1, 24, 2, 2_051).unwrap();
        assert!(layout.bytes < 6 * 1024 * 1024);
    }

    #[test]
    fn indexed_rows_do_not_allocate_per_query_kv_copies() {
        for rows in [1, 33, 128, 512] {
            let old = WorkspaceLayout::plan(rows, 24, 2, 2_051).unwrap();
            let indexed = WorkspaceLayout::plan_with_indirection(rows, 24, 2, 2_051, true).unwrap();
            let avoided = rows * 2 * 2_051 * super::REQUIRED_HEAD_DIM * 4;
            assert!(old.bytes - indexed.bytes >= avoided - 2 * super::WORKSPACE_ALIGNMENT);
            assert_eq!(
                indexed.packed_key_bf16,
                indexed.packed_value_transposed_bf16
            );
            assert_eq!(indexed.packed_key_bf16, indexed.scores_f32);
        }
    }

    #[test]
    fn workspace_rejects_unbounded_selection() {
        assert!(WorkspaceLayout::plan(1, 24, 4, 4_097).is_err());
    }

    #[test]
    fn bulk_prefix_workspace_has_only_two_bf16_matrices() {
        let layout = super::PrefixWorkspaceLayout::plan(262_144, 2).unwrap();
        assert_eq!(layout.key, 0);
        assert_eq!(layout.value, 262_144 * 2 * 256 * 2);
        assert_eq!(layout.bytes, 262_144 * 2 * 256 * 4);
        assert!(super::PrefixWorkspaceLayout::plan(0, 2).is_err());
        assert!(super::PrefixWorkspaceLayout::plan(128, 0).is_err());
        assert!(super::PrefixWorkspaceLayout::plan(128, usize::MAX).is_err());
    }

    #[test]
    fn row_batched_workspace_and_request_remain_bounded() {
        let layout = WorkspaceLayout::plan(128, 16, 2, 2_051).unwrap();
        assert!(layout.bytes < 600 * 1024 * 1024);
        rows_request().validate().unwrap();
    }

    fn rows_request() -> Qwen4ExpSparseIndexedBf16GemmRowsRequest {
        Qwen4ExpSparseIndexedBf16GemmRowsRequest {
            query_f32_device_address: 1,
            gate_f32_device_address: 2,
            key_cache_f32_device_address: 3,
            value_cache_f32_device_address: 4,
            host_key_cache_device_address: 0,
            host_value_cache_device_address: 0,
            host_key_cache_host_address: 0,
            host_value_cache_host_address: 0,
            logical_cache_rows_after: 128,
            host_prefix_revision: 0,
            host_prefix_unchanged_rows: 0,
            physical_page_generations_u64_device_address: 0,
            physical_page_rows: 0,
            gpu_hot_start_row: 0,
            selected_ids_u32_device_address: 5,
            selected_count_u32_device_address: 6,
            output_f32_device_address: 7,
            rows: 128,
            heads: 16,
            kv_heads: 2,
            head_dim: 256,
            selection_capacity: 2_051,
            gpu_cache_capacity_rows: 16_384,
            logical_cache_capacity_rows: 16_384,
            host_tail_union_staging: false,
        }
    }

    #[test]
    fn bulk_prefix_reuse_requires_source_geometry_and_write_identity() {
        let request = Qwen4ExpSparseIndexedBf16GemmRowsRequest {
            host_key_cache_host_address: 64, host_value_cache_host_address: 128,
            logical_cache_rows_after: 1024, host_prefix_revision: 7,
            host_prefix_unchanged_rows: 800, ..rows_request()
        };
        let cached = super::StagedHostPrefix {
            key: 64, value: 128, kv_heads: 2, capacity: 16384, storage_rows: 4096, revision: 7, rows: 900,
        };
        assert_eq!(cached.reusable_rows(request, 4096), 900);
        assert_eq!(cached.reusable_rows(request, 8192), 0);
        assert_eq!(cached.reusable_rows(Qwen4ExpSparseIndexedBf16GemmRowsRequest {
            host_prefix_revision: 8, ..request
        }, 4096), 800);
        assert_eq!(cached.reusable_rows(Qwen4ExpSparseIndexedBf16GemmRowsRequest {
            logical_cache_rows_after: 512, ..request
        }, 4096), 512);
        for changed in [
            Qwen4ExpSparseIndexedBf16GemmRowsRequest { host_key_cache_host_address: 65, ..request },
            Qwen4ExpSparseIndexedBf16GemmRowsRequest { host_value_cache_host_address: 129, ..request },
            Qwen4ExpSparseIndexedBf16GemmRowsRequest { kv_heads: 4, ..request },
            Qwen4ExpSparseIndexedBf16GemmRowsRequest { logical_cache_capacity_rows: 32768, ..request },
            Qwen4ExpSparseIndexedBf16GemmRowsRequest { host_prefix_revision: 6, ..request },
        ] { assert_eq!(cached.reusable_rows(changed, 4096), 0); }
    }

    #[test]
    fn adaptive_bulk_prefix_compares_only_unstaged_rows_to_work_shape() {
        use super::bulk_prefix_within_selected_row_bound as use_bulk;
        let short_append = Qwen4ExpSparseIndexedBf16GemmRowsRequest {
            rows: 32, logical_cache_rows_after: 262_402, ..rows_request()
        };
        assert!(!use_bulk(short_append, 0));
        assert!(use_bulk(short_append, 262_370));
        assert!(use_bulk(Qwen4ExpSparseIndexedBf16GemmRowsRequest {
            rows: 4096, ..short_append
        }, 0));
        assert!(use_bulk(Qwen4ExpSparseIndexedBf16GemmRowsRequest {
            logical_cache_rows_after: 32 * 2051, ..short_append
        }, 0));
        assert!(!use_bulk(Qwen4ExpSparseIndexedBf16GemmRowsRequest {
            logical_cache_rows_after: 32 * 2051 + 1, ..short_append
        }, 0));
    }

    #[test]
    fn row_union_workspace_is_bounded_and_uses_a_half_full_hash_table() {
        let layout = UnionWorkspaceLayout::plan(128, 2, 2_051, 128 * 2_051).unwrap();
        assert!(layout.bytes < 550 * 1024 * 1024);
        assert!(layout.hash_capacity.is_power_of_two());
        assert!(layout.hash_capacity >= layout.occurrence_capacity);
        assert!(layout.hash_capacity < layout.occurrence_capacity * 2);
    }

    #[test]
    fn direct_union_workspace_replaces_occurrence_tables_without_expanding_kv() {
        let (rows, heads, selections, context) = (4096, 2, 2051, 1_048_576);
        let hashed = UnionWorkspaceLayout::plan(rows, heads, selections, context).unwrap();
        let direct = UnionWorkspaceLayout::plan_with_token_map(rows, heads, selections, context, true).unwrap();
        assert_eq!(direct.unique_capacity, hashed.unique_capacity);
        assert_eq!(direct.occurrence_capacity, hashed.occurrence_capacity);
        assert_eq!(direct.hash_capacity, 0);
        assert_eq!(direct.staged_value_bf16 - direct.staged_key_bf16,
            hashed.staged_value_bf16 - hashed.staged_key_bf16);
        assert_eq!(hashed.bytes - direct.bytes, 230_834_176);
    }

    #[test]
    fn union_workspace_grows_in_buckets_without_clipping_populated_rows() {
        let capacity = UnionWorkspaceLayout::capacity_for_populated_rows;
        assert_eq!(capacity(0, 1_048_576), None);
        assert_eq!(capacity(4097, 4096), None);
        assert_eq!(capacity(1, 1_048_576), Some(4096));
        assert_eq!(capacity(65_537, 1_048_576), Some(131_072));
        assert_eq!(capacity(262_144, 1_048_576), Some(262_144));
        assert_eq!(capacity(65_537, 98_304), Some(98_304));
        let full = UnionWorkspaceLayout::plan_with_token_map(4096, 2, 2051, 1_048_576, true).unwrap();
        let used = UnionWorkspaceLayout::plan_with_token_map(4096, 2, 2051, 262_144, true).unwrap();
        assert_eq!(full.bytes - used.bytes, 1_616_904_192);
    }

    #[test]
    fn wider_prompt_batches_scale_workspace_without_a_fixed_row_ceiling() {
        let baseline = WorkspaceLayout::plan(128, 16, 2, 2_051).unwrap();
        let union_baseline = UnionWorkspaceLayout::plan(128, 2, 2_051, 128 * 2_051).unwrap();
        for rows in [256, 512, 1024] {
            let layout = WorkspaceLayout::plan(rows, 16, 2, 2_051).unwrap();
            let union = UnionWorkspaceLayout::plan(rows, 2, 2_051, rows * 2_051).unwrap();
            assert_eq!(layout.bytes, baseline.bytes * (rows / 128));
            assert!(union.bytes <= union_baseline.bytes * (rows / 128));
            assert!(union.hash_capacity.is_power_of_two());
            assert!(union.hash_capacity >= union.occurrence_capacity);
        }
        assert!(WorkspaceLayout::plan(usize::MAX, 16, 2, 2_051).is_err());
        assert!(UnionWorkspaceLayout::plan(usize::MAX, 2, 2_051, usize::MAX).is_err());
    }

    #[test]
    fn union_payload_scales_with_unique_history_not_duplicate_occurrences() {
        let duplicated = UnionWorkspaceLayout::plan(512, 2, 2_051, 512 * 2_051).unwrap();
        let history = UnionWorkspaceLayout::plan(512, 2, 2_051, 24_576).unwrap();
        assert_eq!(history.unique_capacity, 24_576);
        assert_eq!(history.occurrence_capacity, duplicated.occurrence_capacity);
        assert_eq!(history.hash_capacity, duplicated.hash_capacity);
        assert!(history.bytes < 100 * 1024 * 1024);
        assert!(duplicated.bytes - history.bytes > 1_900 * 1024 * 1024);
        assert_eq!(
            UnionWorkspaceLayout::plan(1, 2, 2_051, 100_000)
                .unwrap()
                .unique_capacity,
            2_051
        );
        assert!(UnionWorkspaceLayout::plan(512, 2, 2_051, 511).is_err());
        assert!(UnionWorkspaceLayout::plan(1, 2, 2_051, 0).is_err());
    }

    #[test]
    fn exact_host_tail_requires_both_mapped_caches() {
        let mut candidate = request();
        candidate.host_key_cache_device_address = 7;
        assert_eq!(
            candidate.validate().unwrap_err(),
            "qwen4exp_qsa_bf16_gemm_partial_host_tail"
        );
    }

    #[test]
    fn exact_host_tail_preserves_the_bounded_hot_set_contract() {
        let mut candidate = request();
        candidate.host_key_cache_device_address = 7;
        candidate.host_value_cache_device_address = 8;
        candidate.gpu_hot_start_row = 4_096;
        candidate.validate().unwrap();
    }

    #[test]
    fn decode_hot_set_cache_requires_a_logical_kv_generation() {
        let mut candidate = request();
        candidate.decode_hot_set_cache_key = 7;
        assert!(candidate.validate().is_err());
        candidate.logical_cache_rows_after = 65_537;
        candidate.validate().unwrap();
    }

    #[test]
    fn tiered_append_admits_a_smaller_gpu_ring_than_logical_history() {
        Qwen4ExpTieredKvAppendRequest {
            projected_key_f32_device_address: 1,
            projected_value_f32_device_address: 2,
            key_norm_f32_device_address: 3,
            gpu_key_cache_f32_device_address: 4,
            gpu_value_cache_f32_device_address: 5,
            host_key_cache_device_address: 6,
            host_value_cache_device_address: 7,
            physical_page_generations_u64_device_address: 0,
            physical_page_rows: 0,
            cache_rows_before: 2_051,
            logical_cache_capacity_rows: 8_192,
            gpu_cache_capacity_rows: 4_096,
            rows: 6_141,
            kv_heads: 2,
            head_dim: 256,
            rope_dim: 64,
            rope_theta: 10_000.0,
            epsilon: 1e-6,
        }
        .validate()
        .unwrap();
    }

    #[test]
    fn tiered_append_rejects_gpu_ring_larger_than_history() {
        let error = Qwen4ExpTieredKvAppendRequest {
            projected_key_f32_device_address: 1,
            projected_value_f32_device_address: 2,
            key_norm_f32_device_address: 3,
            gpu_key_cache_f32_device_address: 4,
            gpu_value_cache_f32_device_address: 5,
            host_key_cache_device_address: 6,
            host_value_cache_device_address: 7,
            physical_page_generations_u64_device_address: 0,
            physical_page_rows: 0,
            cache_rows_before: 0,
            logical_cache_capacity_rows: 4_096,
            gpu_cache_capacity_rows: 8_192,
            rows: 1,
            kv_heads: 2,
            head_dim: 256,
            rope_dim: 64,
            rope_theta: 10_000.0,
            epsilon: 1e-6,
        }
        .validate()
        .unwrap_err();
        assert_eq!(error, "qwen4exp_qsa_tiered_kv_append_invalid_shape");
    }

    #[test]
    fn physical_page_table_requires_exact_host_fallback_and_divisible_capacity() {
        let mut candidate = request();
        candidate.physical_page_generations_u64_device_address = 7;
        candidate.physical_page_rows = 64;
        assert_eq!(
            candidate.validate().unwrap_err(),
            "qwen4exp_qsa_bf16_gemm_invalid_physical_page_table"
        );
        candidate.host_key_cache_device_address = 8;
        candidate.host_value_cache_device_address = 9;
        candidate.gpu_cache_capacity_rows = 2_052;
        assert_eq!(
            candidate.validate().unwrap_err(),
            "qwen4exp_qsa_bf16_gemm_invalid_physical_page_table"
        );
        candidate.gpu_cache_capacity_rows = 4_096;
        candidate.validate().unwrap();
    }

    #[test]
    fn physical_page_mark_requires_page_aligned_capacity() {
        Qwen4ExpTieredKvPageMarkRequest {
            physical_page_generations_u64_device_address: 1,
            cache_rows_before: 2_048,
            gpu_cache_capacity_rows: 4_096,
            physical_page_rows: 64,
            rows: 128,
        }
        .validate()
        .unwrap();
        let error = Qwen4ExpTieredKvPageMarkRequest {
            physical_page_generations_u64_device_address: 1,
            cache_rows_before: 2_048,
            gpu_cache_capacity_rows: 4_100,
            physical_page_rows: 64,
            rows: 128,
        }
        .validate()
        .unwrap_err();
        assert_eq!(error, "qwen4exp_qsa_tiered_kv_page_mark_invalid_shape");
    }
}
