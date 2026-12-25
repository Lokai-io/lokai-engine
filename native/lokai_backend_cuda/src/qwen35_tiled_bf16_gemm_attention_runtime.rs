//! High-headroom Qwen3.5/Qwen3.8 prefill attention through BF16 tensor cores.
//!
//! The qualified online attention path remains the low-workspace and decode
//! fallback. This session materializes one query tile of scores and
//! probabilities so long prefill can use cuBLAS BF16 GEMMs for QK and PV.

use crate::bf16_projection_runtime::{
    CudaBf16ProjectionRequest, CudaBf16ProjectionSession, CudaBf16StridedBatchedProjectionRequest,
    CudaF32ProjectionRequest,
};
use crate::cuda_nvrtc_module::{
    bind_bundled_cuda_module, source_identity, CudaNvrtcMathMode, CudaNvrtcModule,
    CudaNvrtcModuleIdentity,
};
use crate::kv_cache_dtype::KvCacheDtype;
use crate::kv_cache_storage_source::specialize_kv_storage;
use crate::qwen35_block_tail_runtime::{allocate, pointer_at, DeviceAllocation};
use libc::c_void;
use std::time::Instant;

#[cfg(not(feature = "vision-rows"))]
const SOURCE: &str = include_str!("../kernels/qwen3_5_full_attention_tiled_bf16_gemm.cu");
#[cfg(feature = "vision-rows")]
const SOURCE: &str = concat!(include_str!("image_rotary.cuh"), "\n", include_str!("../kernels/qwen3_5_full_attention_tiled_bf16_gemm.cu"));
const CACHE_LABEL: &str = "qwen35_tiled_bf16_gemm_attention_v2";
const SOURCE_NAME: &str = "qwen3_5_full_attention_tiled_bf16_gemm.cu";
const PREPARE_Q: &str = "lokai_qwen35_tiled_prepare_q_bf16";
const PREPARE_Q_F32: &str = "lokai_qwen35_tiled_prepare_q_f32";
const PACK_K_V: &str = "lokai_qwen35_tiled_pack_k_v_bf16";
const PACK_K_V_F32: &str = "lokai_qwen35_tiled_pack_k_v_f32";
const SOFTMAX: &str = "lokai_qwen35_tiled_causal_softmax_bf16";
const SOFTMAX_F32: &str = "lokai_qwen35_tiled_causal_softmax_f32";
const GATE_SCATTER: &str = "lokai_qwen35_tiled_gate_scatter_f32";
const STANDARD_PREPARE_Q: &str = "lokai_standard_tiled_prepare_q_bf16";
const STANDARD_SCATTER: &str = "lokai_standard_tiled_scatter_bf16";
const THREADS: u32 = 256;
const MAX_TILE_ROWS: usize = 256;
const MAX_CACHE_ROWS: usize = 65_536;
const REQUIRED_HEADS: usize = 24;
const REQUIRED_HEAD_DIM: usize = 256;
const REQUIRED_ROPE_DIM: usize = 64;
const WORKSPACE_ALIGNMENT: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Qwen35TiledAttentionOperandMode {
    Bf16,
    F32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Qwen35TiledBf16GemmAttentionRequest<'a> {
    pub append_kv_rows_function_handle: usize,
    pub kv_cache_ready: bool,
    pub operand_mode: Qwen35TiledAttentionOperandMode,
    pub direct_primary_kv: bool,
    pub q_device_address: u64,
    pub k_device_address: u64,
    pub v_device_address: u64,
    pub q_norm_device_address: u64,
    pub k_norm_device_address: u64,
    pub k_cache_device_address: u64,
    pub v_cache_device_address: u64,
    pub output_device_address: u64,
    pub cache_rows_before: usize,
    pub rows: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_theta: f32,
    pub epsilon: f32,
    pub stream_address: u64,
    pub label: &'a str,
}

impl Qwen35TiledBf16GemmAttentionRequest<'_> {
    fn validate_for_layout(&self, standard: bool, max_rows: usize, max_tile: usize) -> Result<(), String> {
        if !self.kv_cache_ready && self.append_kv_rows_function_handle == 0 {
            return Err("qwen35_tiled_attention_append_handle_null".into());
        }
        for (label, address) in [
            ("q", self.q_device_address),
            ("k", self.k_device_address),
            ("v", self.v_device_address),
            ("q_norm", self.q_norm_device_address),
            ("k_norm", self.k_norm_device_address),
            ("k_cache", self.k_cache_device_address),
            ("v_cache", self.v_cache_device_address),
            ("output", self.output_device_address),
            ("stream", self.stream_address),
        ] {
            if address == 0 {
                return Err(format!("qwen35_tiled_attention_{label}_address_null"));
            }
        }
        if self.rows == 0
            || self.rows > max_tile
            || self
                .cache_rows_before
                .checked_add(self.rows)
                .is_none_or(|rows| rows > max_rows)
            || self.heads == 0
            || self.kv_heads == 0
            || self.heads % self.kv_heads != 0
            || if standard {
                !matches!(self.head_dim, 32 | 64 | 128 | 256)
                    || self.rope_dim == 0
                    || self.rope_dim > self.head_dim
                    || self.rope_dim % 2 != 0
                    || self.operand_mode != Qwen35TiledAttentionOperandMode::Bf16
                    || self.direct_primary_kv
                    || !self.kv_cache_ready
            } else {
                self.heads != REQUIRED_HEADS
                    || !matches!(self.kv_heads, 2 | 4)
                    || self.head_dim != REQUIRED_HEAD_DIM
                    || self.rope_dim != REQUIRED_ROPE_DIM
            }
            || !self.rope_theta.is_finite()
            || self.rope_theta <= 0.0
            || !self.epsilon.is_finite()
            || self.epsilon <= 0.0
            || self.label.trim().is_empty()
        {
            return Err(format!(
                "qwen35_tiled_attention_geometry_invalid:rows={}:cache={}:heads={}:kv_heads={}:head_dim={}:rope_dim={}",
                self.rows,
                self.cache_rows_before,
                self.heads,
                self.kv_heads,
                self.head_dim,
                self.rope_dim
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen35TiledBf16GemmAttentionReceipt {
    pub rows: usize,
    pub prefix_rows: usize,
    pub kernel_launch_count: u64,
    pub gemm_launch_count: u64,
    pub workspace_bytes: u64,
    pub workspace_allocated: bool,
    pub direct_primary_kv: bool,
    pub packed_kv_bytes: u64,
    pub elapsed_us: u64,
    pub source_sha256: [u8; 32],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct WorkspaceLayout {
    query_bf16: usize,
    packed_k_bf16: Option<usize>,
    packed_v_transposed_bf16: Option<usize>,
    scores_f32: usize,
    probabilities_bf16: usize,
    grouped_output_f32: usize,
    bytes: usize,
}

impl WorkspaceLayout {
    #[cfg(test)]
    fn plan(
        rows: usize,
        prefix_rows: usize,
        kv_heads: usize,
        operand_mode: Qwen35TiledAttentionOperandMode,
    ) -> Result<Self, String> {
        Self::plan_with_primary(rows, prefix_rows, kv_heads, operand_mode, false)
    }

    #[cfg(test)]
    fn plan_with_primary(
        rows: usize,
        prefix_rows: usize,
        kv_heads: usize,
        operand_mode: Qwen35TiledAttentionOperandMode,
        direct_primary: bool,
    ) -> Result<Self, String> {
        if !matches!(kv_heads, 2 | 4) {
            return Err(format!(
                "qwen35_tiled_attention_workspace_kv_heads_invalid:{kv_heads}"
            ));
        }
        Self::plan_geometry(
            rows,
            prefix_rows,
            REQUIRED_HEADS,
            kv_heads,
            REQUIRED_HEAD_DIM,
            operand_mode,
            direct_primary,
        )
    }

    fn plan_geometry(
        rows: usize,
        prefix_rows: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        operand_mode: Qwen35TiledAttentionOperandMode,
        direct_primary: bool,
    ) -> Result<Self, String> {
        if direct_primary && operand_mode != Qwen35TiledAttentionOperandMode::Bf16 {
            return Err("qwen35_tiled_attention_direct_requires_bf16_operands".into());
        }
        if heads == 0 || kv_heads == 0 || heads % kv_heads != 0 || head_dim == 0 {
            return Err(format!(
                "qwen35_tiled_attention_workspace_kv_heads_invalid:{kv_heads}"
            ));
        }
        let query_heads = heads / kv_heads;
        let operand_bytes = match operand_mode {
            Qwen35TiledAttentionOperandMode::Bf16 => 2,
            Qwen35TiledAttentionOperandMode::F32 => 4,
        };
        let query_rows = rows
            .checked_mul(query_heads)
            .ok_or_else(|| "qwen35_tiled_attention_query_rows_overflow".to_string())?;
        let mut cursor = 0usize;
        let query_bf16 = take_region(
            &mut cursor,
            bytes(query_rows, head_dim, operand_bytes, "query")?,
        )?;
        let (packed_k_bf16, packed_v_transposed_bf16) = if direct_primary {
            (None, None)
        } else {
            (
                Some(take_region(
                    &mut cursor,
                    bytes(prefix_rows, head_dim, operand_bytes, "packed_k")?,
                )?),
                Some(take_region(
                    &mut cursor,
                    bytes(prefix_rows, head_dim, operand_bytes, "packed_v")?,
                )?),
            )
        };
        let scores_f32 = take_region(&mut cursor, bytes(query_rows, prefix_rows, 4, "scores")?)?;
        let probabilities_bf16 = take_region(
            &mut cursor,
            bytes(query_rows, prefix_rows, operand_bytes, "probabilities")?,
        )?;
        let grouped_output_f32 = take_region(
            &mut cursor,
            bytes(query_rows, head_dim, 4, "grouped_output")?,
        )?;
        Ok(Self {
            query_bf16,
            packed_k_bf16,
            packed_v_transposed_bf16,
            scores_f32,
            probabilities_bf16,
            grouped_output_f32,
            bytes: cursor,
        })
    }
}

fn bytes(rows: usize, cols: usize, scalar_bytes: usize, label: &str) -> Result<usize, String> {
    rows.checked_mul(cols)
        .and_then(|values| values.checked_mul(scalar_bytes))
        .ok_or_else(|| format!("qwen35_tiled_attention_{label}_bytes_overflow"))
}

fn align_up(value: usize) -> Result<usize, String> {
    value
        .checked_add(WORKSPACE_ALIGNMENT - 1)
        .map(|candidate| candidate & !(WORKSPACE_ALIGNMENT - 1))
        .ok_or_else(|| "qwen35_tiled_attention_alignment_overflow".to_string())
}

fn take_region(cursor: &mut usize, region_bytes: usize) -> Result<usize, String> {
    let offset = align_up(*cursor)?;
    *cursor = offset
        .checked_add(region_bytes)
        .ok_or_else(|| "qwen35_tiled_attention_workspace_overflow".to_string())?;
    Ok(offset)
}

// Matches lokai_online_direct<4> in the SM86 BF16 kernel.
const ONLINE_WARPS: u32 = 4;
const HISTORY_SEGMENT_ROWS: u32 = 32_768;

#[derive(Clone, Copy)]
pub(crate) struct Q1HistoryPages {
    pub expand: usize,
    pub sealed: u32,
}

#[derive(Clone, Copy)]
struct Functions {
    standard_prepare_q: usize,
    standard_scatter: usize,
    prepare_q: usize,
    prepare_q_f32: usize,
    pack_k_v: usize,
    pack_k_v_f32: usize,
    softmax: usize,
    softmax_f32: usize,
    gate_scatter: usize,
    online: Option<usize>,
    segmented: Option<usize>,
}

pub struct Qwen35TiledBf16GemmAttentionSession {
    primary_dtype: KvCacheDtype,
    stream_address: u64,
    identity: CudaNvrtcModuleIdentity,
    module: CudaNvrtcModule,
    functions: Functions,
    projection: CudaBf16ProjectionSession,
    workspace: Option<DeviceAllocation>,
    workspace_capacity_bytes: usize,
}

unsafe impl Send for Qwen35TiledBf16GemmAttentionSession {}

impl Qwen35TiledBf16GemmAttentionSession {
    #[cfg(all(feature = "vision-rows", target_os = "linux"))]
    pub fn set_image_layout(&self, shape: [usize; 3]) -> Result<(), String> {
        self.module.set_image_layout(self.stream_address, shape)
    }

    pub fn bind(architecture: &str, stream_address: u64) -> Result<Self, String> {
        Self::bind_with_kv_dtype(architecture, stream_address, KvCacheDtype::F32)
    }

    pub fn bind_with_kv_dtype(
        architecture: &str,
        stream_address: u64,
        dtype: KvCacheDtype,
    ) -> Result<Self, String> {
        Self::bind_schedule(architecture, stream_address, dtype, false)
    }

    pub(crate) fn bind_schedule(
        architecture: &str,
        stream_address: u64,
        dtype: KvCacheDtype,
        online: bool,
    ) -> Result<Self, String> {
        if online && (architecture != "compute_86" || dtype != KvCacheDtype::Bf16) {
            return Err("online_attention_requires_sm86_bf16".into());
        }
        if stream_address == 0 {
            return Err("qwen35_tiled_attention_stream_null".into());
        }
        let capability = architecture
            .strip_prefix("compute_")
            .and_then(|value| value.parse::<u32>().ok())
            .ok_or_else(|| format!("qwen35_tiled_attention_architecture_invalid:{architecture}"))?;
        if capability < 80 {
            return Err(format!(
                "qwen35_tiled_attention_bf16_unsupported:{architecture}"
            ));
        }
        let mut source = specialize_kv_storage(SOURCE, dtype);
        if online {
            source.to_mut().push('\n');
            source.to_mut().push_str(include_str!("../kernels/qwen35_online_direct_bf16.cu"));
        }
        let identity = source_identity(CACHE_LABEL, architecture, &source)?;
        let module = bind_bundled_cuda_module(
            CACHE_LABEL,
            SOURCE_NAME,
            architecture,
            &source,
            CudaNvrtcMathMode::Default,
        )?;
        let functions = Functions {
            standard_prepare_q: module.required_function(STANDARD_PREPARE_Q)?,
            standard_scatter: module.required_function(STANDARD_SCATTER)?,
            prepare_q: module.required_function(PREPARE_Q)?,
            prepare_q_f32: module.required_function(PREPARE_Q_F32)?,
            pack_k_v: module.required_function(PACK_K_V)?,
            pack_k_v_f32: module.required_function(PACK_K_V_F32)?,
            softmax: module.required_function(SOFTMAX)?,
            softmax_f32: module.required_function(SOFTMAX_F32)?,
            gate_scatter: module.required_function(GATE_SCATTER)?,
            segmented: if online {
                Some(module.required_function("lokai_qwen35_segment_bf16")?)
            } else {
                None
            },
            online: if online {
                Some(module.required_function("lokai_qwen35_online_direct_bf16")?)
            } else { None },
        };
        let projection =
            CudaBf16ProjectionSession::create(stream_address, "qwen35_tiled_bf16_gemm_attention")?;
        Ok(Self {
            primary_dtype: dtype,
            stream_address,
            identity,
            module,
            functions,
            projection,
            workspace: None,
            workspace_capacity_bytes: 0,
        })
    }

    pub fn identity(&self) -> &CudaNvrtcModuleIdentity {
        &self.identity
    }

    pub fn execute(
        &mut self,
        request: Qwen35TiledBf16GemmAttentionRequest<'_>,
    ) -> Result<Qwen35TiledBf16GemmAttentionReceipt, String> {
        self.execute_layout(request, false, MAX_CACHE_ROWS, None)
    }

    pub(crate) fn execute_q1(
        &mut self,
        request: Qwen35TiledBf16GemmAttentionRequest<'_>,
    ) -> Result<Qwen35TiledBf16GemmAttentionReceipt, String> {
        self.execute_q1_paged(request, None)
    }

    pub(crate) fn execute_q1_paged(
        &mut self,
        request: Qwen35TiledBf16GemmAttentionRequest<'_>,
        pages: Option<Q1HistoryPages>,
    ) -> Result<Qwen35TiledBf16GemmAttentionReceipt, String> {
        let limit = if request.direct_primary_kv && request.kv_cache_ready && request.kv_heads == 4 {
            crate::q1_full_block_contract::Q1_FULL_BLOCK_MAX_TILED_ROWS as usize
        } else {
            MAX_CACHE_ROWS
        };
        self.execute_layout(request, false, limit, pages)
    }

    /// Standard GQA reuses the tiled GEMM/softmax machinery without gated Q layout.
    /// The caller must have appended exactly these rows to the F32 KV cache.
    pub fn execute_standard(
        &mut self,
        request: crate::standard_causal_attention_runtime::StandardCausalGqaRowsRequest,
    ) -> Result<Qwen35TiledBf16GemmAttentionReceipt, String> {
        request.geometry.validate()?;
        if request
            .cache_rows_before
            .checked_add(request.rows)
            .is_none_or(|rows| rows > request.cache_capacity_rows)
        {
            return Err("standard_tiled_attention_cache_capacity_exceeded".into());
        }
        self.execute_layout(
            Qwen35TiledBf16GemmAttentionRequest {
                append_kv_rows_function_handle: 0,
                kv_cache_ready: true,
                operand_mode: Qwen35TiledAttentionOperandMode::Bf16,
                direct_primary_kv: false,
                q_device_address: request.projected_q_f32_device_address,
                k_device_address: request.projected_k_f32_device_address,
                v_device_address: request.projected_v_f32_device_address,
                q_norm_device_address: request.q_norm_bf16_device_address,
                k_norm_device_address: request.k_norm_bf16_device_address,
                k_cache_device_address: request.k_cache_f32_device_address,
                v_cache_device_address: request.v_cache_f32_device_address,
                output_device_address: request.output_bf16_device_address,
                cache_rows_before: request.cache_rows_before,
                rows: request.rows,
                heads: request.geometry.heads,
                kv_heads: request.geometry.kv_heads,
                head_dim: request.geometry.head_dim,
                rope_dim: request.geometry.rope_dim,
                rope_theta: request.rope_theta,
                epsilon: request.epsilon,
                stream_address: self.stream_address,
                label: "standard_tiled_attention",
            },
            true,
            MAX_CACHE_ROWS,
            None,
        )
    }

    fn execute_layout(
        &mut self,
        request: Qwen35TiledBf16GemmAttentionRequest<'_>,
        standard: bool,
        max_rows: usize,
        pages: Option<Q1HistoryPages>,
    ) -> Result<Qwen35TiledBf16GemmAttentionReceipt, String> {
        let online = self.functions.online.is_some();
        let max_tile = if pages.is_some() {
            crate::q1_full_block_contract::Q1_FULL_BLOCK_MAX_QUALIFIED_ROWS as usize
        } else if standard || online {
            1_024
        } else {
            MAX_TILE_ROWS
        };
        request.validate_for_layout(standard, max_rows, max_tile)?;
        if let Some(history) = pages {
            if !online || history.expand == 0 || request.kv_heads != 4
                || history.sealed as usize > request.cache_rows_before
                || history.sealed % crate::q1_full_attention_kv_set::Q1_HISTORY_PAGE != 0
            {
                return Err("q1_invalid_history_layout".into());
            }
        }
        if online && (standard || !request.direct_primary_kv || !request.kv_cache_ready
            || request.k_cache_device_address % 16 != 0 || request.v_cache_device_address % 16 != 0) {
            return Err("qwen35_online_direct_requires_aligned_bf16_kv".into());
        }
        if standard && self.primary_dtype != KvCacheDtype::F32 {
            return Err("standard_tiled_attention_requires_f32_primary_cache".into());
        }
        if request.direct_primary_kv
            && (self.primary_dtype != KvCacheDtype::Bf16
                || request.operand_mode != Qwen35TiledAttentionOperandMode::Bf16)
        {
            return Err("qwen35_tiled_attention_direct_primary_dtype_mismatch".into());
        }
        if request.stream_address != self.stream_address
            || self.projection.stream_address() != self.stream_address
        {
            return Err(format!(
                "qwen35_tiled_attention_stream_mismatch:{}!={}",
                request.stream_address, self.stream_address
            ));
        }
        let started = Instant::now();
        let prefix_rows = request.cache_rows_before + request.rows;
        if let Some(function) = self.functions.online {
            return self.execute_online(&request, function, started, pages);
        }
        let workspace_prefix_rows = prefix_rows
            .checked_next_power_of_two()
            .unwrap_or(max_rows)
            .min(max_rows);
        let layout = WorkspaceLayout::plan_geometry(
            request.rows,
            workspace_prefix_rows,
            request.heads,
            request.kv_heads,
            request.head_dim,
            request.operand_mode,
            request.direct_primary_kv,
        )?;
        let workspace_allocated = self.ensure_workspace(layout.bytes, request.label)?;
        let workspace = self
            .workspace
            .as_ref()
            .ok_or_else(|| "qwen35_tiled_attention_workspace_missing".to_string())?;
        let query_bf16 = pointer_at(workspace, layout.query_bf16)?;
        let packed_k_bf16 = layout
            .packed_k_bf16
            .map(|offset| pointer_at(workspace, offset))
            .transpose()?;
        let packed_v_bf16 = layout
            .packed_v_transposed_bf16
            .map(|offset| pointer_at(workspace, offset))
            .transpose()?;
        let scores_f32 = pointer_at(workspace, layout.scores_f32)?;
        let probabilities_bf16 = pointer_at(workspace, layout.probabilities_bf16)?;
        let grouped_output_f32 = pointer_at(workspace, layout.grouped_output_f32)?;

        if !request.kv_cache_ready {
            self.append_kv_rows(&request)?;
        }
        let query_heads = request.heads / request.kv_heads;
        let query_rows = request.rows * query_heads;
        let mut kernel_launch_count = u64::from(!request.kv_cache_ready);
        let mut gemm_launch_count = 0u64;
        for kv_head_value in 0..request.kv_heads {
            let mut projected_q = request.q_device_address as usize as *mut c_void;
            let mut q_norm = request.q_norm_device_address as usize as *mut c_void;
            let mut query = query_bf16;
            let mut cache_rows_before = request.cache_rows_before as u64;
            let mut rows = request.rows as u64;
            let mut heads = request.heads as u64;
            let mut kv_heads = request.kv_heads as u64;
            let mut kv_head = kv_head_value as u64;
            let mut head_dim = request.head_dim as u64;
            let mut rope_dim = request.rope_dim as u64;
            let mut rope_theta = request.rope_theta;
            let mut epsilon = request.epsilon;
            let mut prepare_args = [
                (&mut projected_q as *mut *mut c_void).cast::<c_void>(),
                (&mut q_norm as *mut *mut c_void).cast::<c_void>(),
                (&mut query as *mut *mut c_void).cast::<c_void>(),
                (&mut cache_rows_before as *mut u64).cast::<c_void>(),
                (&mut rows as *mut u64).cast::<c_void>(),
                (&mut heads as *mut u64).cast::<c_void>(),
                (&mut kv_heads as *mut u64).cast::<c_void>(),
                (&mut kv_head as *mut u64).cast::<c_void>(),
                (&mut head_dim as *mut u64).cast::<c_void>(),
                (&mut rope_dim as *mut u64).cast::<c_void>(),
                (&mut rope_theta as *mut f32).cast::<c_void>(),
                (&mut epsilon as *mut f32).cast::<c_void>(),
            ];
            unsafe {
                self.module.launch_function(
                    if standard {
                        self.functions.standard_prepare_q
                    } else {
                        match request.operand_mode {
                            Qwen35TiledAttentionOperandMode::Bf16 => self.functions.prepare_q,
                            Qwen35TiledAttentionOperandMode::F32 => self.functions.prepare_q_f32,
                        }
                    },
                    [query_rows as u32, 1, 1],
                    [THREADS, 1, 1],
                    0,
                    self.stream_address,
                    &mut prepare_args,
                )?;
            }

            let mut k_cache = request.k_cache_device_address as usize as *mut c_void;
            let mut v_cache = request.v_cache_device_address as usize as *mut c_void;
            let mut prefix_rows_u64 = prefix_rows as u64;
            if !request.direct_primary_kv {
                let mut packed_k =
                    packed_k_bf16.ok_or("qwen35_tiled_attention_packed_k_missing")?;
                let mut packed_v =
                    packed_v_bf16.ok_or("qwen35_tiled_attention_packed_v_missing")?;
                let mut pack_args = [
                    (&mut k_cache as *mut *mut c_void).cast::<c_void>(),
                    (&mut v_cache as *mut *mut c_void).cast::<c_void>(),
                    (&mut packed_k as *mut *mut c_void).cast::<c_void>(),
                    (&mut packed_v as *mut *mut c_void).cast::<c_void>(),
                    (&mut prefix_rows_u64 as *mut u64).cast::<c_void>(),
                    (&mut kv_heads as *mut u64).cast::<c_void>(),
                    (&mut kv_head as *mut u64).cast::<c_void>(),
                    (&mut head_dim as *mut u64).cast::<c_void>(),
                ];
                unsafe {
                    self.module.launch_function(
                        match request.operand_mode {
                            Qwen35TiledAttentionOperandMode::Bf16 => self.functions.pack_k_v,
                            Qwen35TiledAttentionOperandMode::F32 => self.functions.pack_k_v_f32,
                        },
                        [prefix_rows as u32, 1, 1],
                        [THREADS, 1, 1],
                        0,
                        self.stream_address,
                        &mut pack_args,
                    )?;
                }
            }

            match request.operand_mode {
                Qwen35TiledAttentionOperandMode::Bf16 if request.direct_primary_kv => {
                    let key = request
                        .k_cache_device_address
                        .checked_add((kv_head_value * request.head_dim * 2) as u64)
                        .ok_or("qwen35_tiled_attention_key_address_overflow")?;
                    self.projection
                        .enqueue_strided_batched_with_weight_row_stride(
                            CudaBf16StridedBatchedProjectionRequest {
                                input_bf16_device_address: query_bf16 as usize as u64,
                                weight_bf16_device_address: key,
                                output_f32_device_address: scores_f32 as usize as u64,
                                rows: query_rows,
                                input_size: request.head_dim,
                                output_size: prefix_rows,
                                input_stride_values: query_rows * request.head_dim,
                                weight_stride_values: request.head_dim,
                                output_stride_values: query_rows * prefix_rows,
                                batch_count: 1,
                            },
                            request.kv_heads * request.head_dim,
                        )?;
                }
                Qwen35TiledAttentionOperandMode::Bf16 => {
                    self.projection.enqueue(CudaBf16ProjectionRequest {
                        input_bf16_device_address: query_bf16 as usize as u64,
                        weight_bf16_device_address: packed_k_bf16
                            .ok_or("qwen35_tiled_attention_packed_k_missing")?
                            as usize as u64,
                        output_f32_device_address: scores_f32 as usize as u64,
                        rows: query_rows,
                        input_size: request.head_dim,
                        output_size: prefix_rows,
                    })?;
                }
                Qwen35TiledAttentionOperandMode::F32 => {
                    self.projection.enqueue_f32(CudaF32ProjectionRequest {
                        input_f32_device_address: query_bf16 as usize as u64,
                        weight_f32_device_address: packed_k_bf16
                            .ok_or("qwen35_tiled_attention_packed_k_missing")?
                            as usize as u64,
                        output_f32_device_address: scores_f32 as usize as u64,
                        rows: query_rows,
                        input_size: request.head_dim,
                        output_size: prefix_rows,
                    })?;
                }
            }
            gemm_launch_count = gemm_launch_count.saturating_add(1);

            let mut scores = scores_f32;
            let mut probabilities = probabilities_bf16;
            let mut query_heads_u64 = query_heads as u64;
            let mut softmax_args = [
                (&mut scores as *mut *mut c_void).cast::<c_void>(),
                (&mut probabilities as *mut *mut c_void).cast::<c_void>(),
                (&mut cache_rows_before as *mut u64).cast::<c_void>(),
                (&mut rows as *mut u64).cast::<c_void>(),
                (&mut query_heads_u64 as *mut u64).cast::<c_void>(),
                (&mut prefix_rows_u64 as *mut u64).cast::<c_void>(),
                (&mut head_dim as *mut u64).cast::<c_void>(),
            ];
            unsafe {
                self.module.launch_function(
                    match request.operand_mode {
                        Qwen35TiledAttentionOperandMode::Bf16 => self.functions.softmax,
                        Qwen35TiledAttentionOperandMode::F32 => self.functions.softmax_f32,
                    },
                    [query_rows as u32, 1, 1],
                    [THREADS, 1, 1],
                    0,
                    self.stream_address,
                    &mut softmax_args,
                )?;
            }

            match request.operand_mode {
                Qwen35TiledAttentionOperandMode::Bf16 if request.direct_primary_kv => {
                    let value = request
                        .v_cache_device_address
                        .checked_add((kv_head_value * request.head_dim * 2) as u64)
                        .ok_or("qwen35_tiled_attention_value_address_overflow")?;
                    self.projection
                        .enqueue_right_strided_batched_with_weight_row_stride(
                            CudaBf16StridedBatchedProjectionRequest {
                                input_bf16_device_address: probabilities_bf16 as usize as u64,
                                weight_bf16_device_address: value,
                                output_f32_device_address: grouped_output_f32 as usize as u64,
                                rows: query_rows,
                                input_size: prefix_rows,
                                output_size: request.head_dim,
                                input_stride_values: query_rows * prefix_rows,
                                weight_stride_values: request.head_dim,
                                output_stride_values: query_rows * request.head_dim,
                                batch_count: 1,
                            },
                            request.kv_heads * request.head_dim,
                        )?;
                }
                Qwen35TiledAttentionOperandMode::Bf16 => {
                    self.projection.enqueue(CudaBf16ProjectionRequest {
                        input_bf16_device_address: probabilities_bf16 as usize as u64,
                        weight_bf16_device_address: packed_v_bf16
                            .ok_or("qwen35_tiled_attention_packed_v_missing")?
                            as usize as u64,
                        output_f32_device_address: grouped_output_f32 as usize as u64,
                        rows: query_rows,
                        input_size: prefix_rows,
                        output_size: request.head_dim,
                    })?;
                }
                Qwen35TiledAttentionOperandMode::F32 => {
                    self.projection.enqueue_f32(CudaF32ProjectionRequest {
                        input_f32_device_address: probabilities_bf16 as usize as u64,
                        weight_f32_device_address: packed_v_bf16
                            .ok_or("qwen35_tiled_attention_packed_v_missing")?
                            as usize as u64,
                        output_f32_device_address: grouped_output_f32 as usize as u64,
                        rows: query_rows,
                        input_size: prefix_rows,
                        output_size: request.head_dim,
                    })?;
                }
            }
            gemm_launch_count = gemm_launch_count.saturating_add(1);

            let mut grouped_output = grouped_output_f32;
            let mut output = request.output_device_address as usize as *mut c_void;
            let mut scatter_args = [
                (&mut projected_q as *mut *mut c_void).cast::<c_void>(),
                (&mut grouped_output as *mut *mut c_void).cast::<c_void>(),
                (&mut output as *mut *mut c_void).cast::<c_void>(),
                (&mut rows as *mut u64).cast::<c_void>(),
                (&mut heads as *mut u64).cast::<c_void>(),
                (&mut kv_heads as *mut u64).cast::<c_void>(),
                (&mut kv_head as *mut u64).cast::<c_void>(),
                (&mut head_dim as *mut u64).cast::<c_void>(),
            ];
            unsafe {
                self.module.launch_function(
                    if standard {
                        self.functions.standard_scatter
                    } else {
                        self.functions.gate_scatter
                    },
                    [query_rows as u32, 1, 1],
                    [THREADS, 1, 1],
                    0,
                    self.stream_address,
                    &mut scatter_args,
                )?;
            }
            kernel_launch_count =
                kernel_launch_count.saturating_add(if request.direct_primary_kv { 3 } else { 4 });
        }
        Ok(Qwen35TiledBf16GemmAttentionReceipt {
            rows: request.rows,
            prefix_rows,
            kernel_launch_count,
            gemm_launch_count,
            workspace_bytes: self.workspace_capacity_bytes as u64,
            workspace_allocated,
            direct_primary_kv: request.direct_primary_kv,
            packed_kv_bytes: if request.direct_primary_kv {
                0
            } else {
                (2 * prefix_rows
                    * request.head_dim
                    * match request.operand_mode {
                        Qwen35TiledAttentionOperandMode::Bf16 => 2,
                        Qwen35TiledAttentionOperandMode::F32 => 4,
                    }) as u64
            },
            elapsed_us: started.elapsed().as_micros().min(u64::MAX as u128) as u64,
            source_sha256: self.identity.source_sha256,
        })
    }

    fn execute_online(
        &mut self, request: &Qwen35TiledBf16GemmAttentionRequest<'_>,
        function: usize, started: Instant, pages: Option<Q1HistoryPages>,
    ) -> Result<Qwen35TiledBf16GemmAttentionReceipt, String> {
        // One grid spans all KV heads. Unlike tiled GEMM, no score or
        // probability matrix proportional to the retained prefix is allocated.
        let query_heads = request.heads / request.kv_heads;
        let query_rows = request.rows * query_heads;
        let query_bytes = bytes(request.rows * request.heads, request.head_dim, 2, "online_query")?;
        // One reusable layer workspace, never a full dequantized context.
        // Carry the online normalizer and accumulated output across segments.
        let mut required = query_bytes * 3;
        let mut scratch_offset = 0;
        if pages.is_some() {
            required += 8 * request.rows * request.heads;
            let segment_rows = HISTORY_SEGMENT_ROWS as usize + request.rows;
            let bytes = bytes(segment_rows, request.kv_heads * request.head_dim, 4, "history")?;
            scratch_offset = take_region(&mut required, bytes)?;
        }
        let workspace_allocated = self.ensure_workspace(required, request.label)?;
        let workspace = self.workspace.as_ref().ok_or("qwen35_online_workspace_missing")?;
        let mut projected_q = request.q_device_address as usize as *mut c_void;
        let mut q_norm = request.q_norm_device_address as usize as *mut c_void;
        let mut query = pointer_at(workspace, 0)?;
        let mut cache_rows_before = request.cache_rows_before as u64;
        let mut rows = request.rows as u64;
        let mut heads = request.heads as u64;
        let mut kv_heads = request.kv_heads as u64;
        let mut kv_head = 0u64;
        let mut head_dim = request.head_dim as u64;
        let mut rope_dim = request.rope_dim as u64;
        let mut rope_theta = request.rope_theta;
        let mut epsilon = request.epsilon;
        let mut prepare_args = [
            (&mut projected_q as *mut *mut c_void).cast::<c_void>(),
            (&mut q_norm as *mut *mut c_void).cast::<c_void>(),
            (&mut query as *mut *mut c_void).cast::<c_void>(),
            (&mut cache_rows_before as *mut u64).cast::<c_void>(),
            (&mut rows as *mut u64).cast::<c_void>(),
            (&mut heads as *mut u64).cast::<c_void>(),
            (&mut kv_heads as *mut u64).cast::<c_void>(),
            (&mut kv_head as *mut u64).cast::<c_void>(),
            (&mut head_dim as *mut u64).cast::<c_void>(),
            (&mut rope_dim as *mut u64).cast::<c_void>(),
            (&mut rope_theta as *mut f32).cast::<c_void>(),
            (&mut epsilon as *mut f32).cast::<c_void>(),
        ];
        let mut grouped_output = pointer_at(workspace, query_bytes)?;
        let mut output = request.output_device_address as usize as *mut c_void;
        let mut scatter_args = [
            (&mut projected_q as *mut *mut c_void).cast::<c_void>(),
            (&mut grouped_output as *mut *mut c_void).cast::<c_void>(),
            (&mut output as *mut *mut c_void).cast::<c_void>(),
            (&mut rows as *mut u64).cast::<c_void>(),
            (&mut heads as *mut u64).cast::<c_void>(),
            (&mut kv_heads as *mut u64).cast::<c_void>(),
            (&mut kv_head as *mut u64).cast::<c_void>(),
            (&mut head_dim as *mut u64).cast::<c_void>(),
        ];
        let mut key = request.k_cache_device_address as usize as *mut c_void;
        let mut value = request.v_cache_device_address as usize as *mut c_void;
        let mut n = query_rows as u32;
        let mut before = request.cache_rows_before as u32;
        let mut group = query_heads as u32;
        let mut kv = request.kv_heads as u32;
        let mut args = [
            (&mut query as *mut *mut c_void).cast::<c_void>(),
            (&mut key as *mut *mut c_void).cast::<c_void>(),
            (&mut value as *mut *mut c_void).cast::<c_void>(),
            (&mut grouped_output as *mut *mut c_void).cast::<c_void>(),
            (&mut n as *mut u32).cast::<c_void>(),
            (&mut before as *mut u32).cast::<c_void>(),
            (&mut group as *mut u32).cast::<c_void>(),
            (&mut kv as *mut u32).cast::<c_void>(),
        ];
        let warps = ONLINE_WARPS;
        let mut launches = 3;
        unsafe {
            self.module.launch_function(self.functions.prepare_q, [n, kv, 1],
                [THREADS, 1, 1], 0, self.stream_address, &mut prepare_args)?;
            let grid = [n.div_ceil(16 * warps), kv, 1];
            if let Some(Q1HistoryPages { expand, sealed }) = pages {
                let step = HISTORY_SEGMENT_ROWS;
                let segment = self.functions.segmented.ok_or("q1_missing_history_segment_kernel")?;
                let mut stats = pointer_at(workspace, query_bytes * 3)?;
                let mut scratch = pointer_at(workspace, scratch_offset)?;
                let mut first = 0u32;
                launches = 2;
                loop {
                    let mut past = before - first;
                    let mut last = u32::from(past < step);
                    let mut size = if last != 0 { past + request.rows as u32 } else { step };
                    let mut bound = sealed.saturating_sub(first).min(size);
                    let mut source_k = key;
                    let mut source_v = value;
                    let mut vbuf = pointer_at(workspace, scratch_offset + size as usize * 2048)?;
                    let mut restore_args = [
                        (&mut source_k as *mut *mut c_void).cast::<c_void>(),
                        (&mut source_v as *mut *mut c_void).cast::<c_void>(),
                        (&mut bound as *mut u32).cast::<c_void>(),
                        (&mut first as *mut u32).cast::<c_void>(),
                        (&mut scratch as *mut *mut c_void).cast::<c_void>(),
                        (&mut size as *mut u32).cast::<c_void>(),
                    ];
                    self.module.launch_function(
                        expand, [size.div_ceil(128) * 8, 1, 1], [256, 1, 1], 0,
                        self.stream_address, &mut restore_args,
                    )?;
                    let mut segment_args = [
                        args[0], (&mut scratch as *mut *mut c_void).cast::<c_void>(),
                        (&mut vbuf as *mut *mut c_void).cast::<c_void>(), args[3],
                        args[4], (&mut past as *mut u32).cast::<c_void>(), args[6], args[7],
                        (&mut stats as *mut *mut c_void).cast::<c_void>(),
                        (&mut first as *mut u32).cast::<c_void>(),
                        (&mut size as *mut u32).cast::<c_void>(),
                        (&mut last as *mut u32).cast::<c_void>(),
                    ];
                    self.module.launch_function(
                        segment, grid, [warps * 32, 1, 1], 0, self.stream_address, &mut segment_args,
                    )?;
                    launches += 2;
                    if last != 0 {
                        break;
                    }
                    first += step;
                }
            } else {
                self.module.launch_function(
                    function, grid, [warps * 32, 1, 1], 0, self.stream_address, &mut args,
                )?;
            }
            self.module.launch_function(self.functions.gate_scatter, [n, kv, 1],
                [THREADS, 1, 1], 0, self.stream_address, &mut scatter_args)?;
        }
        Ok(Qwen35TiledBf16GemmAttentionReceipt {
            rows: request.rows,
            prefix_rows: request.cache_rows_before + request.rows,
            kernel_launch_count: launches,
            gemm_launch_count: 0,
            workspace_bytes: self.workspace_capacity_bytes as u64,
            workspace_allocated,
            direct_primary_kv: true,
            packed_kv_bytes: 0,
            elapsed_us: started.elapsed().as_micros().min(u64::MAX as u128) as u64,
            source_sha256: self.identity.source_sha256,
        })
    }

    fn ensure_workspace(&mut self, required_bytes: usize, label: &str) -> Result<bool, String> {
        if self.workspace_capacity_bytes >= required_bytes && self.workspace.is_some() {
            return Ok(false);
        }
        let allocation = allocate(required_bytes, &format!("{label}.tiled_bf16_attention"))?;
        self.workspace = Some(allocation);
        self.workspace_capacity_bytes = required_bytes;
        Ok(true)
    }

    fn append_kv_rows(
        &self,
        request: &Qwen35TiledBf16GemmAttentionRequest<'_>,
    ) -> Result<(), String> {
        let mut k = request.k_device_address as usize as *mut c_void;
        let mut v = request.v_device_address as usize as *mut c_void;
        let mut k_norm = request.k_norm_device_address as usize as *mut c_void;
        let mut k_cache = request.k_cache_device_address as usize as *mut c_void;
        let mut v_cache = request.v_cache_device_address as usize as *mut c_void;
        let mut cache_rows_before = request.cache_rows_before as u64;
        let mut rows = request.rows as u64;
        let mut kv_heads = request.kv_heads as u64;
        let mut head_dim = request.head_dim as u64;
        let mut rope_dim = request.rope_dim as u64;
        let mut rope_theta = request.rope_theta;
        let mut epsilon = request.epsilon;
        let mut arguments = [
            (&mut k as *mut *mut c_void).cast::<c_void>(),
            (&mut v as *mut *mut c_void).cast::<c_void>(),
            (&mut k_norm as *mut *mut c_void).cast::<c_void>(),
            (&mut k_cache as *mut *mut c_void).cast::<c_void>(),
            (&mut v_cache as *mut *mut c_void).cast::<c_void>(),
            (&mut cache_rows_before as *mut u64).cast::<c_void>(),
            (&mut rows as *mut u64).cast::<c_void>(),
            (&mut kv_heads as *mut u64).cast::<c_void>(),
            (&mut head_dim as *mut u64).cast::<c_void>(),
            (&mut rope_dim as *mut u64).cast::<c_void>(),
            (&mut rope_theta as *mut f32).cast::<c_void>(),
            (&mut epsilon as *mut f32).cast::<c_void>(),
        ];
        unsafe {
            self.module.launch_function(
                request.append_kv_rows_function_handle,
                [request.kv_heads as u32, request.rows as u32, 1],
                [1, 1, 1],
                0,
                self.stream_address,
                &mut arguments,
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn standard_workspace_uses_actual_geometry_and_rejects_overflow() {
        for head_dim in [32, 64, 128, 256] {
            let layout = WorkspaceLayout::plan_geometry(
                256,
                4_096,
                32,
                8,
                head_dim,
                Qwen35TiledAttentionOperandMode::Bf16,
                false,
            )
            .unwrap();
            assert!(layout.bytes < 40 * 1024 * 1024);
        }
        for (heads, kv_heads) in [(0, 8), (32, 0), (31, 8)] {
            assert!(WorkspaceLayout::plan_geometry(
                256,
                4_096,
                heads,
                kv_heads,
                128,
                Qwen35TiledAttentionOperandMode::Bf16,
                false
            )
            .is_err());
        }
        assert!(WorkspaceLayout::plan_geometry(
            usize::MAX,
            usize::MAX,
            32,
            8,
            128,
            Qwen35TiledAttentionOperandMode::Bf16,
            false
        )
        .is_err());
    }

    #[test]
    fn workspace_scales_with_prefix_and_stays_bounded() {
        let short =
            WorkspaceLayout::plan(256, 8_954, 4, Qwen35TiledAttentionOperandMode::Bf16).unwrap();
        let long =
            WorkspaceLayout::plan(256, 32_768, 4, Qwen35TiledAttentionOperandMode::Bf16).unwrap();
        assert!(short.bytes > 80 * 1024 * 1024);
        assert!(short.bytes < 100 * 1024 * 1024);
        assert!(long.bytes > short.bytes);
        assert!(long.bytes < 400 * 1024 * 1024);
    }

    #[test]
    #[ignore = "requires an SM86 CUDA device, NVRTC and cuBLAS"]
    fn online_primary_bf16_matches_causal_reference_across_tiles() {
        use crate::cuda_session_stream::{CudaSessionStream, CudaSessionWorkspace};

        fn upload<T: Copy>(v: &[T]) -> CudaSessionWorkspace {
            let buffer = CudaSessionWorkspace::allocate(std::mem::size_of_val(v), "online_reference").unwrap();
            buffer.copy_from_host(v).unwrap();
            buffer
        }
        fn bf16(v: f32) -> u16 {
            assert_eq!(v.to_bits() & 0xffff, 0);
            (v.to_bits() >> 16) as u16
        }
        fn key(row: usize, kv: usize) -> f32 {
            ((row * 7 + kv * 3) % 11) as f32 - 5.0
        }
        fn value(row: usize, kv: usize, dim: usize) -> f32 {
            ((row * 3 + kv * 5 + dim) % 17) as f32 / 16.0
        }

        let stream = CudaSessionStream::create("online_reference").unwrap();
        let mut session = Qwen35TiledBf16GemmAttentionSession::bind_schedule(
            "compute_86", stream.address(), KvCacheDtype::Bf16, true,
        ).unwrap();
        let norm = upload(&[1.0_f32; 256]);
        for (rows, prefix, kv_heads) in [(1, 0, 4), (19, 15, 4), (41, 52, 2), (1024, 4097, 4)] {
            let mut q = vec![0.0_f32; rows * 24 * 512];
            // A single non-rotary component normalizes to +/-16, cancelling
            // the logit scale. This gives a scalar oracle independent of CUDA.
            for (j, head) in q.chunks_exact_mut(512).enumerate() {
                head[65] = if j % 2 == 0 { 16.0 } else { -16.0 };
                head[256..].fill(if j % 3 == 0 { 1.0 } else { 0.0 });
            }
            let q = upload(&q);
            let mut k = vec![0u16; (rows + prefix) * kv_heads * 256];
            let mut v = vec![0u16; k.len()];
            for (j, (kh, vh)) in k.chunks_exact_mut(256).zip(v.chunks_exact_mut(256)).enumerate() {
                kh[65] = bf16(key(j / kv_heads, j % kv_heads));
                for (dim, x) in vh.iter_mut().enumerate() {
                    *x = bf16(value(j / kv_heads, j % kv_heads, dim));
                }
            }
            let k = upload(&k);
            let v = upload(&v);
            let mut result = vec![f32::NAN; rows * 24 * 256];
            let out = upload(&result);
            let request = Qwen35TiledBf16GemmAttentionRequest {
                append_kv_rows_function_handle: 0,
                kv_cache_ready: true,
                operand_mode: Qwen35TiledAttentionOperandMode::Bf16,
                direct_primary_kv: true,
                q_device_address: q.address(),
                k_device_address: k.address(),
                v_device_address: v.address(),
                q_norm_device_address: norm.address(),
                k_norm_device_address: norm.address(),
                k_cache_device_address: k.address(),
                v_cache_device_address: v.address(),
                output_device_address: out.address(),
                cache_rows_before: prefix,
                rows,
                heads: 24,
                kv_heads,
                head_dim: 256,
                rope_dim: 64,
                rope_theta: 10000.0,
                epsilon: 1e-6,
                stream_address: stream.address(),
                label: "online_reference",
            };
            let receipt = session.execute_q1(request).unwrap();
            stream.synchronize("online_reference").unwrap();
            out.copy_to_host(&mut result).unwrap();
            assert_eq!(receipt.kernel_launch_count, 3);
            assert_eq!(receipt.packed_kv_bytes, 0);
            assert_eq!(receipt.workspace_bytes, (rows * 24 * 256 * 6) as u64);
            assert!(result.iter().all(|x| x.is_finite()));
            for row in [0, 1, 5, 10, 21, 42, rows / 2, rows - 1].into_iter().filter(|&r| r < rows) {
                for h in 0..24 {
                    let kv = h / (24 / kv_heads);
                    let sign = if h % 2 == 0 { 1.0 } else { -1.0 };
                    let gate = if h % 3 == 0 { 1.0 / (1.0 + (-1.0_f64).exp()) } else { 0.5 };
                    for dim in [0, 7, 64, 65, 177, 255] {
                        let mut sum = 0.0;
                        let mut weights = 0.0;
                        for i in 0..=prefix + row {
                            let w = (sign * key(i, kv) as f64).exp();
                            sum += w * value(i, kv, dim) as f64;
                            weights += w;
                        }
                        let expected = gate * sum / weights;
                        let actual = result[(row * 24 + h) * 256 + dim] as f64;
                        assert!((actual - expected).abs() < 0.002,
                            "rows={rows} row={row} head={h} dim={dim}: {actual} vs {expected}");
                    }
                }
            }
        }
    }

    #[test]
    fn online_schedule_requires_qualified_architecture_and_kv() {
        assert!(Qwen35TiledBf16GemmAttentionSession::bind_schedule(
            "compute_86", 1, KvCacheDtype::F32, true,
        ).is_err());
        assert!(Qwen35TiledBf16GemmAttentionSession::bind_schedule(
            "compute_80", 1, KvCacheDtype::Bf16, true,
        ).is_err());
    }

    #[test]
    fn q1_context_growth_preserves_scratch_budget() {
        let plan = |rows, prefix| {
            WorkspaceLayout::plan_with_primary(
                rows, prefix, 4, Qwen35TiledAttentionOperandMode::Bf16, true,
            ).unwrap()
        };
        let half = plan(256, 131072);
        let full = plan(128, 262144);
        assert!(full.bytes <= half.bytes);
        assert!(full.bytes < 1160 * 1024 * 1024);
        assert_eq!(full.probabilities_bf16 - full.scores_f32, 768 * 1024 * 1024);
    }

    #[test]
    fn direct_primary_removes_only_packed_operands_and_keeps_score_capacity() {
        for prefix in [2048, 32768, 65536, 131072] {
            let packed =
                WorkspaceLayout::plan(256, prefix, 4, Qwen35TiledAttentionOperandMode::Bf16)
                    .unwrap();
            let direct = WorkspaceLayout::plan_with_primary(
                256,
                prefix,
                4,
                Qwen35TiledAttentionOperandMode::Bf16,
                true,
            )
            .unwrap();
            assert_eq!(
                packed.bytes - direct.bytes,
                prefix * REQUIRED_HEAD_DIM * 2 * 2
            );
            assert!(direct.packed_k_bf16.is_none() && direct.packed_v_transposed_bf16.is_none());
            assert_eq!(
                packed.probabilities_bf16 - packed.scores_f32,
                direct.probabilities_bf16 - direct.scores_f32
            );
        }
        assert!(WorkspaceLayout::plan_with_primary(
            256,
            65536,
            4,
            Qwen35TiledAttentionOperandMode::F32,
            true
        )
        .is_err());
    }

    #[test]
    fn flash_next_two_kv_head_workspace_is_supported() {
        let dense =
            WorkspaceLayout::plan(194, 2_048, 4, Qwen35TiledAttentionOperandMode::Bf16).unwrap();
        let flash_next =
            WorkspaceLayout::plan(194, 2_048, 2, Qwen35TiledAttentionOperandMode::Bf16).unwrap();
        let flash_next_f32 =
            WorkspaceLayout::plan(194, 2_048, 2, Qwen35TiledAttentionOperandMode::F32).unwrap();
        assert!(flash_next.bytes > dense.bytes);
        assert!(flash_next_f32.bytes > flash_next.bytes);
        assert!(
            WorkspaceLayout::plan(194, 2_048, 3, Qwen35TiledAttentionOperandMode::Bf16).is_err()
        );
    }

    #[test]
    fn source_contract_contains_each_runtime_kernel_once() {
        for symbol in [
            PREPARE_Q,
            PREPARE_Q_F32,
            PACK_K_V,
            PACK_K_V_F32,
            SOFTMAX,
            SOFTMAX_F32,
            GATE_SCATTER,
            STANDARD_PREPARE_Q,
            STANDARD_SCATTER,
        ] {
            assert_eq!(SOURCE.matches(symbol).count(), 1, "{symbol}");
        }
    }
}
