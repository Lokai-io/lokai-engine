//! Append-only BF16 tensor-core attention for single-row Qwen decode.
//!
//! The qualified F32 online-softmax kernel remains the rollback path. This
//! F32-primary compatibility mirrors K/V in head-major BF16. A BF16-primary
//! binding borrows token-major K/V directly with interleaved leading dimensions,
//! avoiding the mirror, packing and per-token copy while retaining both GEMMs.

use crate::bf16_projection_runtime::{
    CudaBf16ProjectionSession, CudaBf16StridedBatchedProjectionRequest,
};
use crate::cuda_nvrtc_module::{
    bind_bundled_cuda_module, source_identity, CudaNvrtcMathMode, CudaNvrtcModule,
    CudaNvrtcModuleIdentity,
};
use crate::kv_cache_dtype::KvCacheDtype;
use crate::qwen35_block_tail_runtime::{allocate, pointer_at, DeviceAllocation};
use crate::qwen35_full_attention_runtime::Qwen35RotaryCoefficients;
use libc::c_void;
use std::time::Instant;

const SOURCE: &str =
    include_str!("../experiments/qwen3_5_full_attention_decode_batched_bf16_gemm.cu");
const CACHE_LABEL: &str = "qwen35_decode_batched_bf16_gemm_v1";
const SOURCE_NAME: &str = "qwen3_5_full_attention_decode_batched_bf16_gemm.cu";
const PREPARE_Q: &str = "lokai_qwen35_decode_prepare_q_bf16_all";
const PACK_K_V_NATURAL: &str = "lokai_qwen35_decode_pack_k_v_bf16_natural_all";
const APPEND_K_V_NATURAL: &str = "lokai_qwen35_decode_append_k_v_bf16_natural_all";
const SOFTMAX: &str = "lokai_qwen35_decode_softmax_bf16_all";
const GATE_SCATTER: &str = "lokai_qwen35_decode_gate_scatter_f32_all";
const THREADS: u32 = 256;
const REQUIRED_HEADS: usize = 24;
const REQUIRED_HEAD_DIM: usize = 256;
const REQUIRED_ROPE_DIM: usize = 64;
const MAX_CACHE_ROWS: usize = 65_536;
const ALIGNMENT: usize = 256;

#[derive(Clone, Copy)]
struct Functions {
    prepare_q: usize,
    pack_k_v_natural: usize,
    append_k_v_natural: usize,
    softmax: usize,
    gate_scatter: usize,
}

#[derive(Clone, Copy)]
pub struct Qwen35DecodeBf16GemmAttentionRequest<'a> {
    pub q_device_address: u64,
    pub q_norm_device_address: u64,
    pub k_cache_device_address: u64,
    pub v_cache_device_address: u64,
    pub output_device_address: u64,
    pub cache_rows_before: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_theta: f32,
    pub epsilon: f32,
    pub stream_address: u64,
    pub rotary: Option<Qwen35RotaryCoefficients>,
    pub label: &'a str,
}

impl Qwen35DecodeBf16GemmAttentionRequest<'_> {
    fn validate(&self, cache_capacity_rows: usize) -> Result<(), String> {
        for (label, address) in [
            ("q", self.q_device_address),
            ("q_norm", self.q_norm_device_address),
            ("k_cache", self.k_cache_device_address),
            ("v_cache", self.v_cache_device_address),
            ("output", self.output_device_address),
            ("stream", self.stream_address),
        ] {
            if address == 0 {
                return Err(format!("qwen35_decode_bf16_attention_{label}_address_null"));
            }
        }
        if self.cache_rows_before >= cache_capacity_rows
            || self.heads != REQUIRED_HEADS
            || !matches!(self.kv_heads, 2 | 4)
            || self.heads % self.kv_heads != 0
            || self.head_dim != REQUIRED_HEAD_DIM
            || self.rope_dim != REQUIRED_ROPE_DIM
            || !self.rope_theta.is_finite()
            || self.rope_theta <= 0.0
            || !self.epsilon.is_finite()
            || self.epsilon <= 0.0
            || self.label.trim().is_empty()
        {
            return Err(format!(
                "qwen35_decode_bf16_attention_geometry_invalid:cache={}:capacity={}:heads={}:kv_heads={}:head_dim={}:rope_dim={}",
                self.cache_rows_before,
                cache_capacity_rows,
                self.heads,
                self.kv_heads,
                self.head_dim,
                self.rope_dim,
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen35DecodeBf16GemmAttentionReceipt {
    pub prefix_rows: usize,
    pub shadow_cache_capacity_rows: usize,
    pub cache_initialized: bool,
    pub kernel_launch_count: u64,
    pub gemm_launch_count: u64,
    pub shadow_cache_bytes: u64,
    pub primary_kv_storage_dtype: &'static str,
    pub workspace_bytes: u64,
    pub elapsed_us: u64,
    pub completion_deferred_to_caller: bool,
    pub source_sha256: [u8; 32],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct WorkspaceLayout {
    query: usize,
    scores: usize,
    probabilities: usize,
    grouped_output: usize,
    bytes: usize,
}

impl WorkspaceLayout {
    fn plan(cache_capacity_rows: usize) -> Result<Self, String> {
        let mut cursor = 0usize;
        let query = take_region(&mut cursor, REQUIRED_HEADS * REQUIRED_HEAD_DIM * 2)?;
        let scores = take_region(&mut cursor, REQUIRED_HEADS * cache_capacity_rows * 4)?;
        let probabilities = take_region(&mut cursor, REQUIRED_HEADS * cache_capacity_rows * 2)?;
        let grouped_output = take_region(&mut cursor, REQUIRED_HEADS * REQUIRED_HEAD_DIM * 4)?;
        Ok(Self {
            query,
            scores,
            probabilities,
            grouped_output,
            bytes: cursor,
        })
    }
}

fn align_up(value: usize) -> Result<usize, String> {
    value
        .checked_add(ALIGNMENT - 1)
        .map(|candidate| candidate & !(ALIGNMENT - 1))
        .ok_or_else(|| "qwen35_decode_bf16_attention_alignment_overflow".to_string())
}

fn take_region(cursor: &mut usize, bytes: usize) -> Result<usize, String> {
    let offset = align_up(*cursor)?;
    *cursor = offset
        .checked_add(bytes)
        .ok_or_else(|| "qwen35_decode_bf16_attention_workspace_overflow".to_string())?;
    Ok(offset)
}

pub struct Qwen35DecodeBf16GemmAttentionSession {
    stream_address: u64,
    cache_capacity_rows: usize,
    kv_heads: usize,
    shadow_cache_rows: usize,
    identity: CudaNvrtcModuleIdentity,
    module: CudaNvrtcModule,
    functions: Functions,
    projection: CudaBf16ProjectionSession,
    natural_k: Option<DeviceAllocation>,
    natural_v: Option<DeviceAllocation>,
    primary_dtype: KvCacheDtype,
    workspace: DeviceAllocation,
    layout: WorkspaceLayout,
}

unsafe impl Send for Qwen35DecodeBf16GemmAttentionSession {}

impl Qwen35DecodeBf16GemmAttentionSession {
    pub fn bind(
        architecture: &str,
        stream_address: u64,
        cache_capacity_rows: usize,
        kv_heads: usize,
    ) -> Result<Self, String> {
        Self::bind_with_primary_dtype(
            architecture,
            stream_address,
            cache_capacity_rows,
            kv_heads,
            KvCacheDtype::F32,
        )
    }

    pub fn bind_with_primary_dtype(
        architecture: &str,
        stream_address: u64,
        cache_capacity_rows: usize,
        kv_heads: usize,
        primary_dtype: KvCacheDtype,
    ) -> Result<Self, String> {
        let capability = architecture
            .strip_prefix("compute_")
            .and_then(|value| value.parse::<u32>().ok())
            .ok_or_else(|| format!("qwen35_decode_bf16_architecture_invalid:{architecture}"))?;
        if capability < 80
            || stream_address == 0
            || cache_capacity_rows == 0
            || cache_capacity_rows > MAX_CACHE_ROWS
            || !matches!(kv_heads, 2 | 4)
        {
            return Err(format!(
                "qwen35_decode_bf16_bind_invalid:architecture={architecture}:stream={stream_address}:capacity={cache_capacity_rows}:kv_heads={kv_heads}"
            ));
        }
        let identity = source_identity(CACHE_LABEL, architecture, SOURCE)?;
        let module = bind_bundled_cuda_module(
            CACHE_LABEL,
            SOURCE_NAME,
            architecture,
            SOURCE,
            CudaNvrtcMathMode::Strict,
        )?;
        let functions = Functions {
            prepare_q: module.required_function(PREPARE_Q)?,
            pack_k_v_natural: module.required_function(PACK_K_V_NATURAL)?,
            append_k_v_natural: module.required_function(APPEND_K_V_NATURAL)?,
            softmax: module.required_function(SOFTMAX)?,
            gate_scatter: module.required_function(GATE_SCATTER)?,
        };
        let cache_values = kv_heads
            .checked_mul(cache_capacity_rows)
            .and_then(|values| values.checked_mul(REQUIRED_HEAD_DIM))
            .ok_or_else(|| "qwen35_decode_bf16_cache_values_overflow".to_string())?;
        let cache_bytes = cache_values
            .checked_mul(2)
            .ok_or_else(|| "qwen35_decode_bf16_cache_bytes_overflow".to_string())?;
        let layout = WorkspaceLayout::plan(cache_capacity_rows)?;
        Ok(Self {
            stream_address,
            cache_capacity_rows,
            kv_heads,
            shadow_cache_rows: 0,
            identity,
            module,
            functions,
            projection: CudaBf16ProjectionSession::create(
                stream_address,
                "qwen35_decode_bf16_gemm_attention",
            )?,
            natural_k: if primary_dtype == KvCacheDtype::F32 {
                Some(allocate(cache_bytes, "qwen35_decode_bf16_attention.k")?)
            } else {
                None
            },
            natural_v: if primary_dtype == KvCacheDtype::F32 {
                Some(allocate(cache_bytes, "qwen35_decode_bf16_attention.v")?)
            } else {
                None
            },
            primary_dtype,
            workspace: allocate(layout.bytes, "qwen35_decode_bf16_attention.workspace")?,
            layout,
        })
    }

    pub fn identity(&self) -> &CudaNvrtcModuleIdentity {
        &self.identity
    }

    pub fn cache_capacity_rows(&self) -> usize {
        self.cache_capacity_rows
    }

    pub fn shadow_cache_bytes(&self) -> u64 {
        self.natural_k
            .as_ref()
            .map_or(0, |cache| cache.bytes as u64)
            + self
                .natural_v
                .as_ref()
                .map_or(0, |cache| cache.bytes as u64)
    }

    pub fn binding_matches(
        &self,
        stream_address: u64,
        cache_capacity_rows: usize,
        kv_heads: usize,
    ) -> bool {
        self.binding_matches_with_primary_dtype(
            stream_address,
            cache_capacity_rows,
            kv_heads,
            KvCacheDtype::F32,
        )
    }

    pub fn binding_matches_with_primary_dtype(
        &self,
        stream_address: u64,
        cache_capacity_rows: usize,
        kv_heads: usize,
        primary_dtype: KvCacheDtype,
    ) -> bool {
        self.stream_address == stream_address
            && self.cache_capacity_rows == cache_capacity_rows
            && self.kv_heads == kv_heads
            && self.primary_dtype == primary_dtype
    }

    pub fn execute(
        &mut self,
        request: Qwen35DecodeBf16GemmAttentionRequest<'_>,
    ) -> Result<Qwen35DecodeBf16GemmAttentionReceipt, String> {
        request.validate(self.cache_capacity_rows)?;
        if request.stream_address != self.stream_address || request.kv_heads != self.kv_heads {
            return Err(format!(
                "qwen35_decode_bf16_session_mismatch:stream={}!={}:kv_heads={}!={}",
                request.stream_address, self.stream_address, request.kv_heads, self.kv_heads,
            ));
        }
        let started = Instant::now();
        let prefix_rows = request.cache_rows_before + 1;
        let direct_primary = self.primary_dtype == KvCacheDtype::Bf16;
        let cache_initialized =
            !direct_primary && self.shadow_cache_rows != request.cache_rows_before;
        if direct_primary {
            // The typed append already committed this row into the primary cache.
        } else if cache_initialized {
            self.pack_cache(&request, prefix_rows)?;
        } else {
            self.append_cache_row(&request)?;
        }
        self.shadow_cache_rows = prefix_rows;

        let query_heads = request.heads / request.kv_heads;
        let query_stride = query_heads * request.head_dim;
        let cache_stride = if direct_primary {
            request.head_dim
        } else {
            self.cache_capacity_rows * request.head_dim
        };
        let weight_row_stride = if direct_primary {
            request.kv_heads * request.head_dim
        } else {
            request.head_dim
        };
        let key_address = if direct_primary {
            request.k_cache_device_address
        } else {
            self.natural_k
                .as_ref()
                .ok_or("qwen35_decode_bf16_shadow_k_missing")?
                .pointer as usize as u64
        };
        let value_address = if direct_primary {
            request.v_cache_device_address
        } else {
            self.natural_v
                .as_ref()
                .ok_or("qwen35_decode_bf16_shadow_v_missing")?
                .pointer as usize as u64
        };
        let score_stride = query_heads * prefix_rows;
        let output_stride = query_heads * request.head_dim;
        let query = pointer_at(&self.workspace, self.layout.query)?;
        let scores = pointer_at(&self.workspace, self.layout.scores)?;
        let probabilities = pointer_at(&self.workspace, self.layout.probabilities)?;
        let grouped_output = pointer_at(&self.workspace, self.layout.grouped_output)?;

        self.prepare_query(&request, query)?;
        self.projection
            .enqueue_strided_batched_with_weight_row_stride(
                CudaBf16StridedBatchedProjectionRequest {
                    input_bf16_device_address: query as usize as u64,
                    weight_bf16_device_address: key_address,
                    output_f32_device_address: scores as usize as u64,
                    rows: query_heads,
                    input_size: request.head_dim,
                    output_size: prefix_rows,
                    input_stride_values: query_stride,
                    weight_stride_values: cache_stride,
                    output_stride_values: score_stride,
                    batch_count: request.kv_heads,
                },
                weight_row_stride,
            )?;
        self.softmax(&request, scores, probabilities, prefix_rows)?;
        self.projection
            .enqueue_right_strided_batched_with_weight_row_stride(
                CudaBf16StridedBatchedProjectionRequest {
                    input_bf16_device_address: probabilities as usize as u64,
                    weight_bf16_device_address: value_address,
                    output_f32_device_address: grouped_output as usize as u64,
                    rows: query_heads,
                    input_size: prefix_rows,
                    output_size: request.head_dim,
                    input_stride_values: score_stride,
                    weight_stride_values: cache_stride,
                    output_stride_values: output_stride,
                    batch_count: request.kv_heads,
                },
                weight_row_stride,
            )?;
        self.gate_scatter(&request, grouped_output)?;

        Ok(Qwen35DecodeBf16GemmAttentionReceipt {
            prefix_rows,
            shadow_cache_capacity_rows: self.cache_capacity_rows,
            cache_initialized,
            kernel_launch_count: if direct_primary { 3 } else { 4 },
            gemm_launch_count: 2,
            shadow_cache_bytes: self
                .natural_k
                .as_ref()
                .map_or(0, |cache| cache.bytes as u64)
                + self
                    .natural_v
                    .as_ref()
                    .map_or(0, |cache| cache.bytes as u64),
            primary_kv_storage_dtype: self.primary_dtype.name(),
            workspace_bytes: self.workspace.bytes as u64,
            elapsed_us: started.elapsed().as_micros().min(u64::MAX as u128) as u64,
            completion_deferred_to_caller: true,
            source_sha256: self.identity.source_sha256,
        })
    }

    fn pack_cache(
        &self,
        request: &Qwen35DecodeBf16GemmAttentionRequest<'_>,
        prefix_rows: usize,
    ) -> Result<(), String> {
        let mut k_cache = request.k_cache_device_address as usize as *mut c_void;
        let mut v_cache = request.v_cache_device_address as usize as *mut c_void;
        let mut packed_k = self
            .natural_k
            .as_ref()
            .ok_or("qwen35_decode_bf16_shadow_k_missing")?
            .pointer;
        let mut packed_v = self
            .natural_v
            .as_ref()
            .ok_or("qwen35_decode_bf16_shadow_v_missing")?
            .pointer;
        let mut prefix = prefix_rows as u64;
        let mut capacity = self.cache_capacity_rows as u64;
        let mut kv_heads = request.kv_heads as u64;
        let mut head_dim = request.head_dim as u64;
        let mut args = [
            (&mut k_cache as *mut *mut c_void).cast::<c_void>(),
            (&mut v_cache as *mut *mut c_void).cast::<c_void>(),
            (&mut packed_k as *mut *mut c_void).cast::<c_void>(),
            (&mut packed_v as *mut *mut c_void).cast::<c_void>(),
            (&mut prefix as *mut u64).cast::<c_void>(),
            (&mut capacity as *mut u64).cast::<c_void>(),
            (&mut kv_heads as *mut u64).cast::<c_void>(),
            (&mut head_dim as *mut u64).cast::<c_void>(),
        ];
        let values = request.kv_heads * prefix_rows * request.head_dim;
        unsafe {
            self.module.launch_function(
                self.functions.pack_k_v_natural,
                [values.div_ceil(THREADS as usize) as u32, 1, 1],
                [THREADS, 1, 1],
                0,
                self.stream_address,
                &mut args,
            )
        }
    }

    fn append_cache_row(
        &self,
        request: &Qwen35DecodeBf16GemmAttentionRequest<'_>,
    ) -> Result<(), String> {
        let mut k_cache = request.k_cache_device_address as usize as *mut c_void;
        let mut v_cache = request.v_cache_device_address as usize as *mut c_void;
        let mut packed_k = self
            .natural_k
            .as_ref()
            .ok_or("qwen35_decode_bf16_shadow_k_missing")?
            .pointer;
        let mut packed_v = self
            .natural_v
            .as_ref()
            .ok_or("qwen35_decode_bf16_shadow_v_missing")?
            .pointer;
        let mut row = request.cache_rows_before as u64;
        let mut capacity = self.cache_capacity_rows as u64;
        let mut kv_heads = request.kv_heads as u64;
        let mut head_dim = request.head_dim as u64;
        let mut args = [
            (&mut k_cache as *mut *mut c_void).cast::<c_void>(),
            (&mut v_cache as *mut *mut c_void).cast::<c_void>(),
            (&mut packed_k as *mut *mut c_void).cast::<c_void>(),
            (&mut packed_v as *mut *mut c_void).cast::<c_void>(),
            (&mut row as *mut u64).cast::<c_void>(),
            (&mut capacity as *mut u64).cast::<c_void>(),
            (&mut kv_heads as *mut u64).cast::<c_void>(),
            (&mut head_dim as *mut u64).cast::<c_void>(),
        ];
        unsafe {
            self.module.launch_function(
                self.functions.append_k_v_natural,
                [
                    (request.kv_heads * request.head_dim).div_ceil(THREADS as usize) as u32,
                    1,
                    1,
                ],
                [THREADS, 1, 1],
                0,
                self.stream_address,
                &mut args,
            )
        }
    }

    fn prepare_query(
        &self,
        request: &Qwen35DecodeBf16GemmAttentionRequest<'_>,
        query: *mut c_void,
    ) -> Result<(), String> {
        let mut projected_q = request.q_device_address as usize as *mut c_void;
        let mut q_norm = request.q_norm_device_address as usize as *mut c_void;
        let mut query_bf16 = query;
        let mut position = request.cache_rows_before as u64;
        let mut heads = request.heads as u64;
        let mut head_dim = request.head_dim as u64;
        let mut rope_dim = request.rope_dim as u64;
        let mut rope_theta = request.rope_theta;
        let mut epsilon = request.epsilon;
        let mut use_supplied_rotary = u32::from(request.rotary.is_some());
        let mut rotary = request
            .rotary
            .unwrap_or_else(|| unsafe { std::mem::zeroed() });
        let mut args = [
            (&mut projected_q as *mut *mut c_void).cast::<c_void>(),
            (&mut q_norm as *mut *mut c_void).cast::<c_void>(),
            (&mut query_bf16 as *mut *mut c_void).cast::<c_void>(),
            (&mut position as *mut u64).cast::<c_void>(),
            (&mut heads as *mut u64).cast::<c_void>(),
            (&mut head_dim as *mut u64).cast::<c_void>(),
            (&mut rope_dim as *mut u64).cast::<c_void>(),
            (&mut rope_theta as *mut f32).cast::<c_void>(),
            (&mut epsilon as *mut f32).cast::<c_void>(),
            (&mut use_supplied_rotary as *mut u32).cast::<c_void>(),
            (&mut rotary as *mut Qwen35RotaryCoefficients).cast::<c_void>(),
        ];
        unsafe {
            self.module.launch_function(
                self.functions.prepare_q,
                [request.heads as u32, 1, 1],
                [THREADS, 1, 1],
                0,
                self.stream_address,
                &mut args,
            )
        }
    }

    fn softmax(
        &self,
        request: &Qwen35DecodeBf16GemmAttentionRequest<'_>,
        mut scores: *mut c_void,
        mut probabilities: *mut c_void,
        prefix_rows: usize,
    ) -> Result<(), String> {
        let mut heads = request.heads as u64;
        let mut prefix = prefix_rows as u64;
        let mut head_dim = request.head_dim as u64;
        let mut args = [
            (&mut scores as *mut *mut c_void).cast::<c_void>(),
            (&mut probabilities as *mut *mut c_void).cast::<c_void>(),
            (&mut heads as *mut u64).cast::<c_void>(),
            (&mut prefix as *mut u64).cast::<c_void>(),
            (&mut head_dim as *mut u64).cast::<c_void>(),
        ];
        unsafe {
            self.module.launch_function(
                self.functions.softmax,
                [request.heads as u32, 1, 1],
                [THREADS, 1, 1],
                0,
                self.stream_address,
                &mut args,
            )
        }
    }

    fn gate_scatter(
        &self,
        request: &Qwen35DecodeBf16GemmAttentionRequest<'_>,
        mut grouped_output: *mut c_void,
    ) -> Result<(), String> {
        let mut projected_q = request.q_device_address as usize as *mut c_void;
        let mut output = request.output_device_address as usize as *mut c_void;
        let mut heads = request.heads as u64;
        let mut head_dim = request.head_dim as u64;
        let mut args = [
            (&mut projected_q as *mut *mut c_void).cast::<c_void>(),
            (&mut grouped_output as *mut *mut c_void).cast::<c_void>(),
            (&mut output as *mut *mut c_void).cast::<c_void>(),
            (&mut heads as *mut u64).cast::<c_void>(),
            (&mut head_dim as *mut u64).cast::<c_void>(),
        ];
        let values = request.heads * request.head_dim;
        unsafe {
            self.module.launch_function(
                self.functions.gate_scatter,
                [values.div_ceil(THREADS as usize) as u32, 1, 1],
                [THREADS, 1, 1],
                0,
                self.stream_address,
                &mut args,
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires a CUDA device"]
    fn primary_bf16_binding_has_no_shadow_cache_allocation() {
        let stream =
            crate::cuda_session_stream::CudaSessionStream::create("bf16_primary_decode_test")
                .unwrap();
        let direct = Qwen35DecodeBf16GemmAttentionSession::bind_with_primary_dtype(
            "compute_86",
            stream.address(),
            256,
            4,
            KvCacheDtype::Bf16,
        )
        .unwrap();
        assert!(direct.natural_k.is_none() && direct.natural_v.is_none());
        assert!(direct.binding_matches_with_primary_dtype(
            stream.address(),
            256,
            4,
            KvCacheDtype::Bf16
        ));
        assert!(!direct.binding_matches(stream.address(), 256, 4));
    }

    #[test]
    fn workspace_stays_small_relative_to_shadow_cache() {
        let layout = WorkspaceLayout::plan(32_768).unwrap();
        assert!(layout.bytes > 4 * 1024 * 1024);
        assert!(layout.bytes < 8 * 1024 * 1024);
    }

    #[test]
    fn source_contains_candidate_kernels_once() {
        for symbol in [
            PREPARE_Q,
            PACK_K_V_NATURAL,
            APPEND_K_V_NATURAL,
            SOFTMAX,
            GATE_SCATTER,
        ] {
            assert_eq!(SOURCE.matches(symbol).count(), 1, "{symbol}");
        }
    }
}
