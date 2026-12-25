use crate::{Qwen3CpuBlockSources, Qwen3CpuMatrix, Qwen3CpuSourcePack};
use lokai_model_qwen3::packed_ffn::{
    execute_qwen3_packed_ffn, Avx2AdaptiveFfnQkvCpuPackedFfnProvider,
    Avx2AdaptiveRowInterleavedCpuPackedFfnProvider, Avx2CpuPackedFfnProvider,
    Avx2FusedFfnCpuPackedFfnProvider, Qwen3PackedFfnProvider, Qwen3PackedFfnWeights,
    ReferenceCpuPackedFfnProvider, Avx2Q8DecodeWidePrefillProvider, Avx2ClassicIntegerProvider,
};
#[cfg(feature = "avx512-canary")]
use lokai_model_qwen3::packed_ffn::{Avx512CpuPackedFfnProvider, Avx512WidePrefillCpuProvider};
#[cfg(feature = "avxvnni-canary")]
use lokai_model_qwen3::packed_ffn::{
    AvxVnniQ8ActivationAllProvider, AvxVnniQ8ActivationFfnProvider,
    AvxVnniQ8ActivationMultirowProvider,
};
use lokai_model_qwen3::Qwen3DenseGeometry;
#[cfg(not(feature = "action-progress"))]
use lokai_prefill_engine::NoopPrefillEventSink;
#[cfg(feature = "action-progress")]
use lokai_prefill_engine::action_progress::{ModelActionProgress, ModelPrefillProgress};
use lokai_prefill_engine::{
    PrefillBlockReceipt, PrefillEngine, PrefillExecutionPlan,
    PrefillExecutionReceipt, PrefillFailure, PrefillProvider, PrefillProviderReceipt,
    PrefillSequence, PrefillTile, PrefillTileReceipt,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

/// A stop inside an unfinished channel can be ignored by Warden. Only
/// materialize a second stream when later tokens must cross such a gap.
#[cfg(feature = "action-progress")]
#[derive(Default)]
struct VisibleTokens(Option<Vec<u32>>);

#[cfg(feature = "action-progress")]
impl VisibleTokens {
    fn push<'a>(&'a mut self, raw: &'a [u32], hidden: bool, done: bool) -> &'a [u32] {
        let (&last, prior) = raw.split_last().expect("sampled token");
        if hidden && !done && self.0.is_none() {
            self.0 = Some(prior.to_vec());
        }
        if let Some(visible) = &mut self.0 {
            if !hidden {
                visible.push(last);
            }
            visible
        } else if hidden {
            prior
        } else {
            raw
        }
    }
}

static REFERENCE_PROVIDER: ReferenceCpuPackedFfnProvider = ReferenceCpuPackedFfnProvider;
static AVX2_PROVIDER: Avx2CpuPackedFfnProvider = Avx2CpuPackedFfnProvider;
static AVX2_ADAPTIVE_FFN_QKV_PROVIDER: Avx2AdaptiveFfnQkvCpuPackedFfnProvider =
    Avx2AdaptiveFfnQkvCpuPackedFfnProvider;
static AVX2_ADAPTIVE_ROW_INTERLEAVED_PROVIDER: Avx2AdaptiveRowInterleavedCpuPackedFfnProvider =
    Avx2AdaptiveRowInterleavedCpuPackedFfnProvider;
static AVX2_FUSED_FFN_PROVIDER: Avx2FusedFfnCpuPackedFfnProvider = Avx2FusedFfnCpuPackedFfnProvider;
static AVX2_Q8_DECODE_PROVIDER: Avx2Q8DecodeWidePrefillProvider = Avx2Q8DecodeWidePrefillProvider::<false>;
static AVX2_Q8_ALL_PROVIDER: Avx2Q8DecodeWidePrefillProvider<true> = Avx2Q8DecodeWidePrefillProvider::<true>;
static CLASSIC_INTEGER_PROVIDER: Avx2ClassicIntegerProvider = Avx2ClassicIntegerProvider;
#[cfg(feature = "avx512-canary")]
static AVX512_PROVIDER: Avx512CpuPackedFfnProvider = Avx512CpuPackedFfnProvider;
#[cfg(feature = "avx512-canary")]
static AVX512_WIDE_PROVIDER: Avx512WidePrefillCpuProvider = Avx512WidePrefillCpuProvider::<false>;
#[cfg(feature = "avx512-canary")]
static AVX512_MATRIX_PROVIDER: Avx512WidePrefillCpuProvider<true> = Avx512WidePrefillCpuProvider::<true>;
#[cfg(feature = "avxvnni-canary")]
static AVX_VNNI_FFN_PROVIDER: AvxVnniQ8ActivationFfnProvider = AvxVnniQ8ActivationFfnProvider;
#[cfg(feature = "avxvnni-canary")]
static AVX_VNNI_ALL_PROVIDER: AvxVnniQ8ActivationAllProvider = AvxVnniQ8ActivationAllProvider;
#[cfg(feature = "avxvnni-canary")]
static AVX_VNNI_MULTIROW_PROVIDER: AvxVnniQ8ActivationMultirowProvider =
    AvxVnniQ8ActivationMultirowProvider;

pub const QWEN3_CPU_BLOCK_STAGE_LABELS: [&str; 7] = [
    "input_norm",
    "qkv_projection",
    "qk_norm_rope",
    "kv_cache_attention",
    "attention_output_projection",
    "attention_residual",
    "ffn",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Qwen3CpuProjectionMode {
    Auto,
    Reference,
    Avx2,
    Avx2FusedFfn,
    Avx2AdaptiveFfnQkv,
    Avx2AdaptiveRowInterleaved,
    Avx2Q8DecodeWidePrefill,
    Avx2Q8All,
    Avx2ClassicInteger,
    #[cfg(target_arch = "aarch64")]
    NeonClassicInteger,
    #[cfg(feature = "avx512-canary")]
    Avx512,
    #[cfg(feature = "avx512-canary")]
    Avx512WidePrefill,
    #[cfg(feature = "avx512-canary")]
    Avx512MatrixPrefill,
    #[cfg(feature = "avxvnni-canary")]
    AvxVnniFfn,
    #[cfg(feature = "avxvnni-canary")]
    AvxVnniAll,
    #[cfg(feature = "avxvnni-canary")]
    AvxVnniMultirow,
}

impl Qwen3CpuProjectionMode {
    pub fn id(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Reference => "reference",
            Self::Avx2 => "avx2",
            Self::Avx2FusedFfn => "avx2_fused_ffn",
            Self::Avx2AdaptiveFfnQkv => "avx2_adaptive_ffn_qkv",
            Self::Avx2AdaptiveRowInterleaved => "avx2_adaptive_row_interleaved",
            Self::Avx2Q8DecodeWidePrefill => "avx2_q8_decode_wide_prefill",
            Self::Avx2Q8All => "avx2_q8_all",
            Self::Avx2ClassicInteger => "avx2_classic_integer",
            #[cfg(target_arch = "aarch64")]
            Self::NeonClassicInteger => "neon_classic_integer",
            #[cfg(feature = "avx512-canary")]
            Self::Avx512 => "avx512",
            #[cfg(feature = "avx512-canary")]
            Self::Avx512WidePrefill => "avx512_wide_prefill_avx2_decode",
            #[cfg(feature = "avx512-canary")]
            Self::Avx512MatrixPrefill => "avx512_matrix_prefill_avx2_decode",
            #[cfg(feature = "avxvnni-canary")]
            Self::AvxVnniFfn => "avxvnni_ffn",
            #[cfg(feature = "avxvnni-canary")]
            Self::AvxVnniAll => "avxvnni_all",
            #[cfg(feature = "avxvnni-canary")]
            Self::AvxVnniMultirow => "avxvnni_multirow",
        }
    }

    fn provider(self) -> Result<&'static dyn Qwen3PackedFfnProvider, String> {
        match self {
            #[cfg(target_arch = "aarch64")]
            Self::NeonClassicInteger => Ok(&CLASSIC_INTEGER_PROVIDER),
            Self::Avx2ClassicInteger => {
                #[cfg(target_arch = "x86_64")]
                if std::is_x86_feature_detected!("avx2") {
                    return Ok(&CLASSIC_INTEGER_PROVIDER);
                }
                Err("qwen3_cpu_projection_avx2_unavailable".into())
            }
            Self::Avx2Q8DecodeWidePrefill | Self::Avx2Q8All => {
                #[cfg(target_arch = "x86_64")]
                if std::is_x86_feature_detected!("avx2") {
                    return Ok(if self == Self::Avx2Q8All { &AVX2_Q8_ALL_PROVIDER } else { &AVX2_Q8_DECODE_PROVIDER });
                }
                Err("qwen3_cpu_projection_avx2_unavailable".into())
            }
            Self::Reference => Ok(&REFERENCE_PROVIDER),
            Self::Avx2 => {
                #[cfg(target_arch = "x86_64")]
                if std::is_x86_feature_detected!("avx2") {
                    return Ok(&AVX2_PROVIDER);
                }
                Err("qwen3_cpu_projection_avx2_unavailable".into())
            }
            Self::Avx2FusedFfn => {
                #[cfg(target_arch = "x86_64")]
                if std::is_x86_feature_detected!("avx2") {
                    return Ok(&AVX2_FUSED_FFN_PROVIDER);
                }
                Err("qwen3_cpu_projection_avx2_unavailable".into())
            }
            Self::Avx2AdaptiveFfnQkv => {
                #[cfg(target_arch = "x86_64")]
                if std::is_x86_feature_detected!("avx2") {
                    return Ok(&AVX2_ADAPTIVE_FFN_QKV_PROVIDER);
                }
                Err("qwen3_cpu_projection_avx2_unavailable".into())
            }
            Self::Avx2AdaptiveRowInterleaved => {
                #[cfg(target_arch = "x86_64")]
                if std::is_x86_feature_detected!("avx2") {
                    return Ok(&AVX2_ADAPTIVE_ROW_INTERLEAVED_PROVIDER);
                }
                Err("qwen3_cpu_projection_avx2_unavailable".into())
            }
            #[cfg(feature = "avx512-canary")]
            Self::Avx512 => {
                #[cfg(target_arch = "x86_64")]
                if std::is_x86_feature_detected!("avx512f") {
                    return Ok(&AVX512_PROVIDER);
                }
                Err("qwen3_cpu_projection_avx512_unavailable".into())
            }
            #[cfg(feature = "avx512-canary")]
            Self::Avx512WidePrefill => {
                #[cfg(target_arch = "x86_64")]
                if std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx2") {
                    return Ok(&AVX512_WIDE_PROVIDER);
                }
                Err("qwen3_cpu_projection_avx512_unavailable".into())
            }
            #[cfg(feature = "avx512-canary")]
            Self::Avx512MatrixPrefill => {
                #[cfg(target_arch = "x86_64")]
                if std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx2") {
                    return Ok(&AVX512_MATRIX_PROVIDER);
                }
                Err("qwen3_cpu_projection_avx512_unavailable".into())
            }
            #[cfg(feature = "avxvnni-canary")]
            Self::AvxVnniFfn => {
                #[cfg(target_arch = "x86_64")]
                if std::is_x86_feature_detected!("avxvnni") {
                    return Ok(&AVX_VNNI_FFN_PROVIDER);
                }
                Err("qwen3_cpu_projection_avxvnni_unavailable".into())
            }
            #[cfg(feature = "avxvnni-canary")]
            Self::AvxVnniAll => {
                #[cfg(target_arch = "x86_64")]
                if std::is_x86_feature_detected!("avxvnni") {
                    return Ok(&AVX_VNNI_ALL_PROVIDER);
                }
                Err("qwen3_cpu_projection_avxvnni_unavailable".into())
            }
            #[cfg(feature = "avxvnni-canary")]
            Self::AvxVnniMultirow => {
                #[cfg(target_arch = "x86_64")]
                if std::is_x86_feature_detected!("avxvnni") {
                    return Ok(&AVX_VNNI_MULTIROW_PROVIDER);
                }
                Err("qwen3_cpu_projection_avxvnni_unavailable".into())
            }
            Self::Auto => {
                #[cfg(target_arch = "x86_64")]
                if std::is_x86_feature_detected!("avx2") {
                    return Ok(&AVX2_ADAPTIVE_ROW_INTERLEAVED_PROVIDER);
                }
                Ok(&REFERENCE_PROVIDER)
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Qwen3CpuTopKRow {
    pub ids: Vec<usize>,
    pub values: Vec<f32>,
    pub nonfinite_count: usize,
}

#[derive(Clone, Debug)]
pub struct Qwen3CpuTokenExecution {
    pub selected_token_id: u32,
    pub topk: Qwen3CpuTopKRow,
    pub position: usize,
    pub block_wall_us: Vec<u64>,
    pub block_stage_wall_us: Vec<[u64; 7]>,
    pub output_head_wall_us: u64,
    pub elapsed_us: u64,
    pub receipt: Value,
}

#[derive(Clone, Debug)]
pub struct Qwen3CpuPromptExecution {
    pub selected_token_id: u32,
    pub topk: Qwen3CpuTopKRow,
    pub start_position: usize,
    pub prompt_rows: usize,
    pub block_wall_us: Vec<u64>,
    pub block_stage_wall_us: Vec<[u64; 7]>,
    pub output_head_wall_us: u64,
    pub elapsed_us: u64,
    pub receipt: Value,
}

#[derive(Clone, Debug)]
struct Qwen3CpuBodyExecution {
    position: usize,
    hidden: Vec<f32>,
    block_wall_us: Vec<u64>,
    block_stage_wall_us: Vec<[u64; 7]>,
}

#[derive(Debug, Default)]
struct Qwen3CpuKvCache {
    #[cfg(feature = "head-major-kv")]
    heads: lokai_backend_cpu::HeadRows,
    key: Vec<f32>,
    value: Vec<f32>,
    rows: usize,
}

impl Qwen3CpuKvCache {
    fn append(&mut self, geometry: &Qwen3DenseGeometry, k: &[f32], v: &[f32], rows: usize) -> Result<(), String> {
        if rows == 0 || geometry.key_value_width().checked_mul(rows) != Some(k.len()) || k.len() != v.len() {
            return Err("qwen3_cpu_attention_shape".into());
        }
        #[cfg(feature = "head-major-kv")]
        if geometry.head_dim == 128 && geometry.key_value_heads.checked_mul(4) == Some(geometry.attention_heads) {
            self.heads.append(geometry.key_value_heads, k, v)
                .map_err(|_| "qwen3_cpu_attention_shape".to_string())?;
            self.rows = self.heads.rows();
            return Ok(());
        }
        self.key.extend_from_slice(k);
        self.value.extend_from_slice(v);
        self.rows += rows;
        Ok(())
    }

    fn prompt_attention(
        &self, geometry: &Qwen3DenseGeometry, query: &[f32], start_position: usize, rows: usize,
    ) -> Result<Vec<f32>, String> {
        #[cfg(feature = "head-major-kv")]
        if self.heads.heads() != 0 {
            return self.heads.attention(query, start_position)
                .map_err(|_| "qwen3_cpu_attention_shape".into());
        }
        lokai_backend_cpu::causal_gqa_prompt_rows(
            lokai_backend_cpu::GqaGeometry { query_heads: geometry.attention_heads,
                key_value_heads: geometry.key_value_heads, head_dim: geometry.head_dim },
            query, &self.key, &self.value, self.rows, start_position, rows,
        ).map_err(|_| "qwen3_cpu_attention_shape".into())
    }

    fn valid(&self, rows: usize, _width: usize, expected: usize) -> bool {
        if self.rows != rows { return false; }
        #[cfg(feature = "head-major-kv")]
        if self.heads.heads() != 0 {
            return self.heads.rows() == rows && _width == self.heads.heads() * 128
                && self.key.is_empty() && self.value.is_empty();
        }
        self.key.len() == expected && self.value.len() == expected
    }

    #[cfg(test)]
    fn copy_rows(&self) -> [Vec<f32>; 2] {
        #[cfg(feature = "head-major-kv")]
        if self.heads.heads() != 0 { return self.heads.copy_rows(); }
        [self.key.clone(), self.value.clone()]
    }

    fn truncate(&mut self, rows: usize, width: usize) {
        #[cfg(feature = "head-major-kv")]
        self.heads.truncate(rows);
        self.key.truncate(rows * width);
        self.value.truncate(rows * width);
        self.rows = rows;
    }

    fn single_row_group(&self) -> Option<usize> {
        #[cfg(feature = "head-major-kv")]
        if self.heads.heads() != 0 {
            return Some(self.heads.single_row_group());
        }
        None
    }

    fn reset(&mut self) { self.truncate(0, 0); }
}

#[derive(Debug)]
pub struct Qwen3CpuModelSession {
    source_pack: Arc<Qwen3CpuSourcePack>,
    projection_mode: Qwen3CpuProjectionMode,
    context_capacity_rows: usize,
    caches: Vec<Qwen3CpuKvCache>,
    cache_rows: usize,
    execution_ordinal: u64,
    pub(crate) cancellation_epoch: Arc<AtomicU64>,
    pub(crate) ranked_tokens: Option<crate::execution_trace::RankedTokens>,
    #[cfg(feature = "shared-warden-canary")]
    pub(crate) warden: Option<crate::warden::CpuWarden>,
}

struct Qwen3CpuPrefillBlockLease {
    sources: Arc<Qwen3CpuBlockSources>,
    source_cache_hit: bool,
    tile_count: u64,
}

struct Qwen3CpuPromptWideProvider<'a> {
    session: &'a mut Qwen3CpuModelSession,
    prompt_token_ids: &'a [u32],
    top_k: Option<usize>,
    geometry: Qwen3DenseGeometry,
    projection_provider: &'static dyn Qwen3PackedFfnProvider,
    start_position: usize,
    hidden: Option<Vec<f32>>,
    block_wall_us: Vec<u64>,
    block_stage_wall_us: Vec<[u64; 7]>,
    output_head_wall_us: u64,
    topk: Option<Qwen3CpuTopKRow>,
    selected_token_id: Option<u32>,
    aborted: bool,
}

impl Qwen3CpuModelSession {
    pub fn open(
        source_pack: Arc<Qwen3CpuSourcePack>,
        projection_mode: Qwen3CpuProjectionMode,
        context_capacity_rows: usize,
    ) -> Result<Self, String> {
        let geometry = &source_pack.role_plan().geometry;
        if context_capacity_rows == 0 || context_capacity_rows > geometry.context_length {
            return Err(format!(
                "qwen3_cpu_session_context_capacity:{context_capacity_rows}:maximum={}",
                geometry.context_length
            ));
        }
        projection_mode.provider()?;
        Ok(Self {
            caches: (0..geometry.layer_count)
                .map(|_| Qwen3CpuKvCache::default())
                .collect(),
            source_pack,
            projection_mode,
            context_capacity_rows,
            cache_rows: 0,
            execution_ordinal: 0,
            cancellation_epoch: Arc::new(AtomicU64::new(0)),
            ranked_tokens: None,
            #[cfg(feature = "shared-warden-canary")]
            warden: None,
        })
    }

    #[cfg(all(target_arch = "x86_64", feature = "cpu-ffn-panels"))]
    pub(crate) fn panel_receipt(&self) -> serde_json::Value {
        self.source_pack.panel_receipt()
    }

    pub fn cache_rows(&self) -> usize {
        self.cache_rows
    }

    pub(crate) fn source_pack(&self) -> &Qwen3CpuSourcePack {
        &self.source_pack
    }

    pub(crate) fn check_cancellation(&self) -> Result<(), String> {
        if self.cancellation_epoch.load(Ordering::Acquire) > 0 {
            return Err("qwen3_cpu_cancelled".into());
        }
        Ok(())
    }

    pub fn context_capacity_rows(&self) -> usize {
        self.context_capacity_rows
    }

    pub fn projection_mode(&self) -> Qwen3CpuProjectionMode {
        self.projection_mode
    }

    pub fn reset(&mut self) {
        for cache in &mut self.caches {
            cache.reset();
        }
        self.cache_rows = 0;
    }

    /// Retain a prefix of this dense causal session without replaying it.
    /// Validate every layer before discarding anything; keep allocations hot.
    pub fn retain_prefix(&mut self, rows: usize) -> Result<(), String> {
        let geometry = &self.source_pack.role_plan().geometry;
        let width = geometry.key_value_heads * geometry.head_dim;
        let expected = self.cache_rows.checked_mul(width).ok_or("kv_size_overflow")?;
        if rows > self.cache_rows
            || self.caches.iter().any(|c| {
                !c.valid(self.cache_rows, width, expected)
            })
        {
            return Err("qwen3_cpu_invalid_kv_prefix".into());
        }
        for cache in &mut self.caches {
            cache.truncate(rows, width);
        }
        self.cache_rows = rows;
        Ok(())
    }

    pub fn execute_token(
        &mut self,
        token_id: u32,
        top_k: usize,
    ) -> Result<Qwen3CpuTokenExecution, String> {
        let geometry = self.source_pack.role_plan().geometry.clone();
        if top_k == 0 || top_k > geometry.vocabulary_size {
            return Err(format!("qwen3_cpu_session_topk_invalid:{top_k}"));
        }
        let provider = self.projection_mode.provider()?;
        let started = Instant::now();
        let body = self.execute_token_body(token_id)?;
        let output_started = Instant::now();
        let topk = output_topk(
            provider,
            self.source_pack.terminal().output_head.clone(),
            self.source_pack.terminal().final_norm.as_slice(),
            geometry.rms_norm_epsilon,
            &body.hidden,
            top_k,
        )?;
        let output_head_wall_us = elapsed_us(output_started);
        let selected_token_id = u32::try_from(
            *topk
                .ids
                .first()
                .ok_or_else(|| "qwen3_cpu_session_selected_token_missing".to_string())?,
        )
        .map_err(|_| "qwen3_cpu_session_selected_token_overflow".to_string())?;
        if let Some(trace) = &mut self.ranked_tokens {
            trace.push(selected_token_id, &topk)?;
        }
        let elapsed_us = elapsed_us(started);
        let receipt = json!({
            "schema_version": "lokai.qwen3.packed.cpu.token-execution.v2",
            "owner": "lokai_model_qwen3_cpu",
            "model_architecture": "standard_qwen3",
            "backend": "cpu",
            "qtype": self.source_pack.primary_qtype(),
            "matrix_qtypes": self.source_pack.matrix_qtypes(),
            "projection_mode_requested": self.projection_mode.id(),
            "projection_provider": provider.provider_id(),
            "attention_input_schedule": provider.attention_input_schedule(1),
            "ffn_schedule": provider.ffn_schedule(1),
            "source_pack_identity_sha256": self.source_pack.stable_source_identity_sha256(),
            "role_plan_sha256": self.source_pack.role_plan().fingerprint_sha256,
            "execution_ordinal": self.execution_ordinal,
            "input_token_id": token_id,
            "selected_token_id": selected_token_id,
            "position": body.position,
            "cache_rows_after": self.cache_rows,
            "context_capacity_rows": self.context_capacity_rows,
            "model_block_count": geometry.layer_count,
            "executed_block_count": body.block_wall_us.len(),
            "full_depth_executed": body.block_wall_us.len() == geometry.layer_count,
            "top_k": top_k,
            "nonfinite_count": topk.nonfinite_count,
            "block_wall_us": body.block_wall_us,
            "block_stage_labels": QWEN3_CPU_BLOCK_STAGE_LABELS,
            "block_stage_wall_us": body.block_stage_wall_us,
            "block_stage_sums_us": summarize_block_stage_wall(&body.block_stage_wall_us),
            "output_head_wall_us": output_head_wall_us,
            "output_head_executed": true,
            "elapsed_us": elapsed_us,
            "native_prompt_embedding": true,
            "native_token_feedback": true,
            "persistent_kv_owned_by_module": true,
            "full_vocabulary_output_head": true,
            "mmap_is_residency": false,
            "monolith_dependency": false,
            "python_hot_callback": false,
            "torch_runtime_dependency": false,
        });
        Ok(Qwen3CpuTokenExecution {
            selected_token_id,
            topk,
            position: body.position,
            block_wall_us: body.block_wall_us,
            block_stage_wall_us: body.block_stage_wall_us,
            output_head_wall_us,
            elapsed_us,
            receipt,
        })
    }

    /// Execute a complete prompt through the model-neutral block-major prefill engine.
    pub fn execute_prompt_blockwise(
        &mut self,
        prompt_token_ids: &[u32],
        top_k: usize,
    ) -> Result<Qwen3CpuPromptExecution, String> {
        let (provider, prefill, elapsed) = self.prefill_tile(prompt_token_ids, Some(top_k))?;
        provider.finish(prefill, elapsed)
    }

    /// Commit a nonterminal chunk to KV. Its vocabulary logits would be discarded.
    pub fn append_prompt_blockwise(&mut self, ids: &[u32]) -> Result<Vec<[u64; 7]>, String> {
        let (provider, _, _) = self.prefill_tile(ids, None)?;
        Ok(provider.block_stage_wall_us)
    }

    fn prefill_tile<'a>(
        &'a mut self,
        prompt_token_ids: &'a [u32],
        top_k: Option<usize>,
    ) -> Result<(Qwen3CpuPromptWideProvider<'a>, PrefillExecutionReceipt, u64), String> {
        let geometry = self.source_pack.role_plan().geometry.clone();
        if prompt_token_ids.is_empty() {
            return Err("qwen3_cpu_blockwise_prompt_empty".into());
        }
        if let Some(k) = top_k {
            if k == 0 || k > geometry.vocabulary_size {
                return Err(format!("qwen3_cpu_session_topk_invalid:{k}"));
            }
        }
        let prompt_rows = prompt_token_ids.len();
        if self
            .cache_rows
            .checked_add(prompt_rows)
            .map_or(true, |rows| rows > self.context_capacity_rows)
        {
            return Err(format!(
                "qwen3_cpu_blockwise_context_exceeded:{prompt_rows}:remaining={}",
                self.context_capacity_rows.saturating_sub(self.cache_rows)
            ));
        }

        let block_count = u32::try_from(geometry.layer_count)
            .map_err(|_| "qwen3_cpu_prefill_block_count_overflow".to_string())?;
        let tile_rows = u32::try_from(prompt_rows)
            .map_err(|_| "qwen3_cpu_prefill_tile_rows_overflow".to_string())?;
        let plan = PrefillExecutionPlan::new(
            block_count,
            tile_rows,
            self.context_capacity_rows as u64,
            vec![PrefillSequence {
                sequence_id: 0,
                cache_rows_before: self.cache_rows as u64,
                prompt_rows: prompt_rows as u64,
            }],
        )
        .map_err(|error| format!("qwen3_cpu_prefill_plan:{error}"))?;
        let projection_provider = self.projection_mode.provider()?;
        let started = Instant::now();
        let mut provider = Qwen3CpuPromptWideProvider::new(
            self,
            prompt_token_ids,
            top_k,
            geometry,
            projection_provider,
        );
        #[cfg(feature = "action-progress")]
        let mut events = ModelPrefillProgress::from_environment(block_count, prompt_rows);
        #[cfg(not(feature = "action-progress"))]
        let mut events = NoopPrefillEventSink;
        let prefill = PrefillEngine
            .execute(&mut provider, &plan, &mut events)
            .map_err(|error| format!("qwen3_cpu_prefill_engine:{error}"))?;
        Ok((provider, prefill, elapsed_us(started)))
    }

    /// Token-major baseline for exact blockwise-prefill qualification.
    pub fn execute_prompt_tokenwise_canary(
        &mut self,
        prompt_token_ids: &[u32],
        top_k: usize,
    ) -> Result<Qwen3CpuPromptExecution, String> {
        let geometry = self.source_pack.role_plan().geometry.clone();
        if prompt_token_ids.is_empty() {
            return Err("qwen3_cpu_tokenwise_prompt_empty".into());
        }
        if top_k == 0 || top_k > geometry.vocabulary_size {
            return Err(format!("qwen3_cpu_session_topk_invalid:{top_k}"));
        }
        let prompt_rows = prompt_token_ids.len();
        if self
            .cache_rows
            .checked_add(prompt_rows)
            .map_or(true, |rows| rows > self.context_capacity_rows)
        {
            return Err(format!(
                "qwen3_cpu_tokenwise_context_exceeded:{prompt_rows}:remaining={}",
                self.context_capacity_rows.saturating_sub(self.cache_rows)
            ));
        }

        let provider = self.projection_mode.provider()?;
        let started = Instant::now();
        let start_position = self.cache_rows;
        let mut block_wall_us = vec![0u64; geometry.layer_count];
        let mut block_stage_wall_us = vec![[0u64; 7]; geometry.layer_count];
        for token_id in &prompt_token_ids[..prompt_rows - 1] {
            let body = self.execute_token_body(*token_id)?;
            accumulate_block_wall(&mut block_wall_us, &body.block_wall_us)?;
            accumulate_block_stage_wall(&mut block_stage_wall_us, &body.block_stage_wall_us)?;
        }
        let terminal = self.execute_token(prompt_token_ids[prompt_rows - 1], top_k)?;
        accumulate_block_wall(&mut block_wall_us, &terminal.block_wall_us)?;
        accumulate_block_stage_wall(&mut block_stage_wall_us, &terminal.block_stage_wall_us)?;
        let elapsed_us = elapsed_us(started);
        let receipt = json!({
            "schema_version": "lokai.qwen3.packed.cpu.tokenwise-prefill-baseline.v1",
            "owner": "lokai_model_qwen3_cpu",
            "qtype": self.source_pack.primary_qtype(),
            "projection_mode_requested": self.projection_mode.id(),
            "projection_provider": provider.provider_id(),
            "attention_input_schedule": provider.attention_input_schedule(1),
            "ffn_schedule": provider.ffn_schedule(1),
            "source_pack_identity_sha256": self.source_pack.stable_source_identity_sha256(),
            "role_plan_sha256": self.source_pack.role_plan().fingerprint_sha256,
            "start_position": start_position,
            "prompt_rows": prompt_rows,
            "cache_rows_after": self.cache_rows,
            "model_block_count": geometry.layer_count,
            "executed_block_count": geometry.layer_count.saturating_mul(prompt_rows),
            "full_depth_executed": true,
            "block_wall_us": block_wall_us,
            "block_stage_labels": QWEN3_CPU_BLOCK_STAGE_LABELS,
            "block_stage_wall_us": block_stage_wall_us,
            "block_stage_sums_us": summarize_block_stage_wall(&block_stage_wall_us),
            "output_head_wall_us": terminal.output_head_wall_us,
            "output_head_executed_rows": 1,
            "output_head_skipped_rows": prompt_rows.saturating_sub(1),
            "selected_token_id": terminal.selected_token_id,
            "top_k": top_k,
            "nonfinite_count": terminal.topk.nonfinite_count,
            "elapsed_us": elapsed_us,
            "execution_shape": "token_major_causal_prompt_rows",
            "qualified_for_product_auto": true,
            "monolith_dependency": false,
        });
        Ok(Qwen3CpuPromptExecution {
            selected_token_id: terminal.selected_token_id,
            topk: terminal.topk,
            start_position,
            prompt_rows,
            block_wall_us,
            block_stage_wall_us,
            output_head_wall_us: terminal.output_head_wall_us,
            elapsed_us,
            receipt,
        })
    }

    fn execute_token_body(&mut self, token_id: u32) -> Result<Qwen3CpuBodyExecution, String> {
        self.check_cancellation()?;
        if self.cache_rows >= self.context_capacity_rows {
            return Err(format!(
                "qwen3_cpu_session_context_exceeded:{}>={}",
                self.cache_rows, self.context_capacity_rows
            ));
        }
        let geometry = self.source_pack.role_plan().geometry.clone();
        let provider = self.projection_mode.provider()?;
        let position = self.cache_rows;
        let mut hidden = self.source_pack.embedding(token_id)?;
        let mut block_wall_us = Vec::with_capacity(geometry.layer_count);
        let mut block_stage_wall_us = Vec::with_capacity(geometry.layer_count);
        for block_index in 0..geometry.layer_count {
            self.check_cancellation()?;
            let block_started = Instant::now();
            let sources = self.source_pack.block(block_index)?;
            let (next_hidden, stage_wall_us) = execute_block(
                provider,
                &geometry,
                &sources,
                &mut self.caches[block_index],
                &hidden,
                position,
            )?;
            hidden = next_hidden;
            block_wall_us.push(elapsed_us(block_started));
            block_stage_wall_us.push(stage_wall_us);
        }
        self.cache_rows += 1;
        self.execution_ordinal = self.execution_ordinal.saturating_add(1);
        Ok(Qwen3CpuBodyExecution {
            position,
            hidden,
            block_wall_us,
            block_stage_wall_us,
        })
    }

    pub fn execute_greedy(
        &mut self,
        prompt_token_ids: &[u32],
        maximum_new_tokens: usize,
        top_k: usize,
    ) -> Result<(Vec<u32>, Value), String> {
        if prompt_token_ids.is_empty() || maximum_new_tokens == 0 {
            return Err("qwen3_cpu_greedy_request_invalid".into());
        }
        let required = prompt_token_ids
            .len()
            .checked_add(maximum_new_tokens.saturating_sub(1))
            .ok_or_else(|| "qwen3_cpu_greedy_context_overflow".to_string())?;
        if self.cache_rows.checked_add(required).unwrap_or(usize::MAX) > self.context_capacity_rows
        {
            return Err(format!(
                "qwen3_cpu_greedy_context_exceeded:{required}:remaining={}",
                self.context_capacity_rows.saturating_sub(self.cache_rows)
            ));
        }
        let started = Instant::now();
        let mut generated = Vec::with_capacity(maximum_new_tokens);
        let mut input = prompt_token_ids.to_vec();
        let prompt_rows = input.len();
        #[cfg(feature = "action-progress")]
        let mut progress = ModelActionProgress::from_environment();
        #[cfg(feature = "action-progress")]
        let mut visible = VisibleTokens::default();
        let mut row_wall_us = Vec::with_capacity(required);
        let mut row_receipts = Vec::with_capacity(required);
        let model_block_count = self.source_pack.role_plan().geometry.layer_count;
        let mut index = 0usize;
        while index < input.len() {
            let output_head_executed = prompt_output_head_required(index, prompt_rows);
            let row_started = Instant::now();
            let (
                selected_token_id,
                nonfinite_count,
                block_wall_us,
                block_stage_wall_us,
                output_head_wall_us,
            ) = if output_head_executed {
                let execution = self.execute_token(input[index], top_k)?;
                (
                    Some(execution.selected_token_id),
                    execution.topk.nonfinite_count,
                    execution.block_wall_us,
                    execution.block_stage_wall_us,
                    execution.output_head_wall_us,
                )
            } else {
                let body = self.execute_token_body(input[index])?;
                (None, 0, body.block_wall_us, body.block_stage_wall_us, 0)
            };
            let row_elapsed_us = elapsed_us(row_started);
            row_wall_us.push(row_elapsed_us);
            let block_wall_sum_us = block_wall_us.iter().copied().sum::<u64>();
            let block_wall_max_us = block_wall_us.iter().copied().max().unwrap_or_default();
            let executed_block_count = block_wall_us.len();
            row_receipts.push(json!({
                "row_index": index,
                "phase": if index < prompt_rows { "prompt" } else { "decode" },
                "generation_index": if index + 1 >= prompt_rows { Some(generated.len()) } else { None },
                "input_token_id": input[index],
                "selected_token_id": selected_token_id,
                "elapsed_us": row_elapsed_us,
                "model_block_count": model_block_count,
                "executed_block_count": executed_block_count,
                "full_depth_executed": executed_block_count == model_block_count,
                "block_wall_sum_us": block_wall_sum_us,
                "block_wall_max_us": block_wall_max_us,
                "block_wall_us": block_wall_us,
                "block_stage_wall_us": block_stage_wall_us,
                "block_stage_sums_us": summarize_block_stage_wall(&block_stage_wall_us),
                "output_head_wall_us": output_head_wall_us,
                "output_head_executed": output_head_executed,
                "nonfinite_count": nonfinite_count,
            }));
            #[cfg(feature = "action-progress")]
            if index < prompt_rows {
                progress.observe_prompt_row(index + 1, prompt_rows);
            }
            if index + 1 >= prompt_rows {
                let selected_token_id = selected_token_id
                    .ok_or_else(|| "qwen3_cpu_greedy_selected_token_missing".to_string())?;
                generated.push(selected_token_id);
                let (_hidden, stop) = self.observe_selection(selected_token_id);
                let done = stop || generated.len() >= maximum_new_tokens;
                #[cfg(feature = "action-progress")]
                progress.observe_visible(visible.push(&generated, _hidden, done), generated.len(), done);
                if done {
                    break;
                }
                input.push(selected_token_id);
            }
            index += 1;
        }
        let (executed_block_count, full_depth_executed) =
            summarize_block_execution(&row_receipts, model_block_count);
        let generated_sha256: [u8; 32] = {
            let mut hasher = Sha256::new();
            for token in &generated {
                hasher.update(token.to_le_bytes());
            }
            hasher.finalize().into()
        };
        let elapsed_us = elapsed_us(started);
        Ok((
            generated.clone(),
            json!({
                "schema_version": "lokai.qwen3.packed.cpu.greedy-execution.v4",
                "cpu_single_row_group": self.caches.first().and_then(Qwen3CpuKvCache::single_row_group),
                "qtype": self.source_pack.primary_qtype(),
                "matrix_qtypes": self.source_pack.matrix_qtypes(),
                "prompt_token_count": prompt_token_ids.len(),
                "generated_token_count": generated.len(),
                "generated_token_ids_sha256": hex_digest(&generated_sha256),
                "cache_rows_after": self.cache_rows,
                "row_wall_us": row_wall_us,
                "row_receipts": row_receipts,
                "block_stage_labels": QWEN3_CPU_BLOCK_STAGE_LABELS,
                "elapsed_us": elapsed_us,
                "stop_reason": if generated.last().is_some_and(|token| self.source_pack.role_plan().geometry.eos_token_ids.contains(token)) { "stop_token" } else { "maximum_steps" },
                "model_block_count": model_block_count,
                "executed_block_count": executed_block_count,
                "full_depth_executed": full_depth_executed,
                "prompt_output_head_policy": {
                    "mode": "terminal_prompt_row_only",
                    "executed_prompt_rows": 1,
                    "skipped_prompt_rows": prompt_rows.saturating_sub(1),
                },
                "runtime_owner": "rust_whole_session",
                "monolith_dependency": false,
            }),
        ))
    }

    fn observe_selection(&mut self, token: u32) -> (bool, bool) {
        let eos = self.source_pack.role_plan().geometry.eos_token_ids.contains(&token);
        #[cfg(feature = "shared-warden-canary")]
        if let Some(warden) = &mut self.warden {
            return warden.observe(token, eos);
        }
        (eos, eos)
    }

    pub fn execute_greedy_blockwise_canary(
        &mut self,
        prompt_token_ids: &[u32],
        maximum_new_tokens: usize,
        top_k: usize,
    ) -> Result<(Vec<u32>, Value), String> {
        if prompt_token_ids.is_empty() || maximum_new_tokens == 0 {
            return Err("qwen3_cpu_blockwise_greedy_request_invalid".into());
        }
        let required = prompt_token_ids
            .len()
            .checked_add(maximum_new_tokens.saturating_sub(1))
            .ok_or_else(|| "qwen3_cpu_blockwise_greedy_context_overflow".to_string())?;
        if self
            .cache_rows
            .checked_add(required)
            .map_or(true, |rows| rows > self.context_capacity_rows)
        {
            return Err(format!(
                "qwen3_cpu_blockwise_greedy_context_exceeded:{required}:remaining={}",
                self.context_capacity_rows.saturating_sub(self.cache_rows)
            ));
        }

        let provider = self.projection_mode.provider()?;
        let started = Instant::now();
        let model_block_count = self.source_pack.role_plan().geometry.layer_count;
        let prompt = self.execute_prompt_blockwise(prompt_token_ids, top_k)?;
        let prompt_prefill_engine = prompt
            .receipt
            .get("prefill_engine")
            .cloned()
            .ok_or_else(|| "qwen3_cpu_blockwise_prefill_engine_receipt_missing".to_string())?;
        if prompt_prefill_engine
            .get("schema_version")
            .and_then(Value::as_str)
            != Some("lokai.prefill.execution_receipt.v1")
            || prompt_prefill_engine
                .get("decode_handoff_ready")
                .and_then(Value::as_bool)
                != Some(true)
            || prompt_prefill_engine
                .get("block_count")
                .and_then(Value::as_u64)
                != Some(model_block_count as u64)
            || prompt_prefill_engine
                .get("prompt_rows_per_block")
                .and_then(Value::as_u64)
                != Some(prompt_token_ids.len() as u64)
        {
            return Err("qwen3_cpu_blockwise_prefill_engine_receipt_invalid".into());
        }
        let prompt_body_wall_us = prompt.block_wall_us.iter().copied().sum::<u64>();
        let mut generated = vec![prompt.selected_token_id];
        let mut decode_row_receipts = Vec::with_capacity(maximum_new_tokens.saturating_sub(1));
        #[cfg(feature = "action-progress")]
        let mut progress = ModelActionProgress::from_environment();
        #[cfg(feature = "action-progress")]
        let mut visible = VisibleTokens::default();
        loop {
            let input_token_id = *generated.last().expect("seeded above");
            let (_hidden, stop) = self.observe_selection(input_token_id);
            let done = stop || generated.len() >= maximum_new_tokens;
            #[cfg(feature = "action-progress")]
            progress.observe_visible(visible.push(&generated, _hidden, done), generated.len(), done);
            if done {
                break;
            }
            let row_started = Instant::now();
            let execution = self.execute_token(input_token_id, top_k)?;
            let row_elapsed_us = elapsed_us(row_started);
            let block_wall_sum_us = execution.block_wall_us.iter().copied().sum::<u64>();
            let block_wall_max_us = execution
                .block_wall_us
                .iter()
                .copied()
                .max()
                .unwrap_or_default();
            let generation_index = generated.len();
            decode_row_receipts.push(json!({
                "row_index": prompt_token_ids.len() + generation_index - 1,
                "phase": "decode",
                "generation_index": generation_index,
                "input_token_id": input_token_id,
                "selected_token_id": execution.selected_token_id,
                "elapsed_us": row_elapsed_us,
                "model_block_count": model_block_count,
                "executed_block_count": execution.block_wall_us.len(),
                "full_depth_executed": execution.block_wall_us.len() == model_block_count,
                "block_wall_sum_us": block_wall_sum_us,
                "block_wall_max_us": block_wall_max_us,
                "block_wall_us": execution.block_wall_us,
                "block_stage_wall_us": execution.block_stage_wall_us,
                "block_stage_sums_us": summarize_block_stage_wall(&execution.block_stage_wall_us),
                "projection_provider": provider.provider_id(),
                "attention_input_schedule": provider.attention_input_schedule(1),
                "ffn_schedule": provider.ffn_schedule(1),
                "output_head_wall_us": execution.output_head_wall_us,
                "output_head_executed": true,
                "nonfinite_count": execution.topk.nonfinite_count,
            }));
            generated.push(execution.selected_token_id);
        }

        let generated_sha256: [u8; 32] = {
            let mut hasher = Sha256::new();
            for token in &generated {
                hasher.update(token.to_le_bytes());
            }
            hasher.finalize().into()
        };
        let decode_executed_blocks = decode_row_receipts
            .iter()
            .filter_map(|row| row.get("executed_block_count").and_then(Value::as_u64))
            .sum::<u64>() as usize;
        let prompt_executed_blocks = model_block_count.saturating_mul(prompt_token_ids.len());
        let full_depth_executed = prompt.block_wall_us.len() == model_block_count
            && decode_row_receipts
                .iter()
                .all(|row| row.get("full_depth_executed").and_then(Value::as_bool) == Some(true));
        let elapsed_us = elapsed_us(started);
        Ok((
            generated.clone(),
            json!({
                "schema_version": "lokai.qwen3.packed.cpu.greedy-execution.v5",
                "cpu_single_row_group": self.caches.first().and_then(Qwen3CpuKvCache::single_row_group),
                "qtype": self.source_pack.primary_qtype(),
                "matrix_qtypes": self.source_pack.matrix_qtypes(),
                "projection_mode_requested": self.projection_mode.id(),
                "projection_provider": provider.provider_id(),
                "prompt_attention_input_schedule": provider.attention_input_schedule(prompt_token_ids.len()),
                "decode_attention_input_schedule": provider.attention_input_schedule(1),
                "prompt_ffn_schedule": provider.ffn_schedule(prompt_token_ids.len()),
                "decode_ffn_schedule": provider.ffn_schedule(1),
                "cpu_attention_schedule": cpu_attention_schedule_id(),
                "prompt_token_count": prompt_token_ids.len(),
                "generated_token_count": generated.len(),
                "generated_token_ids_sha256": hex_digest(&generated_sha256),
                "cache_rows_after": self.cache_rows,
                "row_wall_us": decode_row_receipts.iter().filter_map(|row| row.get("elapsed_us").and_then(Value::as_u64)).collect::<Vec<_>>(),
                "row_receipts": decode_row_receipts,
                "block_stage_labels": QWEN3_CPU_BLOCK_STAGE_LABELS,
                "prompt_batch_receipt": {
                    "schema_version": "lokai.qwen3.packed.cpu.blockwise-prompt-batch.v1",
                    "execution_shape": "block_major_causal_prompt_rows",
                    "row_count": prompt_token_ids.len(),
                    "elapsed_us": prompt.elapsed_us,
                    "model_body_us": prompt_body_wall_us,
                    "output_head_wall_us": prompt.output_head_wall_us,
                    "residual_us": prompt.elapsed_us.saturating_sub(prompt_body_wall_us).saturating_sub(prompt.output_head_wall_us),
                    "model_block_count": model_block_count,
                    "executed_block_count": prompt_executed_blocks,
                    "full_depth_executed": prompt.block_wall_us.len() == model_block_count,
                    "block_wall_us": prompt.block_wall_us,
                    "block_stage_labels": QWEN3_CPU_BLOCK_STAGE_LABELS,
                    "block_stage_wall_us": prompt.block_stage_wall_us,
                    "block_stage_sums_us": summarize_block_stage_wall(&prompt.block_stage_wall_us),
                    "output_head_executed_rows": 1,
                    "output_head_skipped_rows": prompt_token_ids.len().saturating_sub(1),
                    "nonfinite_count": prompt.topk.nonfinite_count,
                    "projection_provider": provider.provider_id(),
                    "attention_input_schedule": provider.attention_input_schedule(prompt_token_ids.len()),
                    "ffn_schedule": provider.ffn_schedule(prompt_token_ids.len()),
                    "prefill_engine": prompt_prefill_engine,
                },
                "elapsed_us": elapsed_us,
                "stop_reason": if generated.last().is_some_and(|token| self.source_pack.role_plan().geometry.eos_token_ids.contains(token)) { "stop_token" } else { "maximum_steps" },
                "model_block_count": model_block_count,
                "executed_block_count": prompt_executed_blocks.saturating_add(decode_executed_blocks),
                "full_depth_executed": full_depth_executed,
                "prompt_output_head_policy": {
                    "mode": "block_major_terminal_prompt_row_only",
                    "executed_prompt_rows": 1,
                    "skipped_prompt_rows": prompt_token_ids.len().saturating_sub(1),
                },
                "prefill_execution": {
                    "mode": "block_major_causal_prompt_rows_canary",
                    "qualified_for_product_auto": false,
                },
                "runtime_owner": "rust_whole_session",
                "monolith_dependency": false,
            }),
        ))
    }
}

impl<'a> Qwen3CpuPromptWideProvider<'a> {
    fn new(
        session: &'a mut Qwen3CpuModelSession,
        prompt_token_ids: &'a [u32],
        top_k: Option<usize>,
        geometry: Qwen3DenseGeometry,
        projection_provider: &'static dyn Qwen3PackedFfnProvider,
    ) -> Self {
        let start_position = session.cache_rows;
        Self {
            session,
            prompt_token_ids,
            top_k,
            geometry,
            projection_provider,
            start_position,
            hidden: None,
            block_wall_us: Vec::new(),
            block_stage_wall_us: Vec::new(),
            output_head_wall_us: 0,
            topk: None,
            selected_token_id: None,
            aborted: false,
        }
    }

    fn finish(
        mut self,
        prefill: PrefillExecutionReceipt,
        elapsed_us: u64,
    ) -> Result<Qwen3CpuPromptExecution, String> {
        let topk = self
            .topk
            .take()
            .ok_or_else(|| "qwen3_cpu_prefill_topk_missing".to_string())?;
        let selected_token_id = self
            .selected_token_id
            .ok_or_else(|| "qwen3_cpu_prefill_selected_token_missing".to_string())?;
        let prompt_rows = self.prompt_token_ids.len();
        let receipt = json!({
            "schema_version": "lokai.qwen3.packed.cpu.blockwise-prefill-canary.v2",
            "owner": "lokai_model_qwen3_cpu",
            "model_architecture": "standard_qwen3",
            "backend": "cpu",
            "qtype": self.session.source_pack.primary_qtype(),
            "matrix_qtypes": self.session.source_pack.matrix_qtypes(),
            "projection_mode_requested": self.session.projection_mode.id(),
            "projection_provider": self.projection_provider.provider_id(),
            "attention_input_schedule": self.projection_provider.attention_input_schedule(prompt_rows),
            "ffn_schedule": self.projection_provider.ffn_schedule(prompt_rows),
            "source_pack_identity_sha256": self.session.source_pack.stable_source_identity_sha256(),
            "role_plan_sha256": self.session.source_pack.role_plan().fingerprint_sha256,
            "start_position": self.start_position,
            "prompt_rows": prompt_rows,
            "cache_rows_after": self.session.cache_rows,
            "context_capacity_rows": self.session.context_capacity_rows,
            "model_block_count": self.geometry.layer_count,
            "executed_block_count": self.block_wall_us.len(),
            "full_depth_executed": self.block_wall_us.len() == self.geometry.layer_count,
            "block_wall_us": self.block_wall_us,
            "block_stage_labels": QWEN3_CPU_BLOCK_STAGE_LABELS,
            "block_stage_wall_us": self.block_stage_wall_us,
            "block_stage_sums_us": summarize_block_stage_wall(&self.block_stage_wall_us),
            "output_head_wall_us": self.output_head_wall_us,
            "output_head_executed_rows": 1,
            "output_head_skipped_rows": prompt_rows.saturating_sub(1),
            "selected_token_id": selected_token_id,
            "top_k": self.top_k,
            "nonfinite_count": topk.nonfinite_count,
            "elapsed_us": elapsed_us,
            "execution_shape": "block_major_causal_prompt_rows",
            "prefill_engine": prefill,
            "persistent_kv_owned_by_module": true,
            "qualified_for_product_auto": false,
            "monolith_dependency": false,
            "python_hot_callback": false,
            "torch_runtime_dependency": false,
        });
        Ok(Qwen3CpuPromptExecution {
            selected_token_id,
            topk,
            start_position: self.start_position,
            prompt_rows,
            block_wall_us: self.block_wall_us,
            block_stage_wall_us: self.block_stage_wall_us,
            output_head_wall_us: self.output_head_wall_us,
            elapsed_us,
            receipt,
        })
    }
}

impl PrefillProvider for Qwen3CpuPromptWideProvider<'_> {
    type BlockLease = Qwen3CpuPrefillBlockLease;

    fn begin_prefill(&mut self, plan: &PrefillExecutionPlan) -> Result<(), String> {
        let sequence = plan
            .sequences
            .first()
            .ok_or_else(|| "qwen3_cpu_prefill_sequence_missing".to_string())?;
        if self.aborted
            || plan.sequences.len() != 1
            || plan.block_count as usize != self.geometry.layer_count
            || plan.tile_rows as usize != self.prompt_token_ids.len()
            || sequence.sequence_id != 0
            || sequence.cache_rows_before as usize != self.start_position
            || sequence.prompt_rows as usize != self.prompt_token_ids.len()
            || self.session.cache_rows != self.start_position
        {
            return Err("qwen3_cpu_prefill_begin_contract_invalid".into());
        }
        let hidden_values = self
            .prompt_token_ids
            .len()
            .checked_mul(self.geometry.hidden_size)
            .ok_or_else(|| "qwen3_cpu_prefill_hidden_overflow".to_string())?;
        let mut hidden = Vec::with_capacity(hidden_values);
        for token_id in self.prompt_token_ids {
            hidden.extend(self.session.source_pack.embedding(*token_id)?);
        }
        if hidden.len() != hidden_values {
            return Err(format!(
                "qwen3_cpu_prefill_embedding_length:{}!={hidden_values}",
                hidden.len()
            ));
        }
        self.hidden = Some(hidden);
        Ok(())
    }

    fn acquire_block(
        &mut self,
        plan: &PrefillExecutionPlan,
        block_ordinal: u32,
    ) -> Result<Self::BlockLease, String> {
        self.session.check_cancellation()?;
        if block_ordinal >= plan.block_count
            || block_ordinal as usize != self.block_wall_us.len()
            || self.hidden.is_none()
        {
            return Err(format!("qwen3_cpu_prefill_acquire_invalid:{block_ordinal}"));
        }
        let (sources, source_cache_hit) = self
            .session
            .source_pack
            .block_with_cache_status(block_ordinal as usize)?;
        Ok(Qwen3CpuPrefillBlockLease {
            sources,
            source_cache_hit,
            tile_count: 0,
        })
    }

    fn execute_tile(
        &mut self,
        plan: &PrefillExecutionPlan,
        block_ordinal: u32,
        lease: &mut Self::BlockLease,
        tile: PrefillTile,
    ) -> Result<PrefillTileReceipt, String> {
        let prompt_rows = self.prompt_token_ids.len();
        if tile.sequence_id != 0
            || tile.sequence_ordinal != 0
            || tile.tile_ordinal != 0
            || tile.prompt_row_offset != 0
            || tile.prompt_rows as usize != prompt_rows
            || plan.tile_rows as usize != prompt_rows
            || lease.sources.block_index != block_ordinal as usize
            || lease.tile_count != 0
        {
            return Err(format!(
                "qwen3_cpu_prefill_tile_contract_invalid:block={block_ordinal}:offset={}:rows={}",
                tile.prompt_row_offset, tile.prompt_rows
            ));
        }
        let hidden = self
            .hidden
            .take()
            .ok_or_else(|| "qwen3_cpu_prefill_hidden_missing".to_string())?;
        let block_started = Instant::now();
        let (next_hidden, stage_wall_us) = execute_block_rows(
            self.projection_provider,
            &self.geometry,
            &lease.sources,
            &mut self.session.caches[block_ordinal as usize],
            &hidden,
            self.start_position,
            prompt_rows,
        )?;
        self.hidden = Some(next_hidden);
        self.block_wall_us.push(elapsed_us(block_started));
        self.block_stage_wall_us.push(stage_wall_us);
        lease.tile_count = 1;
        Ok(PrefillTileReceipt {
            rows_completed: tile.prompt_rows,
            kernel_launch_count: 0,
            device_elapsed_ns: 0,
        })
    }

    fn release_block(
        &mut self,
        plan: &PrefillExecutionPlan,
        block_ordinal: u32,
        lease: Self::BlockLease,
        completed: bool,
    ) -> Result<PrefillBlockReceipt, String> {
        if !completed
            || block_ordinal >= plan.block_count
            || lease.sources.block_index != block_ordinal as usize
            || lease.tile_count != 1
        {
            return Err(format!(
                "qwen3_cpu_prefill_release_invalid:{block_ordinal}:completed={completed}"
            ));
        }
        Ok(PrefillBlockReceipt {
            block_ordinal,
            source_stage_count: u32::from(!lease.source_cache_hit),
            source_cache_hit_count: u32::from(lease.source_cache_hit),
            source_reuse_count: 0,
            provider_details: json!({
                "source": "persistent_mmap_block_cache",
                "source_identity_sha256": lease.sources.stable_source_identity_sha256,
                "tile_count": lease.tile_count,
            }),
        })
    }

    fn commit_prefill(
        &mut self,
        plan: &PrefillExecutionPlan,
    ) -> Result<PrefillProviderReceipt, String> {
        self.session.check_cancellation()?;
        if self.aborted
            || self.block_wall_us.len() != self.geometry.layer_count
            || self.block_stage_wall_us.len() != self.geometry.layer_count
        {
            return Err("qwen3_cpu_prefill_commit_state_invalid".into());
        }
        let prompt_rows = self.prompt_token_ids.len();
        let hidden = self
            .hidden
            .as_ref()
            .ok_or_else(|| "qwen3_cpu_prefill_terminal_hidden_missing".to_string())?;
        let terminal_start = prompt_rows
            .saturating_sub(1)
            .checked_mul(self.geometry.hidden_size)
            .ok_or_else(|| "qwen3_cpu_prefill_terminal_offset_overflow".to_string())?;
        let terminal_hidden = hidden
            .get(terminal_start..terminal_start + self.geometry.hidden_size)
            .ok_or_else(|| "qwen3_cpu_prefill_terminal_hidden_range".to_string())?;
        if let Some(k) = self.top_k {
            let output_started = Instant::now();
            let topk = output_topk(
                self.projection_provider,
                self.session.source_pack.terminal().output_head.clone(),
                self.session.source_pack.terminal().final_norm.as_slice(),
                self.geometry.rms_norm_epsilon,
                terminal_hidden,
                k,
            )?;
            self.output_head_wall_us = elapsed_us(output_started);
            let selected = u32::try_from(
                *topk
                    .ids
                    .first()
                    .ok_or_else(|| "qwen3_cpu_prefill_selected_token_missing".to_string())?,
            )
            .map_err(|_| "qwen3_cpu_prefill_selected_token_overflow".to_string())?;
            if let Some(trace) = &mut self.session.ranked_tokens {
                trace.push(selected, &topk)?;
            }
            self.selected_token_id = Some(selected);
            self.topk = Some(topk);
        }
        self.session.cache_rows = self
            .start_position
            .checked_add(prompt_rows)
            .ok_or_else(|| "qwen3_cpu_prefill_cache_rows_overflow".to_string())?;
        self.session.execution_ordinal = self
            .session
            .execution_ordinal
            .saturating_add(prompt_rows as u64);
        Ok(PrefillProviderReceipt {
            provider_id: "lokai.model.qwen3.cpu.prompt_wide_prefill.v1".into(),
            state_handoff_id: if self.top_k.is_some() {
                "qwen3_cpu_exact_kv_and_terminal_hidden.v1"
            } else {
                "qwen3_cpu_exact_kv_append.v1"
            }.into(),
            provider_details: json!({
                "prompt_rows": prompt_rows,
                "tile_rows": plan.tile_rows,
                "one_full_prompt_tile_per_block": true,
                "projection_provider": self.projection_provider.provider_id(),
                "output_head_executed_rows": usize::from(self.top_k.is_some()),
                "failure_cleanup": "reset_session_until_partial_cache_rewind_is_qualified",
                "production_admission": false,
            }),
        })
    }

    fn abort_prefill(&mut self, _plan: &PrefillExecutionPlan, _failure: &PrefillFailure) {
        self.aborted = true;
        self.hidden = None;
        self.session.reset();
    }
}

fn prompt_output_head_required(row_index: usize, prompt_rows: usize) -> bool {
    row_index.saturating_add(1) >= prompt_rows
}

fn accumulate_block_wall(target: &mut [u64], observed: &[u64]) -> Result<(), String> {
    if target.len() != observed.len() {
        return Err(format!(
            "qwen3_cpu_block_wall_length:{}!={}",
            observed.len(),
            target.len()
        ));
    }
    for (sum, value) in target.iter_mut().zip(observed) {
        *sum = sum.saturating_add(*value);
    }
    Ok(())
}

fn accumulate_block_stage_wall(
    target: &mut [[u64; 7]],
    observed: &[[u64; 7]],
) -> Result<(), String> {
    if target.len() != observed.len() {
        return Err(format!(
            "qwen3_cpu_block_stage_wall_length:{}!={}",
            observed.len(),
            target.len()
        ));
    }
    for (target_block, observed_block) in target.iter_mut().zip(observed) {
        for (target_stage, observed_stage) in target_block.iter_mut().zip(observed_block) {
            *target_stage = target_stage.saturating_add(*observed_stage);
        }
    }
    Ok(())
}

fn summarize_block_stage_wall(observed: &[[u64; 7]]) -> Value {
    let mut sums = [0u64; 7];
    for block in observed {
        for (sum, value) in sums.iter_mut().zip(block) {
            *sum = sum.saturating_add(*value);
        }
    }
    json!({
        "input_norm_us": sums[0],
        "qkv_projection_us": sums[1],
        "qk_norm_rope_us": sums[2],
        "kv_cache_attention_us": sums[3],
        "attention_output_projection_us": sums[4],
        "attention_residual_us": sums[5],
        "ffn_us": sums[6],
        "accounted_us": sums.iter().copied().sum::<u64>(),
    })
}

fn summarize_block_execution(row_receipts: &[Value], model_block_count: usize) -> (usize, bool) {
    if row_receipts.is_empty() || model_block_count == 0 {
        return (0, false);
    }
    let mut executed_total = 0usize;
    let mut full_depth = true;
    for row in row_receipts {
        let observed_model = row
            .get("model_block_count")
            .and_then(Value::as_u64)
            .and_then(|value| usize::try_from(value).ok());
        let executed = row
            .get("executed_block_count")
            .and_then(Value::as_u64)
            .and_then(|value| usize::try_from(value).ok());
        match (observed_model, executed) {
            (Some(observed_model), Some(executed)) => {
                executed_total = executed_total.saturating_add(executed);
                full_depth &= observed_model == model_block_count
                    && executed == model_block_count
                    && row.get("full_depth_executed").and_then(Value::as_bool) == Some(true);
            }
            _ => full_depth = false,
        }
    }
    (executed_total, full_depth)
}

fn execute_block(
    provider: &dyn Qwen3PackedFfnProvider,
    geometry: &Qwen3DenseGeometry,
    sources: &Qwen3CpuBlockSources,
    cache: &mut Qwen3CpuKvCache,
    hidden: &[f32],
    position: usize,
) -> Result<(Vec<f32>, [u64; 7]), String> {
    if hidden.len() != geometry.hidden_size
        || cache.rows != position
        || sources.block_index >= geometry.layer_count
    {
        return Err(format!(
            "qwen3_cpu_block_state:b{}:hidden={}:cache={}:position={position}",
            sources.block_index,
            hidden.len(),
            cache.rows
        ));
    }
    let mut stage_wall_us = [0u64; 7];
    let stage_started = Instant::now();
    let normalized = rms_norm(
        hidden,
        sources.input_norm.as_slice(),
        geometry.rms_norm_epsilon,
    )?;
    stage_wall_us[0] = elapsed_us(stage_started);
    let stage_started = Instant::now();
    let (mut query, mut key, value) = project_three_rows(
        provider,
        &sources.query,
        &sources.key,
        &sources.value,
        &normalized,
        1,
    )?;
    stage_wall_us[1] = elapsed_us(stage_started);
    let stage_started = Instant::now();
    normalize_rotate_rows(
        &mut query, &mut key, sources.query_norm.as_slice(), sources.key_norm.as_slice(),
        geometry, position, 1,
    )?;
    stage_wall_us[2] = elapsed_us(stage_started);
    let stage_started = Instant::now();
    cache.append(geometry, &key, &value, 1)?;

    let attention = causal_gqa(geometry, &query, cache)?;
    stage_wall_us[3] = elapsed_us(stage_started);
    let stage_started = Instant::now();
    let attention_delta = project(provider, &sources.attention_output, &attention)?;
    stage_wall_us[4] = elapsed_us(stage_started);
    if attention_delta.len() != hidden.len() {
        return Err("qwen3_cpu_attention_output_length".into());
    }
    let stage_started = Instant::now();
    let after_attention = hidden
        .iter()
        .zip(attention_delta)
        .map(|(residual, delta)| residual + delta)
        .collect::<Vec<_>>();
    stage_wall_us[5] = elapsed_us(stage_started);
    let stage_started = Instant::now();
    #[cfg(all(target_arch = "x86_64", feature = "cpu-ffn-panels"))]
    let panels = crate::ffn_panels::PanelFfn { original: provider, sources };
    #[cfg(all(target_arch = "x86_64", feature = "cpu-ffn-panels"))]
    let provider = panels.select(1);
    let output = execute_qwen3_packed_ffn(
        provider,
        &after_attention,
        1,
        geometry.rms_norm_epsilon,
        Qwen3PackedFfnWeights {
            post_attention_norm: sources.post_attention_norm.as_slice(),
            gate: sources.gate.packed(),
            up: sources.up.packed(),
            down: sources.down.packed(),
        },
    )
    .map(|output| output.hidden)
    .map_err(|error| format!("qwen3_cpu_ffn:b{}:{error}", sources.block_index))?;
    stage_wall_us[6] = elapsed_us(stage_started);
    Ok((output, stage_wall_us))
}

fn execute_block_rows(
    provider: &dyn Qwen3PackedFfnProvider,
    geometry: &Qwen3DenseGeometry,
    sources: &Qwen3CpuBlockSources,
    cache: &mut Qwen3CpuKvCache,
    hidden: &[f32],
    start_position: usize,
    rows: usize,
) -> Result<(Vec<f32>, [u64; 7]), String> {
    let hidden_values = rows
        .checked_mul(geometry.hidden_size)
        .ok_or_else(|| "qwen3_cpu_blockwise_hidden_overflow".to_string())?;
    if rows == 0
        || hidden.len() != hidden_values
        || cache.rows != start_position
        || sources.block_index >= geometry.layer_count
    {
        return Err(format!(
            "qwen3_cpu_blockwise_block_state:b{}:rows={rows}:hidden={}:expected={hidden_values}:cache={}:position={start_position}",
            sources.block_index,
            hidden.len(),
            cache.rows
        ));
    }

    let mut stage_wall_us = [0u64; 7];
    let stage_started = Instant::now();
    let normalized = rms_norm_rows(
        hidden,
        rows,
        geometry.hidden_size,
        sources.input_norm.as_slice(),
        geometry.rms_norm_epsilon,
    )?;
    stage_wall_us[0] = elapsed_us(stage_started);
    let stage_started = Instant::now();
    let (mut query, mut key, value) = project_three_rows(
        provider,
        &sources.query,
        &sources.key,
        &sources.value,
        &normalized,
        rows,
    )?;
    stage_wall_us[1] = elapsed_us(stage_started);
    let query_width = geometry.query_width();
    let kv_width = geometry.key_value_width();
    if query.len() != rows.saturating_mul(query_width)
        || key.len() != rows.saturating_mul(kv_width)
        || value.len() != rows.saturating_mul(kv_width)
    {
        return Err("qwen3_cpu_blockwise_qkv_length".into());
    }
    let stage_started = Instant::now();
    normalize_rotate_rows(
        &mut query, &mut key, sources.query_norm.as_slice(), sources.key_norm.as_slice(),
        geometry, start_position, rows,
    )?;
    stage_wall_us[2] = elapsed_us(stage_started);

    let stage_started = Instant::now();
    cache.append(geometry, &key, &value, rows)?;
    let attention = if cfg!(feature = "parallel-attention-canary") {
        cache.prompt_attention(geometry, &query, start_position, rows)?
    } else {
        let mut attention = Vec::with_capacity(rows.saturating_mul(query_width));
        for row in 0..rows {
            attention.extend(causal_gqa_visible_rows(geometry,
                &query[row * query_width..(row + 1) * query_width], cache, start_position + row + 1)?);
        }
        attention
    };
    stage_wall_us[3] = elapsed_us(stage_started);
    let stage_started = Instant::now();
    let attention_delta = project_rows(provider, &sources.attention_output, &attention, rows)?;
    stage_wall_us[4] = elapsed_us(stage_started);
    if attention_delta.len() != hidden.len() {
        return Err("qwen3_cpu_blockwise_attention_output_length".into());
    }
    let stage_started = Instant::now();
    let after_attention = hidden
        .iter()
        .zip(attention_delta)
        .map(|(residual, delta)| residual + delta)
        .collect::<Vec<_>>();
    stage_wall_us[5] = elapsed_us(stage_started);
    let stage_started = Instant::now();
    #[cfg(all(target_arch = "x86_64", feature = "cpu-ffn-panels"))]
    let panels = crate::ffn_panels::PanelFfn { original: provider, sources };
    #[cfg(all(target_arch = "x86_64", feature = "cpu-ffn-panels"))]
    let provider = panels.select(rows);
    let output = execute_qwen3_packed_ffn(
        provider,
        &after_attention,
        rows,
        geometry.rms_norm_epsilon,
        Qwen3PackedFfnWeights {
            post_attention_norm: sources.post_attention_norm.as_slice(),
            gate: sources.gate.packed(),
            up: sources.up.packed(),
            down: sources.down.packed(),
        },
    )
    .map(|output| output.hidden)
    .map_err(|error| format!("qwen3_cpu_blockwise_ffn:b{}:{error}", sources.block_index))?;
    stage_wall_us[6] = elapsed_us(stage_started);
    Ok((output, stage_wall_us))
}

fn project(
    provider: &dyn Qwen3PackedFfnProvider,
    matrix: &Qwen3CpuMatrix,
    input: &[f32],
) -> Result<Vec<f32>, String> {
    #[cfg(all(target_arch = "x86_64", feature = "cpu-ffn-panels"))]
    if let Some([values]) = crate::ffn_panels::project_attention(provider, [matrix], input, 1) {
        return Ok(values);
    }
    provider.project(matrix.packed(), input, 1)
}

fn project_rows(
    provider: &dyn Qwen3PackedFfnProvider,
    matrix: &Qwen3CpuMatrix,
    input: &[f32],
    rows: usize,
) -> Result<Vec<f32>, String> {
    provider.project(matrix.packed(), input, rows)
}

fn project_three_rows(
    provider: &dyn Qwen3PackedFfnProvider,
    first: &Qwen3CpuMatrix,
    second: &Qwen3CpuMatrix,
    third: &Qwen3CpuMatrix,
    input: &[f32],
    rows: usize,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), String> {
    #[cfg(all(target_arch = "x86_64", feature = "cpu-ffn-panels"))]
    if let Some([q, k, v]) =
        crate::ffn_panels::project_attention(provider, [first, second, third], input, rows)
    {
        return Ok((q, k, v));
    }
    provider.project_three(first.packed(), second.packed(), third.packed(), input, rows)
}

fn rms_norm(input: &[f32], scale: &[f32], epsilon: f32) -> Result<Vec<f32>, String> {
    if input.is_empty() || input.len() != scale.len() || !epsilon.is_finite() || epsilon <= 0.0 {
        return Err("qwen3_cpu_rms_norm_shape".into());
    }
    let mean_square =
        input.iter().fold(0.0f32, |sum, value| sum + value * value) / input.len() as f32;
    let inverse = 1.0 / (mean_square + epsilon).sqrt();
    Ok(input
        .iter()
        .zip(scale)
        .map(|(value, weight)| value * inverse * weight)
        .collect())
}

fn rms_norm_rows(
    input: &[f32],
    rows: usize,
    width: usize,
    scale: &[f32],
    epsilon: f32,
) -> Result<Vec<f32>, String> {
    if rows == 0 || width == 0 || input.len() != rows.saturating_mul(width) || scale.len() != width
    {
        return Err("qwen3_cpu_rms_norm_rows_shape".into());
    }
    let mut output = Vec::with_capacity(input.len());
    for row in input.chunks_exact(width) {
        output.extend(rms_norm(row, scale, epsilon)?);
    }
    Ok(output)
}

/// Q and K share the same rotations across every head at each position.
/// Preserve the existing RMS reduction and the calculation order for RoPE.
fn normalize_rotate_rows(
    query: &mut [f32], key: &mut [f32],
    q_scale: &[f32], k_scale: &[f32],
    geometry: &Qwen3DenseGeometry, first: usize, rows: usize,
) -> Result<(), String> {
    let dim = geometry.head_dim;
    let theta = geometry.rope_theta;
    let eps = geometry.rms_norm_epsilon;
    if dim == 0 || dim % 2 != 0 || !theta.is_finite() || theta <= 0.0 {
        return Err("qwen3_cpu_rope_geometry".into());
    }
    if !eps.is_finite() || eps <= 0.0 {
        return Err("qwen3_cpu_rms_norm_shape".into());
    }
    let qw = geometry.attention_heads.checked_mul(dim).ok_or("qwen3_cpu_qk_norm_shape")?;
    let kw = geometry.key_value_heads.checked_mul(dim).ok_or("qwen3_cpu_qk_norm_shape")?;
    if kw == 0 || qw == 0 || rows == 0 || q_scale.len() != dim || k_scale.len() != dim
        || qw.checked_mul(rows) != Some(query.len()) || kw.checked_mul(rows) != Some(key.len())
        || first.checked_add(rows - 1).is_none()
    {
        return Err("qwen3_cpu_qk_norm_shape".into());
    }
    let half = dim / 2;
    let frequency: Vec<_> = (0..half)
        .map(|i| 1.0 / theta.powf((2 * i) as f32 / dim as f32)).collect();
    let mut angles = vec![(0.0, 0.0); half];
    for (offset, (q, k)) in query.chunks_exact_mut(qw).zip(key.chunks_exact_mut(kw)).enumerate() {
        let pos = (first + offset) as f32;
        for (angle, freq) in angles.iter_mut().zip(&frequency) {
            *angle = (pos * freq).sin_cos();
        }
        for (heads, scale) in [(q, q_scale), (k, k_scale)] {
            for head in heads.chunks_exact_mut(dim) {
                let sum = head.iter().fold(0.0f32, |s, x| s + x * x);
                let inv = 1.0 / (sum / dim as f32 + eps).sqrt();
                let (left, right) = head.split_at_mut(half);
                for i in 0..half {
                    let x = left[i] * inv * scale[i];
                    let y = right[i] * inv * scale[i + half];
                    let (sin, cos) = angles[i];
                    left[i] = x * cos - y * sin;
                    right[i] = y * cos + x * sin;
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
fn apply_rope(values: &mut [f32], position: usize, theta: f32) -> Result<(), String> {
    if values.is_empty() || values.len() % 2 != 0 || !theta.is_finite() || theta <= 0.0 {
        return Err("qwen3_cpu_rope_geometry".into());
    }
    let half = values.len() / 2;
    for index in 0..half {
        let inverse_frequency = 1.0 / theta.powf((2 * index) as f32 / values.len() as f32);
        let angle = position as f32 * inverse_frequency;
        let (sin, cos) = angle.sin_cos();
        let first = values[index];
        let second = values[index + half];
        values[index] = first * cos - second * sin;
        values[index + half] = second * cos + first * sin;
    }
    Ok(())
}

fn causal_gqa(
    geometry: &Qwen3DenseGeometry,
    query: &[f32],
    cache: &Qwen3CpuKvCache,
) -> Result<Vec<f32>, String> {
    causal_gqa_visible_rows(geometry, query, cache, cache.rows)
}

fn causal_gqa_visible_rows(
    geometry: &Qwen3DenseGeometry,
    query: &[f32],
    cache: &Qwen3CpuKvCache,
    visible_rows: usize,
) -> Result<Vec<f32>, String> {
    #[cfg(feature = "head-major-kv")]
    if cache.heads.heads() != 0 {
        return cache.heads.attention(query, visible_rows.checked_sub(1).ok_or("qwen3_cpu_attention_shape")?)
            .map_err(|_| "qwen3_cpu_attention_shape".into());
    }
    lokai_backend_cpu::causal_gqa_visible_rows(
        lokai_backend_cpu::GqaGeometry {
            query_heads: geometry.attention_heads,
            key_value_heads: geometry.key_value_heads,
            head_dim: geometry.head_dim,
        },
        query, &cache.key, &cache.value, cache.rows, visible_rows,
        if cfg!(feature = "parallel-attention-canary") {
            lokai_backend_cpu::CpuAttentionSchedule::ParallelHeads
        } else {
            lokai_backend_cpu::CpuAttentionSchedule::Serial
        },
    ).map_err(|_| "qwen3_cpu_attention_shape".into())
}

pub fn cpu_attention_schedule_id() -> &'static str {
    if cfg!(feature = "head-major-kv") {
        "shared_causal_gqa_head_major_keys8_pool_group2_or_4x128_or_heads_ordered_sums"
    } else if cfg!(feature = "tiled-gqa-decode") {
        "shared_causal_gqa_paired_prefill_tiled_decode_group4x128_or_heads_ordered_sums"
    } else if cfg!(feature = "paired-gqa-prefill") {
        "shared_causal_gqa_paired_group4x128_or_heads_ordered_sums"
    } else if cfg!(feature = "grouped-heads-canary") {
        "shared_causal_gqa_parallel_group4_or_heads_ordered_sums"
    } else if cfg!(feature = "parallel-attention-canary") {
        "shared_causal_gqa_parallel_rows_and_heads_ordered_sums"
    } else {
        "shared_causal_gqa_serial_ordered_sums"
    }
}

fn output_topk(
    provider: &dyn Qwen3PackedFfnProvider,
    output_head: Qwen3CpuMatrix,
    final_norm: &[f32],
    epsilon: f32,
    hidden: &[f32],
    top_k: usize,
) -> Result<Qwen3CpuTopKRow, String> {
    let normalized = rms_norm(hidden, final_norm, epsilon)?;
    let logits = provider.project(output_head.packed(), &normalized, 1)?;
    let nonfinite_count = logits.iter().filter(|value| !value.is_finite()).count();
    if nonfinite_count != 0 {
        return Err(format!("qwen3_cpu_output_nonfinite:{nonfinite_count}"));
    }
    let mut best = Vec::with_capacity(top_k);
    for (token_id, value) in logits.into_iter().enumerate() {
        topk_insert(&mut best, top_k, token_id, value);
    }
    Ok(Qwen3CpuTopKRow {
        ids: best.iter().map(|(token_id, _)| *token_id).collect(),
        values: best.iter().map(|(_, value)| *value).collect(),
        nonfinite_count,
    })
}

fn topk_insert(
    topk: &mut Vec<(usize, f32)>,
    maximum: usize,
    candidate_id: usize,
    candidate_value: f32,
) {
    let better = |left_id: usize, left: f32, right_id: usize, right: f32| {
        left > right || (left == right && left_id < right_id)
    };
    if topk.len() == maximum {
        let (worst_id, worst_value) = topk[maximum - 1];
        if !better(candidate_id, candidate_value, worst_id, worst_value) {
            return;
        }
    }
    let insertion = topk
        .iter()
        .position(|(id, value)| better(candidate_id, candidate_value, *id, *value))
        .unwrap_or(topk.len());
    if insertion < maximum {
        topk.insert(insertion, (candidate_id, candidate_value));
        topk.truncate(maximum);
    } else if topk.len() < maximum {
        topk.push((candidate_id, candidate_value));
    }
}

fn elapsed_us(started: Instant) -> u64 {
    started.elapsed().as_micros().min(u64::MAX as u128) as u64
}

fn hex_digest(value: &[u8; 32]) -> String {
    value.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "action-progress")]
    #[test]
    fn ignored_stops_stay_hidden_without_altering_sampled_ids() {
        let mut progress = VisibleTokens::default();
        let raw = [1, 9, 2, 9, 3, 7];
        assert_eq!(progress.push(&raw[..1], false, false).as_ptr(), raw.as_ptr());
        assert_eq!(progress.push(&raw[..2], true, false), &[1]);
        assert_eq!(progress.push(&raw[..3], false, false), &[1, 2]);
        assert_eq!(progress.push(&raw[..4], true, false), &[1, 2]);
        assert_eq!(progress.push(&raw[..5], false, false), &[1, 2, 3]);
        assert_eq!(progress.push(&raw, true, true), &[1, 2, 3]);
        let mut plain = VisibleTokens::default();
        assert!(plain.push(&[9], true, true).is_empty());
        assert!(plain.0.is_none());
    }

    // Reproduce a real start/append/replay receipt under the current kernels.
    // Compare before token selection can amplify the first rounding difference.
    #[test]
    #[ignore = "requires local pack, identity, and a three-execution comparison"]
    fn retained_rows_match_batched_replay_layer_by_layer() {
        use std::{env, fs, path::PathBuf};
        let read = |path: PathBuf| fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let path = |key| PathBuf::from(env::var_os(key).expect(key));
        let root = path("LOKAI_TEST_CPU_PACK");
        let config = ["config.json", "model_config.json"].iter()
            .map(|file| root.join(file)).find(|p| p.is_file()).expect("model config");
        let pack = Qwen3CpuSourcePack::open(crate::Qwen3CpuSourcePackOpen {
            model_config_json: read(config),
            tensor_map_json: read(root.join("tensor_map.json")),
            identity_manifest_json: read(path("LOKAI_TEST_CPU_IDENTITY")),
            pack_root: root,
        }).unwrap();
        let run = path("LOKAI_TEST_CPU_COMPARISON");
        let receipt: Value = serde_json::from_slice(&read(run.join("arm_0.json"))).unwrap();
        let fixture: Value = serde_json::from_slice(&read(run.join("fixture.json"))).unwrap();
        let ids = |v: &Value| serde_json::from_value::<Vec<u32>>(v.clone()).unwrap();
        let mut history = ids(&receipt["prompt_token_ids"]);
        let prefix = history.len();
        assert_eq!(history, ids(&fixture["prompt_token_ids"]));
        history.extend(ids(&receipt["executions"][0]["generated_token_ids"]));
        let append = history.len() - 1;
        history.extend(ids(&fixture["followup_token_ids"]));
        let rows = history.len();
        assert_eq!(receipt["retained_comparison"]["cold_prompt_rows"], json!(rows));
        let mode = match receipt["projection_mode"].as_str().unwrap() {
            "avx2_classic_integer" => Qwen3CpuProjectionMode::Avx2ClassicInteger,
            "avx2_q8_all" => Qwen3CpuProjectionMode::Avx2Q8All,
            other => panic!("unsupported comparison provider {other}"),
        };
        let provider = mode.provider().unwrap();
        let g = &pack.role_plan().geometry;
        let mut hidden = Vec::with_capacity(rows * g.hidden_size);
        for id in history {
            hidden.extend(pack.embedding(id).unwrap());
        }
        for layer in 0..g.layer_count {
            let block = pack.block(layer).unwrap();
            let mut cold = Qwen3CpuKvCache::default();
            let (batch, _) = execute_block_rows(provider, g, &block, &mut cold, &hidden, 0, rows).unwrap();
            let mut warm = Qwen3CpuKvCache::default();
            let (mut actual, _) = execute_block_rows(
                provider, g, &block, &mut warm, &hidden[..prefix * g.hidden_size], 0, prefix,
            ).unwrap();
            for row in prefix..append {
                let input = &hidden[row * g.hidden_size..(row + 1) * g.hidden_size];
                actual.extend(execute_block(provider, g, &block, &mut warm, input, row).unwrap().0);
            }
            actual.extend(execute_block_rows(
                provider, g, &block, &mut warm, &hidden[append * g.hidden_size..], append, rows - append,
            ).unwrap().0);
            let mut deltas = Vec::new();
            let [wk, wv] = warm.copy_rows();
            let [ck, cv] = cold.copy_rows();
            for (role, a, b, width) in [
                ("key", &wk, &ck, g.key_value_width()),
                ("value", &wv, &cv, g.key_value_width()),
                ("output", &actual, &batch, g.hidden_size),
            ] {
                assert_eq!(a.len(), rows * width);
                assert_eq!(a.len(), b.len());
                let mut mismatches = a.iter().zip(b).enumerate().filter(|(_, (x, y))| x.to_bits() != y.to_bits());
                if let Some((i, (x, y))) = mismatches.next() {
                    deltas.push(format!("{role} row={} lane={} {x:?} != {y:?} ({} lanes)",
                        i / width, i % width, 1 + mismatches.count()));
                }
            }
            assert!(deltas.is_empty(), "layer {layer}, prefix {prefix}, append {append}: {deltas:?}");
            hidden = batch;
        }
        println!("identical layers={} rows={rows} prefix={prefix} append={append}", g.layer_count);
    }

    #[test]
    fn normalized_rotations_match_the_original_heads_and_rows() {
        let geometry = Qwen3DenseGeometry {
            hidden_size: 1024,
            intermediate_size: 8,
            layer_count: 1,
            attention_heads: 8,
            key_value_heads: 2,
            head_dim: 128,
            vocabulary_size: 8,
            context_length: 8,
            rms_norm_epsilon: 1.0e-6,
            rope_theta: 10_000.0,
            tie_word_embeddings: true,
            bos_token_id: 0,
            eos_token_ids: vec![1],
        };
        let values = |n: usize, mul: usize| (0..n).map(|i| ((i * mul) % 91) as f32 / 23.0 - 1.3).collect::<Vec<_>>();
        for (pos, rows) in [(0usize, 3usize), (2760, 1), (65535, 5)] {
            let q_scale = values(128, 11);
            let k_scale = values(128, 9);
            let mut q = values(1024 * rows, 7);
            let mut k = values(256 * rows, 5);
            let mut expected_q = q.clone();
            let mut expected_k = k.clone();
            normalize_rotate_rows(&mut q, &mut k, &q_scale, &k_scale, &geometry, pos, rows).unwrap();
            for (input, scale, heads) in [(&mut expected_q, &q_scale, 8), (&mut expected_k, &k_scale, 2)] {
                for (h, head) in input.chunks_exact_mut(128).enumerate() {
                    let mut normalized = rms_norm(head, scale, geometry.rms_norm_epsilon).unwrap();
                    apply_rope(&mut normalized, pos + h / heads, geometry.rope_theta).unwrap();
                    head.copy_from_slice(&normalized);
                }
            }
            assert!(q.iter().zip(expected_q).chain(k.iter().zip(expected_k)).all(|(a,b)| a.to_bits() == b.to_bits()));
            assert!(normalize_rotate_rows(&mut q, &mut k, &q_scale[..127], &k_scale, &geometry, pos, rows).is_err());
        }
    }

    #[test]
    fn rotary_position_zero_is_identity() {
        let mut values = vec![1.0, 2.0, 3.0, 4.0];
        apply_rope(&mut values, 0, 10_000.0).unwrap();
        assert_eq!(values, vec![1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn topk_uses_value_then_token_id_order() {
        let mut best = Vec::new();
        for (id, value) in [1.0, 3.0, 3.0, 2.0].into_iter().enumerate() {
            topk_insert(&mut best, 3, id, value);
        }
        assert_eq!(best, vec![(1, 3.0), (2, 3.0), (3, 2.0)]);
    }

    #[test]
    fn session_depth_summary_requires_every_row_to_execute_every_block() {
        let rows = vec![
            json!({
                "model_block_count": 36,
                "executed_block_count": 36,
                "full_depth_executed": true,
            }),
            json!({
                "model_block_count": 36,
                "executed_block_count": 36,
                "full_depth_executed": true,
            }),
        ];
        assert_eq!(summarize_block_execution(&rows, 36), (72, true));

        let incomplete = vec![json!({
            "model_block_count": 36,
            "executed_block_count": 35,
            "full_depth_executed": false,
        })];
        assert_eq!(summarize_block_execution(&incomplete, 36), (35, false));
    }

    #[test]
    fn block_stage_summary_accumulates_each_named_boundary() {
        let observed = vec![[1, 2, 3, 4, 5, 6, 7], [10, 20, 30, 40, 50, 60, 70]];
        let summary = summarize_block_stage_wall(&observed);
        assert_eq!(summary["input_norm_us"], 11);
        assert_eq!(summary["qkv_projection_us"], 22);
        assert_eq!(summary["qk_norm_rope_us"], 33);
        assert_eq!(summary["kv_cache_attention_us"], 44);
        assert_eq!(summary["attention_output_projection_us"], 55);
        assert_eq!(summary["attention_residual_us"], 66);
        assert_eq!(summary["ffn_us"], 77);
        assert_eq!(summary["accounted_us"], 308);

        let mut target = vec![[0u64; 7]; 2];
        accumulate_block_stage_wall(&mut target, &observed).unwrap();
        assert_eq!(target, observed);
        assert!(accumulate_block_stage_wall(&mut target[..1], &observed).is_err());
    }

    #[test]
    fn greedy_prefill_only_projects_the_terminal_prompt_row() {
        assert!(!prompt_output_head_required(0, 3));
        assert!(!prompt_output_head_required(1, 3));
        assert!(prompt_output_head_required(2, 3));
        assert!(prompt_output_head_required(3, 3));
        assert!(prompt_output_head_required(0, 1));
    }

    #[test]
    fn grouped_query_attention_reuses_kv_heads() {
        let geometry = Qwen3DenseGeometry {
            hidden_size: 8,
            intermediate_size: 8,
            layer_count: 1,
            attention_heads: 2,
            key_value_heads: 1,
            head_dim: 4,
            vocabulary_size: 8,
            context_length: 8,
            rms_norm_epsilon: 1.0e-6,
            rope_theta: 10_000.0,
            tie_word_embeddings: true,
            bos_token_id: 0,
            eos_token_ids: vec![1],
        };
        let cache = Qwen3CpuKvCache {
            #[cfg(feature = "head-major-kv")]
            heads: Default::default(),
            key: vec![1.0, 0.0, 0.0, 0.0],
            value: vec![0.25, 0.5, 0.75, 1.0],
            rows: 1,
        };
        let result =
            causal_gqa(&geometry, &[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], &cache).unwrap();
        assert_eq!(result, vec![0.25, 0.5, 0.75, 1.0, 0.25, 0.5, 0.75, 1.0]);
    }
}
