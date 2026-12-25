//! Independent physical assembly for the exact 64-block Qwen Q4 token body.

use crate::{
    bind_linear_attention_host_sources, DenseMixerRolePlan, DenseTensorRolePlan,
    Qwen35MixerDeviceSources, Qwen35MtpDeviceFfnContext, Qwen35PackedBlockSources,
    Qwen35Q4AttentionInputMode, Qwen35Q4ComponentBinding, Qwen35Q4CudaBackendBinding,
    Qwen35Q4InputRmsNormMode, Qwen36MultimodalPromptPlan,
};
use lokai_backend_cuda::cuda_session_stream::CudaSessionStream;
use lokai_backend_cuda::exact_device_source::CudaExactDeviceSourceStage;
use lokai_backend_cuda::exact_source_pipeline::CudaExactSourceStage;
use lokai_backend_cuda::kv_cache_dtype::KvCacheDtype;
use lokai_backend_cuda::q1_full_attention_kv_set::{
    Q1FullAttentionKvCacheSet, Q1FullAttentionPortableCheckpoint, Q1FullAttentionPrefixCheckpoint,
};
use lokai_backend_cuda::q1_linear_state_set::{
    Q1LinearAttentionCheckpointReceipt, Q1LinearAttentionPortableCheckpoint,
    Q1LinearAttentionPrefixCheckpoint, Q1LinearAttentionStateCheckpoint, Q1LinearAttentionStateSet,
    Q1LinearAttentionStateSetBuilder,
};
use lokai_backend_cuda::q4_ffn_body_contract::{
    Q4_FFN_BODY_MODULE_SOURCE_BUNDLED, Q4_FFN_BODY_MODULE_SOURCE_EXTERNAL,
    Q4_FFN_BODY_MODULE_SOURCE_LEGACY, Q4_FFN_BODY_MODULE_SOURCE_PACK,
};
use lokai_backend_cuda::q4_full_block_session_component_loader::OwnedQ4FullBlockSession;
use lokai_backend_cuda::q4_full_block_session_contract::{
    Q4FullBlockSessionCreateV1, Q4FullBlockSessionExecuteV1, Q4_FULL_BLOCK_SESSION_ABI_V1,
};
use lokai_backend_cuda::q4_linear_block_session_component_loader::OwnedQ4LinearBlockSession;
use lokai_backend_cuda::q4_linear_block_session_contract::{
    Q4LinearBlockSessionCreateV1, Q4LinearBlockSessionExecuteV1, Q4_LINEAR_BLOCK_SESSION_ABI_V1,
};
use lokai_backend_cuda::q4_prompt_batch_contract::{
    Q4PromptBatchResultV1, Q4PromptBatchSequenceResultV1,
};
use lokai_backend_cuda::q4_prompt_body_component_loader::LoadedQ4PromptBodyComponent;
use lokai_backend_cuda::q4_prompt_body_contract::{
    Q4PromptBlockBuffersV1, Q4_PROMPT_BODY_MAX_ROWS,
};
use lokai_backend_cuda::q4_row_set_body_component_loader::LoadedQ4RowSetBodyComponent;
use lokai_backend_cuda::q4_token_body_contract::{
    Q4ActivationRangeObservationV1, Q4TokenBodyComponentResultV1,
    Q4_TOKEN_BODY_COMPONENT_STATUS_EXECUTION_FAILED, Q4_TOKEN_BODY_COMPONENT_STATUS_OK,
};
use lokai_backend_cuda::q4_token_body_session::{
    Q4TokenBodyCapture, Q4TokenBodyExecutionReceipt, Q4TokenBodyPreparedExecution,
    Q4TokenBodyPreparedPromptExecution, Q4TokenBodySession,
};
use lokai_backend_cuda::q4_token_io_session::Q4TokenIoSession;
use lokai_backend_cuda::qwen35_block_tail_runtime::Qwen35BlockTailArena;
use lokai_backend_cuda::qwen35_projection_scratch::Qwen35ProjectionScratchArena;
use lokai_backend_cuda::qwen35_resident_chunk_runtime::{
    copy_device_to_device_async, Qwen35ResidentChunkArena,
};
use lokai_backend_cuda::{
    CudaQ4Q6ProjectionFunctionTable, CudaQ4Q6ProjectionKernel, CudaQ4Q6ProjectionModuleSource,
};
use lokai_runtime_core::{
    build_activation_range_trace, emit_activation_range_trace, summarize_activation_ranges,
    ActivationCaptureConfig, MlfSourceCatalog, NoopPrefillEventSink, PrefillBlockReceipt,
    PrefillEngine, PrefillExecutionPlan, PrefillExecutionReceipt, PrefillFailure, PrefillProvider,
    PrefillProviderReceipt, PrefillSequence, PrefillTile, PrefillTileReceipt,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::mem::size_of;
use std::path::Path;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

const BLOCK_COUNT: usize = 64;
const LINEAR_BLOCK_COUNT: usize = 48;
const FULL_BLOCK_COUNT: usize = 16;
const HIDDEN_SIZE: usize = 5_120;
const MIXER_OUTPUT_SIZE: usize = 6_144;
const INTERMEDIATE_SIZE: usize = 17_408;
const EPSILON: f32 = 1.0e-6;
const FULL_ATTENTION_THREADS: u32 = 768;
const EXACT_FULL_ATTENTION_THREADS: u32 = 256;
// The generic Q8 prompt body is qualified through 256 rows. Wider prompt
// transactions require the separately qualified large-batch F32 policy.
pub(crate) const QWEN35_Q4_PROMPT_CHUNK_ROWS_DEFAULT: usize = 256;
pub(crate) const QWEN35_Q4_PROMPT_CHUNK_ROWS_MAX: usize = Q4_PROMPT_BODY_MAX_ROWS as usize;
pub(crate) const QWEN35_Q4_PB1_MAX_CONTEXT_ROWS: u64 = 16_384;
pub(crate) const QWEN35_Q4_CANDIDATE_MAX_CONTEXT_ROWS: u64 = 32_768;
pub(crate) const QWEN35_Q4_RESIDENT_MAX_CONTEXT_ROWS: u64 = 65_536;
const PROMPT_PROJECTION_SIZE: usize = 16_480;
const PORTABLE_PREFIX_MANIFEST: &str = "manifest.json";
const PORTABLE_PREFIX_LINEAR_STATE: &str = "linear_attention_state.lkq4";
const PORTABLE_PREFIX_FULL_KV: &str = "full_attention_kv.lkq4";
const PORTABLE_PREFIX_MANIFEST_MAX_BYTES: u64 = 64 * 1024;

fn activation_range_env_enabled(name: &str) -> bool {
    std::env::var(name)
        .ok()
        .is_some_and(|value| matches!(value.trim(), "1" | "true" | "yes" | "on"))
}

fn parse_activation_range_u32(name: &str, fallback: u32) -> Result<u32, String> {
    std::env::var(name)
        .ok()
        .map(|value| {
            value
                .trim()
                .parse::<u32>()
                .map_err(|_| format!("qwen35_q4_activation_range_env_invalid:{name}"))
        })
        .unwrap_or(Ok(fallback))
}

fn parse_activation_range_u64(name: &str, fallback: u64) -> Result<u64, String> {
    std::env::var(name)
        .ok()
        .map(|value| {
            value
                .trim()
                .parse::<u64>()
                .map_err(|_| format!("qwen35_q4_activation_range_env_invalid:{name}"))
        })
        .unwrap_or(Ok(fallback))
}

fn load_q4_activation_range_config() -> Result<Option<ActivationCaptureConfig>, String> {
    if !activation_range_env_enabled("LOKAI_Q4_ACTIVATION_RANGE_TRACE") {
        return Ok(None);
    }
    let defaults = ActivationCaptureConfig::default();
    let block_selection = std::env::var("LOKAI_Q4_ACTIVATION_RANGE_BLOCKS")
        .ok()
        .map(|value| {
            value
                .split(',')
                .map(|block| {
                    block.trim().parse::<u32>().map_err(|_| {
                        "qwen35_q4_activation_range_env_invalid:LOKAI_Q4_ACTIVATION_RANGE_BLOCKS"
                            .to_string()
                    })
                })
                .collect::<Result<Vec<_>, _>>()
        })
        .transpose()?;
    let selected_count = block_selection
        .as_ref()
        .map_or(defaults.max_blocks, |blocks| blocks.len() as u32);
    let config = ActivationCaptureConfig {
        enabled: true,
        range_width: parse_activation_range_u32(
            "LOKAI_Q4_ACTIVATION_RANGE_WIDTH",
            defaults.range_width,
        )?,
        max_blocks: parse_activation_range_u32(
            "LOKAI_Q4_ACTIVATION_RANGE_MAX_BLOCKS",
            selected_count,
        )?,
        max_tokens_per_block: parse_activation_range_u64(
            "LOKAI_Q4_ACTIVATION_RANGE_MAX_POSITION",
            defaults.max_tokens_per_block,
        )?,
        max_records: parse_activation_range_u32(
            "LOKAI_Q4_ACTIVATION_RANGE_MAX_RECORDS",
            defaults.max_records,
        )?,
        block_selection,
    };
    config
        .validate()
        .map_err(|error| format!("qwen35_q4_activation_range_config:{error}"))?;
    Ok(Some(config))
}

fn q4_activation_range_config() -> Result<Option<ActivationCaptureConfig>, String> {
    static CONFIG: OnceLock<Result<Option<ActivationCaptureConfig>, String>> = OnceLock::new();
    CONFIG.get_or_init(load_q4_activation_range_config).clone()
}

unsafe extern "C" fn q4_activation_range_observer(
    observation: *const Q4ActivationRangeObservationV1,
) -> i32 {
    let result = std::panic::catch_unwind(|| -> Result<(), String> {
        let observation = unsafe { observation.as_ref() }
            .ok_or_else(|| "qwen35_q4_activation_range_observation_null".to_string())?;
        if !observation.is_well_formed() {
            return Err("qwen35_q4_activation_range_observation_invalid".into());
        }
        let Some(config) = q4_activation_range_config()? else {
            return Err("qwen35_q4_activation_range_observer_not_enabled".into());
        };
        if !config.captures(observation.block_ordinal, observation.position) {
            return Ok(());
        }
        let value_count = usize::try_from(observation.value_count)
            .map_err(|_| "qwen35_q4_activation_range_value_count".to_string())?;
        let values =
            lokai_backend_cuda::qwen35_block_tail_runtime::materialize_device_f32_for_validation(
                observation.stream_address,
                observation.activated_device_address,
                value_count,
                "qwen35_q4.activation_range",
            )?;
        let evidence = summarize_activation_ranges(
            observation.lineage_digest,
            observation.block_ordinal,
            observation.position,
            &values,
            &config,
        )
        .map_err(|error| format!("qwen35_q4_activation_range_summarize:{error}"))?;
        if evidence.is_empty() {
            return Ok(());
        }
        let trace = build_activation_range_trace(&evidence)
            .map_err(|error| format!("qwen35_q4_activation_range_encode:{error}"))?;
        if !emit_activation_range_trace(&trace) {
            return Err("qwen35_q4_activation_range_sidecar_enqueue_failed".into());
        }
        Ok(())
    });
    match result {
        Ok(Ok(())) => Q4_TOKEN_BODY_COMPONENT_STATUS_OK,
        Ok(Err(error)) => {
            eprintln!("qwen35_q4_activation_range_capture_failed:{error}");
            Q4_TOKEN_BODY_COMPONENT_STATUS_EXECUTION_FAILED
        }
        Err(_) => {
            eprintln!("qwen35_q4_activation_range_capture_panicked");
            Q4_TOKEN_BODY_COMPONENT_STATUS_EXECUTION_FAILED
        }
    }
}

#[derive(Clone, Copy)]
struct Qwen36MultimodalChunk<'a> {
    plan: &'a Qwen36MultimodalPromptPlan,
    prompt_row_offset: usize,
    merger_output_device_address: u64,
}

fn q4_prompt_tiled_full_attention_warp8_requested() -> bool {
    std::env::var("LOKAI_ENGINE_CUDA_Q4_PROMPT_TILED_FULL_ATTENTION_WARP8")
        .ok()
        .is_some_and(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
}

fn q4_prompt_tiled_full_attention_gqa3_requested() -> bool {
    std::env::var("LOKAI_ENGINE_CUDA_Q4_PROMPT_TILED_FULL_ATTENTION_GQA3")
        .ok()
        .is_some_and(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
}

fn q4_prompt_selected_block_validation_requested() -> bool {
    std::env::var("LOKAI_ENGINE_CUDA_Q4_PROMPT_SELECTED_BLOCK_VALIDATION")
        .ok()
        .is_some_and(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
}

fn q4_prompt_tiled_full_attention_group_heads_requested() -> usize {
    let explicit = std::env::var("LOKAI_ENGINE_CUDA_Q4_PROMPT_TILED_FULL_ATTENTION_GROUP_HEADS")
        .ok()
        .and_then(|value| value.trim().parse::<usize>().ok());
    match explicit {
        Some(value @ (2 | 3)) => value,
        Some(_) => 1,
        None if q4_prompt_tiled_full_attention_gqa3_requested() => 3,
        None => 1,
    }
}

fn q4_prompt_tiled_full_attention_query_rows_requested() -> usize {
    std::env::var("LOKAI_ENGINE_CUDA_Q4_PROMPT_TILED_FULL_ATTENTION_QUERY_ROWS")
        .ok()
        .and_then(|value| value.trim().parse::<usize>().ok())
        .filter(|value| matches!(value, 1 | 2))
        .unwrap_or(1)
}

fn q4_decode_full_attention_group_heads_requested() -> Result<usize, String> {
    match std::env::var("LOKAI_ENGINE_CUDA_Q4_DECODE_FULL_ATTENTION_GROUP_HEADS") {
        Ok(value) => match value.trim().parse::<usize>() {
            Ok(value @ (1 | 2 | 3)) => Ok(value),
            Ok(value) => Err(format!(
                "qwen35_q4_decode_full_attention_group_heads_unsupported:{value}"
            )),
            Err(error) => Err(format!(
                "qwen35_q4_decode_full_attention_group_heads_invalid:{error}"
            )),
        },
        Err(std::env::VarError::NotPresent) => Ok(1),
        Err(error) => Err(format!(
            "qwen35_q4_decode_full_attention_group_heads_env:{error}"
        )),
    }
}

pub struct Qwen35Q4TokenBodyBuilder {
    stream: Arc<CudaSessionStream>,
    role_plan_fingerprint_sha256: [u8; 32],
    role_plan: DenseTensorRolePlan,
    rope_theta: f32,
    backend: Arc<Qwen35Q4CudaBackendBinding>,
    components: Arc<Qwen35Q4ComponentBinding>,
    tail_arena: Qwen35BlockTailArena,
    projection_scratch: Qwen35ProjectionScratchArena,
    linear_states: Option<Q1LinearAttentionStateSetBuilder>,
    full_kv: Q1FullAttentionKvCacheSet,
    capture: Option<Q4TokenBodyCapture<CudaExactDeviceSourceStage>>,
    linear_sessions: Vec<OwnedQ4LinearBlockSession>,
    full_sessions: Vec<OwnedQ4FullBlockSession>,
    projection_threads: u32,
    input_rms_norm_function_handle: u64,
    input_rms_norm_mode: &'static str,
    attention_input_mode: Qwen35Q4AttentionInputMode,
    decode_full_attention_group_heads: usize,
    fused_norm_q8: bool,
    next_block: usize,
}

impl Qwen35Q4TokenBodyBuilder {
    pub fn new(
        stream: Arc<CudaSessionStream>,
        role_plan: DenseTensorRolePlan,
        cache_capacity_rows: u64,
        projection_threads: u32,
        rope_theta: f32,
        input_rms_norm_mode: Qwen35Q4InputRmsNormMode,
        attention_input_mode: Qwen35Q4AttentionInputMode,
        backend: Qwen35Q4CudaBackendBinding,
        components: Qwen35Q4ComponentBinding,
    ) -> Result<Self, String> {
        Self::new_with_context_maximum(
            stream,
            role_plan,
            cache_capacity_rows,
            projection_threads,
            rope_theta,
            input_rms_norm_mode,
            attention_input_mode,
            backend,
            components,
            QWEN35_Q4_PB1_MAX_CONTEXT_ROWS,
        )
    }

    pub(crate) fn new_with_context_maximum(
        stream: Arc<CudaSessionStream>,
        role_plan: DenseTensorRolePlan,
        cache_capacity_rows: u64,
        projection_threads: u32,
        rope_theta: f32,
        input_rms_norm_mode: Qwen35Q4InputRmsNormMode,
        attention_input_mode: Qwen35Q4AttentionInputMode,
        backend: Qwen35Q4CudaBackendBinding,
        components: Qwen35Q4ComponentBinding,
        maximum_context_rows: u64,
    ) -> Result<Self, String> {
        Self::new_shared_with_context_maximum(
            stream,
            role_plan,
            cache_capacity_rows,
            projection_threads,
            rope_theta,
            input_rms_norm_mode,
            attention_input_mode,
            Arc::new(backend),
            Arc::new(components),
            maximum_context_rows,
        )
    }

    pub fn new_shared(
        stream: Arc<CudaSessionStream>,
        role_plan: DenseTensorRolePlan,
        cache_capacity_rows: u64,
        projection_threads: u32,
        rope_theta: f32,
        input_rms_norm_mode: Qwen35Q4InputRmsNormMode,
        attention_input_mode: Qwen35Q4AttentionInputMode,
        backend: Arc<Qwen35Q4CudaBackendBinding>,
        components: Arc<Qwen35Q4ComponentBinding>,
    ) -> Result<Self, String> {
        Self::new_shared_with_context_maximum(
            stream,
            role_plan,
            cache_capacity_rows,
            projection_threads,
            rope_theta,
            input_rms_norm_mode,
            attention_input_mode,
            backend,
            components,
            QWEN35_Q4_PB1_MAX_CONTEXT_ROWS,
        )
    }

    fn new_shared_with_context_maximum(
        stream: Arc<CudaSessionStream>,
        role_plan: DenseTensorRolePlan,
        cache_capacity_rows: u64,
        projection_threads: u32,
        rope_theta: f32,
        input_rms_norm_mode: Qwen35Q4InputRmsNormMode,
        attention_input_mode: Qwen35Q4AttentionInputMode,
        backend: Arc<Qwen35Q4CudaBackendBinding>,
        components: Arc<Qwen35Q4ComponentBinding>,
        maximum_context_rows: u64,
    ) -> Result<Self, String> {
        if !matches!(
            maximum_context_rows,
            QWEN35_Q4_PB1_MAX_CONTEXT_ROWS
                | QWEN35_Q4_CANDIDATE_MAX_CONTEXT_ROWS
                | QWEN35_Q4_RESIDENT_MAX_CONTEXT_ROWS
        ) || cache_capacity_rows == 0
            || cache_capacity_rows > maximum_context_rows
        {
            return Err(format!(
                "qwen35_q4_body_context_candidate_contract:rows={cache_capacity_rows}:maximum={maximum_context_rows}"
            ));
        }
        if role_plan.blocks.len() != BLOCK_COUNT {
            return Err(format!(
                "qwen35_q4_body_role_block_count:{}!={BLOCK_COUNT}",
                role_plan.blocks.len()
            ));
        }
        if role_plan.fingerprint_sha256 == [0; 32] {
            return Err("qwen35_q4_body_role_fingerprint_missing".into());
        }
        if !rope_theta.is_finite() || rope_theta <= 0.0 {
            return Err(format!("qwen35_q4_body_rope_theta:{rope_theta}"));
        }
        if !(32..=1024).contains(&projection_threads) || projection_threads % 32 != 0 {
            return Err(format!(
                "qwen35_q4_body_projection_threads:{projection_threads}"
            ));
        }
        let full_blocks = role_plan
            .blocks
            .iter()
            .filter_map(|block| match block.mixer {
                DenseMixerRolePlan::Full(_) => Some(block.block_index as u32),
                DenseMixerRolePlan::Linear(_) => None,
            })
            .collect::<Vec<_>>();
        if full_blocks.len() != FULL_BLOCK_COUNT
            || role_plan.blocks.len().saturating_sub(full_blocks.len()) != LINEAR_BLOCK_COUNT
        {
            return Err(format!(
                "qwen35_q4_body_mixer_counts:linear={}:full={}",
                role_plan.blocks.len().saturating_sub(full_blocks.len()),
                full_blocks.len()
            ));
        }
        let mut tail_arena = Qwen35BlockTailArena::new();
        tail_arena.ensure_core(
            HIDDEN_SIZE,
            MIXER_OUTPUT_SIZE,
            INTERMEDIATE_SIZE,
            "qwen35_q4_modular_body",
        )?;
        tail_arena.ensure_q8(INTERMEDIATE_SIZE, "qwen35_q4_modular_body")?;
        let projection_scratch = Qwen35ProjectionScratchArena::allocate("qwen35_q4_modular_body")?;
        let shared = backend.shared_handles();
        let decode_full_attention_group_heads = q4_decode_full_attention_group_heads_requested()?;
        let (input_rms_norm_function_handle, input_rms_norm_mode, attention_norm_q8_handle) =
            match input_rms_norm_mode {
                Qwen35Q4InputRmsNormMode::HostOrderF64 => {
                    (shared.rms_norm_host_parity, input_rms_norm_mode.as_str(), 0)
                }
                Qwen35Q4InputRmsNormMode::ParallelF32 => {
                    (shared.rms_norm, input_rms_norm_mode.as_str(), 0)
                }
                Qwen35Q4InputRmsNormMode::ParallelF32Q8 => {
                    if attention_input_mode != Qwen35Q4AttentionInputMode::GroupedQ8 {
                        return Err("qwen35_q4_body_parallel_f32_q8_requires_grouped_q8".into());
                    }
                    if shared.rms_norm_q8 == 0 {
                        return Err("qwen35_q4_body_attention_norm_q8_kernel_missing".into());
                    }
                    (
                        shared.rms_norm,
                        input_rms_norm_mode.as_str(),
                        shared.rms_norm_q8,
                    )
                }
            };
        let role_plan_fingerprint_sha256 = role_plan.fingerprint_sha256;
        let linear_states = Q1LinearAttentionStateSetBuilder::new(
            Arc::clone(&stream),
            role_plan_fingerprint_sha256,
        )?;
        let full_kv = Q1FullAttentionKvCacheSet::allocate_with_dtype(
            Arc::clone(&stream),
            &full_blocks,
            cache_capacity_rows,
            maximum_context_rows,
            backend.kv_dtype(),
            "qwen35_q4_modular_body",
        )?;
        let mut capture = Q4TokenBodyCapture::new();
        capture.set_primary_kv_bf16(backend.kv_dtype() == KvCacheDtype::Bf16)?;
        capture.set_attention_input_mode(attention_input_mode.abi_code())?;
        if attention_norm_q8_handle != 0 {
            capture.set_attention_norm_q8_function_handle(attention_norm_q8_handle)?;
        }
        let fused_norm_q8 = matches!(
            backend.variant(),
            lokai_backend_cuda::q4_q8_body_source::CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionFusedNormQ8_4x128
                | lokai_backend_cuda::q4_q8_body_source::CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8_4x128
                | lokai_backend_cuda::q4_q8_body_source::CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfn8x256MixerAttentionPromptVectorTile4FusedNormQ8
                | lokai_backend_cuda::q4_q8_body_source::CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfn2x64MixerAttentionPromptVectorTile4FusedNormQ8
                | lokai_backend_cuda::q4_q8_body_source::CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8RecurrentUpdateOutput
                | lokai_backend_cuda::q4_q8_body_source::CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8RecurrentSplit64
                | lokai_backend_cuda::q4_q8_body_source::CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8CompactDownSums4x128
                | lokai_backend_cuda::q4_q8_body_source::CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactors4x128
                | lokai_backend_cuda::q4_q8_body_source::CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsHalfBroadcast4x128
                | lokai_backend_cuda::q4_q8_body_source::CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsNarrowPairHeaders4x128
                | lokai_backend_cuda::q4_q8_body_source::CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptRowParallel4FusedNormQ8PairFactors4x128
                | lokai_backend_cuda::q4_q8_body_source::CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptGateUpRoleParallel4FusedNormQ8PairFactors4x128
                | lokai_backend_cuda::q4_q8_body_source::CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8AllPairFactors4x128
                | lokai_backend_cuda::q4_q8_body_source::CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsGate8x256Down4x128
                | lokai_backend_cuda::q4_q8_body_source::CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8DecodePairFactors4x128
                | lokai_backend_cuda::q4_q8_body_source::CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsDownRowPair4x128
                | lokai_backend_cuda::q4_q8_body_source::CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsFusedFullAttention4x128
                | lokai_backend_cuda::q4_q8_body_source::CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsSequentialRows2_4x128
                | lokai_backend_cuda::q4_q8_body_source::CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsLaunchBounds14_4x128
                | lokai_backend_cuda::q4_q8_body_source::CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsStreamingLoads4x128
                | lokai_backend_cuda::q4_q8_body_source::CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptSharedTile8FusedNormQ8PairFactors8x256
                | lokai_backend_cuda::q4_q8_body_source::CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptSourceRowTile8FusedNormQ8PairFactors2x64
                | lokai_backend_cuda::q4_q8_body_source::CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsCooperativeFfn4x128
                | lokai_backend_cuda::q4_q8_body_source::CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsGateUpOutputQ8_2x128
                | lokai_backend_cuda::q4_q8_body_source::CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsDecodeNarrowHeaders4x128
                | lokai_backend_cuda::q4_q8_body_source::CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsParallelState4x128
        );
        if fused_norm_q8 && shared.residual_rmsnorm_q8_pair == 0 {
            return Err("qwen35_q4_body_fused_norm_q8_kernel_missing".into());
        }
        capture.set_fused_full_attention_append(
            backend.kv_dtype() == KvCacheDtype::F32 && decode_full_attention_group_heads == 1
                && backend.variant()
                == lokai_backend_cuda::q4_q8_body_source::CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsFusedFullAttention4x128,
        )?;
        if backend.variant()
            == lokai_backend_cuda::q4_q8_body_source::CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8RecurrentUpdateOutput
            && shared.linear_recurrent_cached_update_output == 0
        {
            return Err("qwen35_q4_body_recurrent_update_output_kernel_missing".into());
        }
        if backend.variant()
            == lokai_backend_cuda::q4_q8_body_source::CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8RecurrentSplit64
            && (shared.linear_recurrent_cached_split64 == 0
                || shared.linear_recurrent_cached_finalize == 0)
        {
            return Err("qwen35_q4_body_recurrent_split64_kernel_pair_missing".into());
        }
        if backend.variant()
            == lokai_backend_cuda::q4_q8_body_source::CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsParallelState4x128
            && shared.linear_recurrent_cached_parallel_state == 0
        {
            return Err("qwen35_q4_body_recurrent_parallel_state_kernel_missing".into());
        }
        capture.set_fused_norm_q8(fused_norm_q8)?;
        capture.set_cooperative_ffn(
            backend.variant()
                == lokai_backend_cuda::q4_q8_body_source::CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsCooperativeFfn4x128,
        )?;
        capture.set_gate_up_output_q8(
            backend.variant()
                == lokai_backend_cuda::q4_q8_body_source::CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsGateUpOutputQ8_2x128,
        )?;
        capture.set_additional_cached_kernel_launches(
            if backend.variant()
                == lokai_backend_cuda::q4_q8_body_source::CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8RecurrentSplit64
            {
                LINEAR_BLOCK_COUNT as u64
            } else {
                0
            },
        )?;
        Ok(Self {
            stream,
            role_plan_fingerprint_sha256,
            role_plan,
            rope_theta,
            backend,
            components,
            tail_arena,
            projection_scratch,
            linear_states: Some(linear_states),
            full_kv,
            capture: Some(capture),
            linear_sessions: Vec::with_capacity(LINEAR_BLOCK_COUNT),
            full_sessions: Vec::with_capacity(FULL_BLOCK_COUNT),
            projection_threads,
            input_rms_norm_function_handle,
            input_rms_norm_mode,
            attention_input_mode,
            decode_full_attention_group_heads,
            fused_norm_q8,
            next_block: 0,
        })
    }

    pub fn stream(&self) -> &Arc<CudaSessionStream> {
        &self.stream
    }

    pub fn prepare_host_state(
        &mut self,
        catalog: &MlfSourceCatalog,
        stage: &CudaExactSourceStage,
    ) -> Result<(), String> {
        let block = stage.first_block_ordinal as usize;
        if block != self.next_block {
            return Err(format!(
                "qwen35_q4_body_host_stage_order:{block}!={}",
                self.next_block
            ));
        }
        if let Some(sources) = bind_linear_attention_host_sources(catalog, &self.role_plan, stage)?
        {
            self.linear_states
                .as_mut()
                .ok_or_else(|| "qwen35_q4_body_linear_builder_missing".to_string())?
                .create_host_mlf_native(block as u32, sources)?;
        }
        Ok(())
    }

    pub fn record_packed_block(&mut self, packed: Qwen35PackedBlockSources) -> Result<(), String> {
        let plan = packed.plan().clone();
        let ownership = packed.into_q4_token_body_ownership()?;
        self.record_packed_plan(plan, ownership)
    }

    pub fn record_shared_packed_block(
        &mut self,
        plan: crate::Qwen35BlockDeviceSourcePlan,
        stages: Arc<Vec<CudaExactDeviceSourceStage>>,
    ) -> Result<(), String> {
        let ownership =
            lokai_backend_cuda::q4_token_body_session::Q4TokenBodySourceOwnership::new_packed(
                Vec::new(),
                Some(stages),
                plan.projection_stable_identities.clone(),
            )?;
        self.record_packed_plan(plan, ownership)
    }

    fn record_packed_plan(
        &mut self,
        plan: crate::Qwen35BlockDeviceSourcePlan,
        ownership: lokai_backend_cuda::q4_token_body_session::Q4TokenBodySourceOwnership<
            CudaExactDeviceSourceStage,
        >,
    ) -> Result<(), String> {
        if plan.block_index != self.next_block {
            return Err(format!(
                "qwen35_q4_body_device_stage_order:{}!={}",
                plan.block_index, self.next_block
            ));
        }
        if plan.role_plan_fingerprint_sha256 != self.role_plan_fingerprint_sha256 {
            return Err(format!(
                "qwen35_q4_body_role_fingerprint_changed:b{}",
                plan.block_index
            ));
        }
        let current_in_down_next = plan.block_index % 2 == 1;
        let pointers = self.tail_arena.pointers(current_in_down_next)?;
        let functions = self.backend.projection_functions();
        let shared = self.backend.shared_handles();
        let common = ProjectionComponentHandles::from_table(functions)?;
        let state_identity = state_identity(
            plan.block_index,
            self.role_plan_fingerprint_sha256,
            self.backend.fingerprint_sha256(),
            pointers.current as usize as u64,
            pointers.down_next as usize as u64,
        );
        match plan.mixer {
            Qwen35MixerDeviceSources::Linear {
                attention_payload_device_addresses,
                ssm_out_payload_device_address,
                ..
            } => {
                let state = self
                    .linear_states
                    .as_ref()
                    .ok_or_else(|| "qwen35_q4_body_linear_builder_missing".to_string())?
                    .device_state_view(plan.block_index as u32)?;
                if state.cache_rows != 0 {
                    return Err(format!(
                        "qwen35_q4_body_linear_activation_rows:b{}:{}!=0",
                        plan.block_index, state.cache_rows
                    ));
                }
                let scratch = self.projection_scratch.linear()?;
                let create = Q4LinearBlockSessionCreateV1 {
                    abi_version: Q4_LINEAR_BLOCK_SESSION_ABI_V1,
                    struct_size: size_of::<Q4LinearBlockSessionCreateV1>() as u32,
                    module_source: common.module_source,
                    threads: self.projection_threads,
                    block_ordinal: plan.block_index as u32,
                    direct_ssm_a: 0,
                    fast_silu: 0,
                    attention_input_mode: self.attention_input_mode.abi_code(),
                    cache_rows: 0,
                    hidden_size: HIDDEN_SIZE as u64,
                    qkv_size: 10_240,
                    value_size: MIXER_OUTPUT_SIZE as u64,
                    intermediate_size: INTERMEDIATE_SIZE as u64,
                    num_k_heads: 16,
                    num_v_heads: 48,
                    head_k_dim: 128,
                    head_v_dim: 128,
                    conv_kernel: 4,
                    module_handle: common.module_handle,
                    source_bytes: common.source_bytes,
                    source_sha256: common.source_sha256,
                    state_identity_sha256: state_identity,
                    base_function_handles: common.base,
                    gate_up_f32_function_handle: common.gate_up_f32,
                    gate_up_q8_function_handle: common.gate_up_q8,
                    projection_q8_function_handle: common.projection_q8,
                    projection_q8_residual_function_handle: common.projection_q8_residual,
                    q8_quantize_function_handle: common.q8_quantize,
                    projection_q4_warp_row_function_handle: common.projection_q4_warp_row,
                    projection_q4_grouped_fixed4_function_handle: common.grouped_fixed4,
                    projection_q4_q8_grouped_fixed4_function_handle: common.grouped_q8_fixed4,
                    ffn_activation_function_handle: shared.ffn_silu_multiply_host_parity,
                    rms_norm_function_handle: self.input_rms_norm_function_handle,
                    residual_rmsnorm_function_handle: shared.residual_rmsnorm_pair,
                    residual_rmsnorm_q8_function_handle: if self.fused_norm_q8 {
                        shared.residual_rmsnorm_q8_pair
                    } else {
                        0
                    },
                    residual_add_function_handle: shared.resident_add_scaled,
                    conv_silu_qk_norm_function_handle: shared.linear_conv_silu_qk_norm,
                    recurrent_function_handle: shared.linear_recurrent,
                    cached_recurrent_function_handle: if self.backend.variant()
                        == lokai_backend_cuda::q4_q8_body_source::CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8RecurrentUpdateOutput
                    {
                        shared.linear_recurrent_cached_update_output
                    } else if self.backend.variant()
                        == lokai_backend_cuda::q4_q8_body_source::CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8RecurrentSplit64
                    {
                        shared.linear_recurrent_cached_split64
                    } else if self.backend.variant()
                        == lokai_backend_cuda::q4_q8_body_source::CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsParallelState4x128
                    {
                        shared.linear_recurrent_cached_parallel_state
                    } else {
                        shared.linear_recurrent_cached_compat
                    },
                    cached_recurrent_finalize_function_handle: if self.backend.variant()
                        == lokai_backend_cuda::q4_q8_body_source::CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8RecurrentSplit64
                    {
                        shared.linear_recurrent_cached_finalize
                    } else {
                        0
                    },
                    conv_tail_device_address: state.conv_tail_device_address,
                    recurrent_state_device_address: state.recurrent_state_device_address,
                    conv_device_address: state.conv_device_address,
                    a_state_device_address: state.a_state_device_address,
                    dt_bias_device_address: state.dt_bias_device_address,
                    linear_norm_device_address: state.linear_norm_device_address,
                    post_norm_device_address: plan.post_attention_norm_device_address,
                    q8_values_device_address: pointers.q4_q8_activation as usize as u64,
                    q8_scales_device_address: pointers.q4_q8_activation_scales as usize as u64,
                    q8_capacity_values: pointers.q4_q8_activation_capacity_values as u64,
                    stream_address: self.stream.address(),
                    epsilon: EPSILON,
                    residual_scale: 1.0,
                    projection_q4_batch_warp_tile4_function_handle: common.batch_warp_tile4,
                    projection_q4_batch_warp_tile8_function_handle: common.batch_warp_tile8,
                    reserved: [self.backend.variant().code() as u64],
                };
                if !create.is_well_formed() {
                    return Err(format!(
                        "qwen35_q4_body_linear_create_invalid:b{}",
                        plan.block_index
                    ));
                }
                let session = unsafe { self.components.linear().create_session(&create) }.map_err(
                    |error| {
                        format!(
                            "qwen35_q4_body_linear_session_create:b{}:{error}",
                            plan.block_index
                        )
                    },
                )?;
                let call = Q4LinearBlockSessionExecuteV1 {
                    abi_version: Q4_LINEAR_BLOCK_SESSION_ABI_V1,
                    struct_size: size_of::<Q4LinearBlockSessionExecuteV1>() as u32,
                    block_ordinal: plan.block_index as u32,
                    execution_mode: lokai_backend_cuda::q4_block_tail_session_contract::Q4_BLOCK_EXECUTION_CACHED_Q8,
                    expected_cache_rows: 0,
                    state_identity_sha256: state_identity,
                    attention_payload_device_addresses,
                    mixer_payload_device_address: ssm_out_payload_device_address,
                    gate_payload_device_address: plan.ffn_payload_device_addresses[0],
                    up_payload_device_address: plan.ffn_payload_device_addresses[1],
                    down_payload_device_address: plan.ffn_payload_device_addresses[2],
                    attention_input_device_address: pointers.mixer_input as usize as u64,
                    qkv_output_device_address: scratch.qkv_device_address,
                    z_output_device_address: scratch.z_device_address,
                    alpha_output_device_address: scratch.alpha_device_address,
                    beta_output_device_address: scratch.beta_device_address,
                    attention_core_output_device_address: pointers.mixer_input as usize as u64,
                    current_device_address: pointers.current as usize as u64,
                    mixer_after_device_address: pointers.mixer_after as usize as u64,
                    ffn_input_device_address: pointers.ffn_input as usize as u64,
                    gate_up_device_address: pointers.gate_up as usize as u64,
                    activated_device_address: pointers.activated as usize as u64,
                    output_device_address: pointers.down_next as usize as u64,
                    reserved: [0; 8],
                };
                self.capture
                    .as_mut()
                    .ok_or_else(|| "qwen35_q4_body_capture_missing".to_string())?
                    .record_linear_packed(
                        plan.block_index,
                        self.stream.address(),
                        session.raw_handle_address(),
                        self.input_rms_norm_function_handle,
                        plan.input_norm_device_address,
                        call,
                        ownership,
                    )?;
                self.linear_sessions.push(session);
            }
            Qwen35MixerDeviceSources::Full {
                attention_payload_device_addresses,
                attention_output_payload_device_address,
                q_norm_device_address,
                k_norm_device_address,
            } => {
                let exact_source_order =
                    std::env::var("LOKAI_Q4_SESSION_EXACT_CACHED_F32").as_deref() == Ok("1");
                if exact_source_order && self.decode_full_attention_group_heads != 1 {
                    return Err("qwen35_q4_exact_cached_f32_rejects_grouped_query_attention".into());
                }
                let attention_threads =
                    if exact_source_order || self.decode_full_attention_group_heads > 1 {
                        EXACT_FULL_ATTENTION_THREADS
                    } else {
                        FULL_ATTENTION_THREADS
                    };
                let attention_function_handle = match self.decode_full_attention_group_heads {
                    2 => shared.full_attention_segmented_gqa2,
                    3 => shared.full_attention_segmented_gqa3,
                    _ if exact_source_order => shared.full_attention_source_order,
                    _ => shared.full_attention_segmented_warp24,
                };
                let kv = self.full_kv.addresses(plan.block_index as u32)?;
                let scratch = self.projection_scratch.full()?;
                let create = Q4FullBlockSessionCreateV1 {
                    abi_version: Q4_FULL_BLOCK_SESSION_ABI_V1,
                    struct_size: size_of::<Q4FullBlockSessionCreateV1>() as u32,
                    module_source: common.module_source,
                    projection_threads: self.projection_threads,
                    attention_threads,
                    block_ordinal: plan.block_index as u32,
                    attention_input_mode: self.attention_input_mode.abi_code(),
                    reserved_u32: self.decode_full_attention_group_heads as u32
                        | if kv.dtype == KvCacheDtype::Bf16 {
                            0x100
                        } else {
                            0
                        },
                    cache_rows: 0,
                    cache_capacity_rows: self.full_kv.capacity_rows(),
                    hidden_size: HIDDEN_SIZE as u64,
                    query_size: 12_288,
                    kv_size: 1_024,
                    value_size: MIXER_OUTPUT_SIZE as u64,
                    intermediate_size: INTERMEDIATE_SIZE as u64,
                    heads: 24,
                    kv_heads: 4,
                    head_dim: 256,
                    rope_dim: 64,
                    module_handle: common.module_handle,
                    source_bytes: common.source_bytes,
                    source_sha256: common.source_sha256,
                    state_identity_sha256: state_identity,
                    base_function_handles: common.base,
                    gate_up_f32_function_handle: common.gate_up_f32,
                    gate_up_q8_function_handle: common.gate_up_q8,
                    projection_q8_function_handle: common.projection_q8,
                    projection_q8_residual_function_handle: common.projection_q8_residual,
                    q8_quantize_function_handle: common.q8_quantize,
                    projection_q4_warp_row_function_handle: common.projection_q4_warp_row,
                    projection_q4_grouped_fixed4_function_handle: common.grouped_fixed4,
                    projection_q4_q8_grouped_fixed4_function_handle: common.grouped_q8_fixed4,
                    ffn_activation_function_handle: shared.ffn_silu_multiply_host_parity,
                    rms_norm_function_handle: self.input_rms_norm_function_handle,
                    residual_rmsnorm_function_handle: shared.residual_rmsnorm_pair,
                    residual_rmsnorm_q8_function_handle: if self.fused_norm_q8 {
                        shared.residual_rmsnorm_q8_pair
                    } else {
                        0
                    },
                    residual_add_function_handle: shared.resident_add_scaled,
                    append_kv_function_handle: if exact_source_order {
                        shared.full_attention_append_kv_host_parity
                    } else {
                        shared.full_attention_append_kv
                    },
                    attention_function_handle,
                    fused_append_attention_function_handle: shared
                        .full_attention_append_source_order_fused,
                    q_norm_device_address,
                    k_norm_device_address,
                    k_cache_device_address: kv.k_cache_device_address,
                    v_cache_device_address: kv.v_cache_device_address,
                    post_norm_device_address: plan.post_attention_norm_device_address,
                    q8_values_device_address: pointers.q4_q8_activation as usize as u64,
                    q8_scales_device_address: pointers.q4_q8_activation_scales as usize as u64,
                    q8_capacity_values: pointers.q4_q8_activation_capacity_values as u64,
                    stream_address: self.stream.address(),
                    rope_theta: self.rope_theta,
                    epsilon: EPSILON,
                    residual_scale: 1.0,
                    reserved_f32: 0.0,
                    projection_q4_batch_warp_tile4_function_handle: common.batch_warp_tile4,
                    projection_q4_batch_warp_tile8_function_handle: common.batch_warp_tile8,
                    reserved: [self.backend.variant().code() as u64],
                };
                if !create.is_well_formed() {
                    return Err(format!(
                        "qwen35_q4_body_full_create_invalid:b{}",
                        plan.block_index
                    ));
                }
                let session =
                    unsafe { self.components.full().create_session(&create) }.map_err(|error| {
                        format!(
                            "qwen35_q4_body_full_session_create:b{}:{error}",
                            plan.block_index
                        )
                    })?;
                let call = Q4FullBlockSessionExecuteV1 {
                    abi_version: Q4_FULL_BLOCK_SESSION_ABI_V1,
                    struct_size: size_of::<Q4FullBlockSessionExecuteV1>() as u32,
                    block_ordinal: plan.block_index as u32,
                    execution_mode: lokai_backend_cuda::q4_block_tail_session_contract::Q4_BLOCK_EXECUTION_CACHED_Q8,
                    expected_cache_rows: 0,
                    state_identity_sha256: state_identity,
                    attention_payload_device_addresses,
                    mixer_payload_device_address: attention_output_payload_device_address,
                    gate_payload_device_address: plan.ffn_payload_device_addresses[0],
                    up_payload_device_address: plan.ffn_payload_device_addresses[1],
                    down_payload_device_address: plan.ffn_payload_device_addresses[2],
                    attention_input_device_address: pointers.mixer_input as usize as u64,
                    qkv_output_device_address: scratch.qkv_device_address,
                    attention_core_output_device_address: pointers.mixer_input as usize as u64,
                    current_device_address: pointers.current as usize as u64,
                    mixer_after_device_address: pointers.mixer_after as usize as u64,
                    ffn_input_device_address: pointers.ffn_input as usize as u64,
                    gate_up_device_address: pointers.gate_up as usize as u64,
                    activated_device_address: pointers.activated as usize as u64,
                    output_device_address: pointers.down_next as usize as u64,
                    reserved: [0; 8],
                };
                self.capture
                    .as_mut()
                    .ok_or_else(|| "qwen35_q4_body_capture_missing".to_string())?
                    .record_full_packed(
                        plan.block_index,
                        self.stream.address(),
                        session.raw_handle_address(),
                        self.input_rms_norm_function_handle,
                        plan.input_norm_device_address,
                        call,
                        ownership,
                    )?;
                self.full_sessions.push(session);
            }
        }
        self.next_block = self.next_block.saturating_add(1);
        Ok(())
    }

    pub fn finish(mut self) -> Result<Qwen35Q4TokenBodyRuntime, String> {
        if self.next_block != BLOCK_COUNT
            || self.linear_sessions.len() != LINEAR_BLOCK_COUNT
            || self.full_sessions.len() != FULL_BLOCK_COUNT
        {
            return Err(format!(
                "qwen35_q4_body_capture_incomplete:blocks={}:linear={}:full={}",
                self.next_block,
                self.linear_sessions.len(),
                self.full_sessions.len()
            ));
        }
        let body = self
            .capture
            .take()
            .ok_or_else(|| "qwen35_q4_body_capture_missing".to_string())?
            .finish()?;
        let linear_states = self
            .linear_states
            .take()
            .ok_or_else(|| "qwen35_q4_body_linear_builder_missing".to_string())?
            .finish()?;
        let mut runtime = Qwen35Q4TokenBodyRuntime {
            body,
            linear_sessions: self.linear_sessions,
            full_sessions: self.full_sessions,
            linear_states,
            full_kv: self.full_kv,
            projection_scratch: self.projection_scratch,
            tail_arena: self.tail_arena,
            prefill_arena: Qwen35ResidentChunkArena::new(),
            prompt_chunk_capacity_rows: QWEN35_Q4_PROMPT_CHUNK_ROWS_DEFAULT,
            transaction_checkpoint: None,
            transaction_start_rows: None,
            session_baseline_checkpoint: None,
            stream: self.stream,
            components: self.components,
            backend: self.backend,
            projection_threads: self.projection_threads,
            input_rms_norm_mode: self.input_rms_norm_mode,
            attention_input_mode: self.attention_input_mode.as_str(),
            decode_full_attention_group_heads: self.decode_full_attention_group_heads,
            prompt_arena_ensure_us: 0,
            prompt_embedding_submission_us: 0,
            prompt_buffer_plan_us: 0,
            prompt_component_dispatch_us: 0,
        };
        if q4_activation_range_config()?.is_some() {
            runtime.body.set_activation_range_observer_for_validation(
                q4_activation_range_observer as *const () as usize as u64,
            )?;
        }
        runtime.capture_session_baseline()?;
        Ok(runtime)
    }
}

/// Completed model-owned body. Field order retires the captured token plan and
/// block sessions before their state, scratch, streams, and CUDA modules.
pub struct Qwen35Q4TokenBodyRuntime {
    body: Q4TokenBodySession<CudaExactDeviceSourceStage>,
    linear_sessions: Vec<OwnedQ4LinearBlockSession>,
    full_sessions: Vec<OwnedQ4FullBlockSession>,
    linear_states: Q1LinearAttentionStateSet,
    full_kv: Q1FullAttentionKvCacheSet,
    projection_scratch: Qwen35ProjectionScratchArena,
    tail_arena: Qwen35BlockTailArena,
    prefill_arena: Qwen35ResidentChunkArena,
    prompt_chunk_capacity_rows: usize,
    transaction_checkpoint: Option<Q1LinearAttentionStateCheckpoint>,
    transaction_start_rows: Option<u64>,
    session_baseline_checkpoint: Option<Q1LinearAttentionStateCheckpoint>,
    stream: Arc<CudaSessionStream>,
    components: Arc<Qwen35Q4ComponentBinding>,
    backend: Arc<Qwen35Q4CudaBackendBinding>,
    projection_threads: u32,
    input_rms_norm_mode: &'static str,
    attention_input_mode: &'static str,
    decode_full_attention_group_heads: usize,
    prompt_arena_ensure_us: u64,
    prompt_embedding_submission_us: u64,
    prompt_buffer_plan_us: u64,
    prompt_component_dispatch_us: u64,
}

#[doc(hidden)]
pub struct Qwen35Q4PromptWideExecution {
    pub body: Q4TokenBodyExecutionReceipt,
    pub prefill: PrefillExecutionReceipt,
    pub output_rows: Vec<u64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Qwen35Q4PromptWideBlockLease {
    block_ordinal: u32,
    tile_count: u64,
}

struct Qwen35Q4PromptWideProvider<'a> {
    runtime: &'a mut Qwen35Q4TokenBodyRuntime,
    token_ids: &'a [u32],
    token_io: &'a mut Q4TokenIoSession,
    tile_capacity_rows: usize,
    hidden_even_device_address: u64,
    hidden_odd_device_address: u64,
    component_elapsed_us: u64,
    kernel_launch_count: u64,
    component_entry_count: u64,
    committed_body: Option<Q4TokenBodyExecutionReceipt>,
    aborted: bool,
}

/// Reusable device-only snapshot of one exact Q4 prompt prefix. Immutable
/// model sources and shared scratch remain owned by the warm model runtime.
pub struct Qwen35Q4PrefixStateCheckpoint {
    linear: Q1LinearAttentionPrefixCheckpoint,
    full: Q1FullAttentionPrefixCheckpoint,
    cache_rows: u64,
}

unsafe impl Send for Qwen35Q4PrefixStateCheckpoint {}

impl Qwen35Q4PrefixStateCheckpoint {
    pub fn cache_rows(&self) -> u64 {
        self.cache_rows
    }
}

/// Address-free exact Q4 prefix state. Immutable model sources stay in the
/// warm runtime and are bound by the stable source/role-plan fingerprint.
pub struct Qwen35Q4PortablePrefixStateCheckpoint {
    linear: Q1LinearAttentionPortableCheckpoint,
    full: Q1FullAttentionPortableCheckpoint,
    cache_rows: u64,
    role_plan_fingerprint_sha256: [u8; 32],
    identity_sha256: [u8; 32],
}

impl Qwen35Q4PortablePrefixStateCheckpoint {
    fn new(
        linear: Q1LinearAttentionPortableCheckpoint,
        full: Q1FullAttentionPortableCheckpoint,
    ) -> Result<Self, String> {
        let cache_rows = linear.cache_rows();
        let role_plan_fingerprint_sha256 = linear.role_plan_fingerprint_sha256();
        let identity_sha256 = portable_prefix_identity(
            cache_rows,
            role_plan_fingerprint_sha256,
            linear.payload_sha256(),
            full.payload_sha256(),
            full.dtype(),
        );
        let checkpoint = Self {
            linear,
            full,
            cache_rows,
            role_plan_fingerprint_sha256,
            identity_sha256,
        };
        checkpoint.validate()?;
        Ok(checkpoint)
    }

    pub fn cache_rows(&self) -> u64 {
        self.cache_rows
    }

    pub fn full_kv_dtype(&self) -> KvCacheDtype {
        self.full.dtype()
    }

    pub fn payload_bytes(&self) -> u64 {
        self.linear
            .payload_bytes()
            .saturating_add(self.full.payload_bytes())
    }

    pub fn identity_sha256_hex(&self) -> String {
        hex_digest(&self.identity_sha256)
    }

    pub fn role_plan_fingerprint_sha256_hex(&self) -> String {
        hex_digest(&self.role_plan_fingerprint_sha256)
    }

    pub fn write_shard_directory(&self, directory: &Path) -> Result<Value, String> {
        self.validate()?;
        fs::create_dir(directory).map_err(|error| {
            format!(
                "qwen35_q4_portable_prefix_create_directory:{}:{error}",
                directory.display()
            )
        })?;
        let linear_path = directory.join(PORTABLE_PREFIX_LINEAR_STATE);
        let full_path = directory.join(PORTABLE_PREFIX_FULL_KV);
        let manifest_path = directory.join(PORTABLE_PREFIX_MANIFEST);
        self.linear.write_file(&linear_path)?;
        self.full.write_file(&full_path)?;
        let linear_file_bytes = file_len(&linear_path, "linear")?;
        let full_file_bytes = file_len(&full_path, "full_kv")?;
        let manifest = json!({
            "schema_version": "lokai.qwen35.q4_portable_prefix_state.v2",
            "cache_rows": self.cache_rows,
            "checkpoint_identity_sha256": self.identity_sha256_hex(),
            "role_plan_fingerprint_sha256": self.role_plan_fingerprint_sha256_hex(),
            "linear_attention": {
                "file": PORTABLE_PREFIX_LINEAR_STATE,
                "file_bytes": linear_file_bytes,
                "payload_bytes": self.linear.payload_bytes(),
                "payload_sha256": self.linear.payload_sha256_hex(),
                "role_plan_fingerprint_sha256": hex_digest(&self.linear.role_plan_fingerprint_sha256()),
            },
            "full_attention": {
                "storage_dtype": self.full.dtype().name(),
                "file": PORTABLE_PREFIX_FULL_KV,
                "file_bytes": full_file_bytes,
                "payload_bytes": self.full.payload_bytes(),
                "payload_sha256": self.full.payload_sha256_hex(),
            },
            "process_local_addresses_serialized": false,
            "immutable_model_sources_included": false,
            "production_admission": false,
            "exact_paged_attention_qualified": false,
        });
        let manifest_bytes = serde_json::to_vec_pretty(&manifest)
            .map_err(|error| format!("qwen35_q4_portable_prefix_manifest_encode:{error}"))?;
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&manifest_path)
            .map_err(|error| {
                format!(
                    "qwen35_q4_portable_prefix_manifest_create:{}:{error}",
                    manifest_path.display()
                )
            })?;
        file.write_all(&manifest_bytes)
            .and_then(|_| file.sync_all())
            .map_err(|error| format!("qwen35_q4_portable_prefix_manifest_write:{error}"))?;
        File::open(directory)
            .and_then(|directory_file| directory_file.sync_all())
            .map_err(|error| format!("qwen35_q4_portable_prefix_directory_sync:{error}"))?;
        Ok(manifest)
    }

    pub fn read_shard_directory(directory: &Path) -> Result<Self, String> {
        let manifest_path = directory.join(PORTABLE_PREFIX_MANIFEST);
        let manifest_bytes = read_bounded_file(
            &manifest_path,
            PORTABLE_PREFIX_MANIFEST_MAX_BYTES,
            "manifest",
        )?;
        let manifest: Value = serde_json::from_slice(&manifest_bytes)
            .map_err(|error| format!("qwen35_q4_portable_prefix_manifest_decode:{error}"))?;
        if manifest["schema_version"].as_str() != Some("lokai.qwen35.q4_portable_prefix_state.v2")
            || manifest["linear_attention"]["file"].as_str() != Some(PORTABLE_PREFIX_LINEAR_STATE)
            || manifest["full_attention"]["file"].as_str() != Some(PORTABLE_PREFIX_FULL_KV)
            || manifest["process_local_addresses_serialized"].as_bool() != Some(false)
            || manifest["immutable_model_sources_included"].as_bool() != Some(false)
            || manifest["production_admission"].as_bool() != Some(false)
            || manifest["exact_paged_attention_qualified"].as_bool() != Some(false)
        {
            return Err("qwen35_q4_portable_prefix_manifest_contract".into());
        }
        let linear_path = directory.join(PORTABLE_PREFIX_LINEAR_STATE);
        let full_path = directory.join(PORTABLE_PREFIX_FULL_KV);
        let linear = Q1LinearAttentionPortableCheckpoint::read_file(&linear_path)?;
        let full = Q1FullAttentionPortableCheckpoint::read_file(&full_path)?;
        let checkpoint = Self::new(linear, full)?;
        let manifest_rows = manifest["cache_rows"]
            .as_u64()
            .ok_or_else(|| "qwen35_q4_portable_prefix_manifest_rows".to_string())?;
        let manifest_identity = manifest["checkpoint_identity_sha256"]
            .as_str()
            .ok_or_else(|| "qwen35_q4_portable_prefix_manifest_identity".to_string())?;
        let linear_file_bytes = manifest["linear_attention"]["file_bytes"]
            .as_u64()
            .ok_or_else(|| "qwen35_q4_portable_prefix_manifest_linear_bytes".to_string())?;
        let full_file_bytes = manifest["full_attention"]["file_bytes"]
            .as_u64()
            .ok_or_else(|| "qwen35_q4_portable_prefix_manifest_full_bytes".to_string())?;
        let linear_payload_sha256 = checkpoint.linear.payload_sha256_hex();
        let full_payload_sha256 = checkpoint.full.payload_sha256_hex();
        let role_plan_fingerprint_sha256 =
            hex_digest(&checkpoint.linear.role_plan_fingerprint_sha256());
        let dtype_matches = match manifest["full_attention"].get("storage_dtype") {
            None => checkpoint.full.dtype() == KvCacheDtype::F32,
            Some(Value::String(name)) => name == checkpoint.full.dtype().name(),
            Some(_) => false,
        };
        if manifest_rows != checkpoint.cache_rows
            || !dtype_matches
            || manifest_identity != checkpoint.identity_sha256_hex()
            || manifest["linear_attention"]["payload_sha256"].as_str()
                != Some(linear_payload_sha256.as_str())
            || manifest["full_attention"]["payload_sha256"].as_str()
                != Some(full_payload_sha256.as_str())
            || manifest["linear_attention"]["role_plan_fingerprint_sha256"].as_str()
                != Some(role_plan_fingerprint_sha256.as_str())
            || manifest["role_plan_fingerprint_sha256"].as_str()
                != Some(role_plan_fingerprint_sha256.as_str())
            || manifest["linear_attention"]["payload_bytes"].as_u64()
                != Some(checkpoint.linear.payload_bytes())
            || manifest["full_attention"]["payload_bytes"].as_u64()
                != Some(checkpoint.full.payload_bytes())
            || linear_file_bytes != file_len(&linear_path, "linear")?
            || full_file_bytes != file_len(&full_path, "full_kv")?
        {
            return Err("qwen35_q4_portable_prefix_manifest_identity_mismatch".into());
        }
        Ok(checkpoint)
    }

    fn validate(&self) -> Result<(), String> {
        let expected_identity = portable_prefix_identity(
            self.cache_rows,
            self.role_plan_fingerprint_sha256,
            self.linear.payload_sha256(),
            self.full.payload_sha256(),
            self.full.dtype(),
        );
        if self.cache_rows == 0
            || self.linear.cache_rows() != self.cache_rows
            || self.full.cache_rows() != self.cache_rows
            || self.role_plan_fingerprint_sha256 == [0; 32]
            || self.role_plan_fingerprint_sha256 != self.linear.role_plan_fingerprint_sha256()
            || self.identity_sha256 != expected_identity
        {
            return Err("qwen35_q4_portable_prefix_contract".into());
        }
        Ok(())
    }
}

#[doc(hidden)]
pub struct Qwen35Q4PrefixStages {
    pub terminal_block_ordinal: u32,
    pub current: Vec<f32>,
    pub attention_qkv_raw: Vec<f32>,
    pub attention_qkv: Vec<f32>,
    pub attention_z: Vec<f32>,
    pub attention_alpha: Vec<f32>,
    pub attention_beta: Vec<f32>,
    pub linear_a_state: Vec<f32>,
    pub linear_conv: Vec<f32>,
    pub linear_dt_bias: Vec<f32>,
    pub linear_norm: Vec<f32>,
    pub full_attention_q: Option<Vec<f32>>,
    pub full_attention_k: Option<Vec<f32>>,
    pub full_attention_v: Option<Vec<f32>>,
    pub attention_core: Vec<f32>,
    pub mixer_residual: Vec<f32>,
    pub ffn_input: Vec<f32>,
    pub gate_up: Vec<f32>,
    pub activated: Vec<f32>,
    pub output: Vec<f32>,
}

#[doc(hidden)]
pub struct Qwen35Q4LinearStateSnapshot {
    pub conv_tail: Vec<f32>,
    pub recurrent_state: Vec<f32>,
    pub conv: Vec<f32>,
    pub a_state: Vec<f32>,
    pub dt_bias: Vec<f32>,
    pub linear_norm: Vec<f32>,
}

#[doc(hidden)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen35Q4BodyTransactionReceipt {
    pub operation: &'static str,
    pub cache_rows_before: u64,
    pub cache_rows_after: u64,
    pub state_copy_bytes: u64,
    pub state_copy_count: u64,
    pub state_copy_elapsed_us: u64,
    pub component_rewind_elapsed_us: u64,
}

unsafe impl Send for Qwen35Q4TokenBodyRuntime {}

impl Qwen35Q4TokenBodyRuntime {
    fn capture_session_baseline(&mut self) -> Result<(), String> {
        if self.session_baseline_checkpoint.is_some() || self.body.cache_rows().is_some() {
            return Err("qwen35_q4_session_baseline_state_invalid".into());
        }
        let hidden_bytes = HIDDEN_SIZE
            .checked_mul(size_of::<f32>())
            .ok_or_else(|| "qwen35_q4_session_baseline_hidden_bytes_overflow".to_string())?;
        let mut checkpoint = self
            .linear_states
            .allocate_checkpoint(hidden_bytes, "qwen35_q4_session_baseline")?;
        self.linear_states.capture_checkpoint(
            &mut checkpoint,
            0,
            self.body.initial_hidden_device_address(),
        )?;
        self.session_baseline_checkpoint = Some(checkpoint);
        Ok(())
    }

    pub fn rearm_for_new_session(
        &mut self,
        token_io: &mut Q4TokenIoSession,
    ) -> Result<Value, String> {
        if self.transaction_start_rows.is_some() {
            return Err("qwen35_q4_session_rearm_transaction_active".into());
        }
        let cache_rows_before = self
            .body
            .cache_rows()
            .ok_or_else(|| "qwen35_q4_session_rearm_prompt_missing".to_string())?;
        if cache_rows_before == 0 {
            return Err("qwen35_q4_session_rearm_already_fresh".into());
        }
        let mut checkpoint = self
            .session_baseline_checkpoint
            .take()
            .ok_or_else(|| "qwen35_q4_session_baseline_missing".to_string())?;
        let (restore, restored_hidden_device_address) = self
            .linear_states
            .restore_checkpoint(&mut checkpoint, cache_rows_before)?;
        let component = self.components.prompt_body();
        let rewind = self.body.rewind_cache_rows(
            cache_rows_before,
            0,
            restored_hidden_device_address,
            |call| unsafe {
                component
                    .rewind_sessions(call)
                    .map_err(|error| format!("qwen35_q4_session_rearm_component:{error}"))
            },
        )?;
        self.body.rearm_request_accounting()?;
        token_io.rearm_request_accounting();
        let recapture = self.linear_states.capture_checkpoint(
            &mut checkpoint,
            0,
            restored_hidden_device_address,
        )?;
        self.session_baseline_checkpoint = Some(checkpoint);
        Ok(json!({
            "schema_version": "lokai.qwen35.q4_session_rearm.v1",
            "cache_rows_before": cache_rows_before,
            "cache_rows_after": 0,
            "linear_state_restore": checkpoint_receipt_json(&restore),
            "linear_state_recapture": checkpoint_receipt_json(&recapture),
            "component_rewind_us": rewind.elapsed_us,
            "full_attention_kv_bulk_clear": false,
            "full_attention_rows_overwritten_from_zero": true,
            "request_accounting_reset": true,
        }))
    }

    /// Adopt a sibling lineage's exact prompt prefix without replaying model
    /// body work. Mutable linear-attention and full-attention state is copied
    /// on device, then every modular block session adopts the restored row.
    pub fn fork_prefix_state_from(
        &mut self,
        source: &Qwen35Q4TokenBodyRuntime,
        cache_rows: u64,
    ) -> Result<Value, String> {
        if cache_rows == 0
            || source.body.cache_rows() != Some(cache_rows)
            || self.body.cache_rows().unwrap_or(0) != 0
            || self.stream.address() != source.stream.address()
        {
            return Err(format!(
                "qwen35_q4_prefix_fork_contract:rows={cache_rows}:source={:?}:target={:?}",
                source.body.cache_rows(),
                self.body.cache_rows()
            ));
        }
        source
            .stream
            .synchronize("qwen35_q4_prefix_fork.source_complete")?;
        let linear = self
            .linear_states
            .fork_prefix_from(&source.linear_states, cache_rows)?;
        let full = self.full_kv.fork_prefix_from(&source.full_kv, cache_rows)?;
        let component = self.components.prompt_body();
        let adopted = self
            .body
            .adopt_forked_cache_rows(cache_rows, |call| unsafe {
                component
                    .adopt_session_rows(call)
                    .map_err(|error| format!("qwen35_q4_prefix_fork_component:{error}"))
            })?;
        Ok(json!({
            "schema_version": "lokai.qwen35.q4_prefix_state_fork.v1",
            "cache_rows": cache_rows,
            "linear_attention": {
                "state_count": linear.state_count,
                "copied_bytes": linear.copied_bytes,
                "copy_count": linear.copy_count,
                "elapsed_us": linear.elapsed_us,
            },
            "full_attention": {
                "block_count": full.block_count,
                "copied_bytes": full.copied_bytes,
                "copy_count": full.copy_count,
                "elapsed_us": full.elapsed_us,
            },
            "block_session_rows": {
                "blocks_adopted": adopted.blocks_adopted,
                "linear_blocks_adopted": adopted.linear_blocks_adopted,
                "full_blocks_adopted": adopted.full_blocks_adopted,
                "elapsed_us": adopted.elapsed_us,
            },
            "copied_bytes": linear.copied_bytes.saturating_add(full.copied_bytes),
            "copy_count": linear.copy_count.saturating_add(full.copy_count),
            "cache_rows_after": self.body.cache_rows(),
            "host_materialization": false,
            "immutable_sources_replayed": false,
        }))
    }

    pub fn capture_prefix_state_checkpoint(
        &self,
        cache_rows: u64,
        label: &str,
    ) -> Result<(Qwen35Q4PrefixStateCheckpoint, Value), String> {
        if cache_rows == 0 || self.body.cache_rows() != Some(cache_rows) || label.is_empty() {
            return Err(format!(
                "qwen35_q4_prefix_checkpoint_capture_contract:rows={cache_rows}:body={:?}",
                self.body.cache_rows()
            ));
        }
        let (linear, linear_receipt) = self
            .linear_states
            .capture_prefix_checkpoint(cache_rows, label)?;
        let (full, full_receipt) = self.full_kv.capture_prefix_checkpoint(cache_rows, label)?;
        let resident_bytes = linear
            .resident_bytes()
            .saturating_add(full.resident_bytes());
        let receipt = json!({
            "schema_version": "lokai.qwen35.q4_prefix_state_checkpoint.v1",
            "operation": "capture",
            "cache_rows": cache_rows,
            "linear_attention": {
                "state_count": linear_receipt.state_count,
                "copied_bytes": linear_receipt.copied_bytes,
                "copy_count": linear_receipt.copy_count,
                "elapsed_us": linear_receipt.elapsed_us,
            },
            "full_attention": {
                "block_count": full_receipt.block_count,
                "copied_bytes": full_receipt.copied_bytes,
                "copy_count": full_receipt.copy_count,
                "elapsed_us": full_receipt.elapsed_us,
            },
            "copied_bytes": linear_receipt.copied_bytes.saturating_add(full_receipt.copied_bytes),
            "copy_count": linear_receipt.copy_count.saturating_add(full_receipt.copy_count),
            "resident_bytes": resident_bytes,
            "host_materialization": false,
            "immutable_model_sources_included": false,
        });
        Ok((
            Qwen35Q4PrefixStateCheckpoint {
                linear,
                full,
                cache_rows,
            },
            receipt,
        ))
    }

    pub fn restore_prefix_state_checkpoint(
        &mut self,
        checkpoint: &Qwen35Q4PrefixStateCheckpoint,
    ) -> Result<Value, String> {
        if checkpoint.cache_rows == 0
            || checkpoint.linear.cache_rows() != checkpoint.cache_rows
            || checkpoint.full.cache_rows() != checkpoint.cache_rows
            || self.body.cache_rows().unwrap_or(0) != 0
        {
            return Err(format!(
                "qwen35_q4_prefix_checkpoint_restore_contract:checkpoint={}:body={:?}",
                checkpoint.cache_rows,
                self.body.cache_rows()
            ));
        }
        let linear = self
            .linear_states
            .restore_prefix_checkpoint(&checkpoint.linear)?;
        let full = self.full_kv.restore_prefix_checkpoint(&checkpoint.full)?;
        let component = self.components.prompt_body();
        let adopted = self
            .body
            .adopt_forked_cache_rows(checkpoint.cache_rows, |call| unsafe {
                component
                    .adopt_session_rows(call)
                    .map_err(|error| format!("qwen35_q4_prefix_restore_component:{error}"))
            })?;
        Ok(json!({
            "schema_version": "lokai.qwen35.q4_prefix_state_checkpoint.v1",
            "operation": "restore",
            "cache_rows": checkpoint.cache_rows,
            "linear_attention": {
                "state_count": linear.state_count,
                "copied_bytes": linear.copied_bytes,
                "copy_count": linear.copy_count,
                "elapsed_us": linear.elapsed_us,
            },
            "full_attention": {
                "block_count": full.block_count,
                "copied_bytes": full.copied_bytes,
                "copy_count": full.copy_count,
                "elapsed_us": full.elapsed_us,
            },
            "block_session_rows": {
                "blocks_adopted": adopted.blocks_adopted,
                "linear_blocks_adopted": adopted.linear_blocks_adopted,
                "full_blocks_adopted": adopted.full_blocks_adopted,
                "elapsed_us": adopted.elapsed_us,
            },
            "copied_bytes": linear.copied_bytes.saturating_add(full.copied_bytes),
            "copy_count": linear.copy_count.saturating_add(full.copy_count),
            "resident_bytes": checkpoint.linear.resident_bytes().saturating_add(checkpoint.full.resident_bytes()),
            "cache_rows_after": self.body.cache_rows(),
            "host_materialization": false,
            "immutable_model_sources_replayed": false,
        }))
    }

    pub fn capture_portable_prefix_state_checkpoint(
        &self,
        cache_rows: u64,
    ) -> Result<(Qwen35Q4PortablePrefixStateCheckpoint, Value), String> {
        self.capture_portable_prefix_state_with_dtype(cache_rows, self.full_kv.dtype(), cache_rows)
    }

    pub fn capture_portable_prefix_state_with_dtype(
        &self,
        cache_rows: u64,
        dtype: KvCacheDtype,
        page_rows: u64,
    ) -> Result<(Qwen35Q4PortablePrefixStateCheckpoint, Value), String> {
        if cache_rows == 0 || self.body.cache_rows() != Some(cache_rows) {
            return Err(format!(
                "qwen35_q4_portable_prefix_capture_contract:rows={cache_rows}:body={:?}",
                self.body.cache_rows()
            ));
        }
        let (linear, linear_receipt) = self.linear_states.capture_portable_prefix(cache_rows)?;
        let (full, full_receipt) = self.full_kv.capture_portable_prefix_with_dtype(
            cache_rows,
            dtype,
            self.backend.architecture(),
            page_rows,
        )?;
        let checkpoint = Qwen35Q4PortablePrefixStateCheckpoint::new(linear, full)?;
        let receipt = json!({
            "schema_version": "lokai.qwen35.q4_portable_prefix_state.v2",
            "operation": "capture_host",
            "cache_rows": cache_rows,
            "checkpoint_identity_sha256": checkpoint.identity_sha256_hex(),
            "role_plan_fingerprint_sha256": checkpoint.role_plan_fingerprint_sha256_hex(),
            "linear_attention": {
                "state_count": linear_receipt.state_count,
                "copied_bytes": linear_receipt.copied_bytes,
                "copy_count": linear_receipt.copy_count,
                "payload_sha256": linear_receipt.payload_sha256,
                "elapsed_us": linear_receipt.elapsed_us,
            },
            "full_attention": {
                "block_count": full_receipt.block_count,
                "storage_dtype": full_receipt.storage_dtype,
                "active_dtype": full_receipt.active_dtype,
                "codec_launch_count": full_receipt.codec_launch_count,
                "device_scratch_bytes": full_receipt.device_scratch_bytes,
                "copied_bytes": full_receipt.copied_bytes,
                "copy_count": full_receipt.copy_count,
                "payload_sha256": full_receipt.payload_sha256,
                "elapsed_us": full_receipt.elapsed_us,
            },
            "payload_bytes": checkpoint.payload_bytes(),
            "copied_bytes": linear_receipt.copied_bytes.saturating_add(full_receipt.copied_bytes),
            "copy_count": linear_receipt.copy_count.saturating_add(full_receipt.copy_count),
            "host_materialization": true,
            "process_local_addresses_serialized": false,
            "immutable_model_sources_included": false,
            "production_admission": false,
            "exact_paged_attention_qualified": false,
        });
        Ok((checkpoint, receipt))
    }

    pub fn restore_portable_prefix_state_checkpoint(
        &mut self,
        checkpoint: &Qwen35Q4PortablePrefixStateCheckpoint,
    ) -> Result<Value, String> {
        self.restore_portable_prefix_state_with_page_rows(checkpoint, 4096)
    }

    pub fn restore_portable_prefix_state_with_page_rows(
        &mut self,
        checkpoint: &Qwen35Q4PortablePrefixStateCheckpoint,
        page_rows: u64,
    ) -> Result<Value, String> {
        checkpoint.validate()?;
        if checkpoint.role_plan_fingerprint_sha256
            != self.linear_states.role_plan_fingerprint_sha256()
            || self.body.cache_rows().unwrap_or(0) != 0
        {
            return Err(format!(
                "qwen35_q4_portable_prefix_restore_contract:checkpoint={}:body={:?}:role_plan_match={}",
                checkpoint.cache_rows,
                self.body.cache_rows(),
                checkpoint.role_plan_fingerprint_sha256
                    == self.linear_states.role_plan_fingerprint_sha256()
            ));
        }
        // Full K/V has no independent logical-row authority. Restore it first
        // so a later recurrent-state failure leaves the body at row zero.
        let full = self.full_kv.restore_portable_prefix_with_codec(
            &checkpoint.full,
            self.backend.architecture(),
            page_rows,
        )?;
        let linear = self
            .linear_states
            .restore_portable_prefix(&checkpoint.linear)?;
        let component = self.components.prompt_body();
        let adopted = self
            .body
            .adopt_forked_cache_rows(checkpoint.cache_rows, |call| unsafe {
                component
                    .adopt_session_rows(call)
                    .map_err(|error| format!("qwen35_q4_portable_prefix_component:{error}"))
            })?;
        Ok(json!({
            "schema_version": "lokai.qwen35.q4_portable_prefix_state.v2",
            "operation": "restore_host",
            "cache_rows": checkpoint.cache_rows,
            "checkpoint_identity_sha256": checkpoint.identity_sha256_hex(),
            "linear_attention": {
                "state_count": linear.state_count,
                "copied_bytes": linear.copied_bytes,
                "copy_count": linear.copy_count,
                "payload_sha256": linear.payload_sha256,
                "elapsed_us": linear.elapsed_us,
            },
            "full_attention": {
                "block_count": full.block_count,
                "storage_dtype": full.storage_dtype,
                "active_dtype": full.active_dtype,
                "codec_launch_count": full.codec_launch_count,
                "device_scratch_bytes": full.device_scratch_bytes,
                "copied_bytes": full.copied_bytes,
                "copy_count": full.copy_count,
                "payload_sha256": full.payload_sha256,
                "elapsed_us": full.elapsed_us,
            },
            "block_session_rows": {
                "blocks_adopted": adopted.blocks_adopted,
                "linear_blocks_adopted": adopted.linear_blocks_adopted,
                "full_blocks_adopted": adopted.full_blocks_adopted,
                "elapsed_us": adopted.elapsed_us,
            },
            "copied_bytes": linear.copied_bytes.saturating_add(full.copied_bytes),
            "copy_count": linear.copy_count.saturating_add(full.copy_count),
            "cache_rows_after": self.body.cache_rows(),
            "host_materialization": true,
            "process_local_addresses_serialized": false,
            "immutable_model_sources_replayed": false,
            "production_admission": false,
            "exact_paged_attention_qualified": false,
        }))
    }

    #[doc(hidden)]
    pub fn mtp_device_ffn_context_for_validation(
        &self,
    ) -> Result<Qwen35MtpDeviceFfnContext, String> {
        self.mtp_device_context_for_validation(None)
    }

    #[doc(hidden)]
    pub fn mtp_device_prompt_context_for_validation(
        &self,
        rows: usize,
        cache_rows: usize,
    ) -> Result<Qwen35MtpDeviceFfnContext, String> {
        self.mtp_device_context_for_validation(Some((rows, cache_rows)))
    }

    fn mtp_device_context_for_validation(
        &self,
        prompt_workspace_shape: Option<(usize, usize)>,
    ) -> Result<Qwen35MtpDeviceFfnContext, String> {
        let handles = self.backend.shared_handles();
        Qwen35MtpDeviceFfnContext::new(
            Arc::clone(&self.stream),
            handles.ffn_silu_multiply_host_parity_bf16,
            handles.mtp_prefc_norm_concat_host_parity_bf16,
            handles.mtp_rmsnorm_host_parity_bf16,
            handles.mtp_residual_rmsnorm_host_parity_bf16,
            handles.mtp_residual_rmsnorm_host_parity_f32,
            handles.mtp_append_kv_rows_host_rotary,
            handles.mtp_attention_rows_host_parity_bf16,
            prompt_workspace_shape,
        )
    }

    pub fn seed_hidden(&mut self, hidden: &[f32]) -> Result<u64, String> {
        self.tail_arena
            .upload_current(hidden, "qwen35_q4_modular_body.seed_hidden")
    }

    pub fn execute_token(
        &mut self,
        cache_rows_before: u64,
        diagnostic_flags: u64,
    ) -> Result<Q4TokenBodyExecutionReceipt, String> {
        let component = self.components.token_body();
        let receipt = self
            .body
            .execute(cache_rows_before, diagnostic_flags, |call| unsafe {
                component
                    .execute(call)
                    .map_err(|error| format!("qwen35_q4_token_body_execute:{error}"))
            })?;
        self.seal_component_row_advance(&receipt)?;
        Ok(receipt)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn execute_multimodal_cached_token(
        &mut self,
        cache_rows_before: u64,
        logical_position: u64,
        rotary_cosine: &[f32],
        rotary_sine: &[f32],
        prompt_plan_fingerprint_sha256: [u8; 32],
        diagnostic_flags: u64,
        exact_f32: bool,
    ) -> Result<Q4TokenBodyExecutionReceipt, String> {
        let component = self.components.token_body();
        if !component.supports_multimodal() {
            return Err("qwen36_q4_multimodal_cached_component_missing".into());
        }
        let receipt = self.body.execute_multimodal_cached(
            cache_rows_before,
            logical_position,
            rotary_cosine,
            rotary_sine,
            prompt_plan_fingerprint_sha256,
            diagnostic_flags,
            exact_f32,
            |call| unsafe {
                component
                    .execute_multimodal(call)
                    .map_err(|error| format!("qwen36_q4_multimodal_cached_execute:{error}"))
            },
        )?;
        self.seal_component_row_advance(&receipt)?;
        Ok(receipt)
    }

    pub fn supports_multimodal_cached_token(&self) -> bool {
        self.components.token_body().supports_multimodal()
    }

    pub(crate) fn prepare_cached_row_set_execution(
        &mut self,
        cache_rows_before: u64,
        exact_f32: bool,
    ) -> Result<Q4TokenBodyPreparedExecution, String> {
        self.body
            .prepare_cached_execution(cache_rows_before, exact_f32)
    }

    pub(crate) fn commit_cached_row_set_execution(
        &mut self,
        prepared: &Q4TokenBodyPreparedExecution,
        result: Q4TokenBodyComponentResultV1,
        shared_physical_launches: bool,
    ) -> Result<Q4TokenBodyExecutionReceipt, String> {
        let receipt = if shared_physical_launches {
            self.body.commit_shared_cached_execution(prepared, result)
        } else {
            self.body.commit_cached_execution(prepared, result)
        }?;
        self.seal_component_row_advance(&receipt)?;
        Ok(receipt)
    }

    pub(crate) fn row_set_component(&self) -> &'static LoadedQ4RowSetBodyComponent {
        self.components.row_set_body()
    }

    pub(crate) fn prepare_prompt_row_set_execution(
        &mut self,
        cache_rows_before: u64,
        prompt_rows: u64,
    ) -> Result<Q4TokenBodyPreparedPromptExecution, String> {
        self.body
            .prepare_exact_prompt_execution(cache_rows_before, prompt_rows)
    }

    pub(crate) fn commit_prompt_row_set_execution(
        &mut self,
        prepared: &Q4TokenBodyPreparedPromptExecution,
        sequence_ordinal: usize,
        sequence: Q4PromptBatchSequenceResultV1,
        aggregate: Q4PromptBatchResultV1,
    ) -> Result<Q4TokenBodyExecutionReceipt, String> {
        let receipt = self.body.commit_shared_prompt_execution(
            prepared,
            sequence_ordinal,
            sequence,
            aggregate,
        )?;
        self.seal_component_row_advance(&receipt)?;
        Ok(receipt)
    }

    pub(crate) fn prompt_body_component(&self) -> &'static LoadedQ4PromptBodyComponent {
        self.components.prompt_body()
    }

    pub fn execute_exact_prefill_token(
        &mut self,
        cache_rows_before: u64,
    ) -> Result<Q4TokenBodyExecutionReceipt, String> {
        let component = self.components.token_body();
        let receipt = self
            .body
            .execute_exact_prefill(cache_rows_before, |call| unsafe {
                component
                    .execute(call)
                    .map_err(|error| format!("qwen35_q4_exact_prefill_execute:{error}"))
            })?;
        self.seal_component_row_advance(&receipt)?;
        Ok(receipt)
    }

    pub fn execute_exact_prefill_prompt(
        &mut self,
        token_ids: &[u32],
        token_io: &mut Q4TokenIoSession,
    ) -> Result<Q4TokenBodyExecutionReceipt, String> {
        self.execute_exact_prefill_prompt_with_output_rows_for_validation(token_ids, token_io)
            .map(|(receipt, _)| receipt)
    }

    /// Execute block-major prompt prefill while retaining the address of every
    /// terminal row until the next body call. This is the target-hidden stream
    /// consumed by the model-owned MTP prompt synchronization rung.
    #[doc(hidden)]
    pub fn execute_exact_prefill_prompt_with_output_rows_for_validation(
        &mut self,
        token_ids: &[u32],
        token_io: &mut Q4TokenIoSession,
    ) -> Result<(Q4TokenBodyExecutionReceipt, Vec<u64>), String> {
        if self.body.cache_rows().is_some_and(|rows| rows != 0) {
            return Err("qwen35_q4_prompt_body_not_fresh".into());
        }
        self.execute_exact_block_major_rows(0, token_ids, token_io)
    }

    /// Execute the complete prompt through the model-neutral prefill engine.
    /// Every block holds one logical source lease while it consumes all prompt
    /// tiles. This is a non-promoting path until cross-tile exactness and
    /// failure cleanup are qualified on physical CUDA hardware.
    #[doc(hidden)]
    pub fn execute_exact_prompt_wide_for_validation(
        &mut self,
        token_ids: &[u32],
        tile_rows: usize,
        token_io: &mut Q4TokenIoSession,
    ) -> Result<Qwen35Q4PromptWideExecution, String> {
        let capacity_rows = self.full_kv.capacity_rows();
        if token_ids.is_empty()
            || token_ids.len() as u64 >= capacity_rows
            || tile_rows == 0
            || tile_rows > QWEN35_Q4_PROMPT_CHUNK_ROWS_MAX
            || self.body.cache_rows().is_some_and(|rows| rows != 0)
        {
            return Err(format!(
                "qwen35_q4_prompt_wide_shape_invalid:tokens={}:tile_rows={tile_rows}:cache={:?}",
                token_ids.len(),
                self.body.cache_rows()
            ));
        }
        self.set_prompt_chunk_capacity_rows(tile_rows)?;
        let plan = PrefillExecutionPlan::new(
            BLOCK_COUNT as u32,
            tile_rows as u32,
            capacity_rows,
            vec![PrefillSequence {
                sequence_id: 0,
                cache_rows_before: 0,
                prompt_rows: token_ids.len() as u64,
            }],
        )
        .map_err(|error| format!("qwen35_q4_prompt_wide_plan:{error}"))?;
        let mut provider = Qwen35Q4PromptWideProvider {
            runtime: self,
            token_ids,
            token_io,
            tile_capacity_rows: tile_rows,
            hidden_even_device_address: 0,
            hidden_odd_device_address: 0,
            component_elapsed_us: 0,
            kernel_launch_count: 0,
            component_entry_count: 0,
            committed_body: None,
            aborted: false,
        };
        let mut events = NoopPrefillEventSink;
        let prefill = PrefillEngine
            .execute(&mut provider, &plan, &mut events)
            .map_err(|error| format!("qwen35_q4_prompt_wide_execute:{error}"))?;
        let body = provider
            .committed_body
            .take()
            .ok_or_else(|| "qwen35_q4_prompt_wide_body_receipt_missing".to_string())?;
        let final_rows_device_address = if BLOCK_COUNT % 2 == 0 {
            provider.hidden_even_device_address
        } else {
            provider.hidden_odd_device_address
        };
        let row_stride = u64::try_from(HIDDEN_SIZE.saturating_mul(size_of::<f32>()))
            .map_err(|_| "qwen35_q4_prompt_wide_row_stride_overflow".to_string())?;
        let output_rows =
            (0..token_ids.len())
                .map(|row| {
                    final_rows_device_address
                        .checked_add((row as u64).checked_mul(row_stride).ok_or_else(|| {
                            "qwen35_q4_prompt_wide_row_offset_overflow".to_string()
                        })?)
                        .ok_or_else(|| "qwen35_q4_prompt_wide_row_address_overflow".to_string())
                })
                .collect::<Result<Vec<_>, _>>()?;
        Ok(Qwen35Q4PromptWideExecution {
            body,
            prefill,
            output_rows,
        })
    }

    /// Diagnostic-only cached append through the same block-major body used
    /// for prompt prefill. The returned addresses name every target output row
    /// until the next body execution reuses the prompt arena.
    #[doc(hidden)]
    pub fn execute_exact_cached_chunk_for_validation(
        &mut self,
        token_ids: &[u32],
        token_io: &mut Q4TokenIoSession,
    ) -> Result<(Q4TokenBodyExecutionReceipt, Vec<u64>), String> {
        let cache_rows_before = self
            .body
            .cache_rows()
            .ok_or_else(|| "qwen35_q4_cached_chunk_prompt_missing".to_string())?;
        self.execute_exact_block_major_rows(cache_rows_before, token_ids, token_io)
    }

    pub fn execute_exact_multimodal_prompt_chunk(
        &mut self,
        cache_rows_before: u64,
        prompt_row_offset: usize,
        token_ids: &[u32],
        plan: &Qwen36MultimodalPromptPlan,
        merger_output_device_address: u64,
        token_io: &mut Q4TokenIoSession,
    ) -> Result<(Q4TokenBodyExecutionReceipt, Vec<u64>), String> {
        let prompt_row_end = prompt_row_offset
            .checked_add(token_ids.len())
            .ok_or_else(|| "qwen36_multimodal_prompt_chunk_end_overflow".to_string())?;
        if merger_output_device_address == 0
            || usize::try_from(cache_rows_before).ok() != Some(prompt_row_offset)
            || prompt_row_end > plan.token_ids.len()
            || plan.token_ids[prompt_row_offset..prompt_row_end] != *token_ids
            || !self.components.prompt_body().supports_multimodal()
        {
            return Err("qwen36_multimodal_prompt_chunk_contract_invalid".into());
        }
        self.execute_exact_block_major_rows_with_multimodal(
            cache_rows_before,
            token_ids,
            token_io,
            Some(Qwen36MultimodalChunk {
                plan,
                prompt_row_offset,
                merger_output_device_address,
            }),
        )
    }

    #[doc(hidden)]
    pub fn begin_cached_transaction_for_validation(
        &mut self,
    ) -> Result<Qwen35Q4BodyTransactionReceipt, String> {
        if self.transaction_start_rows.is_some() {
            return Err("qwen35_q4_transaction_already_active".into());
        }
        let cache_rows = self
            .body
            .cache_rows()
            .ok_or_else(|| "qwen35_q4_transaction_prompt_missing".to_string())?;
        let hidden_device_address = self.body.final_hidden_device_address();
        let mut checkpoint = match self.transaction_checkpoint.take() {
            Some(checkpoint) => checkpoint,
            None => self.linear_states.allocate_checkpoint(
                HIDDEN_SIZE * size_of::<f32>(),
                "qwen35_q4_cached_transaction",
            )?,
        };
        let receipt = self.linear_states.capture_checkpoint(
            &mut checkpoint,
            cache_rows,
            hidden_device_address,
        )?;
        self.transaction_checkpoint = Some(checkpoint);
        self.transaction_start_rows = Some(cache_rows);
        Ok(body_transaction_receipt(receipt, cache_rows, cache_rows, 0))
    }

    #[doc(hidden)]
    pub fn rollback_cached_transaction_for_validation(
        &mut self,
        expected_cache_rows: u64,
    ) -> Result<Qwen35Q4BodyTransactionReceipt, String> {
        let start_rows = self
            .transaction_start_rows
            .ok_or_else(|| "qwen35_q4_transaction_not_active".to_string())?;
        if self.body.cache_rows() != Some(expected_cache_rows) || expected_cache_rows < start_rows {
            return Err(format!(
                "qwen35_q4_transaction_rollback_rows:{:?}:{expected_cache_rows}:{start_rows}",
                self.body.cache_rows()
            ));
        }
        let mut checkpoint = self
            .transaction_checkpoint
            .take()
            .ok_or_else(|| "qwen35_q4_transaction_checkpoint_missing".to_string())?;
        let (state, restored_hidden_device_address) = self
            .linear_states
            .restore_checkpoint(&mut checkpoint, expected_cache_rows)?;
        let component = self.components.prompt_body();
        let rewind = self.body.rewind_cache_rows(
            expected_cache_rows,
            start_rows,
            restored_hidden_device_address,
            |call| unsafe {
                component
                    .rewind_sessions(call)
                    .map_err(|error| format!("qwen35_q4_transaction_component_rewind:{error}"))
            },
        )?;
        self.transaction_checkpoint = Some(checkpoint);
        self.transaction_start_rows = None;
        Ok(body_transaction_receipt(
            state,
            expected_cache_rows,
            start_rows,
            rewind.elapsed_us,
        ))
    }

    #[doc(hidden)]
    pub fn commit_cached_transaction_for_validation(
        &mut self,
        expected_cache_rows: u64,
    ) -> Result<Qwen35Q4BodyTransactionReceipt, String> {
        let start_rows = self
            .transaction_start_rows
            .ok_or_else(|| "qwen35_q4_transaction_not_active".to_string())?;
        if self.body.cache_rows() != Some(expected_cache_rows) || expected_cache_rows < start_rows {
            return Err(format!(
                "qwen35_q4_transaction_commit_rows:{:?}:{expected_cache_rows}:{start_rows}",
                self.body.cache_rows()
            ));
        }
        let mut checkpoint = self
            .transaction_checkpoint
            .take()
            .ok_or_else(|| "qwen35_q4_transaction_checkpoint_missing".to_string())?;
        let state = self
            .linear_states
            .commit_checkpoint(&mut checkpoint, start_rows)?;
        self.transaction_checkpoint = Some(checkpoint);
        self.transaction_start_rows = None;
        Ok(body_transaction_receipt(
            state,
            expected_cache_rows,
            expected_cache_rows,
            0,
        ))
    }

    fn execute_exact_block_major_rows(
        &mut self,
        cache_rows_before: u64,
        token_ids: &[u32],
        token_io: &mut Q4TokenIoSession,
    ) -> Result<(Q4TokenBodyExecutionReceipt, Vec<u64>), String> {
        self.execute_exact_block_major_rows_with_multimodal(
            cache_rows_before,
            token_ids,
            token_io,
            None,
        )
    }

    fn execute_exact_block_major_rows_with_multimodal(
        &mut self,
        cache_rows_before: u64,
        token_ids: &[u32],
        token_io: &mut Q4TokenIoSession,
        multimodal: Option<Qwen36MultimodalChunk<'_>>,
    ) -> Result<(Q4TokenBodyExecutionReceipt, Vec<u64>), String> {
        let rows = token_ids.len();
        if rows == 0 || rows > QWEN35_Q4_PROMPT_CHUNK_ROWS_MAX {
            return Err(format!("qwen35_q4_prompt_rows_invalid:{rows}"));
        }
        if self
            .body
            .cache_rows()
            .is_some_and(|rows| rows != cache_rows_before)
        {
            return Err(format!(
                "qwen35_q4_block_major_cache_rows_changed:{}!={cache_rows_before}",
                self.body.cache_rows().unwrap_or_default()
            ));
        }
        let arena_started = Instant::now();
        self.prefill_arena.ensure_body(
            rows,
            self.prompt_chunk_capacity_rows,
            HIDDEN_SIZE,
            PROMPT_PROJECTION_SIZE,
            MIXER_OUTPUT_SIZE,
            "qwen35_q4_modular_prefill",
        )?;
        self.prefill_arena.ensure_tail(
            rows,
            self.prompt_chunk_capacity_rows,
            HIDDEN_SIZE,
            INTERMEDIATE_SIZE,
            "qwen35_q4_modular_prefill",
        )?;
        self.prompt_arena_ensure_us = self
            .prompt_arena_ensure_us
            .saturating_add(elapsed_us(arena_started));
        let body = self
            .prefill_arena
            .body_pointers("qwen35_q4_modular_prefill")?;
        let embedding_started = Instant::now();
        for (row, &token_id) in token_ids.iter().enumerate() {
            let row_address = (body.current as usize as u64)
                .checked_add(
                    u64::try_from(
                        row.saturating_mul(HIDDEN_SIZE)
                            .saturating_mul(size_of::<f32>()),
                    )
                    .map_err(|_| "qwen35_q4_prompt_embedding_offset_overflow".to_string())?,
                )
                .ok_or_else(|| "qwen35_q4_prompt_embedding_address_overflow".to_string())?;
            token_io.publish_token(token_id, row_address)?;
        }
        if let Some(multimodal) = multimodal {
            let chunk_end = multimodal
                .prompt_row_offset
                .checked_add(rows)
                .ok_or_else(|| "qwen36_multimodal_chunk_end_overflow".to_string())?;
            let image_end = multimodal
                .plan
                .image_start_row
                .checked_add(multimodal.plan.image_rows)
                .ok_or_else(|| "qwen36_multimodal_image_end_overflow".to_string())?;
            let overlap_start = multimodal
                .prompt_row_offset
                .max(multimodal.plan.image_start_row);
            let overlap_end = chunk_end.min(image_end);
            if overlap_start < overlap_end {
                let local_row = overlap_start - multimodal.prompt_row_offset;
                let merger_row = overlap_start - multimodal.plan.image_start_row;
                let row_bytes = HIDDEN_SIZE
                    .checked_mul(size_of::<f32>())
                    .ok_or_else(|| "qwen36_multimodal_row_bytes_overflow".to_string())?;
                let destination = (body.current as usize as u64)
                    .checked_add(
                        u64::try_from(local_row.saturating_mul(row_bytes)).map_err(|_| {
                            "qwen36_multimodal_destination_offset_overflow".to_string()
                        })?,
                    )
                    .ok_or_else(|| "qwen36_multimodal_destination_address_overflow".to_string())?;
                let source = multimodal
                    .merger_output_device_address
                    .checked_add(
                        u64::try_from(merger_row.saturating_mul(row_bytes))
                            .map_err(|_| "qwen36_multimodal_source_offset_overflow".to_string())?,
                    )
                    .ok_or_else(|| "qwen36_multimodal_source_address_overflow".to_string())?;
                let bytes = overlap_end
                    .saturating_sub(overlap_start)
                    .checked_mul(row_bytes)
                    .ok_or_else(|| "qwen36_multimodal_copy_bytes_overflow".to_string())?;
                copy_device_to_device_async(
                    destination,
                    source,
                    bytes,
                    self.stream.address(),
                    "qwen36_multimodal_prompt.image_embedding_injection",
                )?;
            }
        }
        self.prompt_embedding_submission_us = self
            .prompt_embedding_submission_us
            .saturating_add(elapsed_us(embedding_started));
        let buffer_plan_started = Instant::now();
        let hidden_capacity_values = body
            .capacity_rows
            .checked_mul(HIDDEN_SIZE)
            .ok_or_else(|| "qwen35_q4_prompt_hidden_capacity_overflow".to_string())?;
        let mut buffers = Vec::with_capacity(BLOCK_COUNT);
        let mut input_device_address = body.current as usize as u64;
        for block in 0..BLOCK_COUNT {
            let tail = self
                .prefill_arena
                .tail_pointers(block, "qwen35_q4_modular_prefill")?;
            let gate_up_capacity_values = tail
                .capacity_rows
                .checked_mul(2 * INTERMEDIATE_SIZE)
                .ok_or_else(|| "qwen35_q4_prompt_gate_up_capacity_overflow".to_string())?;
            let activated_capacity_values = tail
                .capacity_rows
                .checked_mul(INTERMEDIATE_SIZE)
                .ok_or_else(|| "qwen35_q4_prompt_activated_capacity_overflow".to_string())?;
            let output_device_address = tail.output as usize as u64;
            buffers.push(Q4PromptBlockBuffersV1 {
                input_device_address,
                normalized_device_address: body.attention_norm as usize as u64,
                normalized_capacity_values: hidden_capacity_values as u64,
                projection_device_address: body.attention_input as usize as u64,
                projection_capacity_values: body.attention_input_capacity_values as u64,
                core_device_address: body.attention_core as usize as u64,
                core_capacity_values: body.attention_core_capacity_values as u64,
                mixer_after_device_address: tail.mixer_after as usize as u64,
                mixer_after_capacity_values: hidden_capacity_values as u64,
                ffn_input_device_address: tail.ffn_input as usize as u64,
                ffn_input_capacity_values: hidden_capacity_values as u64,
                gate_up_device_address: tail.gate_up as usize as u64,
                gate_up_capacity_values: gate_up_capacity_values as u64,
                activated_device_address: tail.activated as usize as u64,
                activated_capacity_values: activated_capacity_values as u64,
                output_device_address,
                output_capacity_values: hidden_capacity_values as u64,
                reserved: [0; 4],
            });
            input_device_address = output_device_address;
        }
        let component = self.components.prompt_body();
        let shared = self.backend.shared_handles();
        let projection_functions = self.backend.projection_functions();
        let q8_projection_tile4_function_handle = projection_functions
            .function_handle(CudaQ4Q6ProjectionKernel::Q4DirectQ8BatchWarpTile4)
            .filter(|handle| *handle != 0)
            .ok_or_else(|| "qwen35_q4_prompt_q8_projection_tile4_missing".to_string())?
            as u64;
        let q8_gate_up_tile4_function_handle = projection_functions
            .function_handle(CudaQ4Q6ProjectionKernel::Q4DirectGateUpSiluQ8BatchWarpTile4)
            .filter(|handle| *handle != 0)
            .ok_or_else(|| "qwen35_q4_prompt_q8_gate_up_tile4_missing".to_string())?
            as u64;
        let q8_projection_tile8_function_handle = projection_functions
            .function_handle(CudaQ4Q6ProjectionKernel::Q4DirectQ8BatchWarpTile8)
            .unwrap_or(0) as u64;
        let q8_gate_up_tile8_function_handle = projection_functions
            .function_handle(CudaQ4Q6ProjectionKernel::Q4DirectGateUpSiluQ8BatchWarpTile8)
            .unwrap_or(0) as u64;
        let q8_projection_vector_tile4_function_handle = projection_functions
            .function_handle(CudaQ4Q6ProjectionKernel::Q4DirectQ8VectorHeaderTile4)
            .unwrap_or(0) as u64;
        let q8_gate_up_vector_tile4_function_handle = projection_functions
            .function_handle(CudaQ4Q6ProjectionKernel::Q4DirectGateUpSiluQ8VectorHeaderTile4)
            .unwrap_or(0) as u64;
        let q8_projection_vector_tile4_residual_function_handle = projection_functions
            .function_handle(CudaQ4Q6ProjectionKernel::Q4DirectQ8VectorHeaderTile4Residual)
            .unwrap_or(0) as u64;
        let q8_grouped_projection_function_handle = projection_functions
            .function_handle(CudaQ4Q6ProjectionKernel::Q4DirectQ8GroupedVectorHeaderTile4)
            .unwrap_or(0) as u64;
        let output_rows_device_address = buffers
            .last()
            .map(|buffer| buffer.output_device_address)
            .ok_or_else(|| "qwen35_q4_block_major_output_rows_missing".to_string())?;
        let prompt_attention_group_heads = q4_prompt_tiled_full_attention_group_heads_requested();
        let prompt_attention_query_rows = q4_prompt_tiled_full_attention_query_rows_requested();
        let prompt_segmented_attention_function_handle =
            match (prompt_attention_group_heads, prompt_attention_query_rows) {
                (2, 2) => shared.full_attention_segmented_gqa2_query2,
                (2, _) => shared.full_attention_segmented_gqa2,
                (3, _) => shared.full_attention_segmented_gqa3,
                _ if q4_prompt_tiled_full_attention_warp8_requested() => {
                    shared.full_attention_segmented_warp8
                }
                _ => shared.full_attention_segmented_warp24,
            };
        self.prompt_buffer_plan_us = self
            .prompt_buffer_plan_us
            .saturating_add(elapsed_us(buffer_plan_started));
        let component_dispatch_started = Instant::now();
        let receipt = if let Some(multimodal) = multimodal {
            let rotary_start = multimodal
                .prompt_row_offset
                .checked_mul(32)
                .ok_or_else(|| "qwen36_multimodal_rotary_start_overflow".to_string())?;
            let rotary_end = rotary_start
                .checked_add(rows.saturating_mul(32))
                .ok_or_else(|| "qwen36_multimodal_rotary_end_overflow".to_string())?;
            let rotary_cosine = multimodal
                .plan
                .rotary_cos
                .get(rotary_start..rotary_end)
                .ok_or_else(|| "qwen36_multimodal_rotary_cosine_slice_invalid".to_string())?;
            let rotary_sine = multimodal
                .plan
                .rotary_sin
                .get(rotary_start..rotary_end)
                .ok_or_else(|| "qwen36_multimodal_rotary_sine_slice_invalid".to_string())?;
            self.body.execute_exact_multimodal_prompt(
                cache_rows_before,
                rows as u64,
                &buffers,
                shared.linear_conv_silu_qk_norm_rows,
                shared.linear_recurrent_rows,
                q8_projection_tile4_function_handle,
                q8_gate_up_tile4_function_handle,
                q8_projection_tile8_function_handle,
                q8_gate_up_tile8_function_handle,
                q8_projection_vector_tile4_function_handle,
                q8_gate_up_vector_tile4_function_handle,
                q8_projection_vector_tile4_residual_function_handle,
                q8_grouped_projection_function_handle,
                shared.full_attention_append_kv_rows4_host_parity,
                shared.full_attention_source_order_rows4_host_parity,
                shared.full_attention_append_kv_rows4_device,
                prompt_segmented_attention_function_handle,
                rotary_cosine,
                rotary_sine,
                multimodal.plan.fingerprint_sha256,
                |call| unsafe {
                    component.execute_multimodal(call).map_err(|error| {
                        format!("qwen36_q4_exact_multimodal_prompt_execute:{error}")
                    })
                },
            )?
        } else if q4_prompt_selected_block_validation_requested() {
            if !component.supports_block_prefill() {
                return Err("qwen35_q4_prompt_block_prefill_entrypoint_missing".into());
            }
            self.body.execute_exact_prompt_blocks_for_validation(
                cache_rows_before,
                rows as u64,
                &buffers,
                shared.linear_conv_silu_qk_norm_rows,
                shared.linear_recurrent_rows,
                q8_projection_tile4_function_handle,
                q8_gate_up_tile4_function_handle,
                q8_projection_tile8_function_handle,
                q8_gate_up_tile8_function_handle,
                q8_projection_vector_tile4_function_handle,
                q8_gate_up_vector_tile4_function_handle,
                q8_projection_vector_tile4_residual_function_handle,
                q8_grouped_projection_function_handle,
                shared.full_attention_append_kv_rows4_host_parity,
                shared.full_attention_source_order_rows4_host_parity,
                shared.full_attention_append_kv_rows4_device,
                prompt_segmented_attention_function_handle,
                |call| unsafe {
                    component.execute_block_prefill(call).map_err(|error| {
                        format!("qwen35_q4_exact_prompt_block_prefill_execute:{error}")
                    })
                },
            )?
        } else {
            self.body.execute_exact_prompt(
                cache_rows_before,
                rows as u64,
                &buffers,
                shared.linear_conv_silu_qk_norm_rows,
                shared.linear_recurrent_rows,
                q8_projection_tile4_function_handle,
                q8_gate_up_tile4_function_handle,
                q8_projection_tile8_function_handle,
                q8_gate_up_tile8_function_handle,
                q8_projection_vector_tile4_function_handle,
                q8_gate_up_vector_tile4_function_handle,
                q8_projection_vector_tile4_residual_function_handle,
                q8_grouped_projection_function_handle,
                shared.full_attention_append_kv_rows4_host_parity,
                shared.full_attention_source_order_rows4_host_parity,
                shared.full_attention_append_kv_rows4_device,
                prompt_segmented_attention_function_handle,
                |call| unsafe {
                    component
                        .execute(call)
                        .map_err(|error| format!("qwen35_q4_exact_prompt_execute:{error}"))
                },
            )?
        };
        self.seal_component_row_advance(&receipt)?;
        self.prompt_component_dispatch_us = self
            .prompt_component_dispatch_us
            .saturating_add(elapsed_us(component_dispatch_started));
        let row_stride = u64::try_from(HIDDEN_SIZE.saturating_mul(size_of::<f32>()))
            .map_err(|_| "qwen35_q4_block_major_row_stride_overflow".to_string())?;
        let output_rows = (0..rows)
            .map(|row| {
                output_rows_device_address
                    .checked_add(
                        u64::try_from(row)
                            .map_err(|_| "qwen35_q4_block_major_row_overflow".to_string())?
                            .checked_mul(row_stride)
                            .ok_or_else(|| {
                                "qwen35_q4_block_major_row_offset_overflow".to_string()
                            })?,
                    )
                    .ok_or_else(|| "qwen35_q4_block_major_row_address_overflow".to_string())
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok((receipt, output_rows))
    }

    #[doc(hidden)]
    pub fn execute_exact_cached_token(
        &mut self,
        cache_rows_before: u64,
    ) -> Result<Q4TokenBodyExecutionReceipt, String> {
        let component = self.components.token_body();
        let receipt = self
            .body
            .execute_exact_cached(cache_rows_before, |call| unsafe {
                component
                    .execute(call)
                    .map_err(|error| format!("qwen35_q4_exact_cached_execute:{error}"))
            })?;
        self.seal_component_row_advance(&receipt)?;
        Ok(receipt)
    }

    fn seal_component_row_advance(
        &self,
        receipt: &Q4TokenBodyExecutionReceipt,
    ) -> Result<(), String> {
        self.linear_states
            .seal_external_row_advance(receipt.cache_rows_before, receipt.cache_rows_after)
    }

    #[doc(hidden)]
    pub fn execute_prefix_for_validation(
        &mut self,
        cache_rows_before: u64,
        block_count: u64,
        exact_cached: bool,
    ) -> Result<(u64, u64), String> {
        let component = self.components.token_body();
        let (result, output_device_address) = self.body.execute_prefix_for_validation(
            cache_rows_before,
            block_count,
            exact_cached,
            |call| unsafe {
                component
                    .execute(call)
                    .map_err(|error| format!("qwen35_q4_token_body_prefix_execute:{error}"))
            },
        )?;
        Ok((result.kernel_launch_count, output_device_address))
    }

    #[doc(hidden)]
    pub fn materialize_linear_state_for_validation(
        &self,
        block_ordinal: u32,
    ) -> Result<Qwen35Q4LinearStateSnapshot, String> {
        let state = self
            .linear_states
            .materialize_static_for_validation(block_ordinal)?;
        Ok(Qwen35Q4LinearStateSnapshot {
            conv_tail: state.conv_tail,
            recurrent_state: state.recurrent_state,
            conv: state.conv,
            a_state: state.a_state,
            dt_bias: state.dt_bias,
            linear_norm: state.linear_norm,
        })
    }

    #[doc(hidden)]
    pub fn materialize_prefix_stages_for_validation(
        &self,
        output_device_address: u64,
        terminal_block_ordinal: u32,
        linear_block_ordinal: u32,
    ) -> Result<Qwen35Q4PrefixStages, String> {
        self.stream
            .synchronize("qwen35_q4_prefix_stage_validation")?;
        let scratch = self.projection_scratch.linear()?;
        let pointers = self.tail_arena.pointers(false)?;
        let linear_static = self
            .linear_states
            .materialize_static_for_validation(linear_block_ordinal)?;
        let raw_qkv_start = linear_static.conv_tail.len().saturating_sub(10_240);
        let full_qkv = if terminal_block_ordinal % 4 == 3 {
            let full_scratch = self.projection_scratch.full()?;
            Some(
                self.projection_scratch
                    .materialize_f32_values_for_validation(
                        full_scratch.qkv_device_address,
                        12_288 + 1_024 + 1_024,
                        "qwen35_q4_prefix.full_attention_qkv",
                    )?,
            )
        } else {
            None
        };
        let full_attention_q = full_qkv.as_ref().map(|values| values[..12_288].to_vec());
        let full_attention_k = full_qkv
            .as_ref()
            .map(|values| values[12_288..13_312].to_vec());
        let full_attention_v = full_qkv
            .as_ref()
            .map(|values| values[13_312..14_336].to_vec());
        Ok(Qwen35Q4PrefixStages {
            terminal_block_ordinal,
            current: self.tail_arena.materialize_f32_values_for_validation(
                pointers.current as usize as u64,
                HIDDEN_SIZE,
                "qwen35_q4_prefix.current",
            )?,
            attention_qkv_raw: linear_static.conv_tail[raw_qkv_start..].to_vec(),
            attention_qkv: self
                .projection_scratch
                .materialize_f32_values_for_validation(
                    scratch.qkv_device_address,
                    10_240,
                    "qwen35_q4_prefix.attention_qkv",
                )?,
            attention_z: self
                .projection_scratch
                .materialize_f32_values_for_validation(
                    scratch.z_device_address,
                    MIXER_OUTPUT_SIZE,
                    "qwen35_q4_prefix.attention_z",
                )?,
            attention_alpha: self
                .projection_scratch
                .materialize_f32_values_for_validation(
                    scratch.alpha_device_address,
                    48,
                    "qwen35_q4_prefix.attention_alpha",
                )?,
            attention_beta: self
                .projection_scratch
                .materialize_f32_values_for_validation(
                    scratch.beta_device_address,
                    48,
                    "qwen35_q4_prefix.attention_beta",
                )?,
            linear_a_state: linear_static.a_state,
            linear_conv: linear_static.conv,
            linear_dt_bias: linear_static.dt_bias,
            linear_norm: linear_static.linear_norm,
            full_attention_q,
            full_attention_k,
            full_attention_v,
            attention_core: self.tail_arena.materialize_f32_values_for_validation(
                pointers.mixer_input as usize as u64,
                MIXER_OUTPUT_SIZE,
                "qwen35_q4_prefix.attention_core",
            )?,
            mixer_residual: self.tail_arena.materialize_f32_values_for_validation(
                pointers.mixer_after as usize as u64,
                HIDDEN_SIZE,
                "qwen35_q4_prefix.mixer_residual",
            )?,
            ffn_input: self.tail_arena.materialize_f32_values_for_validation(
                pointers.ffn_input as usize as u64,
                HIDDEN_SIZE,
                "qwen35_q4_prefix.ffn_input",
            )?,
            gate_up: self.tail_arena.materialize_f32_values_for_validation(
                pointers.gate_up as usize as u64,
                INTERMEDIATE_SIZE * 2,
                "qwen35_q4_prefix.gate_up",
            )?,
            activated: self.tail_arena.materialize_f32_values_for_validation(
                pointers.activated as usize as u64,
                INTERMEDIATE_SIZE,
                "qwen35_q4_prefix.activated",
            )?,
            output: self.tail_arena.materialize_f32_values_for_validation(
                output_device_address,
                HIDDEN_SIZE,
                "qwen35_q4_prefix.output",
            )?,
        })
    }

    pub fn final_hidden_device_address(&self) -> u64 {
        self.body.final_hidden_device_address()
    }

    pub fn initial_hidden_device_address(&self) -> u64 {
        self.body.initial_hidden_device_address()
    }

    pub fn cache_rows(&self) -> Option<u64> {
        self.body.cache_rows()
    }

    pub(crate) fn set_prompt_chunk_capacity_rows(
        &mut self,
        capacity_rows: usize,
    ) -> Result<(), String> {
        if !(1..=QWEN35_Q4_PROMPT_CHUNK_ROWS_MAX).contains(&capacity_rows) {
            return Err(format!(
                "qwen35_q4_prompt_chunk_capacity_out_of_range:{capacity_rows}:max={QWEN35_Q4_PROMPT_CHUNK_ROWS_MAX}"
            ));
        }
        if self.prompt_chunk_capacity_rows != capacity_rows
            && self.body.cache_rows().is_some_and(|rows| rows != 0)
        {
            return Err(format!(
                "qwen35_q4_prompt_chunk_capacity_changed:{}!={capacity_rows}",
                self.prompt_chunk_capacity_rows
            ));
        }
        self.prompt_chunk_capacity_rows = capacity_rows;
        Ok(())
    }

    pub fn synchronize(&self, reason: &str) -> Result<(), String> {
        self.stream.synchronize(reason)
    }

    pub fn materialize_final_hidden_for_validation(&self) -> Result<Vec<f32>, String> {
        self.stream
            .synchronize("qwen35_q4_modular_body.materialize_final_hidden")?;
        self.tail_arena.materialize_hidden_for_validation(
            self.body.final_hidden_device_address(),
            "qwen35_q4_modular_body.final_hidden",
        )
    }

    pub fn receipt(&self) -> Value {
        json!({
            "schema_version": "lokai.qwen35.q4_token_body_runtime.v1",
            "owner": "lokai_model_qwen36::q4_body_runtime",
            "blocks": BLOCK_COUNT,
            "linear_blocks": self.linear_sessions.len(),
            "full_blocks": self.full_sessions.len(),
            "logical_projection_sources": self.body.logical_source_count(),
            "token_plan_fingerprint_sha256": self.body.fingerprint_hex(),
            "cache_rows": self.body.cache_rows(),
            "linear_states": self.linear_states.receipt(),
            "full_attention_kv": self.full_kv.receipt(),
            "projection_scratch": self.projection_scratch.receipt(),
            "tail_arena": self.tail_arena.as_json(),
            "prefill_arena": self.prefill_arena.as_json(),
            "prompt_dispatch_attribution": self.prompt_dispatch_attribution(),
            "stream": self.stream.receipt(),
            "components": self.components.receipt(),
            "backend": self.backend.receipt(),
            "component_body_variant": self.backend.variant().name(),
            "component_body_variant_code": self.backend.variant().code(),
            "component_body_variant_authority": "validated_session_create_abi_v1",
            "legacy_process_env_variant_authoritative": false,
            "projection_threads": self.projection_threads,
            "input_rms_norm_mode": self.input_rms_norm_mode,
            "attention_input_mode": self.attention_input_mode,
            "decode_full_attention_group_heads": self.decode_full_attention_group_heads,
            "decode_full_attention_geometry": if self.decode_full_attention_group_heads == 1 {
                "warp24_per_query_head"
            } else {
                "segmented_grouped_query"
            },
            "python_used": false,
            "monolith_callback": false,
        })
    }

    pub fn retained_device_state_receipt(&self) -> Value {
        json!({
            "schema_version": "lokai.qwen35.q4_retained_device_state.v1",
            "linear_states": self.linear_states.receipt(),
            "full_attention_kv": self.full_kv.receipt(),
        })
    }

    pub(crate) fn prompt_dispatch_attribution(&self) -> Value {
        json!({
            "arena_ensure_us": self.prompt_arena_ensure_us,
            "embedding_submission_us": self.prompt_embedding_submission_us,
            "buffer_plan_us": self.prompt_buffer_plan_us,
            "component_dispatch_us": self.prompt_component_dispatch_us,
        })
    }
}

impl PrefillProvider for Qwen35Q4PromptWideProvider<'_> {
    type BlockLease = Qwen35Q4PromptWideBlockLease;

    fn begin_prefill(&mut self, plan: &PrefillExecutionPlan) -> Result<(), String> {
        let sequence = plan
            .sequences
            .first()
            .ok_or_else(|| "qwen35_q4_prompt_wide_sequence_missing".to_string())?;
        if plan.block_count as usize != BLOCK_COUNT
            || plan.sequences.len() != 1
            || sequence.sequence_id != 0
            || sequence.cache_rows_before != 0
            || sequence.prompt_rows as usize != self.token_ids.len()
            || plan.tile_rows as usize != self.tile_capacity_rows
            || self.runtime.body.cache_rows().is_some_and(|rows| rows != 0)
            || !self
                .runtime
                .components
                .prompt_body()
                .supports_block_prefill()
        {
            return Err("qwen35_q4_prompt_wide_begin_contract_invalid".into());
        }
        let rows = self.token_ids.len();
        let scratch_rows = rows.min(self.tile_capacity_rows);
        let arena_started = Instant::now();
        self.runtime.prefill_arena.ensure_body(
            scratch_rows,
            self.tile_capacity_rows,
            HIDDEN_SIZE,
            PROMPT_PROJECTION_SIZE,
            MIXER_OUTPUT_SIZE,
            "qwen35_q4_prompt_wide_prefill",
        )?;
        self.runtime.prefill_arena.ensure_tail(
            scratch_rows,
            self.tile_capacity_rows,
            HIDDEN_SIZE,
            INTERMEDIATE_SIZE,
            "qwen35_q4_prompt_wide_prefill",
        )?;
        self.runtime.prefill_arena.ensure_prompt_context(
            rows,
            rows,
            HIDDEN_SIZE,
            "qwen35_q4_prompt_wide_prefill",
        )?;
        self.runtime.prompt_arena_ensure_us = self
            .runtime
            .prompt_arena_ensure_us
            .saturating_add(elapsed_us(arena_started));
        let context = self
            .runtime
            .prefill_arena
            .prompt_context_pointers("qwen35_q4_prompt_wide_prefill")?;
        self.hidden_even_device_address = context.hidden_even as usize as u64;
        self.hidden_odd_device_address = context.hidden_odd as usize as u64;

        let embedding_started = Instant::now();
        let row_bytes = HIDDEN_SIZE
            .checked_mul(size_of::<f32>())
            .ok_or_else(|| "qwen35_q4_prompt_wide_embedding_row_bytes_overflow".to_string())?;
        for (row, &token_id) in self.token_ids.iter().enumerate() {
            let row_address = self
                .hidden_even_device_address
                .checked_add(
                    u64::try_from(row.saturating_mul(row_bytes)).map_err(|_| {
                        "qwen35_q4_prompt_wide_embedding_offset_overflow".to_string()
                    })?,
                )
                .ok_or_else(|| "qwen35_q4_prompt_wide_embedding_address_overflow".to_string())?;
            self.token_io.publish_token(token_id, row_address)?;
        }
        self.runtime.prompt_embedding_submission_us = self
            .runtime
            .prompt_embedding_submission_us
            .saturating_add(elapsed_us(embedding_started));
        Ok(())
    }

    fn acquire_block(
        &mut self,
        plan: &PrefillExecutionPlan,
        block_ordinal: u32,
    ) -> Result<Self::BlockLease, String> {
        if block_ordinal >= plan.block_count
            || self.hidden_even_device_address == 0
            || self.hidden_odd_device_address == 0
        {
            return Err(format!(
                "qwen35_q4_prompt_wide_acquire_invalid:{block_ordinal}"
            ));
        }
        Ok(Qwen35Q4PromptWideBlockLease {
            block_ordinal,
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
        if lease.block_ordinal != block_ordinal
            || tile.sequence_id != 0
            || tile.sequence_ordinal != 0
            || tile.prompt_rows == 0
            || tile.prompt_rows > plan.tile_rows
        {
            return Err(format!(
                "qwen35_q4_prompt_wide_tile_contract_invalid:block={block_ordinal}:sequence={}:rows={}",
                tile.sequence_id, tile.prompt_rows
            ));
        }
        let rows = tile.prompt_rows as usize;
        let row_offset = tile.prompt_row_offset as usize;
        if row_offset
            .checked_add(rows)
            .is_none_or(|end| end > self.token_ids.len())
        {
            return Err("qwen35_q4_prompt_wide_tile_range_invalid".into());
        }
        let body = self
            .runtime
            .prefill_arena
            .body_pointers("qwen35_q4_prompt_wide_prefill")?;
        let hidden_capacity_values = body
            .capacity_rows
            .checked_mul(HIDDEN_SIZE)
            .ok_or_else(|| "qwen35_q4_prompt_wide_hidden_capacity_overflow".to_string())?;
        let row_offset_bytes = row_offset
            .checked_mul(HIDDEN_SIZE)
            .and_then(|values| values.checked_mul(size_of::<f32>()))
            .ok_or_else(|| "qwen35_q4_prompt_wide_tile_offset_overflow".to_string())?;
        let even = self
            .hidden_even_device_address
            .checked_add(row_offset_bytes as u64)
            .ok_or_else(|| "qwen35_q4_prompt_wide_even_address_overflow".to_string())?;
        let odd = self
            .hidden_odd_device_address
            .checked_add(row_offset_bytes as u64)
            .ok_or_else(|| "qwen35_q4_prompt_wide_odd_address_overflow".to_string())?;
        let mut buffers = Vec::with_capacity(BLOCK_COUNT);
        for block in 0..BLOCK_COUNT {
            let tail = self
                .runtime
                .prefill_arena
                .tail_pointers(block, "qwen35_q4_prompt_wide_prefill")?;
            let gate_up_capacity_values = tail
                .capacity_rows
                .checked_mul(2 * INTERMEDIATE_SIZE)
                .ok_or_else(|| "qwen35_q4_prompt_wide_gate_up_capacity_overflow".to_string())?;
            let activated_capacity_values = tail
                .capacity_rows
                .checked_mul(INTERMEDIATE_SIZE)
                .ok_or_else(|| "qwen35_q4_prompt_wide_activated_capacity_overflow".to_string())?;
            let (input_device_address, output_device_address) = if block % 2 == 0 {
                (even, odd)
            } else {
                (odd, even)
            };
            buffers.push(Q4PromptBlockBuffersV1 {
                input_device_address,
                normalized_device_address: body.attention_norm as usize as u64,
                normalized_capacity_values: hidden_capacity_values as u64,
                projection_device_address: body.attention_input as usize as u64,
                projection_capacity_values: body.attention_input_capacity_values as u64,
                core_device_address: body.attention_core as usize as u64,
                core_capacity_values: body.attention_core_capacity_values as u64,
                mixer_after_device_address: tail.mixer_after as usize as u64,
                mixer_after_capacity_values: hidden_capacity_values as u64,
                ffn_input_device_address: tail.ffn_input as usize as u64,
                ffn_input_capacity_values: hidden_capacity_values as u64,
                gate_up_device_address: tail.gate_up as usize as u64,
                gate_up_capacity_values: gate_up_capacity_values as u64,
                activated_device_address: tail.activated as usize as u64,
                activated_capacity_values: activated_capacity_values as u64,
                output_device_address,
                output_capacity_values: hidden_capacity_values as u64,
                reserved: [0; 4],
            });
        }
        let shared = self.runtime.backend.shared_handles();
        let projection_functions = self.runtime.backend.projection_functions();
        let q8_projection_tile4_function_handle = projection_functions
            .function_handle(CudaQ4Q6ProjectionKernel::Q4DirectQ8BatchWarpTile4)
            .filter(|handle| *handle != 0)
            .ok_or_else(|| "qwen35_q4_prompt_wide_q8_projection_tile4_missing".to_string())?
            as u64;
        let q8_gate_up_tile4_function_handle = projection_functions
            .function_handle(CudaQ4Q6ProjectionKernel::Q4DirectGateUpSiluQ8BatchWarpTile4)
            .filter(|handle| *handle != 0)
            .ok_or_else(|| "qwen35_q4_prompt_wide_q8_gate_up_tile4_missing".to_string())?
            as u64;
        let q8_projection_tile8_function_handle = projection_functions
            .function_handle(CudaQ4Q6ProjectionKernel::Q4DirectQ8BatchWarpTile8)
            .unwrap_or(0) as u64;
        let q8_gate_up_tile8_function_handle = projection_functions
            .function_handle(CudaQ4Q6ProjectionKernel::Q4DirectGateUpSiluQ8BatchWarpTile8)
            .unwrap_or(0) as u64;
        let q8_projection_vector_tile4_function_handle = projection_functions
            .function_handle(CudaQ4Q6ProjectionKernel::Q4DirectQ8VectorHeaderTile4)
            .unwrap_or(0) as u64;
        let q8_gate_up_vector_tile4_function_handle = projection_functions
            .function_handle(CudaQ4Q6ProjectionKernel::Q4DirectGateUpSiluQ8VectorHeaderTile4)
            .unwrap_or(0) as u64;
        let q8_projection_vector_tile4_residual_function_handle = projection_functions
            .function_handle(CudaQ4Q6ProjectionKernel::Q4DirectQ8VectorHeaderTile4Residual)
            .unwrap_or(0) as u64;
        let q8_grouped_projection_function_handle = projection_functions
            .function_handle(CudaQ4Q6ProjectionKernel::Q4DirectQ8GroupedVectorHeaderTile4)
            .unwrap_or(0) as u64;
        let prompt_attention_group_heads = q4_prompt_tiled_full_attention_group_heads_requested();
        let prompt_attention_query_rows = q4_prompt_tiled_full_attention_query_rows_requested();
        let prompt_segmented_attention_function_handle =
            match (prompt_attention_group_heads, prompt_attention_query_rows) {
                (2, 2) => shared.full_attention_segmented_gqa2_query2,
                (2, _) => shared.full_attention_segmented_gqa2,
                (3, _) => shared.full_attention_segmented_gqa3,
                _ if q4_prompt_tiled_full_attention_warp8_requested() => {
                    shared.full_attention_segmented_warp8
                }
                _ => shared.full_attention_segmented_warp24,
            };
        let component = self.runtime.components.prompt_body();
        let dispatch_started = Instant::now();
        let result = self
            .runtime
            .body
            .execute_exact_prompt_block_tile_for_validation(
                block_ordinal as usize,
                tile.cache_rows_before,
                tile.prompt_rows as u64,
                &buffers,
                shared.linear_conv_silu_qk_norm_rows,
                shared.linear_recurrent_rows,
                q8_projection_tile4_function_handle,
                q8_gate_up_tile4_function_handle,
                q8_projection_tile8_function_handle,
                q8_gate_up_tile8_function_handle,
                q8_projection_vector_tile4_function_handle,
                q8_gate_up_vector_tile4_function_handle,
                q8_projection_vector_tile4_residual_function_handle,
                q8_grouped_projection_function_handle,
                shared.full_attention_append_kv_rows4_host_parity,
                shared.full_attention_source_order_rows4_host_parity,
                shared.full_attention_append_kv_rows4_device,
                prompt_segmented_attention_function_handle,
                |call| unsafe {
                    component.execute_block_prefill(call).map_err(|error| {
                        format!("qwen35_q4_prompt_wide_block_prefill_execute:{error}")
                    })
                },
            )?;
        self.runtime.prompt_component_dispatch_us = self
            .runtime
            .prompt_component_dispatch_us
            .saturating_add(elapsed_us(dispatch_started));
        self.component_elapsed_us = self.component_elapsed_us.saturating_add(result.elapsed_us);
        self.kernel_launch_count = self
            .kernel_launch_count
            .saturating_add(result.kernel_launch_count);
        self.component_entry_count = self
            .component_entry_count
            .saturating_add(result.component_entry_count);
        lease.tile_count = lease.tile_count.saturating_add(1);
        Ok(PrefillTileReceipt {
            rows_completed: tile.prompt_rows,
            kernel_launch_count: result.kernel_launch_count,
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
        if !completed || lease.block_ordinal != block_ordinal || block_ordinal >= plan.block_count {
            return Err(format!(
                "qwen35_q4_prompt_wide_release_invalid:{block_ordinal}:completed={completed}"
            ));
        }
        Ok(PrefillBlockReceipt {
            block_ordinal,
            source_stage_count: 0,
            source_cache_hit_count: 1,
            source_reuse_count: lease.tile_count.saturating_sub(1),
            provider_details: json!({
                "source": "resident_model_component",
                "tile_count": lease.tile_count,
            }),
        })
    }

    fn commit_prefill(
        &mut self,
        plan: &PrefillExecutionPlan,
    ) -> Result<PrefillProviderReceipt, String> {
        if self.aborted || self.committed_body.is_some() {
            return Err("qwen35_q4_prompt_wide_commit_state_invalid".into());
        }
        let sequence = plan
            .sequences
            .first()
            .ok_or_else(|| "qwen35_q4_prompt_wide_commit_sequence_missing".to_string())?;
        let final_rows_device_address = if plan.block_count % 2 == 0 {
            self.hidden_even_device_address
        } else {
            self.hidden_odd_device_address
        };
        let terminal_offset = sequence
            .prompt_rows
            .saturating_sub(1)
            .checked_mul(HIDDEN_SIZE as u64)
            .and_then(|values| values.checked_mul(size_of::<f32>() as u64))
            .ok_or_else(|| "qwen35_q4_prompt_wide_terminal_offset_overflow".to_string())?;
        let terminal_hidden_device_address = final_rows_device_address
            .checked_add(terminal_offset)
            .ok_or_else(|| "qwen35_q4_prompt_wide_terminal_address_overflow".to_string())?;
        let receipt = self
            .runtime
            .body
            .commit_exact_prompt_block_major_for_validation(
                sequence.cache_rows_before,
                sequence.prompt_rows,
                terminal_hidden_device_address,
                self.component_elapsed_us,
                self.kernel_launch_count,
                self.component_entry_count,
            )?;
        self.runtime.seal_component_row_advance(&receipt)?;
        self.committed_body = Some(receipt);
        Ok(PrefillProviderReceipt {
            provider_id: "lokai.model.qwen35.q4.prompt_wide_prefill.cuda.v1".into(),
            state_handoff_id: "qwen35_q4_exact_cache_and_terminal_hidden.v1".into(),
            provider_details: json!({
                "component_entrypoint": "lokai_cuda_q4_prompt_block_prefill_v1",
                "hidden_buffer_count": 2,
                "component_elapsed_us": self.component_elapsed_us,
                "kernel_launch_count": self.kernel_launch_count,
                "component_entry_count": self.component_entry_count,
                "failure_cleanup": "discard_session_until_partial_rewind_is_qualified",
                "production_admission": false,
            }),
        })
    }

    fn abort_prefill(&mut self, _plan: &PrefillExecutionPlan, _failure: &PrefillFailure) {
        self.aborted = true;
    }
}

fn elapsed_us(started: Instant) -> u64 {
    started.elapsed().as_micros().try_into().unwrap_or(u64::MAX)
}

fn portable_prefix_identity(
    cache_rows: u64,
    role_plan_fingerprint_sha256: [u8; 32],
    linear_payload_sha256: [u8; 32],
    full_kv_payload_sha256: [u8; 32],
    full_kv_dtype: KvCacheDtype,
) -> [u8; 32] {
    let mut digest = Sha256::new();
    digest.update(b"lokai.qwen35.q4_portable_prefix_state.v2\0");
    digest.update(cache_rows.to_le_bytes());
    digest.update(role_plan_fingerprint_sha256);
    digest.update(linear_payload_sha256);
    digest.update(full_kv_payload_sha256);
    if full_kv_dtype != KvCacheDtype::F32 {
        digest.update(b"full_kv_storage_dtype\0");
        digest.update((full_kv_dtype as u32).to_le_bytes());
    }
    digest.finalize().into()
}

fn file_len(path: &Path, label: &str) -> Result<u64, String> {
    fs::metadata(path)
        .map(|metadata| metadata.len())
        .map_err(|error| {
            format!(
                "qwen35_q4_portable_prefix_{label}_metadata:{}:{error}",
                path.display()
            )
        })
}

fn read_bounded_file(path: &Path, maximum_bytes: u64, label: &str) -> Result<Vec<u8>, String> {
    let bytes = file_len(path, label)?;
    if bytes == 0 || bytes > maximum_bytes {
        return Err(format!(
            "qwen35_q4_portable_prefix_{label}_size:{bytes}>{maximum_bytes}"
        ));
    }
    fs::read(path).map_err(|error| {
        format!(
            "qwen35_q4_portable_prefix_{label}_read:{}:{error}",
            path.display()
        )
    })
}

fn hex_digest(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn body_transaction_receipt(
    state: Q1LinearAttentionCheckpointReceipt,
    cache_rows_before: u64,
    cache_rows_after: u64,
    component_rewind_elapsed_us: u64,
) -> Qwen35Q4BodyTransactionReceipt {
    Qwen35Q4BodyTransactionReceipt {
        operation: state.operation,
        cache_rows_before,
        cache_rows_after,
        state_copy_bytes: state.copied_bytes,
        state_copy_count: state.copy_count,
        state_copy_elapsed_us: state.elapsed_us,
        component_rewind_elapsed_us,
    }
}

fn checkpoint_receipt_json(receipt: &Q1LinearAttentionCheckpointReceipt) -> Value {
    json!({
        "operation": receipt.operation,
        "cache_rows": receipt.cache_rows,
        "state_count": receipt.state_count,
        "copied_bytes": receipt.copied_bytes,
        "copy_count": receipt.copy_count,
        "elapsed_us": receipt.elapsed_us,
    })
}

#[derive(Clone, Copy)]
struct ProjectionComponentHandles {
    module_source: u32,
    module_handle: u64,
    source_bytes: u64,
    source_sha256: [u8; 32],
    base: [u64; 6],
    gate_up_f32: u64,
    gate_up_q8: u64,
    projection_q8: u64,
    projection_q8_residual: u64,
    q8_quantize: u64,
    projection_q4_warp_row: u64,
    grouped_fixed4: u64,
    grouped_q8_fixed4: u64,
    batch_warp_tile4: u64,
    batch_warp_tile8: u64,
}

impl ProjectionComponentHandles {
    fn from_table(functions: CudaQ4Q6ProjectionFunctionTable) -> Result<Self, String> {
        let mut base = [0u64; 6];
        for (slot, kernel) in CudaQ4Q6ProjectionKernel::REQUIRED.into_iter().enumerate() {
            base[slot] = required_handle(functions, kernel)?;
        }
        let module_source = match functions.module_source() {
            CudaQ4Q6ProjectionModuleSource::LegacySharedModule => Q4_FFN_BODY_MODULE_SOURCE_LEGACY,
            CudaQ4Q6ProjectionModuleSource::BackendBundledNvrtc => {
                Q4_FFN_BODY_MODULE_SOURCE_BUNDLED
            }
            CudaQ4Q6ProjectionModuleSource::BackendExternalNvrtc => {
                Q4_FFN_BODY_MODULE_SOURCE_EXTERNAL
            }
            CudaQ4Q6ProjectionModuleSource::BackendSourcePackNvrtc => {
                Q4_FFN_BODY_MODULE_SOURCE_PACK
            }
        };
        Ok(Self {
            module_source,
            module_handle: functions.module_handle() as u64,
            source_bytes: functions.source_bytes(),
            source_sha256: functions.source_sha256(),
            base,
            gate_up_f32: required_handle(
                functions,
                CudaQ4Q6ProjectionKernel::Q4DirectGateUpSiluWarpRow,
            )?,
            gate_up_q8: required_handle(
                functions,
                CudaQ4Q6ProjectionKernel::Q4DirectGateUpSiluQ8WarpRow,
            )?,
            projection_q8: functions
                .function_handle(CudaQ4Q6ProjectionKernel::Q4DirectQ8Mmvq4x128Row)
                .or_else(|| functions.function_handle(CudaQ4Q6ProjectionKernel::Q4DirectQ8WarpRow))
                .filter(|handle| *handle != 0)
                .ok_or_else(|| "qwen35_q4_body_mixer_projection_missing".to_string())?
                as u64,
            projection_q8_residual: required_handle(
                functions,
                CudaQ4Q6ProjectionKernel::Q4DirectQ8WarpRowResidual,
            )?,
            q8_quantize: functions
                .q8_activation_quantize_function_handle()
                .ok_or_else(|| "qwen35_q4_body_quantizer_missing".to_string())?
                as u64,
            projection_q4_warp_row: required_handle(
                functions,
                CudaQ4Q6ProjectionKernel::Q4DirectWarpRow,
            )?,
            grouped_fixed4: required_handle(
                functions,
                CudaQ4Q6ProjectionKernel::Q4DirectGroupedWarpRowFixed4,
            )?,
            grouped_q8_fixed4: functions
                .function_handle(CudaQ4Q6ProjectionKernel::Q4DirectQ8GroupedMmvq4x128)
                .or_else(|| {
                    functions.function_handle(
                        CudaQ4Q6ProjectionKernel::Q4DirectQ8GroupedFlatWarpRowFixed4,
                    )
                })
                .filter(|handle| *handle != 0)
                .ok_or_else(|| "qwen35_q4_body_grouped_q8_projection_missing".to_string())?
                as u64,
            batch_warp_tile4: required_handle(
                functions,
                CudaQ4Q6ProjectionKernel::Q4DirectBatchWarpTile4,
            )?,
            batch_warp_tile8: required_handle(
                functions,
                CudaQ4Q6ProjectionKernel::Q4DirectBatchWarpTile8,
            )?,
        })
    }
}

fn required_handle(
    functions: CudaQ4Q6ProjectionFunctionTable,
    kernel: CudaQ4Q6ProjectionKernel,
) -> Result<u64, String> {
    functions
        .function_handle(kernel)
        .filter(|handle| *handle != 0)
        .map(|handle| handle as u64)
        .ok_or_else(|| format!("qwen35_q4_body_function_missing:{}", kernel.symbol()))
}

fn state_identity(
    block: usize,
    role_plan_fingerprint_sha256: [u8; 32],
    backend_fingerprint_sha256: [u8; 32],
    current_device_address: u64,
    output_device_address: u64,
) -> [u8; 32] {
    let mut digest = Sha256::new();
    digest.update(b"lokai.qwen35.q4_block_state.v1\0");
    digest.update((block as u64).to_le_bytes());
    digest.update(role_plan_fingerprint_sha256);
    digest.update(backend_fingerprint_sha256);
    digest.update(current_device_address.to_le_bytes());
    digest.update(output_device_address.to_le_bytes());
    digest.finalize().into()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn portable_prefix_identity_preserves_f32_and_binds_bf16_storage() {
        let mut legacy = Sha256::new();
        legacy.update(b"lokai.qwen35.q4_portable_prefix_state.v2\0");
        legacy.update(30719u64.to_le_bytes());
        legacy.update([1; 32]);
        legacy.update([2; 32]);
        legacy.update([3; 32]);
        let f32_identity =
            portable_prefix_identity(30719, [1; 32], [2; 32], [3; 32], KvCacheDtype::F32);
        assert_eq!(f32_identity, <[u8; 32]>::from(legacy.finalize()));
        assert_ne!(
            f32_identity,
            portable_prefix_identity(30719, [1; 32], [2; 32], [3; 32], KvCacheDtype::Bf16)
        );
    }

    #[cfg(target_os = "linux")]
    fn f32_validation_stats(values: &[f32]) -> Value {
        let mut fnv = 0xcbf2_9ce4_8422_2325u64;
        let mut maximum_abs = 0.0f32;
        let mut sum = 0.0f64;
        let mut square_sum = 0.0f64;
        let mut nonfinite_count = 0usize;
        for value in values {
            for byte in value.to_le_bytes() {
                fnv ^= u64::from(byte);
                fnv = fnv.wrapping_mul(0x100_0000_01b3);
            }
            if !value.is_finite() {
                nonfinite_count += 1;
                continue;
            }
            maximum_abs = maximum_abs.max(value.abs());
            sum += f64::from(*value);
            square_sum += f64::from(*value) * f64::from(*value);
        }
        serde_json::json!({
            "f32_le_fnv1a64": format!("{fnv:016x}"),
            "max_abs": maximum_abs,
            "mean": sum / values.len() as f64,
            "rms": (square_sum / values.len() as f64).sqrt(),
            "nonfinite_count": nonfinite_count,
        })
    }

    #[cfg(target_os = "linux")]
    fn host_linear_core_from_normalized_qkv(stages: &Qwen35Q4PrefixStages) -> Vec<f32> {
        host_linear_core_from_normalized_qkv_with_state(stages, vec![0.0; 48 * 128 * 128]).0
    }

    #[cfg(target_os = "linux")]
    fn host_linear_core_from_normalized_qkv_with_state(
        stages: &Qwen35Q4PrefixStages,
        mut state: Vec<f32>,
    ) -> (Vec<f32>, Vec<f32>) {
        const NUM_K_HEADS: usize = 16;
        const NUM_V_HEADS: usize = 48;
        const HEAD_K_DIM: usize = 128;
        const HEAD_V_DIM: usize = 128;
        const KEY_DIM: usize = NUM_K_HEADS * HEAD_K_DIM;

        assert_eq!(state.len(), NUM_V_HEADS * HEAD_K_DIM * HEAD_V_DIM);
        let mut recurrent = vec![0.0f32; NUM_V_HEADS * HEAD_V_DIM];
        for vh in 0..NUM_V_HEADS {
            let kh = vh % NUM_K_HEADS;
            let q_base = kh * HEAD_K_DIM;
            let k_base = KEY_DIM + kh * HEAD_K_DIM;
            let v_base = 2 * KEY_DIM + vh * HEAD_V_DIM;
            let state_base = vh * HEAD_K_DIM * HEAD_V_DIM;
            let beta_x = stages.attention_beta[vh].clamp(-60.0, 60.0);
            let beta = 1.0f32 / (1.0f32 + (-beta_x).exp());
            let alpha_x =
                (stages.attention_alpha[vh] + stages.linear_dt_bias[vh]).clamp(-60.0, 60.0);
            let a_signed = -stages.linear_a_state[vh].clamp(-60.0, 60.0).exp();
            let decay = (a_signed * alpha_x.exp().ln_1p()).exp();
            for value in &mut state[state_base..state_base + HEAD_K_DIM * HEAD_V_DIM] {
                *value *= decay;
            }
            let mut kv_mem = vec![0.0f32; HEAD_V_DIM];
            for kd in 0..HEAD_K_DIM {
                let key = stages.attention_qkv[k_base + kd];
                let state_row = state_base + kd * HEAD_V_DIM;
                for hd in 0..HEAD_V_DIM {
                    kv_mem[hd] += state[state_row + hd] * key;
                }
            }
            for kd in 0..HEAD_K_DIM {
                let key = stages.attention_qkv[k_base + kd];
                let state_row = state_base + kd * HEAD_V_DIM;
                for hd in 0..HEAD_V_DIM {
                    let delta = (stages.attention_qkv[v_base + hd] - kv_mem[hd]) * beta;
                    state[state_row + hd] += key * delta;
                }
            }
            let out_base = vh * HEAD_V_DIM;
            for hd in 0..HEAD_V_DIM {
                let mut sum = 0.0f32;
                for kd in 0..HEAD_K_DIM {
                    sum += state[state_base + kd * HEAD_V_DIM + hd]
                        * stages.attention_qkv[q_base + kd];
                }
                recurrent[out_base + hd] = sum;
            }
        }

        let mut core = vec![0.0f32; recurrent.len()];
        for vh in 0..NUM_V_HEADS {
            let base = vh * HEAD_V_DIM;
            let mut square_sum = 0.0f32;
            for hd in 0..HEAD_V_DIM {
                let value = recurrent[base + hd];
                square_sum += value * value;
            }
            let inverse = 1.0f32 / (square_sum / HEAD_V_DIM as f32 + EPSILON).sqrt();
            for hd in 0..HEAD_V_DIM {
                let z = stages.attention_z[base + hd];
                core[base + hd] = recurrent[base + hd]
                    * inverse
                    * stages.linear_norm[hd]
                    * (z / (1.0f32 + (-z).exp()));
            }
        }
        (core, state)
    }

    #[cfg(target_os = "linux")]
    fn q1_linear_host_parity_expf_reference(value: f32) -> f32 {
        const TABLE: [u64; 32] = [
            0x3ff0000000000000,
            0x3fefd9b0d3158574,
            0x3fefb5586cf9890f,
            0x3fef9301d0125b51,
            0x3fef72b83c7d517b,
            0x3fef54873168b9aa,
            0x3fef387a6e756238,
            0x3fef1e9df51fdee1,
            0x3fef06fe0a31b715,
            0x3feef1a7373aa9cb,
            0x3feedea64c123422,
            0x3feece086061892d,
            0x3feebfdad5362a27,
            0x3feeb42b569d4f82,
            0x3feeab07dd485429,
            0x3feea47eb03a5585,
            0x3feea09e667f3bcd,
            0x3fee9f75e8ec5f74,
            0x3feea11473eb0187,
            0x3feea589994cce13,
            0x3feeace5422aa0db,
            0x3feeb737b0cdc5e5,
            0x3feec49182a3f090,
            0x3feed503b23e255d,
            0x3feee89f995ad3ad,
            0x3feeff76f2fb5e47,
            0x3fef199bdd85529c,
            0x3fef3720dcef9069,
            0x3fef5818dcfba487,
            0x3fef7c97337b9b5f,
            0x3fefa4afa2a490da,
            0x3fefd0765b6e4540,
        ];
        if value.is_nan() {
            return value + value;
        }
        if value < -103.972_084 {
            return 0.0;
        }
        if value > 88.722_84 {
            return f32::INFINITY;
        }
        let z = 46.166_241_308_446_83f64 * f64::from(value);
        let k = z.round_ties_even() as i64;
        let r = z - k as f64;
        let key = k as u64;
        let bits = TABLE[(key & 31) as usize].wrapping_add(key << 47);
        let scale = f64::from_bits(bits);
        let polynomial = 1.693_835_925_092_021_2e-6f64.mul_add(r, 0.000_234_598_097_895_090_04);
        let squared = r * r;
        let mut result = 0.021_660_849_396_613_134f64.mul_add(r, 1.0);
        result = polynomial.mul_add(squared, result);
        (result * scale) as f32
    }

    #[cfg(target_os = "linux")]
    fn host_linear_conv_silu_from_raw(
        stages: &Qwen35Q4PrefixStages,
        device_exp_reference: bool,
    ) -> Vec<f32> {
        const NUM_V_HEADS: usize = 48;
        const HEAD_K_DIM: usize = 128;
        const HEAD_V_DIM: usize = 128;
        const NUM_K_HEADS: usize = 16;
        const KEY_DIM: usize = NUM_K_HEADS * HEAD_K_DIM;
        const QKV_DIM: usize = 2 * KEY_DIM + NUM_V_HEADS * HEAD_V_DIM;
        const CONV_KERNEL: usize = 4;

        let mut output = vec![0.0f32; QKV_DIM];
        for channel in 0..QKV_DIM {
            let mut sum = 0.0f32;
            for kernel in 0..CONV_KERNEL {
                let source = if kernel + 1 == CONV_KERNEL {
                    stages.attention_qkv_raw[channel]
                } else {
                    0.0f32
                };
                sum += source * stages.linear_conv[channel * CONV_KERNEL + kernel];
            }
            let exponential = if device_exp_reference {
                q1_linear_host_parity_expf_reference(-sum)
            } else {
                (-sum).exp()
            };
            output[channel] = sum / (1.0f32 + exponential);
        }
        output
    }

    #[cfg(target_os = "linux")]
    fn host_linear_conv_qk_from_raw(
        stages: &Qwen35Q4PrefixStages,
        device_exp_reference: bool,
    ) -> Vec<f32> {
        const NUM_K_HEADS: usize = 16;
        const HEAD_K_DIM: usize = 128;
        const KEY_DIM: usize = NUM_K_HEADS * HEAD_K_DIM;

        let mut output = host_linear_conv_silu_from_raw(stages, device_exp_reference);
        for group in 0..2 * NUM_K_HEADS {
            let base = if group < NUM_K_HEADS {
                group * HEAD_K_DIM
            } else {
                KEY_DIM + (group - NUM_K_HEADS) * HEAD_K_DIM
            };
            let mut square_sum = 0.0f32;
            for value in &output[base..base + HEAD_K_DIM] {
                square_sum += value * value;
            }
            let inverse = 1.0f32 / (square_sum + EPSILON).sqrt();
            for value in &mut output[base..base + HEAD_K_DIM] {
                *value *= inverse;
            }
            if group < NUM_K_HEADS {
                let scale = 1.0f32 / (HEAD_K_DIM as f32).sqrt();
                for value in &mut output[base..base + HEAD_K_DIM] {
                    *value *= scale;
                }
            }
        }
        output
    }

    #[cfg(target_os = "linux")]
    fn host_linear_conv_qk_from_state(
        stages: &Qwen35Q4PrefixStages,
        state: &Qwen35Q4LinearStateSnapshot,
    ) -> (Vec<f32>, Vec<f32>) {
        const NUM_V_HEADS: usize = 48;
        const HEAD_K_DIM: usize = 128;
        const HEAD_V_DIM: usize = 128;
        const NUM_K_HEADS: usize = 16;
        const KEY_DIM: usize = NUM_K_HEADS * HEAD_K_DIM;
        const QKV_DIM: usize = 2 * KEY_DIM + NUM_V_HEADS * HEAD_V_DIM;
        const CONV_KERNEL: usize = 4;
        const TAIL_ROWS: usize = CONV_KERNEL - 1;

        assert_eq!(state.conv_tail.len(), TAIL_ROWS * QKV_DIM);
        assert_eq!(state.conv.len(), CONV_KERNEL * QKV_DIM);
        let mut output = vec![0.0f32; QKV_DIM];
        let mut next_tail = vec![0.0f32; TAIL_ROWS * QKV_DIM];
        for channel in 0..QKV_DIM {
            let mut sum = 0.0f32;
            for kernel in 0..CONV_KERNEL {
                let source = if kernel < TAIL_ROWS {
                    state.conv_tail[kernel * QKV_DIM + channel]
                } else {
                    stages.attention_qkv_raw[channel]
                };
                sum += source * state.conv[channel * CONV_KERNEL + kernel];
            }
            output[channel] = sum / (1.0f32 + q1_linear_host_parity_expf_reference(-sum));
            next_tail[channel] = state.conv_tail[QKV_DIM + channel];
            next_tail[QKV_DIM + channel] = state.conv_tail[2 * QKV_DIM + channel];
            next_tail[2 * QKV_DIM + channel] = stages.attention_qkv_raw[channel];
        }
        for group in 0..2 * NUM_K_HEADS {
            let base = if group < NUM_K_HEADS {
                group * HEAD_K_DIM
            } else {
                KEY_DIM + (group - NUM_K_HEADS) * HEAD_K_DIM
            };
            let mut square_sum = 0.0f32;
            for value in &output[base..base + HEAD_K_DIM] {
                square_sum += value * value;
            }
            let inverse = 1.0f32 / (square_sum + EPSILON).sqrt();
            for value in &mut output[base..base + HEAD_K_DIM] {
                *value *= inverse;
            }
            if group < NUM_K_HEADS {
                let scale = 1.0f32 / (HEAD_K_DIM as f32).sqrt();
                for value in &mut output[base..base + HEAD_K_DIM] {
                    *value *= scale;
                }
            }
        }
        (output, next_tail)
    }

    #[cfg(target_os = "linux")]
    fn nearby_rms_inverse_match(
        input: &[f32],
        target: &[f32],
        center: f32,
        radius: i32,
    ) -> Option<(f32, i32)> {
        let center_bits = center.to_bits() as i64;
        (-radius..=radius).find_map(|delta| {
            let candidate_bits = center_bits + i64::from(delta);
            if !(0..=i64::from(u32::MAX)).contains(&candidate_bits) {
                return None;
            }
            let candidate = f32::from_bits(candidate_bits as u32);
            input
                .iter()
                .zip(target)
                .all(|(source, expected)| (*source * candidate).to_bits() == expected.to_bits())
                .then_some((candidate, delta))
        })
    }

    #[cfg(target_os = "linux")]
    fn cpu_q4_embedding_row(
        catalog: &MlfSourceCatalog,
        plan_slot: u64,
        token_id: usize,
        hidden_size: usize,
    ) -> Vec<f32> {
        use std::io::{Read, Seek, SeekFrom};

        fn f16_to_f32(bits: u16) -> f32 {
            let sign = u32::from(bits & 0x8000) << 16;
            let exponent = u32::from((bits >> 10) & 0x1f);
            let mut mantissa = u32::from(bits & 0x03ff);
            let output = if exponent == 0 {
                if mantissa == 0 {
                    sign
                } else {
                    let mut adjusted = -14i32;
                    while mantissa & 0x0400 == 0 {
                        mantissa <<= 1;
                        adjusted -= 1;
                    }
                    mantissa &= 0x03ff;
                    sign | (((adjusted + 127) as u32) << 23) | (mantissa << 13)
                }
            } else if exponent == 31 {
                sign | 0x7f80_0000 | (mantissa << 13)
            } else {
                sign | (((exponent as i32 - 15 + 127) as u32) << 23) | (mantissa << 13)
            };
            f32::from_bits(output)
        }

        fn value(block: &[u8; 144], inblock: usize) -> f32 {
            let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
            let dmin = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
            let scales = &block[4..16];
            let qs = &block[16..144];
            let group = inblock >> 5;
            let lane = inblock & 31;
            let (scale, minimum) = if group < 4 {
                (scales[group] & 0x3f, scales[4 + group] & 0x3f)
            } else {
                let index = group - 4;
                let mixed = scales[8 + index];
                (
                    (mixed & 0x0f) | ((scales[index] >> 2) & 0x30),
                    (mixed >> 4) | ((scales[4 + index] >> 2) & 0x30),
                )
            };
            let packed = qs[(group >> 1) * 32 + lane];
            let quant = if group & 1 == 0 {
                packed & 0x0f
            } else {
                packed >> 4
            };
            d * f32::from(scale) * f32::from(quant) - dmin * f32::from(minimum)
        }

        assert_eq!(hidden_size % 256, 0);
        let coordinate = catalog.resolve(plan_slot).unwrap();
        let row_offset = (token_id * hidden_size / 256 * 144) as u64;
        let mut file = std::fs::File::open(&coordinate.path).unwrap();
        file.seek(SeekFrom::Start(coordinate.source_offset + row_offset))
            .unwrap();
        let mut row = vec![0.0f32; hidden_size];
        for block_index in 0..hidden_size / 256 {
            let mut block = [0u8; 144];
            file.read_exact(&mut block).unwrap();
            for inblock in 0..256 {
                row[block_index * 256 + inblock] = value(&block, inblock);
            }
        }
        row
    }

    #[cfg(target_os = "linux")]
    fn real_q4_activation(root: &std::path::Path) -> (crate::Qwen35RuntimeActivation, usize) {
        use lokai_runtime_core::MlfSourceSpec;
        use sha2::{Digest, Sha256};

        const MODEL_ID: &str = "qwen3_6_27b_q4_k_pure";
        const BACKEND_ID: &str = "cuda";

        fn hex_digest(value: &[u8; 32]) -> String {
            value.iter().map(|byte| format!("{byte:02x}")).collect()
        }

        let config_raw = std::fs::read(root.join("model_config.json")).unwrap();
        let tensor_map_raw = std::fs::read(root.join("tensor_map.json")).unwrap();
        let tokenizer_raw = std::fs::read(root.join("tokenizer.json")).unwrap();
        let config: serde_json::Value = serde_json::from_slice(&config_raw).unwrap();
        let tensor_map: serde_json::Value = serde_json::from_slice(&tensor_map_raw).unwrap();
        let role_plan = DenseTensorRolePlan::bind_json(&config, &tensor_map, BLOCK_COUNT).unwrap();
        let mut bindings = Vec::with_capacity(role_plan.role_count());
        bindings.push(&role_plan.embedding);
        for block in &role_plan.blocks {
            bindings.extend(block.bindings());
        }
        bindings.push(&role_plan.final_norm);
        bindings.push(&role_plan.output_head);
        let sources = bindings
            .iter()
            .map(|binding| MlfSourceSpec {
                plan_slot: binding.plan_slot,
                relative_path: binding.mlf_relative_path.clone(),
                expected_tensor_name: binding.name.clone(),
                source_artifact_sha256: Sha256::digest(binding.mlf_relative_path.as_bytes()).into(),
                payload_slice: None,
            })
            .collect::<Vec<_>>();
        let manifest: [u8; 32] =
            Sha256::digest([config_raw.as_slice(), tensor_map_raw.as_slice()].concat()).into();
        let catalog = MlfSourceCatalog::open(root, manifest, sources.clone()).unwrap();
        let payload = serde_json::to_vec(&json!({
            "schema_version": crate::QWEN35_RUNTIME_PAYLOAD_SCHEMA_V1,
            "model_id": MODEL_ID,
            "backend_id": BACKEND_ID,
            "qtype": "Q4_K",
            "pack_root": root,
            "admitted_manifest_sha256": hex_digest(&manifest),
            "catalog_sha256": hex_digest(&catalog.catalog_sha256()),
            "model_config_sha256": hex_digest(&Sha256::digest(&config_raw).into()),
            "tensor_map_sha256": hex_digest(&Sha256::digest(&tensor_map_raw).into()),
            "tokenizer_sha256": hex_digest(&Sha256::digest(&tokenizer_raw).into()),
            "role_plan_sha256": hex_digest(&role_plan.fingerprint_sha256),
            "kernel_module_sha256": hex_digest(&[9; 32]),
            "model_config_relative_path": "model_config.json",
            "tensor_map_relative_path": "tensor_map.json",
            "role_plan_block_count": BLOCK_COUNT,
            "source_pipeline": {
                "maximum_islands": BLOCK_COUNT,
                "maximum_demands": 1024,
                "maximum_stage_bytes": 2147483648u64,
                "maximum_live_stages": 2,
                "source_readers": 8,
                "byte_balanced_readers": true,
                "automatic_read_ahead": true,
            },
            "sources": sources,
        }))
        .unwrap();
        let payload_sha256: [u8; 32] = Sha256::digest(&payload).into();
        let phase_a = serde_json::to_vec(&json!({
            "schema_version": crate::QWEN35_PHASE_A_MODULE_BINDING_SCHEMA_V1,
            "model_id": MODEL_ID,
            "backend_id": BACKEND_ID,
            "runtime_payload_sha256": hex_digest(&payload_sha256),
        }))
        .unwrap();
        let phase_hash: [u8; 32] = Sha256::digest(&phase_a).into();
        let activation = crate::Qwen35RuntimeActivation::open(
            MODEL_ID, BACKEND_ID, 1, &phase_a, phase_hash, &payload,
        )
        .unwrap();
        (activation, catalog.len())
    }

    #[cfg(target_os = "linux")]
    fn real_q4_native_session(
        root: &std::path::Path,
        component: &std::path::Path,
        component_sha256: &str,
        architecture: &str,
        completion_contract: crate::Qwen35AdaptiveCompletionContract,
        admitted_decode_steps: usize,
        top_k: u32,
    ) -> crate::Qwen35Q4NativeSession {
        let (activation, _) = real_q4_activation(root);
        let body_variant = std::env::var("LOKAI_Q4_BODY_VARIANT")
            .ok()
            .map(|value| {
                lokai_backend_cuda::q4_q8_body_source::CudaQ4Q8BodyVariant::from_name(&value)
                    .expect("valid LOKAI_Q4_BODY_VARIANT")
            })
            .unwrap_or(
                lokai_backend_cuda::q4_q8_body_source::CudaQ4Q8BodyVariant::Pb1VectorHeaders,
            );
        crate::open_qwen35_q4_native_session(
            activation,
            crate::Qwen35Q4NativeSessionConfig {
                owner: crate::Qwen35Q4NativeOwnerConfig {
                    cuda_architecture: architecture.to_owned(),
                    component_artifact: component.to_path_buf(),
                    component_sha256: component_sha256.to_owned(),
                    body_variant,
                    cache_capacity_rows: 256,
                    primary_kv_dtype: KvCacheDtype::F32,
                    projection_threads: 256,
                    rope_theta: 10_000_000.0,
                    top_k,
                    rms_epsilon: EPSILON,
                    prompt_prefill_mode: crate::Qwen35Q4PromptPrefillMode::SequentialExact,
                    input_rms_norm_mode: crate::Qwen35Q4InputRmsNormMode::HostOrderF64,
                    attention_input_mode: crate::Qwen35Q4AttentionInputMode::ExactF32,
                    output_head_mode: crate::Qwen35Q4OutputHeadMode::ExactF32,
                    stream_label: "qwen35_q4_native_session_gate".into(),
                },
                completion_contract,
                admitted_decode_steps,
            },
        )
        .unwrap()
    }

    #[test]
    fn block_state_identity_binds_plan_backend_and_ping_pong_addresses() {
        let reference = state_identity(3, [1; 32], [2; 32], 11, 12);
        assert_ne!(reference, state_identity(4, [1; 32], [2; 32], 11, 12));
        assert_ne!(reference, state_identity(3, [1; 32], [3; 32], 11, 12));
        assert_ne!(reference, state_identity(3, [1; 32], [2; 32], 12, 11));
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires the admitted Qwen3.6 Q4 pack, component DSO, and CUDA"]
    fn real_q4_pack_builds_complete_native_body_without_monolith() {
        let root = std::path::PathBuf::from(
            std::env::var("LOKAI_QWEN36_Q4_PACK_ROOT").expect("LOKAI_QWEN36_Q4_PACK_ROOT"),
        );
        let component = std::path::PathBuf::from(
            std::env::var("LOKAI_Q4_COMPONENT_ARTIFACT").expect("LOKAI_Q4_COMPONENT_ARTIFACT"),
        );
        let component_sha256 =
            std::env::var("LOKAI_Q4_COMPONENT_SHA256").expect("LOKAI_Q4_COMPONENT_SHA256");
        let architecture =
            std::env::var("LOKAI_TEST_CUDA_ARCH").unwrap_or_else(|_| "compute_86".into());
        let (activation, source_count) = real_q4_activation(&root);
        let role_plan = activation.role_plan().cloned().unwrap();
        let catalog = activation.catalog().clone();
        let mut source_session = crate::Qwen35CudaRuntimeSession::open(activation).unwrap();
        let stream =
            Arc::new(CudaSessionStream::create("qwen35_q4_native_body_qualification").unwrap());
        let backend = Qwen35Q4CudaBackendBinding::bind(
            &architecture,
            lokai_backend_cuda::q4_q8_body_source::CudaQ4Q8BodyVariant::Pb1VectorHeaders,
        )
        .unwrap();
        let projection_functions = backend.projection_functions();
        let token_io_handles = backend.token_io_handles();
        let shared_handles = backend.shared_handles();
        let rms_norm_function_handle = shared_handles.rms_norm_host_parity;
        let rms_norm_q8_function_handle = shared_handles.rms_norm_q8;
        let components = Qwen35Q4ComponentBinding::load(&component, &component_sha256).unwrap();
        let mut builder = Qwen35Q4TokenBodyBuilder::new(
            Arc::clone(&stream),
            role_plan.clone(),
            256,
            256,
            10_000_000.0,
            Qwen35Q4InputRmsNormMode::HostOrderF64,
            Qwen35Q4AttentionInputMode::ExactF32,
            backend,
            components,
        )
        .unwrap();
        let islands = crate::dense_cuda_exact_block_islands(&catalog, &role_plan, 0).unwrap();
        source_session.admit_token_sources(islands).unwrap();
        for block in 0..BLOCK_COUNT {
            let stage = source_session
                .take_next_persistent_source_stage_with_host(
                    stream.pointer(),
                    &format!("qwen35_q4_native_body.b{block}"),
                    |host_stage| builder.prepare_host_state(&catalog, host_stage),
                )
                .unwrap()
                .unwrap()
                .0;
            let packed = Qwen35PackedBlockSources::bind(&catalog, &role_plan, stage).unwrap();
            builder.record_packed_block(packed).unwrap();
        }
        assert!(source_session
            .take_next_persistent_source_stage(
                stream.pointer(),
                "qwen35_q4_native_body.trailing_stage",
            )
            .unwrap()
            .is_none());
        let mut body = builder.finish().unwrap();
        let receipt = body.receipt();
        eprintln!("qwen35_q4_native_body_receipt={receipt}");
        eprintln!(
            "qwen35_q4_native_source_receipt={}",
            source_session.receipt()
        );
        assert_eq!(receipt["blocks"], BLOCK_COUNT);
        assert_eq!(receipt["linear_blocks"], LINEAR_BLOCK_COUNT);
        assert_eq!(receipt["full_blocks"], FULL_BLOCK_COUNT);
        assert_eq!(receipt["logical_projection_sources"], 496);
        assert_eq!(receipt["linear_states"]["state_count"], LINEAR_BLOCK_COUNT);
        assert_eq!(
            receipt["full_attention_kv"]["block_count"],
            FULL_BLOCK_COUNT
        );
        assert_eq!(receipt["python_used"], false);
        assert_eq!(receipt["monolith_callback"], false);
        assert_eq!(
            source_session.persistent_source_count() + 3,
            source_count as u64
        );
        assert_eq!(source_session.persistent_source_count(), 848);
        assert_eq!(source_count, 851);

        let hidden = (0..HIDDEN_SIZE)
            .map(|index| ((index as f32 + 1.0) * 0.000_976_562_5).sin() * 0.125)
            .collect::<Vec<_>>();
        body.seed_hidden(&hidden).unwrap();
        let execution = body.execute_token(0, 0).unwrap();
        body.synchronize("qwen35_q4_native_body_qualification")
            .unwrap();
        eprintln!("qwen35_q4_native_body_execution={execution:?}");
        assert_eq!(execution.cache_rows_before, 0);
        assert_eq!(execution.cache_rows_after, 1);
        assert_eq!(execution.kernel_launch_count, 704);
        assert_eq!(execution.component_entry_count, 1);
        assert_eq!(execution.executions, 1);
        assert_eq!(body.cache_rows(), Some(1));
        let final_hidden = body.materialize_final_hidden_for_validation().unwrap();
        assert_eq!(final_hidden.len(), HIDDEN_SIZE);
        assert!(final_hidden.iter().all(|value| value.is_finite()));
        assert!(final_hidden.iter().any(|value| *value != 0.0));
        let final_hidden_sha256: [u8; 32] = Sha256::digest(
            final_hidden
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .into();
        eprintln!(
            "qwen35_q4_native_final_hidden_sha256={}",
            final_hidden_sha256
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect::<String>()
        );

        let terminal = crate::dense_cuda_exact_terminal_island(&catalog, &role_plan, 1).unwrap();
        source_session.admit_token_sources(vec![terminal]).unwrap();
        let terminal_stage = source_session
            .take_next_persistent_source_stage(
                stream.pointer(),
                "qwen35_q4_native_body.terminal_sources",
            )
            .unwrap()
            .unwrap();
        let slots = role_plan.source_slots();
        let mut token_io = lokai_backend_cuda::q4_token_io_session::Q4TokenIoSession::bind(
            Arc::clone(&stream),
            terminal_stage,
            lokai_backend_cuda::q4_token_io_session::Q4TokenIoSourceSlots {
                embedding: slots.embedding,
                output_norm: slots.final_norm,
                output_head: slots.output_head,
            },
            projection_functions,
            lokai_backend_cuda::q4_token_io_session::Q4TokenIoProjectionPolicy::exact_pb1_warp_row(
            ),
            token_io_handles,
            rms_norm_function_handle,
            rms_norm_q8_function_handle,
            248_320,
            HIDDEN_SIZE as u64,
            8,
            EPSILON,
        )
        .unwrap();
        let embedding_launch = token_io
            .publish_token(1, body.initial_hidden_device_address())
            .unwrap();
        let embedding = token_io
            .materialize_hidden_for_validation(body.initial_hidden_device_address())
            .unwrap();
        let cpu_embedding = cpu_q4_embedding_row(&catalog, slots.embedding, 1, HIDDEN_SIZE);
        assert_eq!(embedding.len(), HIDDEN_SIZE);
        assert!(embedding.iter().all(|value| value.is_finite()));
        assert!(embedding.iter().any(|value| *value != 0.0));
        assert_eq!(embedding, cpu_embedding);
        let embedding_sha256: [u8; 32] = Sha256::digest(
            embedding
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .into();
        let second_body = body.execute_token(1, 0).unwrap();
        let output = token_io
            .execute_output_head(body.final_hidden_device_address())
            .unwrap();
        let selection = token_io.materialize_selection().unwrap();
        eprintln!("qwen35_q4_native_embedding_launch={embedding_launch:?}");
        eprintln!(
            "qwen35_q4_native_embedding_sha256={}",
            embedding_sha256
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect::<String>()
        );
        eprintln!("qwen35_q4_native_second_body={second_body:?}");
        eprintln!("qwen35_q4_native_output={output:?}");
        eprintln!("qwen35_q4_native_selection={selection:?}");
        eprintln!("qwen35_q4_native_token_io_receipt={}", token_io.receipt());
        assert_eq!(second_body.cache_rows_before, 1);
        assert_eq!(second_body.cache_rows_after, 2);
        assert_eq!(output.full_vocab_size, 248_320);
        assert_eq!(selection.values.len(), 8);
        assert_eq!(selection.indices.len(), 8);
        assert!(selection.values.iter().all(|value| value.is_finite()));
        assert_eq!(selection.nonfinite_count, 0);
        assert_eq!(token_io.receipt()["full_vocabulary"], true);
        assert_eq!(token_io.receipt()["monolith_callback"], false);
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires the admitted Qwen3.6 Q4 pack, component DSO, CUDA, and compatibility oracle"]
    fn real_q4_native_session_matches_compatibility_oracle() {
        let root = std::path::PathBuf::from(
            std::env::var("LOKAI_QWEN36_Q4_PACK_ROOT").expect("LOKAI_QWEN36_Q4_PACK_ROOT"),
        );
        let component = std::path::PathBuf::from(
            std::env::var("LOKAI_Q4_COMPONENT_ARTIFACT").expect("LOKAI_Q4_COMPONENT_ARTIFACT"),
        );
        let component_sha256 =
            std::env::var("LOKAI_Q4_COMPONENT_SHA256").expect("LOKAI_Q4_COMPONENT_SHA256");
        let architecture =
            std::env::var("LOKAI_TEST_CUDA_ARCH").unwrap_or_else(|_| "compute_86".into());
        let oracle_path = std::path::PathBuf::from(
            std::env::var("LOKAI_Q4_COMPATIBILITY_ORACLE").expect("LOKAI_Q4_COMPATIBILITY_ORACLE"),
        );
        let oracle: Value = serde_json::from_slice(&std::fs::read(&oracle_path).unwrap()).unwrap();
        let case = oracle
            .get("cases")
            .and_then(Value::as_array)
            .and_then(|cases| cases.first())
            .expect("oracle case");
        let prompt_token_ids = case["prompt_token_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_u64().unwrap() as u32)
            .collect::<Vec<_>>();
        let expected_generated = case["generated_token_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_u64().unwrap() as u32)
            .collect::<Vec<_>>();
        let expected_steps = case["native"]["generation"]["steps"]
            .as_array()
            .expect("oracle steps");
        let admitted_decode_steps = oracle["decode_steps"].as_u64().unwrap() as usize;
        let top_k = oracle["top_k"].as_u64().unwrap() as u32;
        let completion_raw = serde_json::to_string(&case["completion_contract"]).unwrap();
        let completion_contract = crate::Qwen35AdaptiveCompletionContract::from_json(
            &completion_raw,
            admitted_decode_steps,
            248_320,
        )
        .unwrap();
        let mut session = real_q4_native_session(
            &root,
            &component,
            &component_sha256,
            &architecture,
            completion_contract,
            admitted_decode_steps,
            top_k,
        );
        session.execute_prompt(&prompt_token_ids).unwrap();
        if std::env::var("LOKAI_Q4_SESSION_EXACT_CACHED_F32").as_deref() == Ok("1") {
            session
                .execute_exact_cached_decode_for_validation()
                .unwrap();
        } else {
            session.execute_adaptive_decode().unwrap();
        }
        let execution = session.finish();
        eprintln!("qwen35_q4_native_session_receipt={}", execution.receipt);

        assert_eq!(execution.generated_token_ids, expected_generated);
        assert_eq!(execution.token_trace.len(), expected_steps.len());
        for (actual, expected) in execution.token_trace.iter().zip(expected_steps) {
            let expected_topk = expected["topk"]
                .as_array()
                .and_then(|rows| rows.first())
                .expect("oracle topk row");
            let expected_ids = expected_topk["ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|value| value.as_u64().unwrap() as u32)
                .collect::<Vec<_>>();
            let expected_value_bits = expected_topk["values"]
                .as_array()
                .unwrap()
                .iter()
                .map(|value| (value.as_f64().unwrap() as f32).to_bits())
                .collect::<Vec<_>>();
            let actual_value_bits = actual
                .topk_values
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>();
            assert_eq!(
                actual.token_id,
                expected["selected_token_id"].as_u64().unwrap() as u32
            );
            assert_eq!(actual.topk_ids, expected_ids);
            assert_eq!(
                actual_value_bits, expected_value_bits,
                "top-k value bits diverged at token ordinal {}",
                actual.token_ordinal
            );
            assert_eq!(actual.nonfinite_count, 0);
        }
        let oracle_warden = &case["native"]["generation"]["warden"];
        assert_eq!(execution.warden["decision"], oracle_warden["decision"]);
        assert_eq!(
            execution.warden["terminated_by"],
            oracle_warden["terminated_by"]
        );
        assert_eq!(
            execution.warden["completion_accepted"],
            oracle_warden["completion_accepted"]
        );
        assert_eq!(execution.receipt["full_vocabulary"], true);
        assert_eq!(execution.receipt["python_used"], false);
        assert_eq!(execution.receipt["torch_used"], false);
        assert_eq!(execution.receipt["monolith_callback"], false);
        if let Ok(minimum_hits) = std::env::var("LOKAI_Q4_REQUIRE_PTX_CACHE_HITS") {
            let minimum_hits = minimum_hits
                .parse::<u64>()
                .expect("numeric LOKAI_Q4_REQUIRE_PTX_CACHE_HITS");
            let ptx_cache = &execution.receipt["body"]["linear_states"]["ptx_cache"];
            assert_eq!(ptx_cache["requested"], true);
            assert_eq!(ptx_cache["strict"], true);
            assert_eq!(ptx_cache["misses"], 0);
            assert_eq!(ptx_cache["writes"], 0);
            assert_eq!(ptx_cache["invalid_entries"], 0);
            assert_eq!(ptx_cache["io_errors"], 0);
            assert!(
                ptx_cache["hits"].as_u64().unwrap_or_default() >= minimum_hits,
                "validated PTX cache hits below required minimum: {ptx_cache}"
            );
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires the admitted Qwen3.6 Q4 pack, component DSO, CUDA, and a prefix oracle"]
    fn real_q4_native_prefix_matches_compatibility_oracle() {
        let root = std::path::PathBuf::from(
            std::env::var("LOKAI_QWEN36_Q4_PACK_ROOT").expect("LOKAI_QWEN36_Q4_PACK_ROOT"),
        );
        let component = std::path::PathBuf::from(
            std::env::var("LOKAI_Q4_COMPONENT_ARTIFACT").expect("LOKAI_Q4_COMPONENT_ARTIFACT"),
        );
        let component_sha256 =
            std::env::var("LOKAI_Q4_COMPONENT_SHA256").expect("LOKAI_Q4_COMPONENT_SHA256");
        let architecture =
            std::env::var("LOKAI_TEST_CUDA_ARCH").unwrap_or_else(|_| "compute_86".into());
        let block_count = std::env::var("LOKAI_Q4_PREFIX_BLOCKS")
            .expect("LOKAI_Q4_PREFIX_BLOCKS")
            .parse::<u64>()
            .expect("numeric LOKAI_Q4_PREFIX_BLOCKS");
        let oracle_path = std::path::PathBuf::from(
            std::env::var("LOKAI_Q4_COMPATIBILITY_ORACLE").expect("LOKAI_Q4_COMPATIBILITY_ORACLE"),
        );
        let oracle: Value = serde_json::from_slice(&std::fs::read(&oracle_path).unwrap()).unwrap();
        let case = oracle
            .get("cases")
            .and_then(Value::as_array)
            .and_then(|cases| cases.first())
            .expect("oracle case");
        let prompt_token_ids = case["prompt_token_ids"]
            .as_array()
            .expect("prompt token IDs");
        assert_eq!(prompt_token_ids.len(), 1);
        let prompt_token_id = prompt_token_ids[0].as_u64().unwrap() as u32;
        let expected_step = &case["native"]["generation"]["steps"][0];
        let expected_topk = &expected_step["topk"][0];
        let expected_ids = expected_topk["ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_u64().unwrap() as u32)
            .collect::<Vec<_>>();
        let expected_value_bits = expected_topk["values"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| (value.as_f64().unwrap() as f32).to_bits())
            .collect::<Vec<_>>();
        let admitted_decode_steps = oracle["decode_steps"].as_u64().unwrap() as usize;
        let top_k = oracle["top_k"].as_u64().unwrap() as u32;
        let completion_raw = serde_json::to_string(&case["completion_contract"]).unwrap();
        let completion_contract = crate::Qwen35AdaptiveCompletionContract::from_json(
            &completion_raw,
            admitted_decode_steps,
            248_320,
        )
        .unwrap();
        let mut session = real_q4_native_session(
            &root,
            &component,
            &component_sha256,
            &architecture,
            completion_contract,
            admitted_decode_steps,
            top_k,
        );
        let (selection, stages) = session
            .execute_prompt_prefix_for_validation(prompt_token_id, block_count)
            .unwrap();
        let actual_value_bits = selection
            .values
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>();
        eprintln!(
            "qwen35_q4_prefix_validation=blocks={block_count}:selected={}:expected={}",
            selection.indices[0], expected_ids[0]
        );
        eprintln!("qwen35_q4_prefix_stage_stats={}", {
            let down = stages
                .output
                .iter()
                .zip(&stages.mixer_residual)
                .map(|(output, residual)| output - residual)
                .collect::<Vec<_>>();
            let mixer_output = stages
                .mixer_residual
                .iter()
                .zip(&stages.current)
                .map(|(residual, current)| residual - current)
                .collect::<Vec<_>>();
            serde_json::json!({
            "current": f32_validation_stats(&stages.current),
            "attention_qkv_raw": f32_validation_stats(&stages.attention_qkv_raw),
            "attention_qkv": f32_validation_stats(&stages.attention_qkv),
            "attention_z": f32_validation_stats(&stages.attention_z),
            "attention_alpha": f32_validation_stats(&stages.attention_alpha),
            "attention_beta": f32_validation_stats(&stages.attention_beta),
            "linear_a_state": f32_validation_stats(&stages.linear_a_state),
            "linear_conv": f32_validation_stats(&stages.linear_conv),
            "linear_dt_bias": f32_validation_stats(&stages.linear_dt_bias),
            "linear_norm": f32_validation_stats(&stages.linear_norm),
            "attention_core": f32_validation_stats(&stages.attention_core),
            "mixer_output": f32_validation_stats(&mixer_output),
            "mixer_residual": f32_validation_stats(&stages.mixer_residual),
            "ffn_input": f32_validation_stats(&stages.ffn_input),
            "gate_up": f32_validation_stats(&stages.gate_up),
            "activated": f32_validation_stats(&stages.activated),
            "derived_down": f32_validation_stats(&down),
            "output": f32_validation_stats(&stages.output),
            })
        });
        const DIAGNOSTIC_NUM_K_HEADS: usize = 16;
        const DIAGNOSTIC_HEAD_K_DIM: usize = 128;
        const DIAGNOSTIC_KEY_DIM: usize = DIAGNOSTIC_NUM_K_HEADS * DIAGNOSTIC_HEAD_K_DIM;
        let host_pre_norm = host_linear_conv_silu_from_raw(&stages, true);
        let host_qkv = host_linear_conv_qk_from_raw(&stages, false);
        let device_exp_qkv = host_linear_conv_qk_from_raw(&stages, true);
        let value_start = 2 * DIAGNOSTIC_KEY_DIM;
        let value_mismatch_count = host_pre_norm[value_start..]
            .iter()
            .zip(&stages.attention_qkv[value_start..])
            .filter(|(host, device)| host.to_bits() != device.to_bits())
            .count();
        let first_key_start = DIAGNOSTIC_KEY_DIM;
        let first_key_end = first_key_start + DIAGNOSTIC_HEAD_K_DIM;
        let mut first_key_square_sum = 0.0f32;
        for value in &host_pre_norm[first_key_start..first_key_end] {
            first_key_square_sum += value * value;
        }
        let first_key_host_inverse = 1.0f32 / (first_key_square_sum + EPSILON).sqrt();
        let first_key_inverse_match = nearby_rms_inverse_match(
            &host_pre_norm[first_key_start..first_key_end],
            &stages.attention_qkv[first_key_start..first_key_end],
            first_key_host_inverse,
            4_096,
        );
        eprintln!(
            "qwen35_q4_prefix_qk_boundary_diagnostic={}",
            serde_json::json!({
                "value_channels": stages.attention_qkv.len().saturating_sub(value_start),
                "value_mismatch_count": value_mismatch_count,
                "value_channels_exact": value_mismatch_count == 0,
                "first_key_host_square_sum": first_key_square_sum,
                "first_key_host_inverse": first_key_host_inverse,
                "first_key_host_inverse_bits": first_key_host_inverse.to_bits(),
                "first_key_nearby_inverse_match": first_key_inverse_match.map(|(value, delta)| {
                    serde_json::json!({
                        "value": value,
                        "bits": value.to_bits(),
                        "ulp_delta": delta,
                    })
                }),
            })
        );
        let first_qkv_mismatch = host_qkv
            .iter()
            .zip(&stages.attention_qkv)
            .enumerate()
            .find(|(_, (host, device))| host.to_bits() != device.to_bits())
            .map(|(index, (host, device))| {
                serde_json::json!({
                    "index": index,
                    "host": host,
                    "host_bits": host.to_bits(),
                    "device": device,
                    "device_bits": device.to_bits(),
                })
            });
        eprintln!(
            "qwen35_q4_prefix_host_qkv_comparison={}",
            serde_json::json!({
                "exact": host_qkv == stages.attention_qkv,
                "host": f32_validation_stats(&host_qkv),
                "device": f32_validation_stats(&stages.attention_qkv),
                "first_mismatch": first_qkv_mismatch,
                "device_exp_reference_exact": device_exp_qkv == stages.attention_qkv,
                "device_exp_reference": f32_validation_stats(&device_exp_qkv),
            })
        );
        let host_core = host_linear_core_from_normalized_qkv(&stages);
        let first_core_mismatch = host_core
            .iter()
            .zip(&stages.attention_core)
            .enumerate()
            .find(|(_, (host, device))| host.to_bits() != device.to_bits())
            .map(|(index, (host, device))| {
                serde_json::json!({
                    "index": index,
                    "host": host,
                    "host_bits": host.to_bits(),
                    "device": device,
                    "device_bits": device.to_bits(),
                })
            });
        eprintln!(
            "qwen35_q4_prefix_host_core_comparison={}",
            serde_json::json!({
                "exact": host_core == stages.attention_core,
                "host": f32_validation_stats(&host_core),
                "device": f32_validation_stats(&stages.attention_core),
                "first_mismatch": first_core_mismatch,
            })
        );
        assert_eq!(selection.indices, expected_ids);
        assert_eq!(actual_value_bits, expected_value_bits);
        assert_eq!(selection.nonfinite_count, 0);
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires the admitted Qwen3.6 Q4 pack, component DSO, CUDA, and a full cached control"]
    fn real_q4_native_cached_prefix_reports_first_divergent_block() {
        let root = std::path::PathBuf::from(
            std::env::var("LOKAI_QWEN36_Q4_PACK_ROOT").expect("LOKAI_QWEN36_Q4_PACK_ROOT"),
        );
        let component = std::path::PathBuf::from(
            std::env::var("LOKAI_Q4_COMPONENT_ARTIFACT").expect("LOKAI_Q4_COMPONENT_ARTIFACT"),
        );
        let component_sha256 =
            std::env::var("LOKAI_Q4_COMPONENT_SHA256").expect("LOKAI_Q4_COMPONENT_SHA256");
        let architecture =
            std::env::var("LOKAI_TEST_CUDA_ARCH").unwrap_or_else(|_| "compute_86".into());
        let block_count = std::env::var("LOKAI_Q4_PREFIX_BLOCKS")
            .expect("LOKAI_Q4_PREFIX_BLOCKS")
            .parse::<u64>()
            .expect("numeric LOKAI_Q4_PREFIX_BLOCKS");
        assert!((1..=BLOCK_COUNT as u64).contains(&block_count));
        let oracle_path = std::path::PathBuf::from(
            std::env::var("LOKAI_Q4_COMPATIBILITY_ORACLE").expect("LOKAI_Q4_COMPATIBILITY_ORACLE"),
        );
        let oracle: Value = serde_json::from_slice(&std::fs::read(&oracle_path).unwrap()).unwrap();
        let case = oracle
            .get("cases")
            .and_then(Value::as_array)
            .and_then(|cases| cases.first())
            .expect("oracle case");
        let prompt_token_ids = case["prompt_token_ids"]
            .as_array()
            .expect("prompt token IDs");
        assert_eq!(prompt_token_ids.len(), 1);
        let prompt_token_id = prompt_token_ids[0].as_u64().unwrap() as u32;
        let expected_steps = case["native"]["generation"]["steps"]
            .as_array()
            .expect("oracle generation steps");
        assert!(expected_steps.len() >= 2);
        let accepted_token_id = expected_steps[0]["selected_token_id"].as_u64().unwrap() as u32;
        let expected_block = &expected_steps[1]["blocks"][block_count as usize - 1];
        assert_eq!(expected_block["block"].as_u64(), Some(block_count - 1));
        let expected_stats = &expected_block["output_stats"];
        let expected_fingerprint = expected_stats["f32_le_fnv1a64"]
            .as_str()
            .expect("expected block output fingerprint");
        let admitted_decode_steps = oracle["decode_steps"].as_u64().unwrap() as usize;
        let top_k = oracle["top_k"].as_u64().unwrap() as u32;
        let completion_raw = serde_json::to_string(&case["completion_contract"]).unwrap();
        let completion_contract = crate::Qwen35AdaptiveCompletionContract::from_json(
            &completion_raw,
            admitted_decode_steps,
            248_320,
        )
        .unwrap();
        let mut session = real_q4_native_session(
            &root,
            &component,
            &component_sha256,
            &architecture,
            completion_contract,
            admitted_decode_steps,
            top_k,
        );
        let (prompt_selection, linear_state_before, linear_state_after, stages) = session
            .execute_cached_prefix_for_validation(prompt_token_id, accepted_token_id, block_count)
            .unwrap();
        let actual_stats = f32_validation_stats(&stages.output);
        let actual_fingerprint = actual_stats["f32_le_fnv1a64"].as_str().unwrap();
        let exact = actual_fingerprint == expected_fingerprint;
        let down = stages
            .output
            .iter()
            .zip(&stages.mixer_residual)
            .map(|(output, residual)| output - residual)
            .collect::<Vec<_>>();
        let mixer_output = stages
            .mixer_residual
            .iter()
            .zip(&stages.current)
            .map(|(residual, current)| residual - current)
            .collect::<Vec<_>>();
        eprintln!(
            "qwen35_q4_cached_prefix_validation={}",
            serde_json::json!({
                "block_count": block_count,
                "block": block_count - 1,
                "prompt_token_id": prompt_token_id,
                "accepted_token_id": accepted_token_id,
                "prompt_selected_token_id": prompt_selection.indices[0],
                "actual": actual_stats,
                "expected": expected_stats,
                "exact": exact,
            })
        );
        eprintln!(
            "qwen35_q4_cached_prefix_stage_stats={}",
            serde_json::json!({
                "terminal_block_ordinal": stages.terminal_block_ordinal,
                "terminal_mixer": if stages.terminal_block_ordinal % 4 == 3 {
                    "full_attention"
                } else {
                    "linear_attention"
                },
                "current": f32_validation_stats(&stages.current),
                "attention_qkv_raw": f32_validation_stats(&stages.attention_qkv_raw),
                "attention_qkv": f32_validation_stats(&stages.attention_qkv),
                "attention_z": f32_validation_stats(&stages.attention_z),
                "attention_alpha": f32_validation_stats(&stages.attention_alpha),
                "attention_beta": f32_validation_stats(&stages.attention_beta),
                "linear_a_state": f32_validation_stats(&stages.linear_a_state),
                "linear_conv": f32_validation_stats(&stages.linear_conv),
                "linear_dt_bias": f32_validation_stats(&stages.linear_dt_bias),
                "linear_norm": f32_validation_stats(&stages.linear_norm),
                "full_attention_q": stages.full_attention_q.as_deref().map(f32_validation_stats),
                "full_attention_k": stages.full_attention_k.as_deref().map(f32_validation_stats),
                "full_attention_v": stages.full_attention_v.as_deref().map(f32_validation_stats),
                "attention_core": f32_validation_stats(&stages.attention_core),
                "mixer_output": f32_validation_stats(&mixer_output),
                "mixer_residual": f32_validation_stats(&stages.mixer_residual),
                "ffn_input": f32_validation_stats(&stages.ffn_input),
                "gate_up": f32_validation_stats(&stages.gate_up),
                "activated": f32_validation_stats(&stages.activated),
                "derived_down": f32_validation_stats(&down),
                "output": actual_stats,
            })
        );
        if (block_count - 1) % 4 != 3 {
            let (host_qkv, host_conv_tail) =
                host_linear_conv_qk_from_state(&stages, &linear_state_before);
            let (host_core, host_recurrent_state) = host_linear_core_from_normalized_qkv_with_state(
                &stages,
                linear_state_before.recurrent_state.clone(),
            );
            let first_qkv_mismatch = host_qkv
                .iter()
                .zip(&stages.attention_qkv)
                .position(|(host, device)| host.to_bits() != device.to_bits());
            let first_core_mismatch = host_core
                .iter()
                .zip(&stages.attention_core)
                .position(|(host, device)| host.to_bits() != device.to_bits());
            let first_recurrent_state_mismatch = host_recurrent_state
                .iter()
                .zip(&linear_state_after.recurrent_state)
                .position(|(host, device)| host.to_bits() != device.to_bits());
            let core_mismatch_count = host_core
                .iter()
                .zip(&stages.attention_core)
                .filter(|(host, device)| host.to_bits() != device.to_bits())
                .count();
            let recurrent_state_mismatch_count = host_recurrent_state
                .iter()
                .zip(&linear_state_after.recurrent_state)
                .filter(|(host, device)| host.to_bits() != device.to_bits())
                .count();
            let core_first_difference = first_core_mismatch.map(|index| {
                serde_json::json!({
                    "index": index,
                    "value_head": index / 128,
                    "head_dim": index % 128,
                    "host": host_core[index],
                    "host_bits": format!("{:08x}", host_core[index].to_bits()),
                    "device": stages.attention_core[index],
                    "device_bits": format!("{:08x}", stages.attention_core[index].to_bits()),
                })
            });
            let recurrent_state_first_difference = first_recurrent_state_mismatch.map(|index| {
                let head_values = 128 * 128;
                let head_offset = index % head_values;
                serde_json::json!({
                    "index": index,
                    "value_head": index / head_values,
                    "key_dim": head_offset / 128,
                    "head_dim": head_offset % 128,
                    "host": host_recurrent_state[index],
                    "host_bits": format!("{:08x}", host_recurrent_state[index].to_bits()),
                    "device": linear_state_after.recurrent_state[index],
                    "device_bits": format!("{:08x}", linear_state_after.recurrent_state[index].to_bits()),
                })
            });
            eprintln!(
                "qwen35_q4_cached_prefix_host_state_comparison={}",
                serde_json::json!({
                    "state_before": {
                        "conv_tail": f32_validation_stats(&linear_state_before.conv_tail),
                        "recurrent": f32_validation_stats(&linear_state_before.recurrent_state),
                        "a_state": f32_validation_stats(&linear_state_before.a_state),
                        "dt_bias": f32_validation_stats(&linear_state_before.dt_bias),
                        "linear_norm": f32_validation_stats(&linear_state_before.linear_norm),
                    },
                    "qkv": {
                        "exact": host_qkv == stages.attention_qkv,
                        "first_mismatch": first_qkv_mismatch,
                        "host": f32_validation_stats(&host_qkv),
                        "device": f32_validation_stats(&stages.attention_qkv),
                    },
                    "conv_tail_after": {
                        "host": f32_validation_stats(&host_conv_tail),
                        "device": f32_validation_stats(&linear_state_after.conv_tail),
                        "exact": host_conv_tail == linear_state_after.conv_tail,
                    },
                    "core": {
                        "exact": host_core == stages.attention_core,
                        "first_mismatch": first_core_mismatch,
                        "mismatch_count": core_mismatch_count,
                        "first_difference": core_first_difference,
                        "host": f32_validation_stats(&host_core),
                        "device": f32_validation_stats(&stages.attention_core),
                    },
                    "recurrent_after": {
                        "host": f32_validation_stats(&host_recurrent_state),
                        "device": f32_validation_stats(&linear_state_after.recurrent_state),
                        "exact": host_recurrent_state == linear_state_after.recurrent_state,
                        "first_mismatch": first_recurrent_state_mismatch,
                        "mismatch_count": recurrent_state_mismatch_count,
                        "first_difference": recurrent_state_first_difference,
                    },
                })
            );
        }
        assert_eq!(prompt_selection.indices[0], accepted_token_id);
        if std::env::var("LOKAI_Q4_PREFIX_REQUIRE_EXACT").as_deref() == Ok("1") {
            assert_eq!(actual_fingerprint, expected_fingerprint);
        }
    }
}
