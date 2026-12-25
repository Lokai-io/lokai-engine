//! Production assembly for one persistent Qwen3.6 Q4 CUDA session.

use crate::q4_body_runtime::{
    QWEN35_Q4_CANDIDATE_MAX_CONTEXT_ROWS, QWEN35_Q4_PB1_MAX_CONTEXT_ROWS,
    QWEN35_Q4_RESIDENT_MAX_CONTEXT_ROWS,
};
use crate::{
    dense_cuda_exact_block_islands, dense_cuda_exact_terminal_island,
    Qwen35AdaptiveCompletionContract, Qwen35CudaRuntimeSession, Qwen35PackedBlockSources,
    Qwen35Q4AttentionInputMode, Qwen35Q4ComponentBinding, Qwen35Q4CudaBackendBinding,
    Qwen35Q4InputRmsNormMode, Qwen35Q4NativeRowSetOwner, Qwen35Q4NativeSession,
    Qwen35Q4OutputHeadMode, Qwen35Q4PromptPrefillMode, Qwen35Q4RowSetBodyBuilder,
    Qwen35Q4RowSetBodyRuntime, Qwen35Q4TokenBodyBuilder, Qwen35Q4TokenBodyRuntime,
    Qwen35RuntimeActivation,
};
use lokai_backend_cuda::cuda_session_stream::CudaSessionStream;
use lokai_backend_cuda::q4_q8_body_source::CudaQ4Q8BodyVariant;
use lokai_backend_cuda::q4_token_io_session::{
    Q4TokenIoProjectionPolicy, Q4TokenIoSession, Q4TokenIoSourceSlots,
};
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::Arc;

const QWEN35_Q4_BLOCK_COUNT: usize = 64;
const QWEN35_Q4_HIDDEN_SIZE: usize = 5_120;
const QWEN35_Q4_VOCAB_SIZE: usize = 248_320;

#[derive(Clone, Debug)]
pub struct Qwen35Q4NativeOwnerConfig {
    pub cuda_architecture: String,
    pub component_artifact: PathBuf,
    pub component_sha256: String,
    pub body_variant: CudaQ4Q8BodyVariant,
    pub cache_capacity_rows: u64,
    pub primary_kv_dtype: lokai_backend_cuda::kv_cache_dtype::KvCacheDtype,
    pub projection_threads: u32,
    pub rope_theta: f32,
    pub top_k: u32,
    pub rms_epsilon: f32,
    pub prompt_prefill_mode: Qwen35Q4PromptPrefillMode,
    pub input_rms_norm_mode: Qwen35Q4InputRmsNormMode,
    pub attention_input_mode: Qwen35Q4AttentionInputMode,
    pub output_head_mode: Qwen35Q4OutputHeadMode,
    pub stream_label: String,
}

impl Qwen35Q4NativeOwnerConfig {
    pub fn validate(&self) -> Result<(), String> {
        self.validate_with_maximum(QWEN35_Q4_PB1_MAX_CONTEXT_ROWS)
    }

    fn validate_with_maximum(&self, maximum_context_rows: u64) -> Result<(), String> {
        if !matches!(
            maximum_context_rows,
            QWEN35_Q4_PB1_MAX_CONTEXT_ROWS
                | QWEN35_Q4_CANDIDATE_MAX_CONTEXT_ROWS
                | QWEN35_Q4_RESIDENT_MAX_CONTEXT_ROWS
        ) {
            return Err(format!(
                "qwen35_q4_native_context_maximum_invalid:{maximum_context_rows}"
            ));
        }
        if maximum_context_rows == QWEN35_Q4_RESIDENT_MAX_CONTEXT_ROWS
            && self.primary_kv_dtype != lokai_backend_cuda::kv_cache_dtype::KvCacheDtype::Bf16
        {
            return Err("qwen35_q4_native_64k_candidate_requires_bf16_primary".into());
        }
        if self.cuda_architecture.trim().is_empty() {
            return Err("qwen35_q4_native_cuda_architecture_empty".into());
        }
        if !self.component_artifact.is_absolute() {
            return Err("qwen35_q4_native_component_path_not_absolute".into());
        }
        if self.component_sha256.len() != 64
            || !self
                .component_sha256
                .bytes()
                .all(|byte| byte.is_ascii_hexdigit())
        {
            return Err("qwen35_q4_native_component_sha256_invalid".into());
        }
        if self.cache_capacity_rows == 0 || self.cache_capacity_rows > maximum_context_rows {
            return Err(format!(
                "qwen35_q4_native_cache_rows_unqualified:{}:max={maximum_context_rows}",
                self.cache_capacity_rows
            ));
        }
        if !(32..=1024).contains(&self.projection_threads) || self.projection_threads % 32 != 0 {
            return Err(format!(
                "qwen35_q4_native_projection_threads_invalid:{}",
                self.projection_threads
            ));
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(format!(
                "qwen35_q4_native_rope_theta_invalid:{}",
                self.rope_theta
            ));
        }
        if self.top_k == 0 || self.top_k > 256 {
            return Err(format!("qwen35_q4_native_top_k_invalid:{}", self.top_k));
        }
        if !self.rms_epsilon.is_finite() || self.rms_epsilon <= 0.0 {
            return Err(format!(
                "qwen35_q4_native_rms_epsilon_invalid:{}",
                self.rms_epsilon
            ));
        }
        if self.stream_label.trim().is_empty() || self.stream_label.len() > 256 {
            return Err("qwen35_q4_native_stream_label_invalid".into());
        }
        Ok(())
    }
}

pub fn qwen35_q4_native_owner_config_from_activation(
    activation: &Qwen35RuntimeActivation,
    stream_label: impl Into<String>,
) -> Result<Qwen35Q4NativeOwnerConfig, String> {
    let binding = activation
        .q4_runtime()
        .cloned()
        .ok_or_else(|| "qwen35_q4_native_binding_missing".to_string())?;
    Ok(Qwen35Q4NativeOwnerConfig {
        cuda_architecture: binding.cuda_architecture,
        component_artifact: binding.component_artifact,
        component_sha256: binding
            .component_sha256
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect(),
        body_variant: CudaQ4Q8BodyVariant::from_name(&binding.body_variant)?,
        cache_capacity_rows: binding.cache_capacity_rows,
        primary_kv_dtype: lokai_backend_cuda::kv_cache_dtype::KvCacheDtype::from_code(
            binding.primary_kv_dtype_code,
        )?,
        projection_threads: binding.projection_threads,
        rope_theta: binding.rope_theta,
        top_k: binding.top_k,
        rms_epsilon: binding.rms_epsilon,
        prompt_prefill_mode: binding.prompt_prefill_mode,
        input_rms_norm_mode: binding.input_rms_norm_mode,
        attention_input_mode: binding.attention_input_mode,
        output_head_mode: binding.output_head_mode,
        stream_label: stream_label.into(),
    })
}

#[derive(Clone, Debug)]
pub struct Qwen35Q4NativeSessionConfig {
    pub owner: Qwen35Q4NativeOwnerConfig,
    pub completion_contract: Qwen35AdaptiveCompletionContract,
    pub admitted_decode_steps: usize,
}

impl Qwen35Q4NativeSessionConfig {
    pub fn validate(&self) -> Result<(), String> {
        self.owner.validate()?;
        if self.admitted_decode_steps == 0 {
            return Err("qwen35_q4_native_decode_steps_zero".into());
        }
        Ok(())
    }
}

/// Activation-time owner for persistent model sources, CUDA state, and token
/// I/O. Request-specific Warden authority is deliberately absent until
/// `into_session`, allowing Phase A to prewarm the model lane safely.
pub struct Qwen35Q4NativeOwner {
    body: Qwen35Q4TokenBodyRuntime,
    token_io: Q4TokenIoSession,
    activation_receipt: Value,
    source_receipt: Value,
    prompt_prefill_mode: Qwen35Q4PromptPrefillMode,
}

unsafe impl Send for Qwen35Q4NativeOwner {}

impl Qwen35Q4NativeOwner {
    pub fn receipt(&self) -> Value {
        json!({
            "schema_version": "lokai.qwen35.q4_native_owner.v1",
            "owner": "lokai_model_qwen36::q4_native_runtime",
            "activation": self.activation_receipt,
            "source_lifecycle": self.source_receipt,
            "body": self.body.receipt(),
            "token_io": self.token_io.receipt(),
            "prompt_prefill_mode": self.prompt_prefill_mode.as_str(),
            "python_used": false,
            "torch_used": false,
            "monolith_callback": false,
        })
    }

    pub fn into_session(
        self,
        completion_contract: Qwen35AdaptiveCompletionContract,
        admitted_decode_steps: usize,
    ) -> Result<Qwen35Q4NativeSession, String> {
        Qwen35Q4NativeSession::new_with_owner_receipts(
            self.body,
            self.token_io,
            completion_contract,
            admitted_decode_steps,
            self.prompt_prefill_mode,
            self.activation_receipt,
            self.source_receipt,
        )
    }

    pub(crate) fn from_rearmed_parts(
        body: Qwen35Q4TokenBodyRuntime,
        token_io: Q4TokenIoSession,
        activation_receipt: Value,
        source_receipt: Value,
        prompt_prefill_mode: Qwen35Q4PromptPrefillMode,
    ) -> Self {
        Self {
            body,
            token_io,
            activation_receipt,
            source_receipt,
            prompt_prefill_mode,
        }
    }
}

/// Assemble the exact Q4 model body, terminal token I/O, and adaptive decode
/// under one persistent native owner. Artifact identity and Phase A authority
/// remain fail-closed before any model source is admitted to CUDA.
pub fn open_qwen35_q4_native_session(
    activation: Qwen35RuntimeActivation,
    config: Qwen35Q4NativeSessionConfig,
) -> Result<Qwen35Q4NativeSession, String> {
    config.validate()?;
    let owner = open_qwen35_q4_native_owner(activation, config.owner)?;
    owner.into_session(config.completion_contract, config.admitted_decode_steps)
}

pub fn open_qwen35_q4_native_owner(
    activation: Qwen35RuntimeActivation,
    config: Qwen35Q4NativeOwnerConfig,
) -> Result<Qwen35Q4NativeOwner, String> {
    config.validate()?;
    open_qwen35_q4_native_owner_with_context_maximum(
        activation,
        config,
        QWEN35_Q4_PB1_MAX_CONTEXT_ROWS,
    )
}

#[doc(hidden)]
pub fn open_qwen35_q4_native_owner_32k_candidate(
    activation: Qwen35RuntimeActivation,
    config: Qwen35Q4NativeOwnerConfig,
) -> Result<Qwen35Q4NativeOwner, String> {
    config.validate_with_maximum(QWEN35_Q4_CANDIDATE_MAX_CONTEXT_ROWS)?;
    if config.cache_capacity_rows != QWEN35_Q4_CANDIDATE_MAX_CONTEXT_ROWS {
        return Err(format!(
            "qwen35_q4_native_32k_candidate_rows:{}!={QWEN35_Q4_CANDIDATE_MAX_CONTEXT_ROWS}",
            config.cache_capacity_rows
        ));
    }
    open_qwen35_q4_native_owner_with_context_maximum(
        activation,
        config,
        QWEN35_Q4_CANDIDATE_MAX_CONTEXT_ROWS,
    )
}

#[doc(hidden)]
pub fn open_qwen35_q4_native_owner_64k_candidate(
    activation: Qwen35RuntimeActivation,
    config: Qwen35Q4NativeOwnerConfig,
) -> Result<Qwen35Q4NativeOwner, String> {
    config.validate_with_maximum(QWEN35_Q4_RESIDENT_MAX_CONTEXT_ROWS)?;
    open_qwen35_q4_native_owner_with_context_maximum(
        activation, config, QWEN35_Q4_RESIDENT_MAX_CONTEXT_ROWS,
    )
}

fn open_qwen35_q4_native_owner_with_context_maximum(
    activation: Qwen35RuntimeActivation,
    config: Qwen35Q4NativeOwnerConfig,
    maximum_context_rows: u64,
) -> Result<Qwen35Q4NativeOwner, String> {
    if activation.backend_id() != "cuda" || activation.qtype() != "Q4_K" {
        return Err(format!(
            "qwen35_q4_native_activation_mismatch:backend={}:qtype={}",
            activation.backend_id(),
            activation.qtype()
        ));
    }

    let role_plan = activation
        .role_plan()
        .cloned()
        .ok_or_else(|| "qwen35_q4_native_role_plan_missing".to_string())?;
    if role_plan.blocks.len() != QWEN35_Q4_BLOCK_COUNT {
        return Err(format!(
            "qwen35_q4_native_block_count:{}!={QWEN35_Q4_BLOCK_COUNT}",
            role_plan.blocks.len()
        ));
    }
    let hidden_size = role_plan
        .embedding
        .shape
        .first()
        .copied()
        .ok_or_else(|| "qwen35_q4_native_embedding_hidden_missing".to_string())?;
    let vocab_size = role_plan
        .embedding
        .shape
        .get(1)
        .copied()
        .ok_or_else(|| "qwen35_q4_native_embedding_vocab_missing".to_string())?;
    if hidden_size != QWEN35_Q4_HIDDEN_SIZE || vocab_size != QWEN35_Q4_VOCAB_SIZE {
        return Err(format!(
            "qwen35_q4_native_architecture_shape:hidden={hidden_size}:vocab={vocab_size}"
        ));
    }
    let hidden_size_u64 = u64::try_from(hidden_size)
        .map_err(|_| "qwen35_q4_native_hidden_size_overflow".to_string())?;
    let vocab_size_u64 = u64::try_from(vocab_size)
        .map_err(|_| "qwen35_q4_native_vocab_size_overflow".to_string())?;

    let activation_receipt = activation.activation_receipt();
    let catalog = activation.catalog().clone();
    let mut source_session = Qwen35CudaRuntimeSession::open(activation)?;
    let stream = Arc::new(CudaSessionStream::create(&config.stream_label)?);
    let backend = Qwen35Q4CudaBackendBinding::bind_with_kv_dtype(
        &config.cuda_architecture,
        config.body_variant,
        config.primary_kv_dtype,
    )?;
    let projection_functions = backend.projection_functions();
    let token_io_handles = backend.token_io_handles();
    let shared_handles = backend.shared_handles();
    let rms_norm_function_handle = shared_handles.rms_norm_host_parity;
    let rms_norm_q8_function_handle = shared_handles.rms_norm_q8;
    let components =
        Qwen35Q4ComponentBinding::load(&config.component_artifact, &config.component_sha256)?;
    let mut builder = Qwen35Q4TokenBodyBuilder::new_with_context_maximum(
        Arc::clone(&stream),
        role_plan.clone(),
        config.cache_capacity_rows,
        config.projection_threads,
        config.rope_theta,
        config.input_rms_norm_mode,
        config.attention_input_mode,
        backend,
        components,
        maximum_context_rows,
    )?;

    let islands = dense_cuda_exact_block_islands(&catalog, &role_plan, 0)
        .map_err(|error| format!("qwen35_q4_native_source_islands:{error}"))?;
    source_session.admit_token_sources(islands)?;
    for block in 0..role_plan.blocks.len() {
        let stage = source_session
            .take_next_persistent_source_stage_with_host(
                stream.pointer(),
                &format!("{}.b{block}", config.stream_label),
                |host_stage| builder.prepare_host_state(&catalog, host_stage),
            )?
            .ok_or_else(|| format!("qwen35_q4_native_source_stage_missing:b{block}"))?
            .0;
        let packed = Qwen35PackedBlockSources::bind(&catalog, &role_plan, stage)?;
        builder.record_packed_block(packed)?;
    }
    if source_session
        .take_next_persistent_source_stage(
            stream.pointer(),
            &format!("{}.body_trailing", config.stream_label),
        )?
        .is_some()
    {
        return Err("qwen35_q4_native_body_source_stage_trailing".into());
    }
    let body = builder.finish()?;

    let terminal = dense_cuda_exact_terminal_island(&catalog, &role_plan, 1)
        .map_err(|error| format!("qwen35_q4_native_terminal_island:{error}"))?;
    source_session.admit_token_sources(vec![terminal])?;
    let terminal_stage = source_session
        .take_next_persistent_source_stage(
            stream.pointer(),
            &format!("{}.terminal", config.stream_label),
        )?
        .ok_or_else(|| "qwen35_q4_native_terminal_stage_missing".to_string())?;
    if source_session
        .take_next_persistent_source_stage(
            stream.pointer(),
            &format!("{}.terminal_trailing", config.stream_label),
        )?
        .is_some()
    {
        return Err("qwen35_q4_native_terminal_source_stage_trailing".into());
    }

    let slots = role_plan.source_slots();
    let output_projection_policy = match config.output_head_mode {
        Qwen35Q4OutputHeadMode::ExactF32 => Q4TokenIoProjectionPolicy::exact_pb1_warp_row(),
        Qwen35Q4OutputHeadMode::Q8 => {
            Q4TokenIoProjectionPolicy::q8_pb1_warp_row(config.projection_threads)
        }
        Qwen35Q4OutputHeadMode::Q8FusedNorm => {
            Q4TokenIoProjectionPolicy::q8_fused_norm_pb1_warp_row(config.projection_threads)
        }
    };
    let token_io = Q4TokenIoSession::bind(
        Arc::clone(&stream),
        terminal_stage,
        Q4TokenIoSourceSlots {
            embedding: slots.embedding,
            output_norm: slots.final_norm,
            output_head: slots.output_head,
        },
        projection_functions,
        output_projection_policy,
        token_io_handles,
        rms_norm_function_handle,
        rms_norm_q8_function_handle,
        vocab_size_u64,
        hidden_size_u64,
        config.top_k,
        config.rms_epsilon,
    )?;
    let source_receipt = source_session.receipt();
    Ok(Qwen35Q4NativeOwner {
        body,
        token_io,
        activation_receipt,
        source_receipt,
        prompt_prefill_mode: config.prompt_prefill_mode,
    })
}

/// Assemble one four-lineage owner over shared immutable model and terminal
/// sources. Mutable recurrent, KV, body scratch, token-I/O scratch, and Warden
/// state remain row-local.
pub fn open_qwen35_q4_native_row_set_owner(
    activation: Qwen35RuntimeActivation,
    config: Qwen35Q4NativeOwnerConfig,
) -> Result<Qwen35Q4NativeRowSetOwner, String> {
    config.validate()?;
    if activation.backend_id() != "cuda" || activation.qtype() != "Q4_K" {
        return Err(format!(
            "qwen35_q4_native_row_set_activation_mismatch:backend={}:qtype={}",
            activation.backend_id(),
            activation.qtype()
        ));
    }
    let role_plan = activation
        .role_plan()
        .cloned()
        .ok_or_else(|| "qwen35_q4_native_row_set_role_plan_missing".to_string())?;
    if role_plan.blocks.len() != QWEN35_Q4_BLOCK_COUNT {
        return Err(format!(
            "qwen35_q4_native_row_set_block_count:{}!={QWEN35_Q4_BLOCK_COUNT}",
            role_plan.blocks.len()
        ));
    }
    let hidden_size = role_plan
        .embedding
        .shape
        .first()
        .copied()
        .ok_or_else(|| "qwen35_q4_native_row_set_hidden_missing".to_string())?;
    let vocab_size = role_plan
        .embedding
        .shape
        .get(1)
        .copied()
        .ok_or_else(|| "qwen35_q4_native_row_set_vocab_missing".to_string())?;
    if hidden_size != QWEN35_Q4_HIDDEN_SIZE || vocab_size != QWEN35_Q4_VOCAB_SIZE {
        return Err(format!(
            "qwen35_q4_native_row_set_architecture_shape:hidden={hidden_size}:vocab={vocab_size}"
        ));
    }
    let hidden_size_u64 = u64::try_from(hidden_size)
        .map_err(|_| "qwen35_q4_native_row_set_hidden_overflow".to_string())?;
    let vocab_size_u64 = u64::try_from(vocab_size)
        .map_err(|_| "qwen35_q4_native_row_set_vocab_overflow".to_string())?;

    let activation_receipt = activation.activation_receipt();
    let catalog = activation.catalog().clone();
    let mut source_session = Qwen35CudaRuntimeSession::open(activation)?;
    let stream = Arc::new(CudaSessionStream::create(&config.stream_label)?);
    let backend = Qwen35Q4CudaBackendBinding::bind_with_kv_dtype(
        &config.cuda_architecture,
        config.body_variant,
        config.primary_kv_dtype,
    )?;
    let projection_functions = backend.projection_functions();
    let token_io_handles = backend.token_io_handles();
    let shared_handles = backend.shared_handles();
    let components =
        Qwen35Q4ComponentBinding::load(&config.component_artifact, &config.component_sha256)?;
    let mut builder = Qwen35Q4RowSetBodyBuilder::new(
        Arc::clone(&stream),
        role_plan.clone(),
        4,
        config.cache_capacity_rows,
        config.projection_threads,
        config.rope_theta,
        config.input_rms_norm_mode,
        config.attention_input_mode,
        backend,
        components,
    )?;

    let islands = dense_cuda_exact_block_islands(&catalog, &role_plan, 0)
        .map_err(|error| format!("qwen35_q4_native_row_set_source_islands:{error}"))?;
    source_session.admit_token_sources(islands)?;
    for block in 0..role_plan.blocks.len() {
        let stage = source_session
            .take_next_persistent_source_stage_with_host(
                stream.pointer(),
                &format!("{}.b{block}", config.stream_label),
                |host_stage| builder.prepare_host_state(&catalog, host_stage),
            )?
            .ok_or_else(|| format!("qwen35_q4_native_row_set_source_stage_missing:b{block}"))?
            .0;
        builder
            .record_packed_block(Qwen35PackedBlockSources::bind(&catalog, &role_plan, stage)?)?;
    }
    if source_session
        .take_next_persistent_source_stage(
            stream.pointer(),
            &format!("{}.body_trailing", config.stream_label),
        )?
        .is_some()
    {
        return Err("qwen35_q4_native_row_set_body_source_stage_trailing".into());
    }
    let body = builder.finish()?;

    source_session.admit_token_sources(vec![dense_cuda_exact_terminal_island(
        &catalog, &role_plan, 1,
    )
    .map_err(|error| format!("qwen35_q4_native_row_set_terminal_island:{error}"))?])?;
    let terminal_stage = source_session
        .take_next_persistent_source_stage(
            stream.pointer(),
            &format!("{}.terminal", config.stream_label),
        )?
        .ok_or_else(|| "qwen35_q4_native_row_set_terminal_stage_missing".to_string())?;
    if source_session
        .take_next_persistent_source_stage(
            stream.pointer(),
            &format!("{}.terminal_trailing", config.stream_label),
        )?
        .is_some()
    {
        return Err("qwen35_q4_native_row_set_terminal_source_stage_trailing".into());
    }
    let output_projection_policy = match config.output_head_mode {
        Qwen35Q4OutputHeadMode::ExactF32 => Q4TokenIoProjectionPolicy::exact_pb1_warp_row(),
        Qwen35Q4OutputHeadMode::Q8 => {
            Q4TokenIoProjectionPolicy::q8_pb1_warp_row(config.projection_threads)
        }
        Qwen35Q4OutputHeadMode::Q8FusedNorm => {
            Q4TokenIoProjectionPolicy::q8_fused_norm_pb1_warp_row(config.projection_threads)
        }
    };
    let slots = role_plan.source_slots();
    let first = Q4TokenIoSession::bind(
        Arc::clone(&stream),
        terminal_stage,
        Q4TokenIoSourceSlots {
            embedding: slots.embedding,
            output_norm: slots.final_norm,
            output_head: slots.output_head,
        },
        projection_functions,
        output_projection_policy,
        token_io_handles,
        shared_handles.rms_norm_host_parity,
        shared_handles.rms_norm_q8,
        vocab_size_u64,
        hidden_size_u64,
        config.top_k,
        config.rms_epsilon,
    )?;
    let mut token_io = Vec::with_capacity(4);
    token_io.push(first);
    for row in 1..4 {
        let fork = token_io[0].fork_shared(&format!(
            "{}.row{row}.token_io_scratch",
            config.stream_label
        ))?;
        token_io.push(fork);
    }
    Qwen35Q4NativeRowSetOwner::new(
        body,
        token_io,
        activation_receipt,
        source_session.receipt(),
        config.prompt_prefill_mode,
    )
}

/// Open only the bounded physical cached-body row wave. This qualification
/// surface excludes terminal token I/O so scheduling parity can be measured
/// independently from output-head work.
#[doc(hidden)]
pub fn open_qwen35_q4_row_set_body_for_validation(
    activation: Qwen35RuntimeActivation,
    config: Qwen35Q4NativeOwnerConfig,
    row_count: usize,
) -> Result<Qwen35Q4RowSetBodyRuntime, String> {
    config.validate()?;
    if activation.backend_id() != "cuda" || activation.qtype() != "Q4_K" {
        return Err(format!(
            "qwen35_q4_row_set_activation_mismatch:backend={}:qtype={}",
            activation.backend_id(),
            activation.qtype()
        ));
    }
    let role_plan = activation
        .role_plan()
        .cloned()
        .ok_or_else(|| "qwen35_q4_row_set_role_plan_missing".to_string())?;
    if role_plan.blocks.len() != QWEN35_Q4_BLOCK_COUNT {
        return Err(format!(
            "qwen35_q4_row_set_block_count:{}!={QWEN35_Q4_BLOCK_COUNT}",
            role_plan.blocks.len()
        ));
    }
    let activation_hidden = role_plan.embedding.shape.first().copied();
    let activation_vocab = role_plan.embedding.shape.get(1).copied();
    if activation_hidden != Some(QWEN35_Q4_HIDDEN_SIZE)
        || activation_vocab != Some(QWEN35_Q4_VOCAB_SIZE)
    {
        return Err(format!(
            "qwen35_q4_row_set_architecture_shape:hidden={activation_hidden:?}:vocab={activation_vocab:?}"
        ));
    }
    let catalog = activation.catalog().clone();
    let mut source_session = Qwen35CudaRuntimeSession::open(activation)?;
    let stream = Arc::new(CudaSessionStream::create(&config.stream_label)?);
    let backend = Qwen35Q4CudaBackendBinding::bind_with_kv_dtype(
        &config.cuda_architecture,
        config.body_variant,
        config.primary_kv_dtype,
    )?;
    let components =
        Qwen35Q4ComponentBinding::load(&config.component_artifact, &config.component_sha256)?;
    let mut builder = Qwen35Q4RowSetBodyBuilder::new(
        Arc::clone(&stream),
        role_plan.clone(),
        row_count,
        config.cache_capacity_rows,
        config.projection_threads,
        config.rope_theta,
        config.input_rms_norm_mode,
        config.attention_input_mode,
        backend,
        components,
    )?;
    let islands = dense_cuda_exact_block_islands(&catalog, &role_plan, 0)
        .map_err(|error| format!("qwen35_q4_row_set_source_islands:{error}"))?;
    source_session.admit_token_sources(islands)?;
    for block in 0..role_plan.blocks.len() {
        let stage = source_session
            .take_next_persistent_source_stage_with_host(
                stream.pointer(),
                &format!("{}.b{block}", config.stream_label),
                |host_stage| builder.prepare_host_state(&catalog, host_stage),
            )?
            .ok_or_else(|| format!("qwen35_q4_row_set_source_stage_missing:b{block}"))?
            .0;
        let packed = Qwen35PackedBlockSources::bind(&catalog, &role_plan, stage)?;
        builder.record_packed_block(packed)?;
    }
    if source_session
        .take_next_persistent_source_stage(
            stream.pointer(),
            &format!("{}.body_trailing", config.stream_label),
        )?
        .is_some()
    {
        return Err("qwen35_q4_row_set_source_stage_trailing".into());
    }
    builder.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn owner_config(path: PathBuf) -> Qwen35Q4NativeOwnerConfig {
        Qwen35Q4NativeOwnerConfig {
            cuda_architecture: "compute_86".into(),
            component_artifact: path,
            component_sha256: "a".repeat(64),
            body_variant: CudaQ4Q8BodyVariant::Pb1VectorHeaders,
            cache_capacity_rows: 256,
            primary_kv_dtype: lokai_backend_cuda::kv_cache_dtype::KvCacheDtype::F32,
            projection_threads: 256,
            rope_theta: 10_000_000.0,
            top_k: 2,
            rms_epsilon: 1.0e-6,
            prompt_prefill_mode: Qwen35Q4PromptPrefillMode::SequentialExact,
            input_rms_norm_mode: Qwen35Q4InputRmsNormMode::HostOrderF64,
            attention_input_mode: Qwen35Q4AttentionInputMode::ExactF32,
            output_head_mode: Qwen35Q4OutputHeadMode::ExactF32,
            stream_label: "qwen35_q4_native_session_test".into(),
        }
    }

    fn config(path: PathBuf) -> Qwen35Q4NativeSessionConfig {
        Qwen35Q4NativeSessionConfig {
            owner: owner_config(path),
            completion_contract: Qwen35AdaptiveCompletionContract::from_json("{}", 4, 248_320)
                .unwrap(),
            admitted_decode_steps: 4,
        }
    }

    #[test]
    fn native_session_config_requires_absolute_hash_bound_component() {
        let relative = config(PathBuf::from("component.so"));
        assert_eq!(
            relative.validate().unwrap_err(),
            "qwen35_q4_native_component_path_not_absolute"
        );
        let mut invalid_hash = config(PathBuf::from("/tmp/component.so"));
        invalid_hash.owner.component_sha256 = "not-a-sha".into();
        assert_eq!(
            invalid_hash.validate().unwrap_err(),
            "qwen35_q4_native_component_sha256_invalid"
        );
    }

    #[test]
    fn native_session_config_accepts_bounded_exact_contract() {
        config(PathBuf::from("/tmp/component.so"))
            .validate()
            .unwrap();
    }

    #[test]
    fn native_owner_admits_pb1_16k_without_widening_beyond_it() {
        let mut maximum = owner_config(PathBuf::from("/tmp/component.so"));
        maximum.cache_capacity_rows = QWEN35_Q4_PB1_MAX_CONTEXT_ROWS;
        maximum.validate().unwrap();

        maximum.cache_capacity_rows = QWEN35_Q4_PB1_MAX_CONTEXT_ROWS + 1;
        assert_eq!(
            maximum.validate().unwrap_err(),
            "qwen35_q4_native_cache_rows_unqualified:16385:max=16384"
        );
    }

    #[test]
    fn native_owner_32k_ceiling_is_validation_only() {
        let mut candidate = owner_config(PathBuf::from("/tmp/component.so"));
        candidate.cache_capacity_rows = QWEN35_Q4_CANDIDATE_MAX_CONTEXT_ROWS;
        assert_eq!(
            candidate.validate().unwrap_err(),
            "qwen35_q4_native_cache_rows_unqualified:32768:max=16384"
        );
        candidate
            .validate_with_maximum(QWEN35_Q4_CANDIDATE_MAX_CONTEXT_ROWS)
            .unwrap();
        assert!(candidate.validate_with_maximum(65_536).is_err());
    }

    #[test]
    fn resident_64k_candidate_requires_bf16_and_keeps_default_limit() {
        let mut candidate = owner_config(PathBuf::from("/tmp/component.so"));
        candidate.cache_capacity_rows = 65_536;
        candidate.primary_kv_dtype = lokai_backend_cuda::kv_cache_dtype::KvCacheDtype::F32;
        assert_eq!(candidate.validate_with_maximum(65_536).unwrap_err(),
                   "qwen35_q4_native_64k_candidate_requires_bf16_primary");
        candidate.primary_kv_dtype = lokai_backend_cuda::kv_cache_dtype::KvCacheDtype::Bf16;
        candidate.validate_with_maximum(65_536).unwrap();
        assert!(candidate.validate().is_err());
        candidate.cache_capacity_rows += 1;
        assert!(candidate.validate_with_maximum(65_536).is_err());
    }
}
