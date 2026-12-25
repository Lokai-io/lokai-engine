//! Independent physical assembly for the exact 64-block Bonsai Q1 body.

use crate::{
    bind_linear_attention_host_sources, DenseMixerRolePlan, DenseTensorRolePlan,
    Qwen35Q1MixerDeviceSources, Qwen35Q1PackedBlockSources, QWEN35_Q1_PREFILL_MAX_ROWS,
};
use lokai_backend_cuda::cuda_session_stream::CudaSessionStream;
use lokai_backend_cuda::exact_device_source::CudaExactDeviceSourceStage;
use lokai_backend_cuda::exact_source_pipeline::CudaExactSourceStage;
use lokai_backend_cuda::q1_full_attention_kv_set::{
    Q1FullAttentionKvCacheSet, Q1FullAttentionPrefixCheckpoint,
};
use lokai_backend_cuda::q1_full_block_contract::{
    Q1FullBlockExecuteCallV1, Q1_FULL_BLOCK_COMPONENT_ABI_V1, Q1_FULL_BLOCK_INTERMEDIATE_SIZE,
    Q1_FULL_BLOCK_MAX_QUALIFIED_ROWS, Q1_FULL_BLOCK_MAX_TILED_ROWS,
};
use lokai_backend_cuda::q1_linear_block_contract::{
    Q1LinearBlockExecuteCallV1, Q1_LINEAR_BLOCK_COMPONENT_ABI_V1,
};
use lokai_backend_cuda::q1_linear_state_set::{
    Q1LinearAttentionPrefixCheckpoint, Q1LinearAttentionStateSet, Q1LinearAttentionStateSetBuilder,
};
use lokai_backend_cuda::q1_prompt_prefill_contract::Q1PromptPrefillReceipt;
use lokai_backend_cuda::q1_q8_ffn_runtime;
use lokai_backend_cuda::q1_token_body_contract::{
    Q1TokenBodyComponentResultV1, Q1_TOKEN_BODY_BLOCK_COUNT, Q1_TOKEN_BODY_BLOCK_KIND_FULL,
    Q1_TOKEN_BODY_BLOCK_KIND_LINEAR, Q1_TOKEN_BODY_COMPONENT_ABI_V1,
    Q1_TOKEN_BODY_COMPONENT_STATUS_OK, Q1_TOKEN_BODY_KERNEL_LAUNCH_COUNT,
    Q1_TOKEN_BODY_PROJECTION_COUNT,
};
use lokai_backend_cuda::q1_token_body_session::{
    Q1TokenBodyCapture, Q1TokenBodyExecutionReceipt, Q1TokenBodyPreparedExecution,
    Q1TokenBodySession,
};
use lokai_backend_cuda::q1_token_chain_contract::Q1TokenChainComponentResultV1;
use lokai_backend_cuda::q1_token_execution_contract::Q1TokenExecutionComponentResultV1;
use lokai_backend_cuda::q1_token_io_session::Q1TokenIoSession;
use lokai_backend_cuda::qwen35_block_tail_runtime::Qwen35BlockTailArena;
use lokai_backend_cuda::qwen35_resident_chunk_runtime::{
    Qwen35ResidentChunkArena, Qwen35ResidentChunkBodyPointers, Qwen35ResidentChunkTailPointers,
};
use lokai_runtime_core::{
    MlfSourceCatalog, NoopPrefillEventSink, PrefillBlockReceipt, PrefillEngine,
    PrefillExecutionPlan, PrefillExecutionReceipt, PrefillFailure, PrefillProvider,
    PrefillProviderReceipt, PrefillSequence, PrefillTile, PrefillTileReceipt,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::mem::size_of;
use std::sync::Arc;
use std::time::Instant;

// These come from separate crates. A mixed baseline would skip the
// reservation and publish rows that have no BF16 input storage.
const _: () = assert!(
    QWEN35_Q1_PREFILL_MAX_ROWS
        == lokai_backend_cuda::q1_prompt_prefill_contract::Q1_PROMPT_PREFILL_BASE_ROWS
);

const HIDDEN_SIZE: usize = 5_120;
const ATTENTION_CORE_SIZE: usize = 6_144;
const LINEAR_QKV_SIZE: usize = 10_240;
const PREFILL_ATTENTION_INPUT_SIZE: usize = 16_480;
const FIRST_LINEAR_ISLAND_BLOCKS: usize = 3;
const FIRST_FULL_BLOCK_ORDINAL: usize = 3;
const INTERMEDIATE_SIZE: usize = Q1_FULL_BLOCK_INTERMEDIATE_SIZE as usize;
const EPS: f32 = 1.0e-6;

pub struct Qwen35Q1TokenBodyBuilder {
    stream: Arc<CudaSessionStream>,
    role_plan_fingerprint_sha256: [u8; 32],
    role_plan: DenseTensorRolePlan,
    rope_theta: f32,
    tail_arena: Qwen35BlockTailArena,
    linear_states: Option<Q1LinearAttentionStateSetBuilder>,
    full_kv: Q1FullAttentionKvCacheSet,
    capture: Option<Q1TokenBodyCapture<CudaExactDeviceSourceStage>>,
    next_block: usize,
}

use lokai_backend_cuda::kv_cache_dtype::KvCacheDtype;

impl Qwen35Q1TokenBodyBuilder {
    pub fn new(
        stream: Arc<CudaSessionStream>,
        role_plan: DenseTensorRolePlan,
        cache_capacity_rows: u64,
        rope_theta: f32,
    ) -> Result<Self, String> {
        Self::new_with_kv_dtype(stream, role_plan, cache_capacity_rows, rope_theta, KvCacheDtype::F32)
    }

    pub fn new_with_kv_dtype(
        stream: Arc<CudaSessionStream>,
        role_plan: DenseTensorRolePlan,
        cache_capacity_rows: u64,
        rope_theta: f32,
        dtype: KvCacheDtype,
    ) -> Result<Self, String> {
        Self::new_with_history(stream, role_plan, cache_capacity_rows, rope_theta, dtype, false)
    }

    pub fn new_with_history(
        stream: Arc<CudaSessionStream>,
        role_plan: DenseTensorRolePlan,
        cache_capacity_rows: u64,
        rope_theta: f32,
        dtype: KvCacheDtype,
        q8_history: bool,
    ) -> Result<Self, String> {
        if q8_history {
            if dtype != KvCacheDtype::Bf16 || cache_capacity_rows < 65_536 {
                return Err("q1_q8_history_requires_tiled_bf16".into());
            }
            q1_q8_ffn_runtime::validate_q8_history_schedule()?;
        }
        if dtype == KvCacheDtype::Bf16 && cache_capacity_rows <= Q1_FULL_BLOCK_MAX_QUALIFIED_ROWS {
            return Err("q1_bf16_requires_tiled_candidate".into());
        }
        if role_plan.blocks.len() != Q1_TOKEN_BODY_BLOCK_COUNT as usize {
            return Err(format!(
                "qwen35_q1_body_role_block_count:{}!={}",
                role_plan.blocks.len(),
                Q1_TOKEN_BODY_BLOCK_COUNT
            ));
        }
        if role_plan.fingerprint_sha256 == [0; 32] {
            return Err("qwen35_q1_body_role_fingerprint_missing".into());
        }
        if !rope_theta.is_finite() || rope_theta <= 0.0 {
            return Err(format!("qwen35_q1_body_rope_theta:{rope_theta}"));
        }
        let max_rows = if dtype == KvCacheDtype::Bf16 {
            Q1_FULL_BLOCK_MAX_TILED_ROWS
        } else {
            lokai_backend_cuda::q1_full_block_contract::Q1_FULL_BLOCK_MAX_F32_TILED_ROWS
        };
        if cache_capacity_rows == 0 || cache_capacity_rows > max_rows {
            return Err(format!(
                "qwen35_q1_body_cache_capacity:{cache_capacity_rows}"
            ));
        }
        if cache_capacity_rows > Q1_FULL_BLOCK_MAX_QUALIFIED_ROWS {
            q1_q8_ffn_runtime::validate_tiled_context_device_with_dtype(dtype)?;
        }
        let full_blocks = role_plan
            .blocks
            .iter()
            .filter_map(|block| match &block.mixer {
                DenseMixerRolePlan::Full(_) => Some(block.block_index as u32),
                DenseMixerRolePlan::Linear(_) => None,
            })
            .collect::<Vec<_>>();
        let linear_count = role_plan.blocks.len().saturating_sub(full_blocks.len());
        if full_blocks.len() != 16 || linear_count != 48 {
            return Err(format!(
                "qwen35_q1_body_mixer_counts:linear={linear_count}:full={}",
                full_blocks.len()
            ));
        }
        let mut tail_arena = Qwen35BlockTailArena::new();
        tail_arena.ensure_core(
            HIDDEN_SIZE,
            ATTENTION_CORE_SIZE,
            INTERMEDIATE_SIZE,
            "qwen35_q1_modular_body",
        )?;
        let role_plan_fingerprint_sha256 = role_plan.fingerprint_sha256;
        let linear_states = Q1LinearAttentionStateSetBuilder::new(
            Arc::clone(&stream),
            role_plan_fingerprint_sha256,
        )?;
        let full_kv = Q1FullAttentionKvCacheSet::allocate_with_layout(
            Arc::clone(&stream),
            &full_blocks,
            cache_capacity_rows,
            max_rows,
            dtype,
            q8_history,
            "qwen35_q1_modular_body",
        )?;
        Ok(Self {
            stream,
            role_plan_fingerprint_sha256,
            role_plan,
            rope_theta,
            tail_arena,
            linear_states: Some(linear_states),
            full_kv,
            capture: Some(Q1TokenBodyCapture::new()),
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
                "qwen35_q1_body_host_stage_order:{block}!={}",
                self.next_block
            ));
        }
        if let Some(sources) = bind_linear_attention_host_sources(catalog, &self.role_plan, stage)?
        {
            self.linear_states
                .as_mut()
                .ok_or_else(|| "qwen35_q1_body_linear_builder_missing".to_string())?
                .create_host_mlf_native(block as u32, sources)?;
        }
        Ok(())
    }

    pub fn record_packed_block(
        &mut self,
        packed: Qwen35Q1PackedBlockSources,
    ) -> Result<(), String> {
        let plan = packed.plan().clone();
        let ownership = packed.into_token_body_ownership()?;
        self.record_packed_plan(plan, ownership)
    }

    pub fn record_shared_packed_block(
        &mut self,
        plan: crate::Qwen35Q1BlockDeviceSourcePlan,
        stages: Arc<Vec<CudaExactDeviceSourceStage>>,
    ) -> Result<(), String> {
        let ownership =
            lokai_backend_cuda::q1_token_body_session::Q1TokenBodySourceOwnership::new_packed(
                Vec::new(),
                Some(stages),
                plan.projection_stable_identities.clone(),
            )?;
        self.record_packed_plan(plan, ownership)
    }

    fn record_packed_plan(
        &mut self,
        plan: crate::Qwen35Q1BlockDeviceSourcePlan,
        ownership: lokai_backend_cuda::q1_token_body_session::Q1TokenBodySourceOwnership<
            CudaExactDeviceSourceStage,
        >,
    ) -> Result<(), String> {
        if plan.block_index != self.next_block {
            return Err(format!(
                "qwen35_q1_body_device_stage_order:{}!={}",
                plan.block_index, self.next_block
            ));
        }
        if plan.role_plan_fingerprint_sha256 != self.role_plan_fingerprint_sha256 {
            return Err(format!(
                "qwen35_q1_body_role_fingerprint_changed:b{}",
                plan.block_index
            ));
        }
        let pointers = self.tail_arena.pointers(plan.block_index % 2 == 1)?;
        let gate_output = pointers.gate_up as usize as u64;
        let up_output = unsafe {
            pointers
                .gate_up
                .cast::<u8>()
                .add(INTERMEDIATE_SIZE * size_of::<f32>())
        } as usize as u64;
        let tail_fingerprint = tail_plan_fingerprint(
            plan.block_index,
            self.role_plan_fingerprint_sha256,
            &plan.projection_identity_sha256,
        );
        let capture = self
            .capture
            .as_mut()
            .ok_or_else(|| "qwen35_q1_body_capture_missing".to_string())?;
        match plan.mixer {
            Qwen35Q1MixerDeviceSources::Linear {
                attention_payload_device_addresses,
                ssm_out_payload_device_address,
                ..
            } => {
                let state_handle = self
                    .linear_states
                    .as_ref()
                    .ok_or_else(|| "qwen35_q1_body_linear_builder_missing".to_string())?
                    .state_count();
                if state_handle == 0 {
                    return Err(format!(
                        "qwen35_q1_body_linear_state_not_prepared:b{}",
                        plan.block_index
                    ));
                }
                let state_handle = linear_state_handle(
                    self.linear_states.as_ref().expect("checked above"),
                    plan.block_index as u32,
                )?;
                capture.record_linear_packed(
                    plan.block_index,
                    plan.input_norm_device_address,
                    Q1LinearBlockExecuteCallV1 {
                        abi_version: Q1_LINEAR_BLOCK_COMPONENT_ABI_V1,
                        struct_size: size_of::<Q1LinearBlockExecuteCallV1>() as u32,
                        state_handle,
                        block_ordinal: plan.block_index as u32,
                        reserved_u32: 0,
                        attention_payload_device_addresses,
                        ssm_out_payload_device_address,
                        ffn_payload_device_addresses: plan.ffn_payload_device_addresses,
                        attention_input_device_address: pointers.mixer_input as usize as u64,
                        attention_core_output_device_address: pointers.mixer_input as usize as u64,
                        residual_device_address: pointers.current as usize as u64,
                        post_attention_norm_device_address: plan.post_attention_norm_device_address,
                        mixer_after_device_address: pointers.mixer_after as usize as u64,
                        ffn_input_device_address: pointers.ffn_input as usize as u64,
                        gate_output_device_address: gate_output,
                        up_output_device_address: up_output,
                        output_device_address: pointers.down_next as usize as u64,
                        stream_address: self.stream.address(),
                        role_plan_fingerprint_sha256: self.role_plan_fingerprint_sha256,
                        tail_plan_fingerprint_sha256: tail_fingerprint,
                        reserved: [0; 8],
                    },
                    ownership,
                )?;
            }
            Qwen35Q1MixerDeviceSources::Full {
                attention_payload_device_addresses,
                attention_output_payload_device_address,
                q_norm_device_address,
                k_norm_device_address,
            } => {
                let kv = self.full_kv.addresses(plan.block_index as u32)?;
                capture.record_full_packed(
                    plan.block_index,
                    plan.input_norm_device_address,
                    Q1FullBlockExecuteCallV1 {
                        abi_version: Q1_FULL_BLOCK_COMPONENT_ABI_V1,
                        struct_size: size_of::<Q1FullBlockExecuteCallV1>() as u32,
                        block_ordinal: plan.block_index as u32,
                        reserved_u32: if self.full_kv.has_q8_history() {
                            3
                        } else if kv.dtype == KvCacheDtype::Bf16 {
                            2
                        } else {
                            0
                        },
                        attention_payload_device_addresses,
                        attention_output_payload_device_address,
                        ffn_payload_device_addresses: plan.ffn_payload_device_addresses,
                        attention_input_device_address: pointers.mixer_input as usize as u64,
                        attention_core_output_device_address: pointers.mixer_input as usize as u64,
                        residual_device_address: pointers.current as usize as u64,
                        post_attention_norm_device_address: plan.post_attention_norm_device_address,
                        mixer_after_device_address: pointers.mixer_after as usize as u64,
                        ffn_input_device_address: pointers.ffn_input as usize as u64,
                        gate_output_device_address: gate_output,
                        up_output_device_address: up_output,
                        output_device_address: pointers.down_next as usize as u64,
                        q_norm_device_address,
                        k_norm_device_address,
                        k_cache_device_address: kv.k_cache_device_address,
                        v_cache_device_address: kv.v_cache_device_address,
                        cache_rows_before: 0,
                        cache_capacity_rows: self.full_kv.capacity_rows(),
                        rope_theta: self.rope_theta,
                        eps: EPS,
                        stream_address: self.stream.address(),
                        role_plan_fingerprint_sha256: self.role_plan_fingerprint_sha256,
                        tail_plan_fingerprint_sha256: tail_fingerprint,
                        reserved: [0; 8],
                    },
                    ownership,
                )?;
            }
        }
        self.next_block = self.next_block.saturating_add(1);
        Ok(())
    }

    pub fn finish(mut self) -> Result<Qwen35Q1TokenBodyRuntime, String> {
        if self.next_block != Q1_TOKEN_BODY_BLOCK_COUNT as usize {
            return Err(format!(
                "qwen35_q1_body_capture_incomplete:{}!={}",
                self.next_block, Q1_TOKEN_BODY_BLOCK_COUNT
            ));
        }
        let body = self
            .capture
            .take()
            .ok_or_else(|| "qwen35_q1_body_capture_missing".to_string())?
            .finish()?;
        let linear_states = self
            .linear_states
            .take()
            .ok_or_else(|| "qwen35_q1_body_linear_builder_missing".to_string())?
            .finish()?;
        Ok(Qwen35Q1TokenBodyRuntime {
            body,
            linear_states,
            full_kv: self.full_kv,
            tail_arena: self.tail_arena,
            prefill_arena: Qwen35ResidentChunkArena::new(),
            prefill_capacity_rows: QWEN35_Q1_PREFILL_MAX_ROWS,
            stream: self.stream,
        })
    }
}

/// Completed body owner. Field order intentionally retires captured source
/// arenas and recurrent state before scratch/cache storage and the stream.
pub struct Qwen35Q1TokenBodyRuntime {
    body: Q1TokenBodySession<CudaExactDeviceSourceStage>,
    linear_states: Q1LinearAttentionStateSet,
    full_kv: Q1FullAttentionKvCacheSet,
    tail_arena: Qwen35BlockTailArena,
    prefill_arena: Qwen35ResidentChunkArena,
    prefill_capacity_rows: usize,
    stream: Arc<CudaSessionStream>,
}

/// Reusable device-only snapshot of one fully evaluated prompt prefix. It
/// owns mutable attention state only; model sources and scratch stay with the
/// parent runtime.
pub struct Qwen35Q1PrefixStateCheckpoint {
    linear: Q1LinearAttentionPrefixCheckpoint,
    full: Q1FullAttentionPrefixCheckpoint,
    cache_rows: u64,
}

unsafe impl Send for Qwen35Q1PrefixStateCheckpoint {}

#[derive(Clone, Debug)]
pub struct Qwen35Q1PromptBatchExecution {
    pub embedding: Q1PromptPrefillReceipt,
    pub body: Q1TokenBodyExecutionReceipt,
    pub token: Q1TokenExecutionComponentResultV1,
}

#[derive(Clone, Debug)]
pub struct Qwen35Q1PromptWideExecution {
    pub prompt: Qwen35Q1PromptBatchExecution,
    pub prefill: PrefillExecutionReceipt,
}

#[derive(Clone, Copy, Debug)]
struct Qwen35Q1PromptWideBlockLease {
    block_ordinal: u32,
    tile_count: u64,
}

struct Qwen35Q1PromptWideProvider<'a> {
    runtime: &'a mut Qwen35Q1TokenBodyRuntime,
    token_ids: &'a [u32],
    token_io: &'a mut Q1TokenIoSession,
    cache_rows_before: u64,
    tile_capacity_rows: usize,
    hidden_even_device_address: u64,
    hidden_odd_device_address: u64,
    embedding: Option<Q1PromptPrefillReceipt>,
    committed_prompt: Option<Qwen35Q1PromptBatchExecution>,
    body_started: Option<Instant>,
    kernel_launch_count: u64,
    aborted: bool,
}

#[derive(Clone, Debug)]
pub struct Qwen35Q1FirstLinearBlockStages {
    pub normalized: Vec<f32>,
    pub projection: Vec<f32>,
    pub work: Vec<f32>,
    pub core: Vec<f32>,
    pub mixer_after: Vec<f32>,
    pub ffn_input: Vec<f32>,
    pub gate_up: Vec<f32>,
    pub output: Vec<f32>,
}

unsafe impl Send for Qwen35Q1TokenBodyRuntime {}

fn projection_candidates(rows: usize, current: usize) -> impl Iterator<Item = usize> {
    // Do not allocate a larger matrix unless it removes at least one body pass.
    [4_096, 2_048].into_iter().filter(move |&n| n > current && rows > n / 2)
}

impl Qwen35Q1TokenBodyRuntime {
    /// Reset mutable model state between unrelated work units while keeping
    /// source tensors, CUDA allocations, streams, and compiled plans warm.
    pub fn rearm_independent_work(&mut self) -> Result<Value, String> {
        let reset = self.linear_states.reset_to_zero()?;
        q1_q8_ffn_runtime::reset_token_body_policy_for_exact_prefill()?;
        self.body.rearm_independent_work();
        Ok(json!({
            "schema_version": "lokai.q1.independent_owner_rearm.v1",
            "recurrent_state_reset": {
                "state_count": reset.state_count,
                "reset_bytes": reset.reset_bytes,
                "memset_count": reset.memset_count,
                "elapsed_us": reset.elapsed_us,
            },
            "full_attention_kv_policy": "logical_row_authority_reset_old_rows_unreachable",
            "immutable_sources_retained": true,
            "body_plan_retained": true,
            "additional_resident_checkpoint_bytes": 0,
            "cache_rows_after": Value::Null,
        }))
    }

    /// Arm the qualified decode graph after exact prompt prefill has committed
    /// and its first output has been materialized. Prefill deliberately remains
    /// on policy zero because its multi-row executor does not use token graphs.
    pub fn transition_prefill_to_linear_graph_decode(&mut self) -> Result<(), String> {
        self.body.transition_prefill_to_decode_policy(
            lokai_backend_cuda::q1_token_body_contract::Q1_TOKEN_BODY_EXECUTION_POLICY_LINEAR_GRAPH,
            q1_q8_ffn_runtime::transition_prefill_to_linear_graph_decode,
        )
    }

    /// Adopt a sibling lineage's exact prompt prefix without replaying model
    /// body work. Immutable sources stay shared; only recurrent and K/V state
    /// is copied on device.
    pub fn fork_prefix_state_from(
        &mut self,
        source: &Qwen35Q1TokenBodyRuntime,
        cache_rows: u64,
    ) -> Result<Value, String> {
        self.full_kv.require_flat_prefix()?;
        source.full_kv.require_flat_prefix()?;
        if cache_rows == 0
            || source.body.cache_rows() != Some(cache_rows)
            || self.body.cache_rows().is_some()
            || self.stream.address() != source.stream.address()
        {
            return Err(format!(
                "qwen35_q1_prefix_fork_contract:rows={cache_rows}:source={:?}:target={:?}",
                source.body.cache_rows(),
                self.body.cache_rows()
            ));
        }
        source
            .stream
            .synchronize("qwen35_q1_prefix_fork.source_complete")?;
        let linear = self
            .linear_states
            .fork_prefix_from(&source.linear_states, cache_rows)?;
        let full = self.full_kv.fork_prefix_from(&source.full_kv, cache_rows)?;
        self.body.adopt_forked_cache_rows(cache_rows)?;
        Ok(json!({
            "schema_version": "lokai.qwen35.q1_prefix_state_fork.v1",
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
    ) -> Result<(Qwen35Q1PrefixStateCheckpoint, Value), String> {
        self.full_kv.require_flat_prefix()?;
        if cache_rows == 0 || self.body.cache_rows() != Some(cache_rows) || label.is_empty() {
            return Err(format!(
                "qwen35_q1_prefix_checkpoint_capture_contract:rows={cache_rows}:body={:?}",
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
            "schema_version": "lokai.qwen35.q1_prefix_state_checkpoint.v1",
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
            Qwen35Q1PrefixStateCheckpoint {
                linear,
                full,
                cache_rows,
            },
            receipt,
        ))
    }

    pub fn restore_prefix_state_checkpoint(
        &mut self,
        checkpoint: &Qwen35Q1PrefixStateCheckpoint,
    ) -> Result<Value, String> {
        self.full_kv.require_flat_prefix()?;
        if checkpoint.cache_rows == 0
            || checkpoint.linear.cache_rows() != checkpoint.cache_rows
            || checkpoint.full.cache_rows() != checkpoint.cache_rows
            || self.body.cache_rows().is_some()
        {
            return Err(format!(
                "qwen35_q1_prefix_checkpoint_restore_contract:checkpoint={}:body={:?}",
                checkpoint.cache_rows,
                self.body.cache_rows()
            ));
        }
        let linear = self
            .linear_states
            .restore_prefix_checkpoint(&checkpoint.linear)?;
        let full = self.full_kv.restore_prefix_checkpoint(&checkpoint.full)?;
        self.body.adopt_forked_cache_rows(checkpoint.cache_rows)?;
        Ok(json!({
            "schema_version": "lokai.qwen35.q1_prefix_state_checkpoint.v1",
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
            "copied_bytes": linear.copied_bytes.saturating_add(full.copied_bytes),
            "copy_count": linear.copy_count.saturating_add(full.copy_count),
            "resident_bytes": checkpoint.linear.resident_bytes().saturating_add(checkpoint.full.resident_bytes()),
            "cache_rows_after": self.body.cache_rows(),
            "host_materialization": false,
            "immutable_model_sources_replayed": false,
        }))
    }

    pub fn body_mut(&mut self) -> &mut Q1TokenBodySession<CudaExactDeviceSourceStage> {
        &mut self.body
    }

    pub fn cache_rows(&self) -> Option<u64> {
        self.body.cache_rows()
    }

    pub fn initial_hidden_device_address(&self) -> u64 {
        self.body.initial_hidden_device_address()
    }

    pub fn final_hidden_device_address(&self) -> u64 {
        self.body.final_hidden_device_address()
    }

    pub fn execution_count(&self) -> u64 {
        self.body.execution_count()
    }

    pub fn seed_hidden(&mut self, hidden: &[f32]) -> Result<u64, String> {
        self.tail_arena
            .upload_current(hidden, "qwen35_q1_modular_body.seed_hidden")
    }

    /// Grow only between requests. Scratch contains no recurrent state or KV;
    /// retain the live arena until both parts of the replacement are ready.
    pub fn prepare_prompt_batch(&mut self, rows: usize) -> Result<usize, String> {
        for capacity in projection_candidates(rows, self.prefill_capacity_rows) {
            let bytes = Qwen35ResidentChunkArena::body_and_tail_bytes(
                capacity, HIDDEN_SIZE, PREFILL_ATTENTION_INPUT_SIZE,
                ATTENTION_CORE_SIZE, INTERMEDIATE_SIZE,
            )?;
            if !q1_q8_ffn_runtime::reserve_q1_projection_batch(capacity, bytes)? {
                continue;
            }
            let mut next = Qwen35ResidentChunkArena::new();
            next.ensure_body(
                capacity, capacity, HIDDEN_SIZE, PREFILL_ATTENTION_INPUT_SIZE,
                ATTENTION_CORE_SIZE, "qwen35_q1_modular_prefill",
            )?;
            next.ensure_tail(
                capacity, capacity, HIDDEN_SIZE, INTERMEDIATE_SIZE, "qwen35_q1_modular_prefill",
            )?;
            if self.prefill_arena.body_initialized() || self.prefill_arena.tail_initialized() {
                self.stream.synchronize("qwen35_q1_prefill_grow")?;
            }
            self.prefill_arena = next;
            self.prefill_capacity_rows = capacity;
            break;
        }
        Ok(self.prefill_capacity_rows)
    }

    pub fn publish_prompt_matrix(
        &mut self,
        token_ids: &[u32],
        token_io: &mut Q1TokenIoSession,
    ) -> Result<(u64, Q1PromptPrefillReceipt), String> {
        self.publish_prompt_matrix_with_limit(token_ids, token_io, QWEN35_Q1_PREFILL_MAX_ROWS)
    }

    fn publish_prompt_matrix_with_limit(
        &mut self,
        token_ids: &[u32],
        token_io: &mut Q1TokenIoSession,
        limit: usize,
    ) -> Result<(u64, Q1PromptPrefillReceipt), String> {
        if token_ids.is_empty() || token_ids.len() > limit {
            return Err(format!(
                "qwen35_q1_prompt_matrix_rows_invalid:{}",
                token_ids.len()
            ));
        }
        self.prefill_arena.ensure_body(
            token_ids.len(),
            self.prefill_capacity_rows,
            HIDDEN_SIZE,
            PREFILL_ATTENTION_INPUT_SIZE,
            ATTENTION_CORE_SIZE,
            "qwen35_q1_modular_prefill",
        )?;
        let pointers = self
            .prefill_arena
            .body_pointers("qwen35_q1_modular_prefill")?;
        let current_address = pointers.current as usize as u64;
        let receipt = token_io.publish_prompt_tokens(token_ids, current_address)?;
        Ok((current_address, receipt))
    }

    pub fn materialize_prompt_matrix_for_validation(
        &mut self,
        token_ids: &[u32],
        token_io: &mut Q1TokenIoSession,
    ) -> Result<Vec<f32>, String> {
        let (address, _) = self.publish_prompt_matrix(token_ids, token_io)?;
        token_io.materialize_hidden_rows_for_validation(address, token_ids.len())
    }

    pub fn materialize_first_block_attention_projection_for_validation(
        &mut self,
        token_ids: &[u32],
        token_io: &mut Q1TokenIoSession,
    ) -> Result<Vec<f32>, String> {
        let (input_address, _) = self.publish_prompt_matrix(token_ids, token_io)?;
        let pointers = self
            .prefill_arena
            .body_pointers("qwen35_q1_modular_prefill")?;
        let normalized_address = pointers.attention_norm as usize as u64;
        let output_address = pointers.attention_input as usize as u64;
        let output_device_address = self.body.execute_first_block_for_validation(
            0,
            |call| unsafe {
                q1_q8_ffn_runtime::execute_first_block_attention_projection_batch_for_validation(
                    call,
                    token_ids.len(),
                    input_address,
                    normalized_address,
                    token_ids.len() * HIDDEN_SIZE,
                    output_address,
                    pointers.attention_input_capacity_values,
                )
            },
        )?;
        let values = token_ids
            .len()
            .checked_mul(PREFILL_ATTENTION_INPUT_SIZE)
            .ok_or_else(|| "qwen35_q1_prefill_projection_values_overflow".to_string())?;
        token_io.materialize_f32_values_for_validation(
            output_device_address,
            values,
            "qwen35_q1_modular_prefill.attention_projection",
        )
    }

    pub fn materialize_first_block_attention_projection_row_for_validation(
        &mut self,
        token_ids: &[u32],
        row: usize,
        token_io: &mut Q1TokenIoSession,
    ) -> Result<Vec<f32>, String> {
        if row >= token_ids.len() {
            return Err(format!(
                "qwen35_q1_prefill_projection_row_oob:{row}>={}",
                token_ids.len()
            ));
        }
        let (input_address, _) = self.publish_prompt_matrix(token_ids, token_io)?;
        let row_bytes = row
            .checked_mul(HIDDEN_SIZE)
            .and_then(|values| values.checked_mul(size_of::<f32>()))
            .ok_or_else(|| "qwen35_q1_prefill_projection_row_offset_overflow".to_string())?;
        let row_input_address = input_address
            .checked_add(row_bytes as u64)
            .ok_or_else(|| "qwen35_q1_prefill_projection_row_address_overflow".to_string())?;
        let pointers = self
            .prefill_arena
            .body_pointers("qwen35_q1_modular_prefill")?;
        let normalized_address = pointers.attention_norm as usize as u64;
        let output_address = pointers.attention_input as usize as u64;
        let output_device_address = self.body.execute_first_block_for_validation(
            0,
            |call| unsafe {
                q1_q8_ffn_runtime::execute_first_block_attention_projection_batch_for_validation(
                    call,
                    1,
                    row_input_address,
                    normalized_address,
                    HIDDEN_SIZE,
                    output_address,
                    pointers.attention_input_capacity_values,
                )
            },
        )?;
        token_io.materialize_f32_values_for_validation(
            output_device_address,
            PREFILL_ATTENTION_INPUT_SIZE,
            "qwen35_q1_modular_prefill.attention_projection_row",
        )
    }

    pub fn materialize_first_block_linear_core_for_validation(
        &mut self,
        token_ids: &[u32],
        token_io: &mut Q1TokenIoSession,
    ) -> Result<Vec<f32>, String> {
        let (input_address, _) = self.publish_prompt_matrix(token_ids, token_io)?;
        let pointers = self
            .prefill_arena
            .body_pointers("qwen35_q1_modular_prefill")?;
        let core_device_address =
            self.body
                .execute_first_block_for_validation(0, |call| unsafe {
                    q1_q8_ffn_runtime::execute_first_block_linear_core_batch_for_validation(
                        call,
                        token_ids.len(),
                        input_address,
                        pointers.attention_norm as usize as u64,
                        token_ids.len() * HIDDEN_SIZE,
                        pointers.attention_input as usize as u64,
                        pointers.attention_input_capacity_values,
                        pointers.attention_work as usize as u64,
                        pointers.attention_work_capacity_values,
                        pointers.attention_core as usize as u64,
                        pointers.attention_core_capacity_values,
                    )
                })?;
        let values = token_ids
            .len()
            .checked_mul(ATTENTION_CORE_SIZE)
            .ok_or_else(|| "qwen35_q1_prefill_linear_core_values_overflow".to_string())?;
        token_io.materialize_f32_values_for_validation(
            core_device_address,
            values,
            "qwen35_q1_modular_prefill.linear_core",
        )
    }

    pub fn materialize_first_block_linear_core_rows_sequential_for_validation(
        &mut self,
        token_ids: &[u32],
        token_io: &mut Q1TokenIoSession,
    ) -> Result<Vec<f32>, String> {
        let (input_address, _) = self.publish_prompt_matrix(token_ids, token_io)?;
        let pointers = self
            .prefill_arena
            .body_pointers("qwen35_q1_modular_prefill")?;
        let mut result = Vec::with_capacity(token_ids.len() * ATTENTION_CORE_SIZE);
        for row in 0..token_ids.len() {
            let row_bytes = row
                .checked_mul(HIDDEN_SIZE)
                .and_then(|values| values.checked_mul(size_of::<f32>()))
                .ok_or_else(|| "qwen35_q1_prefill_linear_row_offset_overflow".to_string())?;
            let row_input_address = input_address
                .checked_add(row_bytes as u64)
                .ok_or_else(|| "qwen35_q1_prefill_linear_row_address_overflow".to_string())?;
            let core_device_address =
                self.body
                    .execute_first_block_for_validation(row as u64, |call| unsafe {
                        q1_q8_ffn_runtime::execute_first_block_linear_core_batch_for_validation(
                            call,
                            1,
                            row_input_address,
                            pointers.attention_norm as usize as u64,
                            HIDDEN_SIZE,
                            pointers.attention_input as usize as u64,
                            pointers.attention_input_capacity_values,
                            pointers.attention_work as usize as u64,
                            pointers.attention_work_capacity_values,
                            pointers.attention_core as usize as u64,
                            pointers.attention_core_capacity_values,
                        )
                    })?;
            result.extend(token_io.materialize_f32_values_for_validation(
                core_device_address,
                ATTENTION_CORE_SIZE,
                "qwen35_q1_modular_prefill.linear_core_rows_kernel_row",
            )?);
        }
        Ok(result)
    }

    pub fn materialize_first_linear_block_for_validation(
        &mut self,
        token_ids: &[u32],
        token_io: &mut Q1TokenIoSession,
    ) -> Result<Vec<f32>, String> {
        let (input_address, _) = self.publish_prompt_matrix(token_ids, token_io)?;
        self.prefill_arena.ensure_tail(
            token_ids.len(),
            QWEN35_Q1_PREFILL_MAX_ROWS,
            HIDDEN_SIZE,
            INTERMEDIATE_SIZE,
            "qwen35_q1_modular_prefill",
        )?;
        let body = self
            .prefill_arena
            .body_pointers("qwen35_q1_modular_prefill")?;
        let tail = self
            .prefill_arena
            .tail_pointers(0, "qwen35_q1_modular_prefill")?;
        let hidden_capacity_values = tail
            .capacity_rows
            .checked_mul(HIDDEN_SIZE)
            .ok_or_else(|| "qwen35_q1_prefill_hidden_capacity_overflow".to_string())?;
        let gate_up_capacity_values = tail
            .capacity_rows
            .checked_mul(2 * INTERMEDIATE_SIZE)
            .ok_or_else(|| "qwen35_q1_prefill_gate_up_capacity_overflow".to_string())?;
        let output_device_address =
            self.body
                .execute_first_block_for_validation(0, |call| unsafe {
                    q1_q8_ffn_runtime::execute_linear_block_exact_prefill_batch_for_validation(
                        call,
                        0,
                        token_ids.len(),
                        q1_q8_ffn_runtime::Q1PromptBlockBuffers {
                            input_device_address: input_address,
                            normalized_device_address: body.attention_norm as usize as u64,
                            normalized_capacity_values: body.capacity_rows * HIDDEN_SIZE,
                            projection_device_address: body.attention_input as usize as u64,
                            projection_capacity_values: body.attention_input_capacity_values,
                            work_device_address: body.attention_work as usize as u64,
                            work_capacity_values: body.attention_work_capacity_values,
                            core_device_address: body.attention_core as usize as u64,
                            core_capacity_values: body.attention_core_capacity_values,
                            mixer_after_device_address: tail.mixer_after as usize as u64,
                            mixer_after_capacity_values: hidden_capacity_values,
                            ffn_input_device_address: tail.ffn_input as usize as u64,
                            ffn_input_capacity_values: hidden_capacity_values,
                            gate_up_device_address: tail.gate_up as usize as u64,
                            gate_up_capacity_values,
                            output_device_address: tail.output as usize as u64,
                            output_capacity_values: hidden_capacity_values,
                        },
                    )
                })?;
        let values = token_ids
            .len()
            .checked_mul(HIDDEN_SIZE)
            .ok_or_else(|| "qwen35_q1_prefill_linear_block_values_overflow".to_string())?;
        token_io.materialize_f32_values_for_validation(
            output_device_address,
            values,
            "qwen35_q1_modular_prefill.linear_block",
        )
    }

    pub fn materialize_first_block_ssm_output_for_validation(
        &mut self,
        token_ids: &[u32],
        token_io: &mut Q1TokenIoSession,
    ) -> Result<Vec<f32>, String> {
        let rows = token_ids.len();
        let (input_address, _) = self.publish_prompt_matrix(token_ids, token_io)?;
        self.prefill_arena.ensure_tail(
            rows,
            QWEN35_Q1_PREFILL_MAX_ROWS,
            HIDDEN_SIZE,
            INTERMEDIATE_SIZE,
            "qwen35_q1_modular_prefill",
        )?;
        let body = self
            .prefill_arena
            .body_pointers("qwen35_q1_modular_prefill")?;
        let tail = self
            .prefill_arena
            .tail_pointers(0, "qwen35_q1_modular_prefill")?;
        let hidden_capacity_values = tail
            .capacity_rows
            .checked_mul(HIDDEN_SIZE)
            .ok_or_else(|| "qwen35_q1_prefill_ssm_output_capacity_overflow".to_string())?;
        let output_device_address =
            self.body
                .execute_first_block_for_validation(0, |call| unsafe {
                    q1_q8_ffn_runtime::execute_first_block_ssm_output_batch_for_validation(
                        call,
                        rows,
                        q1_q8_ffn_runtime::Q1PromptBlockBuffers {
                            input_device_address: input_address,
                            normalized_device_address: body.attention_norm as usize as u64,
                            normalized_capacity_values: body.capacity_rows * HIDDEN_SIZE,
                            projection_device_address: body.attention_input as usize as u64,
                            projection_capacity_values: body.attention_input_capacity_values,
                            work_device_address: body.attention_work as usize as u64,
                            work_capacity_values: body.attention_work_capacity_values,
                            core_device_address: body.attention_core as usize as u64,
                            core_capacity_values: body.attention_core_capacity_values,
                            mixer_after_device_address: tail.mixer_after as usize as u64,
                            mixer_after_capacity_values: hidden_capacity_values,
                            ffn_input_device_address: 0,
                            ffn_input_capacity_values: 0,
                            gate_up_device_address: 0,
                            gate_up_capacity_values: 0,
                            output_device_address: 0,
                            output_capacity_values: 0,
                        },
                    )
                })?;
        token_io.materialize_f32_values_for_validation(
            output_device_address,
            rows * HIDDEN_SIZE,
            "qwen35_q1_modular_prefill.ssm_output",
        )
    }

    pub fn materialize_first_linear_block_stages_for_validation(
        &mut self,
        token_ids: &[u32],
        token_io: &mut Q1TokenIoSession,
    ) -> Result<Qwen35Q1FirstLinearBlockStages, String> {
        let rows = token_ids.len();
        let (input_address, _) = self.publish_prompt_matrix(token_ids, token_io)?;
        self.prefill_arena.ensure_tail(
            rows,
            QWEN35_Q1_PREFILL_MAX_ROWS,
            HIDDEN_SIZE,
            INTERMEDIATE_SIZE,
            "qwen35_q1_modular_prefill",
        )?;
        let body = self
            .prefill_arena
            .body_pointers("qwen35_q1_modular_prefill")?;
        let tail = self
            .prefill_arena
            .tail_pointers(0, "qwen35_q1_modular_prefill")?;
        let hidden_capacity_values = tail
            .capacity_rows
            .checked_mul(HIDDEN_SIZE)
            .ok_or_else(|| "qwen35_q1_prefill_hidden_capacity_overflow".to_string())?;
        let gate_up_capacity_values = tail
            .capacity_rows
            .checked_mul(2 * INTERMEDIATE_SIZE)
            .ok_or_else(|| "qwen35_q1_prefill_gate_up_capacity_overflow".to_string())?;
        let buffers = q1_q8_ffn_runtime::Q1PromptBlockBuffers {
            input_device_address: input_address,
            normalized_device_address: body.attention_norm as usize as u64,
            normalized_capacity_values: body.capacity_rows * HIDDEN_SIZE,
            projection_device_address: body.attention_input as usize as u64,
            projection_capacity_values: body.attention_input_capacity_values,
            work_device_address: body.attention_work as usize as u64,
            work_capacity_values: body.attention_work_capacity_values,
            core_device_address: body.attention_core as usize as u64,
            core_capacity_values: body.attention_core_capacity_values,
            mixer_after_device_address: tail.mixer_after as usize as u64,
            mixer_after_capacity_values: hidden_capacity_values,
            ffn_input_device_address: tail.ffn_input as usize as u64,
            ffn_input_capacity_values: hidden_capacity_values,
            gate_up_device_address: tail.gate_up as usize as u64,
            gate_up_capacity_values,
            output_device_address: tail.output as usize as u64,
            output_capacity_values: hidden_capacity_values,
        };
        let output_device_address =
            self.body
                .execute_first_block_for_validation(0, |call| unsafe {
                    q1_q8_ffn_runtime::execute_linear_block_exact_prefill_batch_for_validation(
                        call, 0, rows, buffers,
                    )
                })?;
        if output_device_address != buffers.output_device_address {
            return Err(format!(
                "qwen35_q1_prefill_stage_output_address:{}!={}",
                output_device_address, buffers.output_device_address
            ));
        }

        let materialize = |address, values, label| {
            token_io.materialize_f32_values_for_validation(address, values, label)
        };
        Ok(Qwen35Q1FirstLinearBlockStages {
            normalized: materialize(
                buffers.normalized_device_address,
                rows * HIDDEN_SIZE,
                "qwen35_q1_modular_prefill.stage.normalized",
            )?,
            projection: materialize(
                buffers.projection_device_address,
                rows * PREFILL_ATTENTION_INPUT_SIZE,
                "qwen35_q1_modular_prefill.stage.projection",
            )?,
            work: materialize(
                buffers.work_device_address,
                rows * LINEAR_QKV_SIZE,
                "qwen35_q1_modular_prefill.stage.work",
            )?,
            core: materialize(
                buffers.core_device_address,
                rows * ATTENTION_CORE_SIZE,
                "qwen35_q1_modular_prefill.stage.core",
            )?,
            mixer_after: materialize(
                buffers.mixer_after_device_address,
                rows * HIDDEN_SIZE,
                "qwen35_q1_modular_prefill.stage.mixer_after",
            )?,
            ffn_input: materialize(
                buffers.ffn_input_device_address,
                rows * HIDDEN_SIZE,
                "qwen35_q1_modular_prefill.stage.ffn_input",
            )?,
            gate_up: materialize(
                buffers.gate_up_device_address,
                rows * 2 * INTERMEDIATE_SIZE,
                "qwen35_q1_modular_prefill.stage.gate_up",
            )?,
            output: materialize(
                buffers.output_device_address,
                rows * HIDDEN_SIZE,
                "qwen35_q1_modular_prefill.stage.output",
            )?,
        })
    }

    pub fn materialize_first_linear_block_rows_sequential_for_validation(
        &mut self,
        token_ids: &[u32],
        token_io: &mut Q1TokenIoSession,
    ) -> Result<Vec<f32>, String> {
        let (input_address, _) = self.publish_prompt_matrix(token_ids, token_io)?;
        self.prefill_arena.ensure_tail(
            token_ids.len(),
            QWEN35_Q1_PREFILL_MAX_ROWS,
            HIDDEN_SIZE,
            INTERMEDIATE_SIZE,
            "qwen35_q1_modular_prefill",
        )?;
        let body = self
            .prefill_arena
            .body_pointers("qwen35_q1_modular_prefill")?;
        let tail = self
            .prefill_arena
            .tail_pointers(0, "qwen35_q1_modular_prefill")?;
        let hidden_capacity_values = tail
            .capacity_rows
            .checked_mul(HIDDEN_SIZE)
            .ok_or_else(|| "qwen35_q1_prefill_hidden_capacity_overflow".to_string())?;
        let gate_up_capacity_values = tail
            .capacity_rows
            .checked_mul(2 * INTERMEDIATE_SIZE)
            .ok_or_else(|| "qwen35_q1_prefill_gate_up_capacity_overflow".to_string())?;
        let mut result = Vec::with_capacity(token_ids.len() * HIDDEN_SIZE);
        for row in 0..token_ids.len() {
            let row_bytes = row
                .checked_mul(HIDDEN_SIZE)
                .and_then(|values| values.checked_mul(size_of::<f32>()))
                .ok_or_else(|| "qwen35_q1_prefill_linear_block_row_overflow".to_string())?;
            let row_input_address = input_address
                .checked_add(row_bytes as u64)
                .ok_or_else(|| "qwen35_q1_prefill_linear_block_row_address_overflow".to_string())?;
            let output_device_address =
                self.body
                    .execute_first_block_for_validation(row as u64, |call| unsafe {
                        q1_q8_ffn_runtime::execute_linear_block_exact_prefill_batch_for_validation(
                            call,
                            0,
                            1,
                            q1_q8_ffn_runtime::Q1PromptBlockBuffers {
                                input_device_address: row_input_address,
                                normalized_device_address: body.attention_norm as usize as u64,
                                normalized_capacity_values: body.capacity_rows * HIDDEN_SIZE,
                                projection_device_address: body.attention_input as usize as u64,
                                projection_capacity_values: body.attention_input_capacity_values,
                                work_device_address: body.attention_work as usize as u64,
                                work_capacity_values: body.attention_work_capacity_values,
                                core_device_address: body.attention_core as usize as u64,
                                core_capacity_values: body.attention_core_capacity_values,
                                mixer_after_device_address: tail.mixer_after as usize as u64,
                                mixer_after_capacity_values: hidden_capacity_values,
                                ffn_input_device_address: tail.ffn_input as usize as u64,
                                ffn_input_capacity_values: hidden_capacity_values,
                                gate_up_device_address: tail.gate_up as usize as u64,
                                gate_up_capacity_values,
                                output_device_address: tail.output as usize as u64,
                                output_capacity_values: hidden_capacity_values,
                            },
                        )
                    })?;
            result.extend(token_io.materialize_f32_values_for_validation(
                output_device_address,
                HIDDEN_SIZE,
                "qwen35_q1_modular_prefill.linear_block_rows_kernel_row",
            )?);
        }
        Ok(result)
    }

    pub fn materialize_first_linear_island_for_validation(
        &mut self,
        token_ids: &[u32],
        token_io: &mut Q1TokenIoSession,
    ) -> Result<Vec<f32>, String> {
        let (mut input_address, _) = self.publish_prompt_matrix(token_ids, token_io)?;
        self.prefill_arena.ensure_tail(
            token_ids.len(),
            QWEN35_Q1_PREFILL_MAX_ROWS,
            HIDDEN_SIZE,
            INTERMEDIATE_SIZE,
            "qwen35_q1_modular_prefill",
        )?;
        let body = self
            .prefill_arena
            .body_pointers("qwen35_q1_modular_prefill")?;
        for block_ordinal in 0..FIRST_LINEAR_ISLAND_BLOCKS {
            let tail = self
                .prefill_arena
                .tail_pointers(block_ordinal, "qwen35_q1_modular_prefill")?;
            let hidden_capacity_values = tail
                .capacity_rows
                .checked_mul(HIDDEN_SIZE)
                .ok_or_else(|| "qwen35_q1_prefill_hidden_capacity_overflow".to_string())?;
            let gate_up_capacity_values = tail
                .capacity_rows
                .checked_mul(2 * INTERMEDIATE_SIZE)
                .ok_or_else(|| "qwen35_q1_prefill_gate_up_capacity_overflow".to_string())?;
            input_address = self
                .body
                .execute_first_block_for_validation(0, |call| unsafe {
                    q1_q8_ffn_runtime::execute_linear_block_exact_prefill_batch_for_validation(
                        call,
                        block_ordinal,
                        token_ids.len(),
                        q1_q8_ffn_runtime::Q1PromptBlockBuffers {
                            input_device_address: input_address,
                            normalized_device_address: body.attention_norm as usize as u64,
                            normalized_capacity_values: body.capacity_rows * HIDDEN_SIZE,
                            projection_device_address: body.attention_input as usize as u64,
                            projection_capacity_values: body.attention_input_capacity_values,
                            work_device_address: body.attention_work as usize as u64,
                            work_capacity_values: body.attention_work_capacity_values,
                            core_device_address: body.attention_core as usize as u64,
                            core_capacity_values: body.attention_core_capacity_values,
                            mixer_after_device_address: tail.mixer_after as usize as u64,
                            mixer_after_capacity_values: hidden_capacity_values,
                            ffn_input_device_address: tail.ffn_input as usize as u64,
                            ffn_input_capacity_values: hidden_capacity_values,
                            gate_up_device_address: tail.gate_up as usize as u64,
                            gate_up_capacity_values,
                            output_device_address: tail.output as usize as u64,
                            output_capacity_values: hidden_capacity_values,
                        },
                    )
                })?;
        }
        let values = token_ids
            .len()
            .checked_mul(HIDDEN_SIZE)
            .ok_or_else(|| "qwen35_q1_prefill_linear_island_values_overflow".to_string())?;
        token_io.materialize_f32_values_for_validation(
            input_address,
            values,
            "qwen35_q1_modular_prefill.linear_island",
        )
    }

    pub fn materialize_first_linear_island_rows_sequential_for_validation(
        &mut self,
        token_ids: &[u32],
        token_io: &mut Q1TokenIoSession,
    ) -> Result<Vec<f32>, String> {
        let (prompt_address, _) = self.publish_prompt_matrix(token_ids, token_io)?;
        self.prefill_arena.ensure_tail(
            token_ids.len(),
            QWEN35_Q1_PREFILL_MAX_ROWS,
            HIDDEN_SIZE,
            INTERMEDIATE_SIZE,
            "qwen35_q1_modular_prefill",
        )?;
        let body = self
            .prefill_arena
            .body_pointers("qwen35_q1_modular_prefill")?;
        let mut result = Vec::with_capacity(token_ids.len() * HIDDEN_SIZE);
        for row in 0..token_ids.len() {
            let row_bytes = row
                .checked_mul(HIDDEN_SIZE)
                .and_then(|values| values.checked_mul(size_of::<f32>()))
                .ok_or_else(|| "qwen35_q1_prefill_linear_island_row_overflow".to_string())?;
            let mut input_address =
                prompt_address
                    .checked_add(row_bytes as u64)
                    .ok_or_else(|| {
                        "qwen35_q1_prefill_linear_island_row_address_overflow".to_string()
                    })?;
            for block_ordinal in 0..FIRST_LINEAR_ISLAND_BLOCKS {
                let tail = self
                    .prefill_arena
                    .tail_pointers(block_ordinal, "qwen35_q1_modular_prefill")?;
                let hidden_capacity_values = tail
                    .capacity_rows
                    .checked_mul(HIDDEN_SIZE)
                    .ok_or_else(|| "qwen35_q1_prefill_hidden_capacity_overflow".to_string())?;
                let gate_up_capacity_values = tail
                    .capacity_rows
                    .checked_mul(2 * INTERMEDIATE_SIZE)
                    .ok_or_else(|| "qwen35_q1_prefill_gate_up_capacity_overflow".to_string())?;
                input_address = self.body.execute_first_block_for_validation(
                    row as u64,
                    |call| unsafe {
                        q1_q8_ffn_runtime::execute_linear_block_exact_prefill_batch_for_validation(
                            call,
                            block_ordinal,
                            1,
                            q1_q8_ffn_runtime::Q1PromptBlockBuffers {
                                input_device_address: input_address,
                                normalized_device_address: body.attention_norm as usize as u64,
                                normalized_capacity_values: body.capacity_rows * HIDDEN_SIZE,
                                projection_device_address: body.attention_input as usize as u64,
                                projection_capacity_values: body.attention_input_capacity_values,
                                work_device_address: body.attention_work as usize as u64,
                                work_capacity_values: body.attention_work_capacity_values,
                                core_device_address: body.attention_core as usize as u64,
                                core_capacity_values: body.attention_core_capacity_values,
                                mixer_after_device_address: tail.mixer_after as usize as u64,
                                mixer_after_capacity_values: hidden_capacity_values,
                                ffn_input_device_address: tail.ffn_input as usize as u64,
                                ffn_input_capacity_values: hidden_capacity_values,
                                gate_up_device_address: tail.gate_up as usize as u64,
                                gate_up_capacity_values,
                                output_device_address: tail.output as usize as u64,
                                output_capacity_values: hidden_capacity_values,
                            },
                        )
                    },
                )?;
            }
            result.extend(token_io.materialize_f32_values_for_validation(
                input_address,
                HIDDEN_SIZE,
                "qwen35_q1_modular_prefill.linear_island_rows_kernel_row",
            )?);
        }
        Ok(result)
    }

    pub fn materialize_first_full_block_for_validation(
        &mut self,
        token_ids: &[u32],
        token_io: &mut Q1TokenIoSession,
    ) -> Result<Vec<f32>, String> {
        let (input_address, _) = self.publish_prompt_matrix(token_ids, token_io)?;
        self.prefill_arena.ensure_tail(
            token_ids.len(),
            QWEN35_Q1_PREFILL_MAX_ROWS,
            HIDDEN_SIZE,
            INTERMEDIATE_SIZE,
            "qwen35_q1_modular_prefill",
        )?;
        let body = self
            .prefill_arena
            .body_pointers("qwen35_q1_modular_prefill")?;
        let tail = self
            .prefill_arena
            .tail_pointers(FIRST_FULL_BLOCK_ORDINAL, "qwen35_q1_modular_prefill")?;
        let hidden_capacity_values = tail
            .capacity_rows
            .checked_mul(HIDDEN_SIZE)
            .ok_or_else(|| "qwen35_q1_prefill_hidden_capacity_overflow".to_string())?;
        let gate_up_capacity_values = tail
            .capacity_rows
            .checked_mul(2 * INTERMEDIATE_SIZE)
            .ok_or_else(|| "qwen35_q1_prefill_gate_up_capacity_overflow".to_string())?;
        let output_device_address =
            self.body
                .execute_first_block_for_validation(0, |call| unsafe {
                    q1_q8_ffn_runtime::execute_full_block_exact_prefill_batch_for_validation(
                        call,
                        FIRST_FULL_BLOCK_ORDINAL,
                        token_ids.len(),
                        q1_q8_ffn_runtime::Q1PromptBlockBuffers {
                            input_device_address: input_address,
                            normalized_device_address: body.attention_norm as usize as u64,
                            normalized_capacity_values: body.capacity_rows * HIDDEN_SIZE,
                            projection_device_address: body.attention_input as usize as u64,
                            projection_capacity_values: body.attention_input_capacity_values,
                            work_device_address: body.attention_work as usize as u64,
                            work_capacity_values: body.attention_work_capacity_values,
                            core_device_address: body.attention_core as usize as u64,
                            core_capacity_values: body.attention_core_capacity_values,
                            mixer_after_device_address: tail.mixer_after as usize as u64,
                            mixer_after_capacity_values: hidden_capacity_values,
                            ffn_input_device_address: tail.ffn_input as usize as u64,
                            ffn_input_capacity_values: hidden_capacity_values,
                            gate_up_device_address: tail.gate_up as usize as u64,
                            gate_up_capacity_values,
                            output_device_address: tail.output as usize as u64,
                            output_capacity_values: hidden_capacity_values,
                        },
                    )
                })?;
        let values = token_ids
            .len()
            .checked_mul(HIDDEN_SIZE)
            .ok_or_else(|| "qwen35_q1_prefill_full_block_values_overflow".to_string())?;
        token_io.materialize_f32_values_for_validation(
            output_device_address,
            values,
            "qwen35_q1_modular_prefill.full_block",
        )
    }

    pub fn materialize_first_full_block_rows_sequential_for_validation(
        &mut self,
        token_ids: &[u32],
        token_io: &mut Q1TokenIoSession,
    ) -> Result<Vec<f32>, String> {
        let (prompt_address, _) = self.publish_prompt_matrix(token_ids, token_io)?;
        self.prefill_arena.ensure_tail(
            token_ids.len(),
            QWEN35_Q1_PREFILL_MAX_ROWS,
            HIDDEN_SIZE,
            INTERMEDIATE_SIZE,
            "qwen35_q1_modular_prefill",
        )?;
        let body = self
            .prefill_arena
            .body_pointers("qwen35_q1_modular_prefill")?;
        let tail = self
            .prefill_arena
            .tail_pointers(FIRST_FULL_BLOCK_ORDINAL, "qwen35_q1_modular_prefill")?;
        let hidden_capacity_values = tail
            .capacity_rows
            .checked_mul(HIDDEN_SIZE)
            .ok_or_else(|| "qwen35_q1_prefill_hidden_capacity_overflow".to_string())?;
        let gate_up_capacity_values = tail
            .capacity_rows
            .checked_mul(2 * INTERMEDIATE_SIZE)
            .ok_or_else(|| "qwen35_q1_prefill_gate_up_capacity_overflow".to_string())?;
        let mut result = Vec::with_capacity(token_ids.len() * HIDDEN_SIZE);
        for row in 0..token_ids.len() {
            let row_bytes = row
                .checked_mul(HIDDEN_SIZE)
                .and_then(|values| values.checked_mul(size_of::<f32>()))
                .ok_or_else(|| "qwen35_q1_prefill_full_block_row_overflow".to_string())?;
            let row_input_address = prompt_address
                .checked_add(row_bytes as u64)
                .ok_or_else(|| "qwen35_q1_prefill_full_block_row_address_overflow".to_string())?;
            let output_device_address =
                self.body
                    .execute_first_block_for_validation(row as u64, |call| unsafe {
                        q1_q8_ffn_runtime::execute_full_block_exact_prefill_batch_for_validation(
                            call,
                            FIRST_FULL_BLOCK_ORDINAL,
                            1,
                            q1_q8_ffn_runtime::Q1PromptBlockBuffers {
                                input_device_address: row_input_address,
                                normalized_device_address: body.attention_norm as usize as u64,
                                normalized_capacity_values: body.capacity_rows * HIDDEN_SIZE,
                                projection_device_address: body.attention_input as usize as u64,
                                projection_capacity_values: body.attention_input_capacity_values,
                                work_device_address: body.attention_work as usize as u64,
                                work_capacity_values: body.attention_work_capacity_values,
                                core_device_address: body.attention_core as usize as u64,
                                core_capacity_values: body.attention_core_capacity_values,
                                mixer_after_device_address: tail.mixer_after as usize as u64,
                                mixer_after_capacity_values: hidden_capacity_values,
                                ffn_input_device_address: tail.ffn_input as usize as u64,
                                ffn_input_capacity_values: hidden_capacity_values,
                                gate_up_device_address: tail.gate_up as usize as u64,
                                gate_up_capacity_values,
                                output_device_address: tail.output as usize as u64,
                                output_capacity_values: hidden_capacity_values,
                            },
                        )
                    })?;
            result.extend(token_io.materialize_f32_values_for_validation(
                output_device_address,
                HIDDEN_SIZE,
                "qwen35_q1_modular_prefill.full_block_rows_kernel_row",
            )?);
        }
        Ok(result)
    }

    pub fn materialize_first_hybrid_prefix_for_validation(
        &mut self,
        token_ids: &[u32],
        token_io: &mut Q1TokenIoSession,
    ) -> Result<Vec<f32>, String> {
        let (mut input_address, _) = self.publish_prompt_matrix(token_ids, token_io)?;
        self.prefill_arena.ensure_tail(
            token_ids.len(),
            QWEN35_Q1_PREFILL_MAX_ROWS,
            HIDDEN_SIZE,
            INTERMEDIATE_SIZE,
            "qwen35_q1_modular_prefill",
        )?;
        let body = self
            .prefill_arena
            .body_pointers("qwen35_q1_modular_prefill")?;
        for block_ordinal in 0..FIRST_LINEAR_ISLAND_BLOCKS {
            let tail = self
                .prefill_arena
                .tail_pointers(block_ordinal, "qwen35_q1_modular_prefill")?;
            let buffers = prompt_block_buffers(input_address, body, tail)?;
            input_address = self
                .body
                .execute_first_block_for_validation(0, |call| unsafe {
                    q1_q8_ffn_runtime::execute_linear_block_exact_prefill_batch_for_validation(
                        call,
                        block_ordinal,
                        token_ids.len(),
                        buffers,
                    )
                })?;
        }
        let tail = self
            .prefill_arena
            .tail_pointers(FIRST_FULL_BLOCK_ORDINAL, "qwen35_q1_modular_prefill")?;
        let buffers = prompt_block_buffers(input_address, body, tail)?;
        input_address = self
            .body
            .execute_first_block_for_validation(0, |call| unsafe {
                q1_q8_ffn_runtime::execute_full_block_exact_prefill_batch_for_validation(
                    call,
                    FIRST_FULL_BLOCK_ORDINAL,
                    token_ids.len(),
                    buffers,
                )
            })?;
        let values = token_ids
            .len()
            .checked_mul(HIDDEN_SIZE)
            .ok_or_else(|| "qwen35_q1_prefill_hybrid_prefix_values_overflow".to_string())?;
        token_io.materialize_f32_values_for_validation(
            input_address,
            values,
            "qwen35_q1_modular_prefill.hybrid_prefix",
        )
    }

    pub fn materialize_first_hybrid_prefix_rows_sequential_for_validation(
        &mut self,
        token_ids: &[u32],
        token_io: &mut Q1TokenIoSession,
    ) -> Result<Vec<f32>, String> {
        let (prompt_address, _) = self.publish_prompt_matrix(token_ids, token_io)?;
        self.prefill_arena.ensure_tail(
            token_ids.len(),
            QWEN35_Q1_PREFILL_MAX_ROWS,
            HIDDEN_SIZE,
            INTERMEDIATE_SIZE,
            "qwen35_q1_modular_prefill",
        )?;
        let body = self
            .prefill_arena
            .body_pointers("qwen35_q1_modular_prefill")?;
        let mut result = Vec::with_capacity(token_ids.len() * HIDDEN_SIZE);
        for row in 0..token_ids.len() {
            let row_bytes = row
                .checked_mul(HIDDEN_SIZE)
                .and_then(|values| values.checked_mul(size_of::<f32>()))
                .ok_or_else(|| "qwen35_q1_prefill_hybrid_prefix_row_overflow".to_string())?;
            let mut input_address =
                prompt_address
                    .checked_add(row_bytes as u64)
                    .ok_or_else(|| {
                        "qwen35_q1_prefill_hybrid_prefix_row_address_overflow".to_string()
                    })?;
            for block_ordinal in 0..FIRST_LINEAR_ISLAND_BLOCKS {
                let tail = self
                    .prefill_arena
                    .tail_pointers(block_ordinal, "qwen35_q1_modular_prefill")?;
                let buffers = prompt_block_buffers(input_address, body, tail)?;
                input_address = self.body.execute_first_block_for_validation(
                    row as u64,
                    |call| unsafe {
                        q1_q8_ffn_runtime::execute_linear_block_exact_prefill_batch_for_validation(
                            call,
                            block_ordinal,
                            1,
                            buffers,
                        )
                    },
                )?;
            }
            let tail = self
                .prefill_arena
                .tail_pointers(FIRST_FULL_BLOCK_ORDINAL, "qwen35_q1_modular_prefill")?;
            let buffers = prompt_block_buffers(input_address, body, tail)?;
            input_address =
                self.body
                    .execute_first_block_for_validation(row as u64, |call| unsafe {
                        q1_q8_ffn_runtime::execute_full_block_exact_prefill_batch_for_validation(
                            call,
                            FIRST_FULL_BLOCK_ORDINAL,
                            1,
                            buffers,
                        )
                    })?;
            result.extend(token_io.materialize_f32_values_for_validation(
                input_address,
                HIDDEN_SIZE,
                "qwen35_q1_modular_prefill.hybrid_prefix_rows_kernel_row",
            )?);
        }
        Ok(result)
    }

    pub fn materialize_full_prompt_body_for_validation(
        &mut self,
        token_ids: &[u32],
        token_io: &mut Q1TokenIoSession,
    ) -> Result<Vec<f32>, String> {
        let (mut input_address, _) = self.publish_prompt_matrix(token_ids, token_io)?;
        self.prefill_arena.ensure_tail(
            token_ids.len(),
            QWEN35_Q1_PREFILL_MAX_ROWS,
            HIDDEN_SIZE,
            INTERMEDIATE_SIZE,
            "qwen35_q1_modular_prefill",
        )?;
        let body = self
            .prefill_arena
            .body_pointers("qwen35_q1_modular_prefill")?;
        for block_ordinal in 0..Q1_TOKEN_BODY_BLOCK_COUNT as usize {
            let block_kind = self.body.block_kind(block_ordinal)?;
            let tail = self
                .prefill_arena
                .tail_pointers(block_ordinal, "qwen35_q1_modular_prefill")?;
            let buffers = prompt_block_buffers(input_address, body, tail)?;
            input_address =
                self.body
                    .execute_first_block_for_validation(0, |call| unsafe {
                        match block_kind {
                            Q1_TOKEN_BODY_BLOCK_KIND_LINEAR => {
                                q1_q8_ffn_runtime::execute_linear_block_exact_prefill_batch_for_validation(
                                    call,
                                    block_ordinal,
                                    token_ids.len(),
                                    buffers,
                                )
                            }
                            Q1_TOKEN_BODY_BLOCK_KIND_FULL => {
                                q1_q8_ffn_runtime::execute_full_block_exact_prefill_batch_for_validation(
                                    call,
                                    block_ordinal,
                                    token_ids.len(),
                                    buffers,
                                )
                            }
                            other => Err(format!(
                                "qwen35_q1_prefill_block_kind_invalid:b{block_ordinal}:{other}"
                            )),
                        }
                    })?;
        }
        let values = token_ids
            .len()
            .checked_mul(HIDDEN_SIZE)
            .ok_or_else(|| "qwen35_q1_prefill_full_body_values_overflow".to_string())?;
        token_io.materialize_f32_values_for_validation(
            input_address,
            values,
            "qwen35_q1_modular_prefill.full_body",
        )
    }

    pub fn materialize_full_prompt_body_fused_for_validation(
        &mut self,
        token_ids: &[u32],
        token_io: &mut Q1TokenIoSession,
    ) -> Result<Vec<f32>, String> {
        let (mut input_address, _) = self.publish_prompt_matrix(token_ids, token_io)?;
        self.prefill_arena.ensure_tail(
            token_ids.len(),
            QWEN35_Q1_PREFILL_MAX_ROWS,
            HIDDEN_SIZE,
            INTERMEDIATE_SIZE,
            "qwen35_q1_modular_prefill",
        )?;
        let body = self
            .prefill_arena
            .body_pointers("qwen35_q1_modular_prefill")?;
        let mut buffers = Vec::with_capacity(Q1_TOKEN_BODY_BLOCK_COUNT as usize);
        for block_ordinal in 0..Q1_TOKEN_BODY_BLOCK_COUNT as usize {
            let tail = self
                .prefill_arena
                .tail_pointers(block_ordinal, "qwen35_q1_modular_prefill")?;
            let block_buffers = prompt_block_buffers(input_address, body, tail)?;
            input_address = block_buffers.output_device_address;
            buffers.push(block_buffers);
        }
        let output_device_address =
            self.body
                .execute_first_block_for_validation(0, |call| unsafe {
                    q1_q8_ffn_runtime::execute_prompt_body_exact_prefill_batch_for_validation(
                        call,
                        token_ids.len(),
                        &buffers,
                    )
                })?;
        let values = token_ids
            .len()
            .checked_mul(HIDDEN_SIZE)
            .ok_or_else(|| "qwen35_q1_prefill_fused_body_values_overflow".to_string())?;
        token_io.materialize_f32_values_for_validation(
            output_device_address,
            values,
            "qwen35_q1_modular_prefill.fused_body",
        )
    }

    pub fn project_prompt_prefix_for_validation(
        &mut self,
        token_ids: &[u32],
        block_count: usize,
        token_io: &mut Q1TokenIoSession,
    ) -> Result<(Vec<f32>, Vec<i64>, u64), String> {
        if block_count == 0 || block_count > Q1_TOKEN_BODY_BLOCK_COUNT as usize {
            return Err(format!(
                "qwen35_q1_prefill_prefix_blocks_invalid:{block_count}"
            ));
        }
        let (mut input_address, _) = self.publish_prompt_matrix(token_ids, token_io)?;
        self.prefill_arena.ensure_tail(
            token_ids.len(),
            QWEN35_Q1_PREFILL_MAX_ROWS,
            HIDDEN_SIZE,
            INTERMEDIATE_SIZE,
            "qwen35_q1_modular_prefill",
        )?;
        let body = self
            .prefill_arena
            .body_pointers("qwen35_q1_modular_prefill")?;
        let body_call = self.body.call_for_validation(0)?;
        for block_ordinal in 0..block_count {
            let block_kind = self.body.block_kind(block_ordinal)?;
            let tail = self
                .prefill_arena
                .tail_pointers(block_ordinal, "qwen35_q1_modular_prefill")?;
            let buffers = prompt_block_buffers(input_address, body, tail)?;
            input_address = unsafe {
                match block_kind {
                    Q1_TOKEN_BODY_BLOCK_KIND_LINEAR => {
                        q1_q8_ffn_runtime::execute_linear_block_exact_prefill_batch_for_validation(
                            &body_call,
                            block_ordinal,
                            token_ids.len(),
                            buffers,
                        )
                    }
                    Q1_TOKEN_BODY_BLOCK_KIND_FULL => {
                        q1_q8_ffn_runtime::execute_full_block_exact_prefill_batch_for_validation(
                            &body_call,
                            block_ordinal,
                            token_ids.len(),
                            buffers,
                        )
                    }
                    other => Err(format!(
                        "qwen35_q1_prefill_prefix_block_kind_invalid:b{block_ordinal}:{other}"
                    )),
                }
            }?;
        }
        let last_row_offset = token_ids
            .len()
            .checked_sub(1)
            .and_then(|row| row.checked_mul(HIDDEN_SIZE))
            .and_then(|values| values.checked_mul(size_of::<f32>()))
            .ok_or_else(|| "qwen35_q1_prefill_prefix_last_row_overflow".to_string())?;
        let last_hidden_device_address = input_address
            .checked_add(last_row_offset as u64)
            .ok_or_else(|| "qwen35_q1_prefill_prefix_last_row_address_overflow".to_string())?;
        token_io.project_hidden_for_validation(&body_call, last_hidden_device_address)
    }

    /// Establish every prompt row under one exact block-major body lifecycle,
    /// project the final row, and atomically transfer cache authority to the
    /// persistent token session for adaptive decode.
    pub fn execute_prompt_batch(
        &mut self,
        cache_rows_before: u64,
        token_ids: &[u32],
        token_io: &mut Q1TokenIoSession,
    ) -> Result<Qwen35Q1PromptBatchExecution, String> {
        let (mut input_address, embedding) = self.publish_prompt_matrix_with_limit(
            token_ids, token_io, self.prefill_capacity_rows,
        )?;
        self.prefill_arena.ensure_tail(
            token_ids.len(),
            self.prefill_capacity_rows,
            HIDDEN_SIZE,
            INTERMEDIATE_SIZE,
            "qwen35_q1_modular_prefill",
        )?;
        let body = self
            .prefill_arena
            .body_pointers("qwen35_q1_modular_prefill")?;
        let mut buffers = Vec::with_capacity(Q1_TOKEN_BODY_BLOCK_COUNT as usize);
        for block_ordinal in 0..Q1_TOKEN_BODY_BLOCK_COUNT as usize {
            let tail = self
                .prefill_arena
                .tail_pointers(block_ordinal, "qwen35_q1_modular_prefill")?;
            let block_buffers = prompt_block_buffers(input_address, body, tail)?;
            input_address = block_buffers.output_device_address;
            buffers.push(block_buffers);
        }
        let (body, token) = self.body.execute_prompt_batch_token(
            cache_rows_before,
            token_ids.len() as u64,
            0,
            |call| token_io.execute_exact_prefill_batch(call, token_ids.len(), &buffers),
        )?;
        Ok(Qwen35Q1PromptBatchExecution {
            embedding,
            body,
            token,
        })
    }

    /// Execute a complete prompt through the model-neutral prefill engine.
    /// Unlike the ordinary chunk-major route, this keeps full-prompt hidden
    /// ping-pong buffers resident and traverses block -> every causal tile.
    /// It remains an explicit validation candidate until physical speed and
    /// continuation parity are qualified on supported CUDA hardware.
    #[doc(hidden)]
    pub fn execute_prompt_wide_for_validation(
        &mut self,
        cache_rows_before: u64,
        token_ids: &[u32],
        tile_rows: usize,
        token_io: &mut Q1TokenIoSession,
    ) -> Result<Qwen35Q1PromptWideExecution, String> {
        let maximum_context_rows =
            lokai_backend_cuda::q1_token_body_contract::Q1_TOKEN_BODY_MAX_CONTEXT_ROWS as u64;
        if token_ids.is_empty()
            || tile_rows == 0
            || tile_rows > QWEN35_Q1_PREFILL_MAX_ROWS
            || cache_rows_before
                .checked_add(token_ids.len() as u64)
                .is_none_or(|rows| rows > maximum_context_rows)
            || self
                .body
                .cache_rows()
                .is_some_and(|rows| rows != cache_rows_before)
        {
            return Err(format!(
                "qwen35_q1_prompt_wide_shape_invalid:tokens={}:tile_rows={tile_rows}:cache={cache_rows_before}:body={:?}",
                token_ids.len(),
                self.body.cache_rows()
            ));
        }
        let plan = PrefillExecutionPlan::new(
            Q1_TOKEN_BODY_BLOCK_COUNT as u32,
            tile_rows as u32,
            maximum_context_rows,
            vec![PrefillSequence {
                sequence_id: 0,
                cache_rows_before,
                prompt_rows: token_ids.len() as u64,
            }],
        )
        .map_err(|error| format!("qwen35_q1_prompt_wide_plan:{error}"))?;
        let mut provider = Qwen35Q1PromptWideProvider {
            runtime: self,
            token_ids,
            token_io,
            cache_rows_before,
            tile_capacity_rows: tile_rows,
            hidden_even_device_address: 0,
            hidden_odd_device_address: 0,
            embedding: None,
            committed_prompt: None,
            body_started: None,
            kernel_launch_count: 0,
            aborted: false,
        };
        let mut events = NoopPrefillEventSink;
        let prefill = PrefillEngine
            .execute(&mut provider, &plan, &mut events)
            .map_err(|error| format!("qwen35_q1_prompt_wide_execute:{error}"))?;
        let prompt = provider
            .committed_prompt
            .take()
            .ok_or_else(|| "qwen35_q1_prompt_wide_commit_missing".to_string())?;
        Ok(Qwen35Q1PromptWideExecution { prompt, prefill })
    }

    pub fn materialize_full_prompt_body_rows_sequential_for_validation(
        &mut self,
        token_ids: &[u32],
        token_io: &mut Q1TokenIoSession,
    ) -> Result<Vec<f32>, String> {
        let (prompt_address, _) = self.publish_prompt_matrix(token_ids, token_io)?;
        self.prefill_arena.ensure_tail(
            token_ids.len(),
            QWEN35_Q1_PREFILL_MAX_ROWS,
            HIDDEN_SIZE,
            INTERMEDIATE_SIZE,
            "qwen35_q1_modular_prefill",
        )?;
        let body = self
            .prefill_arena
            .body_pointers("qwen35_q1_modular_prefill")?;
        let mut result = Vec::with_capacity(token_ids.len() * HIDDEN_SIZE);
        for row in 0..token_ids.len() {
            let row_bytes = row
                .checked_mul(HIDDEN_SIZE)
                .and_then(|values| values.checked_mul(size_of::<f32>()))
                .ok_or_else(|| "qwen35_q1_prefill_full_body_row_overflow".to_string())?;
            let mut input_address = prompt_address
                .checked_add(row_bytes as u64)
                .ok_or_else(|| "qwen35_q1_prefill_full_body_row_address_overflow".to_string())?;
            for block_ordinal in 0..Q1_TOKEN_BODY_BLOCK_COUNT as usize {
                let block_kind = self.body.block_kind(block_ordinal)?;
                let tail = self
                    .prefill_arena
                    .tail_pointers(block_ordinal, "qwen35_q1_modular_prefill")?;
                let buffers = prompt_block_buffers(input_address, body, tail)?;
                input_address =
                    self.body
                        .execute_first_block_for_validation(row as u64, |call| unsafe {
                            match block_kind {
                                Q1_TOKEN_BODY_BLOCK_KIND_LINEAR => {
                                    q1_q8_ffn_runtime::execute_linear_block_exact_prefill_batch_for_validation(
                                        call,
                                        block_ordinal,
                                        1,
                                        buffers,
                                    )
                                }
                                Q1_TOKEN_BODY_BLOCK_KIND_FULL => {
                                    q1_q8_ffn_runtime::execute_full_block_exact_prefill_batch_for_validation(
                                        call,
                                        block_ordinal,
                                        1,
                                        buffers,
                                    )
                                }
                                other => Err(format!(
                                    "qwen35_q1_prefill_block_kind_invalid:b{block_ordinal}:{other}"
                                )),
                            }
                        })?;
            }
            result.extend(token_io.materialize_f32_values_for_validation(
                input_address,
                HIDDEN_SIZE,
                "qwen35_q1_modular_prefill.full_body_rows_kernel_row",
            )?);
        }
        Ok(result)
    }

    pub fn synchronize(&self, reason: &str) -> Result<(), String> {
        self.stream.synchronize(reason)
    }

    pub fn execute_token(
        &mut self,
        cache_rows_before: u64,
        execution_policy_flags: u64,
        token_io: &mut Q1TokenIoSession,
    ) -> Result<
        (
            Q1TokenBodyExecutionReceipt,
            Q1TokenExecutionComponentResultV1,
        ),
        String,
    > {
        self.body
            .execute_token(cache_rows_before, execution_policy_flags, |call| {
                token_io.execute(call)
            })
    }

    pub fn prepare_cached_row_set_execution(
        &mut self,
        cache_rows_before: u64,
    ) -> Result<Q1TokenBodyPreparedExecution, String> {
        self.body
            .prepare_cached_row_set_execution(cache_rows_before)
    }

    pub fn commit_cached_row_set_execution(
        &mut self,
        prepared: &Q1TokenBodyPreparedExecution,
        result: Q1TokenBodyComponentResultV1,
    ) -> Result<Q1TokenBodyExecutionReceipt, String> {
        self.body.commit_cached_row_set_execution(prepared, result)
    }

    /// PB1 reference used only to qualify the block-major row-set schedule.
    #[doc(hidden)]
    pub fn execute_cached_for_validation(
        &mut self,
        cache_rows_before: u64,
    ) -> Result<Q1TokenBodyExecutionReceipt, String> {
        self.body.execute(cache_rows_before, 0, |call| {
            let receipt = unsafe { q1_q8_ffn_runtime::execute_token_body(call) }?;
            Ok(Q1TokenBodyComponentResultV1 {
                abi_version: Q1_TOKEN_BODY_COMPONENT_ABI_V1,
                struct_size: size_of::<Q1TokenBodyComponentResultV1>() as u32,
                status: Q1_TOKEN_BODY_COMPONENT_STATUS_OK,
                operation: 1,
                blocks_executed: receipt.blocks_executed,
                linear_blocks_executed: receipt.linear_blocks_executed,
                full_blocks_executed: receipt.full_blocks_executed,
                cache_rows_after: receipt.cache_rows_after,
                elapsed_us: receipt.elapsed_us,
                projection_count: Q1_TOKEN_BODY_PROJECTION_COUNT,
                kernel_launch_count: Q1_TOKEN_BODY_KERNEL_LAUNCH_COUNT,
                completion_count: 1,
                requested_policy_flags: receipt.requested_policy_flags,
                effective_policy_flags: receipt.effective_policy_flags,
                host_submission_count: receipt.host_submission_count,
                graph_capture_count: receipt.graph_capture_count,
                graph_launch_count: receipt.graph_launch_count,
                graph_node_count: receipt.graph_node_count,
                reserved: [0; 2],
            })
        })
    }

    #[doc(hidden)]
    pub fn materialize_final_hidden_for_validation(&self) -> Result<Vec<f32>, String> {
        self.stream
            .synchronize("qwen35_q1_modular_body.materialize_final_hidden")?;
        self.tail_arena.materialize_hidden_for_validation(
            self.body.final_hidden_device_address(),
            "qwen35_q1_modular_body.final_hidden",
        )
    }

    /// Re-project a private-canary row after a post-final-norm adapter has
    /// modified it on the host. This borrows the immutable body identity only
    /// to satisfy the exact token-I/O contract and does not advance KV state.
    #[doc(hidden)]
    pub fn project_normalized_host_for_adapter_canary(
        &mut self,
        normalized_hidden: &[f32],
        token_io: &Q1TokenIoSession,
    ) -> Result<(Vec<f32>, Vec<i64>, u64), String> {
        let cache_rows = self.body.cache_rows().unwrap_or_default();
        let body_call = self.body.call_for_validation(cache_rows)?;
        token_io.project_normalized_host_for_adapter_canary(&body_call, normalized_hidden)
    }

    pub fn execute_token_chain(
        &mut self,
        cache_rows_before: u64,
        requested_steps: u64,
        execution_policy_flags: u64,
        token_io: &mut Q1TokenIoSession,
    ) -> Result<Q1TokenChainComponentResultV1, String> {
        self.body.execute_token_chain(
            cache_rows_before,
            requested_steps,
            execution_policy_flags,
            |call| token_io.execute_chain(call, requested_steps),
        )
    }

    pub fn execute_token_chain_profile_start(
        &mut self,
        cache_rows_before: u64,
        requested_steps: u64,
        expected_profile_steps: u64,
        execution_policy_flags: u64,
        token_io: &mut Q1TokenIoSession,
    ) -> Result<Q1TokenChainComponentResultV1, String> {
        self.body.execute_token_chain(
            cache_rows_before,
            requested_steps,
            execution_policy_flags,
            |call| {
                token_io.arm_token_chain_profile(call, expected_profile_steps)?;
                token_io.execute_chain(call, requested_steps)
            },
        )
    }

    pub fn execute_prompt_token(
        &mut self,
        cache_rows_before: u64,
        execution_policy_flags: u64,
        token_id: u32,
        token_io: &mut Q1TokenIoSession,
    ) -> Result<Q1TokenBodyExecutionReceipt, String> {
        token_io.publish_prompt_token(token_id, self.body.initial_hidden_device_address())?;
        self.body
            .execute(cache_rows_before, execution_policy_flags, |call| {
                let receipt = unsafe { q1_q8_ffn_runtime::execute_exact_prefill_token_body(call) }?;
                Ok(Q1TokenBodyComponentResultV1 {
                    abi_version: Q1_TOKEN_BODY_COMPONENT_ABI_V1,
                    struct_size: size_of::<Q1TokenBodyComponentResultV1>() as u32,
                    status: Q1_TOKEN_BODY_COMPONENT_STATUS_OK,
                    operation: 1,
                    blocks_executed: receipt.blocks_executed,
                    linear_blocks_executed: receipt.linear_blocks_executed,
                    full_blocks_executed: receipt.full_blocks_executed,
                    cache_rows_after: receipt.cache_rows_after,
                    elapsed_us: receipt.elapsed_us,
                    projection_count: Q1_TOKEN_BODY_PROJECTION_COUNT,
                    kernel_launch_count: Q1_TOKEN_BODY_KERNEL_LAUNCH_COUNT,
                    completion_count: 1,
                    requested_policy_flags: receipt.requested_policy_flags,
                    effective_policy_flags: receipt.effective_policy_flags,
                    host_submission_count: receipt.host_submission_count,
                    graph_capture_count: receipt.graph_capture_count,
                    graph_launch_count: receipt.graph_launch_count,
                    graph_node_count: receipt.graph_node_count,
                    reserved: [0; 2],
                })
            })
    }

    pub fn execute_final_prompt_token(
        &mut self,
        cache_rows_before: u64,
        token_id: u32,
        token_io: &mut Q1TokenIoSession,
    ) -> Result<
        (
            Q1TokenBodyExecutionReceipt,
            Q1TokenExecutionComponentResultV1,
        ),
        String,
    > {
        token_io.publish_prompt_token(token_id, self.body.initial_hidden_device_address())?;
        self.body.execute_token(cache_rows_before, 0, |call| {
            token_io.execute_exact_prefill(call)
        })
    }

    pub fn prepare_prompt_token(
        &mut self,
        token_id: u32,
        token_io: &mut Q1TokenIoSession,
    ) -> Result<(), String> {
        token_io.publish_prompt_token(token_id, self.body.initial_hidden_device_address())
    }

    /// Publish and materialize one prompt embedding for an exact qualification
    /// canary. Normal execution never copies this device-resident row to host.
    pub fn materialize_prompt_embedding_for_validation(
        &mut self,
        token_id: u32,
        token_io: &mut Q1TokenIoSession,
    ) -> Result<Vec<f32>, String> {
        let hidden_device_address = self.body.initial_hidden_device_address();
        token_io.publish_prompt_token(token_id, hidden_device_address)?;
        token_io.materialize_hidden_for_validation(hidden_device_address)
    }

    /// Execute block zero from a caller-supplied hidden row and materialize the
    /// result for comparison with the compatibility oracle.
    pub fn execute_first_block_for_validation(
        &mut self,
        hidden: &[f32],
        token_io: &Q1TokenIoSession,
    ) -> Result<Vec<f32>, String> {
        self.seed_hidden(hidden)?;
        let output_device_address =
            self.body
                .execute_first_block_for_validation(0, |call| unsafe {
                    q1_q8_ffn_runtime::execute_first_token_body_block_for_validation(call)
                })?;
        token_io.materialize_hidden_for_validation(output_device_address)
    }

    /// Exact-prefill counterpart used to qualify modular extraction against
    /// the compatibility runtime without mutating production accounting.
    pub fn execute_first_block_exact_prefill_for_validation(
        &mut self,
        hidden: &[f32],
        token_io: &Q1TokenIoSession,
    ) -> Result<Vec<f32>, String> {
        self.seed_hidden(hidden)?;
        let output_device_address =
            self.body
                .execute_first_block_for_validation(0, |call| unsafe {
                    q1_q8_ffn_runtime::execute_first_token_body_block_exact_prefill_for_validation(
                        call,
                    )
                })?;
        token_io.materialize_hidden_for_validation(output_device_address)
    }

    pub fn execute_prefix_exact_prefill_for_validation(
        &mut self,
        hidden: &[f32],
        block_count: usize,
        token_io: &Q1TokenIoSession,
    ) -> Result<Vec<f32>, String> {
        self.seed_hidden(hidden)?;
        let output_device_address =
            self.body
                .execute_first_block_for_validation(0, |call| unsafe {
                    q1_q8_ffn_runtime::execute_token_body_prefix_exact_prefill_for_validation(
                        call,
                        block_count,
                    )
                })?;
        token_io.materialize_hidden_for_validation(output_device_address)
    }

    pub fn receipt(&self) -> Value {
        json!({
            "schema_version": "lokai.qwen35.q1_token_body_runtime.v1",
            "owner": "lokai_model_qwen36::q1_body_runtime",
            "token_body_fingerprint_sha256": self.body.fingerprint_hex(),
            "logical_projection_sources": self.body.logical_source_count(),
            "q1_q8_backend": q1_q8_ffn_runtime::report(),
            "linear_states": self.linear_states.receipt(),
            "ptx_disk_cache": lokai_backend_cuda::nvrtc_ptx_cache::snapshot(),
            "full_attention_kv": self.full_kv.receipt(),
            "block_tail": self.tail_arena.as_json(),
            "prefill_arena": self.prefill_arena.as_json(),
            "stream": self.stream.receipt(),
            "monolith_callback": false,
        })
    }
}

impl PrefillProvider for Qwen35Q1PromptWideProvider<'_> {
    type BlockLease = Qwen35Q1PromptWideBlockLease;

    fn begin_prefill(&mut self, plan: &PrefillExecutionPlan) -> Result<(), String> {
        let sequence = plan
            .sequences
            .first()
            .ok_or_else(|| "qwen35_q1_prompt_wide_sequence_missing".to_string())?;
        if plan.block_count != Q1_TOKEN_BODY_BLOCK_COUNT as u32
            || plan.sequences.len() != 1
            || sequence.sequence_id != 0
            || sequence.cache_rows_before != self.cache_rows_before
            || sequence.prompt_rows as usize != self.token_ids.len()
            || plan.tile_rows as usize != self.tile_capacity_rows
        {
            return Err("qwen35_q1_prompt_wide_begin_contract_invalid".into());
        }

        self.runtime.prefill_arena.ensure_body(
            self.token_ids.len().min(self.tile_capacity_rows),
            self.tile_capacity_rows,
            HIDDEN_SIZE,
            PREFILL_ATTENTION_INPUT_SIZE,
            ATTENTION_CORE_SIZE,
            "qwen35_q1_prompt_wide",
        )?;
        self.runtime.prefill_arena.ensure_tail(
            self.token_ids.len().min(self.tile_capacity_rows),
            self.tile_capacity_rows,
            HIDDEN_SIZE,
            INTERMEDIATE_SIZE,
            "qwen35_q1_prompt_wide",
        )?;
        self.runtime.prefill_arena.ensure_prompt_context(
            self.token_ids.len(),
            self.token_ids.len(),
            HIDDEN_SIZE,
            "qwen35_q1_prompt_wide",
        )?;
        let context = self
            .runtime
            .prefill_arena
            .prompt_context_pointers("qwen35_q1_prompt_wide")?;
        self.hidden_even_device_address = context.hidden_even as usize as u64;
        self.hidden_odd_device_address = context.hidden_odd as usize as u64;

        let row_bytes = HIDDEN_SIZE
            .checked_mul(size_of::<f32>())
            .ok_or_else(|| "qwen35_q1_prompt_wide_embedding_row_bytes_overflow".to_string())?;
        let mut embedding = Q1PromptPrefillReceipt::default();
        for (chunk_index, chunk) in self.token_ids.chunks(self.tile_capacity_rows).enumerate() {
            let row_offset = chunk_index
                .checked_mul(self.tile_capacity_rows)
                .ok_or_else(|| "qwen35_q1_prompt_wide_embedding_offset_overflow".to_string())?;
            let byte_offset = row_offset
                .checked_mul(row_bytes)
                .ok_or_else(|| "qwen35_q1_prompt_wide_embedding_bytes_overflow".to_string())?;
            let output_address = self
                .hidden_even_device_address
                .checked_add(byte_offset as u64)
                .ok_or_else(|| "qwen35_q1_prompt_wide_embedding_address_overflow".to_string())?;
            let receipt = self.token_io.publish_prompt_tokens(chunk, output_address)?;
            embedding.rows_published = embedding
                .rows_published
                .saturating_add(receipt.rows_published);
            embedding.kernel_launch_count = embedding
                .kernel_launch_count
                .saturating_add(receipt.kernel_launch_count);
            embedding.host_sync_count = embedding
                .host_sync_count
                .saturating_add(receipt.host_sync_count);
            embedding.elapsed_us = embedding.elapsed_us.saturating_add(receipt.elapsed_us);
        }
        if embedding.rows_published != self.token_ids.len() as u64 || embedding.host_sync_count != 0
        {
            return Err(format!(
                "qwen35_q1_prompt_wide_embedding_receipt_invalid:rows={}:syncs={}",
                embedding.rows_published, embedding.host_sync_count
            ));
        }
        self.embedding = Some(embedding);
        self.body_started = Some(Instant::now());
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
                "qwen35_q1_prompt_wide_acquire_invalid:{block_ordinal}"
            ));
        }
        Ok(Qwen35Q1PromptWideBlockLease {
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
                "qwen35_q1_prompt_wide_tile_contract_invalid:block={block_ordinal}:sequence={}:rows={}",
                tile.sequence_id, tile.prompt_rows
            ));
        }
        let rows = tile.prompt_rows as usize;
        let row_offset = tile.prompt_row_offset as usize;
        if row_offset
            .checked_add(rows)
            .is_none_or(|end| end > self.token_ids.len())
        {
            return Err("qwen35_q1_prompt_wide_tile_range_invalid".into());
        }
        let row_offset_bytes = row_offset
            .checked_mul(HIDDEN_SIZE)
            .and_then(|values| values.checked_mul(size_of::<f32>()))
            .ok_or_else(|| "qwen35_q1_prompt_wide_tile_offset_overflow".to_string())?;
        let (input_base, output_base) = if block_ordinal % 2 == 0 {
            (
                self.hidden_even_device_address,
                self.hidden_odd_device_address,
            )
        } else {
            (
                self.hidden_odd_device_address,
                self.hidden_even_device_address,
            )
        };
        let input_device_address = input_base
            .checked_add(row_offset_bytes as u64)
            .ok_or_else(|| "qwen35_q1_prompt_wide_input_address_overflow".to_string())?;
        let output_device_address = output_base
            .checked_add(row_offset_bytes as u64)
            .ok_or_else(|| "qwen35_q1_prompt_wide_output_address_overflow".to_string())?;
        let body = self
            .runtime
            .prefill_arena
            .body_pointers("qwen35_q1_prompt_wide")?;
        let tail = self
            .runtime
            .prefill_arena
            .tail_pointers(block_ordinal as usize, "qwen35_q1_prompt_wide")?;
        let mut buffers = prompt_block_buffers(input_device_address, body, tail)?;
        buffers.output_device_address = output_device_address;
        buffers.output_capacity_values = rows
            .checked_mul(HIDDEN_SIZE)
            .ok_or_else(|| "qwen35_q1_prompt_wide_output_capacity_overflow".to_string())?;
        let block_kind = self.runtime.body.block_kind(block_ordinal as usize)?;
        let output = self.runtime.body.execute_first_block_for_validation(
            tile.cache_rows_before,
            |call| unsafe {
                match block_kind {
                    Q1_TOKEN_BODY_BLOCK_KIND_LINEAR => {
                        q1_q8_ffn_runtime::execute_linear_block_exact_prefill_batch_for_validation(
                            call,
                            block_ordinal as usize,
                            rows,
                            buffers,
                        )
                    }
                    Q1_TOKEN_BODY_BLOCK_KIND_FULL => {
                        q1_q8_ffn_runtime::execute_full_block_exact_prefill_batch_for_validation(
                            call,
                            block_ordinal as usize,
                            rows,
                            buffers,
                        )
                    }
                    other => Err(format!(
                        "qwen35_q1_prompt_wide_block_kind_invalid:{block_ordinal}:{other}"
                    )),
                }
            },
        )?;
        if output != output_device_address {
            return Err(format!(
                "qwen35_q1_prompt_wide_output_changed:{output}!={output_device_address}"
            ));
        }
        let launches_per_block = Q1_TOKEN_BODY_KERNEL_LAUNCH_COUNT
            .checked_div(Q1_TOKEN_BODY_BLOCK_COUNT)
            .ok_or_else(|| "qwen35_q1_prompt_wide_launch_divisor_zero".to_string())?;
        self.kernel_launch_count = self.kernel_launch_count.saturating_add(launches_per_block);
        lease.tile_count = lease.tile_count.saturating_add(1);
        Ok(PrefillTileReceipt {
            rows_completed: tile.prompt_rows,
            kernel_launch_count: launches_per_block,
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
                "qwen35_q1_prompt_wide_release_invalid:{block_ordinal}:completed={completed}"
            ));
        }
        Ok(PrefillBlockReceipt {
            block_ordinal,
            source_stage_count: 0,
            source_cache_hit_count: 1,
            source_reuse_count: lease.tile_count.saturating_sub(1),
            provider_details: json!({
                "source": "resident_q1_packed_projection_sources",
                "tile_count": lease.tile_count,
            }),
        })
    }

    fn commit_prefill(
        &mut self,
        plan: &PrefillExecutionPlan,
    ) -> Result<PrefillProviderReceipt, String> {
        if self.aborted || self.committed_prompt.is_some() {
            return Err("qwen35_q1_prompt_wide_commit_state_invalid".into());
        }
        let sequence = plan
            .sequences
            .first()
            .ok_or_else(|| "qwen35_q1_prompt_wide_commit_sequence_missing".to_string())?;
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
            .ok_or_else(|| "qwen35_q1_prompt_wide_terminal_offset_overflow".to_string())?;
        let terminal_hidden_device_address = final_rows_device_address
            .checked_add(terminal_offset)
            .ok_or_else(|| "qwen35_q1_prompt_wide_terminal_address_overflow".to_string())?;
        let body_elapsed_us = self
            .body_started
            .take()
            .ok_or_else(|| "qwen35_q1_prompt_wide_body_timer_missing".to_string())?
            .elapsed()
            .as_micros()
            .min(u64::MAX as u128) as u64;
        let prompt_rows = sequence.prompt_rows as usize;
        let token_io = &mut *self.token_io;
        let (body, token) = self.runtime.body.execute_prompt_batch_token(
            sequence.cache_rows_before,
            sequence.prompt_rows,
            0,
            |call| {
                token_io.execute_prefilled_prompt_output(
                    call,
                    prompt_rows,
                    terminal_hidden_device_address,
                    body_elapsed_us,
                    self.kernel_launch_count,
                )
            },
        )?;
        let embedding = self
            .embedding
            .take()
            .ok_or_else(|| "qwen35_q1_prompt_wide_embedding_missing".to_string())?;
        self.committed_prompt = Some(Qwen35Q1PromptBatchExecution {
            embedding,
            body,
            token,
        });
        Ok(PrefillProviderReceipt {
            provider_id: "lokai.model.qwen35.q1.prompt_wide_prefill.cuda.v1".into(),
            state_handoff_id: "qwen35_q1_exact_cache_and_terminal_hidden.v1".into(),
            provider_details: json!({
                "execution_geometry": "block_major_prompt_tiles",
                "hidden_buffer_count": 2,
                "body_elapsed_us": body_elapsed_us,
                "kernel_launch_count": self.kernel_launch_count,
                "physical_tile_dispatches": plan.tiles_per_block().unwrap_or_default()
                    .saturating_mul(u64::from(plan.block_count)),
                "failure_cleanup": "discard_poisoned_session",
                "production_admission": false,
            }),
        })
    }

    fn abort_prefill(&mut self, _plan: &PrefillExecutionPlan, _failure: &PrefillFailure) {
        self.aborted = true;
    }
}

fn prompt_block_buffers(
    input_device_address: u64,
    body: Qwen35ResidentChunkBodyPointers,
    tail: Qwen35ResidentChunkTailPointers,
) -> Result<q1_q8_ffn_runtime::Q1PromptBlockBuffers, String> {
    let hidden_capacity_values = tail
        .capacity_rows
        .checked_mul(HIDDEN_SIZE)
        .ok_or_else(|| "qwen35_q1_prefill_hidden_capacity_overflow".to_string())?;
    let gate_up_capacity_values = tail
        .capacity_rows
        .checked_mul(2 * INTERMEDIATE_SIZE)
        .ok_or_else(|| "qwen35_q1_prefill_gate_up_capacity_overflow".to_string())?;
    Ok(q1_q8_ffn_runtime::Q1PromptBlockBuffers {
        input_device_address,
        normalized_device_address: body.attention_norm as usize as u64,
        normalized_capacity_values: body.capacity_rows * HIDDEN_SIZE,
        projection_device_address: body.attention_input as usize as u64,
        projection_capacity_values: body.attention_input_capacity_values,
        work_device_address: body.attention_work as usize as u64,
        work_capacity_values: body.attention_work_capacity_values,
        core_device_address: body.attention_core as usize as u64,
        core_capacity_values: body.attention_core_capacity_values,
        mixer_after_device_address: tail.mixer_after as usize as u64,
        mixer_after_capacity_values: hidden_capacity_values,
        ffn_input_device_address: tail.ffn_input as usize as u64,
        ffn_input_capacity_values: hidden_capacity_values,
        gate_up_device_address: tail.gate_up as usize as u64,
        gate_up_capacity_values,
        output_device_address: tail.output as usize as u64,
        output_capacity_values: hidden_capacity_values,
    })
}

fn linear_state_handle(
    builder: &Q1LinearAttentionStateSetBuilder,
    block_ordinal: u32,
) -> Result<u64, String> {
    // Builders intentionally expose no mutable state records. The block must
    // have been prepared in exact order, so its one-based ordinal among linear
    // blocks is not a native handle. Add a narrow exact lookup at the owner.
    builder.state_handle(block_ordinal)
}

fn tail_plan_fingerprint(
    block_index: usize,
    role_plan_fingerprint_sha256: [u8; 32],
    projection_identity_sha256: &[[u8; 32]],
) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(b"lokai.qwen35.q1.modular-tail-plan.v1\0");
    hasher.update((block_index as u64).to_le_bytes());
    hasher.update(role_plan_fingerprint_sha256);
    hasher.update((HIDDEN_SIZE as u64).to_le_bytes());
    hasher.update((ATTENTION_CORE_SIZE as u64).to_le_bytes());
    hasher.update((INTERMEDIATE_SIZE as u64).to_le_bytes());
    for identity in projection_identity_sha256 {
        hasher.update(identity);
    }
    hasher.finalize().into()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q1_prompt_growth_only_tries_smaller_fallbacks_until_saturated() {
        let options = |n, current| projection_candidates(n, current).collect::<Vec<_>>();
        assert!(options(1_024, 1_024).is_empty());
        assert_eq!(options(1_025, 1_024), [2_048]);
        assert_eq!(options(2_048, 1_024), [2_048]);
        assert_eq!(options(2_049, 1_024), [4_096, 2_048]);
        assert_eq!(options(260_409, 2_048), [4_096]);
        assert!(options(3, 2_048).is_empty());
        assert!(options(260_409, 4_096).is_empty());
    }

    #[test]
    fn product_prefill_capacity_covers_grounded_prompts() {
        assert_eq!(QWEN35_Q1_PREFILL_MAX_ROWS, 1_024);
        assert!(QWEN35_Q1_PREFILL_MAX_ROWS <= Q1_FULL_BLOCK_MAX_QUALIFIED_ROWS as usize);
    }

    #[test]
    fn tail_fingerprint_is_block_and_source_bound() {
        let a = tail_plan_fingerprint(1, [2; 32], &[[3; 32]; 8]);
        let b = tail_plan_fingerprint(2, [2; 32], &[[3; 32]; 8]);
        let c = tail_plan_fingerprint(1, [2; 32], &[[4; 32]; 8]);
        assert_ne!(a, [0; 32]);
        assert_ne!(a, b);
        assert_ne!(a, c);
    }
}
