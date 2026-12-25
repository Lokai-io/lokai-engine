//! Persistent physical plan for one exact Q4 64-block token body.

use crate::q4_full_block_session_contract::Q4FullBlockSessionExecuteV1;
use crate::q4_linear_block_session_contract::{
    q4_attention_input_mode_is_valid, Q4LinearBlockSessionExecuteV1, Q4_ATTENTION_INPUT_EXACT_F32,
    Q4_ATTENTION_INPUT_GROUPED_Q8,
};
use crate::q4_prompt_batch_contract::{
    Q4PromptBatchResultV1, Q4PromptBatchSequenceResultV1, Q4_PROMPT_BATCH_STATUS_OK,
};
use crate::q4_prompt_body_contract::{
    Q4PromptBlockBuffersV1, Q4PromptBlockPrefillCallV1, Q4PromptBodyAdoptRowsCallV1,
    Q4PromptBodyAdoptRowsResultV1, Q4PromptBodyComponentResultV1, Q4PromptBodyExecuteCallV1,
    Q4PromptBodyExecuteCallV2, Q4PromptBodyRewindCallV1, Q4PromptBodyRewindResultV1,
    Q4_PROMPT_BLOCK_PREFILL_ABI_V1, Q4_PROMPT_BLOCK_PREFILL_OPERATION,
    Q4_PROMPT_BODY_COMPONENT_ABI_V1, Q4_PROMPT_BODY_COMPONENT_STATUS_OK,
    Q4_PROMPT_BODY_MULTIMODAL_ABI_V2, Q4_PROMPT_HIDDEN_SIZE,
};
use crate::q4_token_body_contract::*;
use sha2::{Digest, Sha256};
use std::mem::size_of;
use std::sync::Arc;

const Q4_DECODE_BF16_GEMM_ATTENTION_NET_LAUNCH_DELTA_PER_FULL_BLOCK: u64 = 5;

fn q4_decode_bf16_gemm_attention_requested() -> bool {
    std::env::var("LOKAI_ENGINE_CUDA_Q4_DECODE_BF16_GEMM_ATTENTION")
        .ok()
        .is_some_and(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
}

fn q4_decode_full_attention_group_heads() -> usize {
    std::env::var("LOKAI_ENGINE_CUDA_Q4_DECODE_FULL_ATTENTION_GROUP_HEADS")
        .ok()
        .and_then(|value| value.trim().parse::<usize>().ok())
        .filter(|value| matches!(value, 1..=3))
        .unwrap_or(1)
}

fn q4_decode_bf16_gemm_attention_launch_delta(
    requested: bool,
    primary_kv_bf16: bool,
    attention_group_heads: usize,
    fused_full_attention_append: bool,
    full_block_count: u64,
) -> u64 {
    if requested && attention_group_heads == 1 && !fused_full_attention_append {
        full_block_count.saturating_mul(
            Q4_DECODE_BF16_GEMM_ATTENTION_NET_LAUNCH_DELTA_PER_FULL_BLOCK
                - u64::from(primary_kv_bf16),
        )
    } else {
        0
    }
}

pub struct Q4TokenBodySourceOwnership<T> {
    owned: Vec<T>,
    persistent: Option<Arc<Vec<T>>>,
    stable_identities: Vec<String>,
}

impl<T> Q4TokenBodySourceOwnership<T> {
    pub fn new(
        owned: Vec<T>,
        persistent: Option<Arc<Vec<T>>>,
        stable_identities: Vec<String>,
    ) -> Result<Self, String> {
        let logical_len = owned.len()
            + persistent
                .as_ref()
                .map(|sources| sources.len())
                .unwrap_or(0);
        if logical_len != stable_identities.len() {
            return Err(format!(
                "q4_token_body_source_identity_count:{}!={logical_len}",
                stable_identities.len()
            ));
        }
        if stable_identities.iter().any(|identity| identity.is_empty()) {
            return Err("q4_token_body_source_identity_empty".into());
        }
        Ok(Self {
            owned,
            persistent,
            stable_identities,
        })
    }

    /// Retain one or more packed arenas that jointly back several logical
    /// projection sources. Identity accounting remains tensor-granular while
    /// physical ownership follows the arena lifecycle.
    pub fn new_packed(
        owned: Vec<T>,
        persistent: Option<Arc<Vec<T>>>,
        stable_identities: Vec<String>,
    ) -> Result<Self, String> {
        let physical_owner_count = owned.len()
            + persistent
                .as_ref()
                .map(|sources| sources.len())
                .unwrap_or(0);
        if physical_owner_count == 0 {
            return Err("q4_token_body_packed_source_owner_missing".into());
        }
        if stable_identities.is_empty() {
            return Err("q4_token_body_packed_source_identity_missing".into());
        }
        if stable_identities.iter().any(|identity| identity.is_empty()) {
            return Err("q4_token_body_source_identity_empty".into());
        }
        Ok(Self {
            owned,
            persistent,
            stable_identities,
        })
    }

    pub fn logical_len(&self) -> usize {
        self.stable_identities.len()
    }

    pub fn physical_owner_count(&self) -> usize {
        self.owned.len()
            + self
                .persistent
                .as_ref()
                .map(|sources| sources.len())
                .unwrap_or(0)
    }
}

pub struct Q4TokenBodyCapture<T> {
    blocks: Vec<Q4TokenBodyBlockPlanV1>,
    linear_calls: Vec<Q4LinearBlockSessionExecuteV1>,
    full_calls: Vec<Q4FullBlockSessionExecuteV1>,
    owned_sources: Vec<T>,
    persistent_sources: Vec<Arc<Vec<T>>>,
    stable_source_identities: Vec<String>,
    stream_address: u64,
    initial_hidden_device_address: u64,
    final_hidden_device_address: u64,
    attention_input_mode: u32,
    fused_norm_q8: bool,
    cooperative_ffn: bool,
    gate_up_output_q8: bool,
    fused_full_attention_append: bool,
    primary_kv_bf16: bool,
    attention_norm_q8_function_handle: u64,
    additional_cached_kernel_launches: u64,
}

impl<T> Default for Q4TokenBodyCapture<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> Q4TokenBodyCapture<T> {
    pub fn new() -> Self {
        Self {
            blocks: Vec::with_capacity(Q4_TOKEN_BODY_BLOCK_COUNT as usize),
            linear_calls: Vec::with_capacity(Q4_TOKEN_BODY_LINEAR_BLOCK_COUNT as usize),
            full_calls: Vec::with_capacity(Q4_TOKEN_BODY_FULL_BLOCK_COUNT as usize),
            owned_sources: Vec::with_capacity(Q4_TOKEN_BODY_PROJECTION_COUNT as usize),
            persistent_sources: Vec::with_capacity(Q4_TOKEN_BODY_BLOCK_COUNT as usize),
            stable_source_identities: Vec::with_capacity(Q4_TOKEN_BODY_PROJECTION_COUNT as usize),
            stream_address: 0,
            initial_hidden_device_address: 0,
            final_hidden_device_address: 0,
            attention_input_mode: Q4_ATTENTION_INPUT_EXACT_F32,
            fused_norm_q8: false,
            cooperative_ffn: false,
            gate_up_output_q8: false,
            fused_full_attention_append: false,
            primary_kv_bf16: false,
            attention_norm_q8_function_handle: 0,
            additional_cached_kernel_launches: 0,
        }
    }

    pub fn set_attention_input_mode(&mut self, mode: u32) -> Result<(), String> {
        if !self.blocks.is_empty() {
            return Err("q4_token_body_attention_mode_after_capture".into());
        }
        if !q4_attention_input_mode_is_valid(mode) {
            return Err(format!("q4_token_body_attention_mode_invalid:{mode}"));
        }
        self.attention_input_mode = mode;
        Ok(())
    }

    pub fn set_fused_norm_q8(&mut self, enabled: bool) -> Result<(), String> {
        if !self.blocks.is_empty() {
            return Err("q4_token_body_fused_norm_q8_after_capture".into());
        }
        self.fused_norm_q8 = enabled;
        Ok(())
    }

    pub fn set_cooperative_ffn(&mut self, enabled: bool) -> Result<(), String> {
        if !self.blocks.is_empty() {
            return Err("q4_token_body_cooperative_ffn_after_capture".into());
        }
        self.cooperative_ffn = enabled;
        Ok(())
    }

    pub fn set_gate_up_output_q8(&mut self, enabled: bool) -> Result<(), String> {
        if !self.blocks.is_empty() {
            return Err("q4_token_body_gate_up_output_q8_after_capture".into());
        }
        self.gate_up_output_q8 = enabled;
        Ok(())
    }

    pub fn set_fused_full_attention_append(&mut self, enabled: bool) -> Result<(), String> {
        if !self.blocks.is_empty() {
            return Err("q4_token_body_fused_full_attention_after_capture".into());
        }
        self.fused_full_attention_append = enabled;
        Ok(())
    }

    pub fn set_primary_kv_bf16(&mut self, enabled: bool) -> Result<(), String> {
        if !self.blocks.is_empty() {
            return Err("q4_token_body_primary_kv_dtype_after_capture".into());
        }
        self.primary_kv_bf16 = enabled;
        Ok(())
    }

    pub fn set_additional_cached_kernel_launches(&mut self, count: u64) -> Result<(), String> {
        if !self.blocks.is_empty() {
            return Err("q4_token_body_additional_launches_after_capture".into());
        }
        if count > Q4_TOKEN_BODY_LINEAR_BLOCK_COUNT {
            return Err(format!("q4_token_body_additional_launches_invalid:{count}"));
        }
        self.additional_cached_kernel_launches = count;
        Ok(())
    }

    pub fn set_attention_norm_q8_function_handle(
        &mut self,
        function_handle: u64,
    ) -> Result<(), String> {
        if !self.blocks.is_empty() {
            return Err("q4_token_body_attention_norm_q8_after_capture".into());
        }
        if function_handle == 0 {
            return Err("q4_token_body_attention_norm_q8_handle_missing".into());
        }
        if self.attention_input_mode != Q4_ATTENTION_INPUT_GROUPED_Q8 {
            return Err("q4_token_body_attention_norm_q8_requires_grouped_q8".into());
        }
        self.attention_norm_q8_function_handle = function_handle;
        Ok(())
    }

    pub fn block_count(&self) -> usize {
        self.blocks.len()
    }

    pub fn record_linear(
        &mut self,
        block: usize,
        stream_address: u64,
        session_handle_address: u64,
        attention_norm_function_handle: u64,
        attention_norm_scale_device_address: u64,
        call: Q4LinearBlockSessionExecuteV1,
        attention_sources: Q4TokenBodySourceOwnership<T>,
        body_sources: Q4TokenBodySourceOwnership<T>,
    ) -> Result<(), String> {
        if attention_sources.logical_len() != 4 || body_sources.logical_len() != 4 {
            return Err(format!(
                "q4_token_body_linear_source_count:b{block}:attention={}:body={}",
                attention_sources.logical_len(),
                body_sources.logical_len()
            ));
        }
        self.record_linear_call(
            block,
            stream_address,
            session_handle_address,
            attention_norm_function_handle,
            attention_norm_scale_device_address,
            call,
        )?;
        self.absorb_sources(attention_sources, 4, &format!("b{block}.attention"))?;
        self.absorb_sources(body_sources, 4, &format!("b{block}.body"))
    }

    pub fn record_linear_packed(
        &mut self,
        block: usize,
        stream_address: u64,
        session_handle_address: u64,
        attention_norm_function_handle: u64,
        attention_norm_scale_device_address: u64,
        call: Q4LinearBlockSessionExecuteV1,
        sources: Q4TokenBodySourceOwnership<T>,
    ) -> Result<(), String> {
        if sources.logical_len() != 8 {
            return Err(format!(
                "q4_token_body_linear_source_count:b{block}.packed:{}!=8",
                sources.logical_len()
            ));
        }
        self.record_linear_call(
            block,
            stream_address,
            session_handle_address,
            attention_norm_function_handle,
            attention_norm_scale_device_address,
            call,
        )?;
        self.absorb_sources(sources, 8, &format!("b{block}.packed"))
    }

    fn record_linear_call(
        &mut self,
        block: usize,
        stream_address: u64,
        session_handle_address: u64,
        attention_norm_function_handle: u64,
        attention_norm_scale_device_address: u64,
        call: Q4LinearBlockSessionExecuteV1,
    ) -> Result<(), String> {
        if !call.is_well_formed() || call.block_ordinal as usize != block {
            return Err(format!("q4_token_body_linear_call_invalid:b{block}"));
        }
        self.validate_common(
            block,
            stream_address,
            session_handle_address,
            attention_norm_function_handle,
            attention_norm_scale_device_address,
            call.current_device_address,
            call.output_device_address,
        )?;
        let call_index = self.linear_calls.len();
        self.blocks.push(Q4TokenBodyBlockPlanV1 {
            block_ordinal: block as u32,
            block_kind: Q4_TOKEN_BODY_BLOCK_KIND_LINEAR,
            call_index: call_index as u32,
            reserved_u32: 0,
            session_handle_address,
            current_device_address: call.current_device_address,
            output_device_address: call.output_device_address,
            attention_norm_function_handle,
            attention_norm_scale_device_address,
            reserved: self.attention_norm_q8_plan_reserved(),
        });
        self.linear_calls.push(call);
        Ok(())
    }

    pub fn record_full(
        &mut self,
        block: usize,
        stream_address: u64,
        session_handle_address: u64,
        attention_norm_function_handle: u64,
        attention_norm_scale_device_address: u64,
        call: Q4FullBlockSessionExecuteV1,
        attention_sources: Q4TokenBodySourceOwnership<T>,
        body_sources: Q4TokenBodySourceOwnership<T>,
    ) -> Result<(), String> {
        if attention_sources.logical_len() != 3 || body_sources.logical_len() != 4 {
            return Err(format!(
                "q4_token_body_full_source_count:b{block}:attention={}:body={}",
                attention_sources.logical_len(),
                body_sources.logical_len()
            ));
        }
        self.record_full_call(
            block,
            stream_address,
            session_handle_address,
            attention_norm_function_handle,
            attention_norm_scale_device_address,
            call,
        )?;
        self.absorb_sources(attention_sources, 3, &format!("b{block}.attention"))?;
        self.absorb_sources(body_sources, 4, &format!("b{block}.body"))
    }

    pub fn record_full_packed(
        &mut self,
        block: usize,
        stream_address: u64,
        session_handle_address: u64,
        attention_norm_function_handle: u64,
        attention_norm_scale_device_address: u64,
        call: Q4FullBlockSessionExecuteV1,
        sources: Q4TokenBodySourceOwnership<T>,
    ) -> Result<(), String> {
        if sources.logical_len() != 7 {
            return Err(format!(
                "q4_token_body_full_source_count:b{block}.packed:{}!=7",
                sources.logical_len()
            ));
        }
        self.record_full_call(
            block,
            stream_address,
            session_handle_address,
            attention_norm_function_handle,
            attention_norm_scale_device_address,
            call,
        )?;
        self.absorb_sources(sources, 7, &format!("b{block}.packed"))
    }

    fn record_full_call(
        &mut self,
        block: usize,
        stream_address: u64,
        session_handle_address: u64,
        attention_norm_function_handle: u64,
        attention_norm_scale_device_address: u64,
        call: Q4FullBlockSessionExecuteV1,
    ) -> Result<(), String> {
        if !call.is_well_formed() || call.block_ordinal as usize != block {
            return Err(format!("q4_token_body_full_call_invalid:b{block}"));
        }
        self.validate_common(
            block,
            stream_address,
            session_handle_address,
            attention_norm_function_handle,
            attention_norm_scale_device_address,
            call.current_device_address,
            call.output_device_address,
        )?;
        let call_index = self.full_calls.len();
        self.blocks.push(Q4TokenBodyBlockPlanV1 {
            block_ordinal: block as u32,
            block_kind: Q4_TOKEN_BODY_BLOCK_KIND_FULL,
            call_index: call_index as u32,
            reserved_u32: 0,
            session_handle_address,
            current_device_address: call.current_device_address,
            output_device_address: call.output_device_address,
            attention_norm_function_handle,
            attention_norm_scale_device_address,
            reserved: self.attention_norm_q8_plan_reserved(),
        });
        self.full_calls.push(call);
        Ok(())
    }

    pub fn finish(self) -> Result<Q4TokenBodySession<T>, String> {
        if self.blocks.len() as u64 != Q4_TOKEN_BODY_BLOCK_COUNT
            || self.linear_calls.len() as u64 != Q4_TOKEN_BODY_LINEAR_BLOCK_COUNT
            || self.full_calls.len() as u64 != Q4_TOKEN_BODY_FULL_BLOCK_COUNT
            || self.stable_source_identities.len() as u64 != Q4_TOKEN_BODY_PROJECTION_COUNT
            || self.stream_address == 0
            || self.initial_hidden_device_address == 0
            || self.final_hidden_device_address == 0
        {
            return Err(format!(
                "q4_token_body_capture_incomplete:blocks={}:linear={}:full={}:sources={}:stream={}:initial={}:final={}",
                self.blocks.len(),
                self.linear_calls.len(),
                self.full_calls.len(),
                self.stable_source_identities.len(),
                self.stream_address,
                self.initial_hidden_device_address,
                self.final_hidden_device_address,
            ));
        }
        let role_plan_fingerprint_sha256 = fingerprint_sources(&self.stable_source_identities);
        let fingerprint_sha256 = fingerprint_plan(
            &self.blocks,
            &self.linear_calls,
            &self.full_calls,
            role_plan_fingerprint_sha256,
            self.attention_input_mode,
            self.fused_norm_q8,
            self.cooperative_ffn,
            self.gate_up_output_q8,
            self.fused_full_attention_append,
            self.attention_norm_q8_function_handle != 0,
            self.additional_cached_kernel_launches,
        );
        Ok(Q4TokenBodySession {
            blocks: self.blocks,
            linear_calls: self.linear_calls,
            full_calls: self.full_calls,
            _owned_sources: self.owned_sources,
            _persistent_sources: self.persistent_sources,
            logical_source_count: self.stable_source_identities.len(),
            stream_address: self.stream_address,
            initial_hidden_device_address: self.initial_hidden_device_address,
            final_hidden_device_address: self.final_hidden_device_address,
            active_hidden_device_address: self.final_hidden_device_address,
            attention_input_mode: self.attention_input_mode,
            fused_norm_q8: self.fused_norm_q8,
            cooperative_ffn: self.cooperative_ffn,
            gate_up_output_q8: self.gate_up_output_q8,
            fused_full_attention_append: self.fused_full_attention_append,
            primary_kv_bf16: self.primary_kv_bf16,
            attention_norm_q8: self.attention_norm_q8_function_handle != 0,
            additional_cached_kernel_launches: self.additional_cached_kernel_launches,
            role_plan_fingerprint_sha256,
            fingerprint_sha256,
            activation_range_observer_address: 0,
            cache_rows: None,
            executions: 0,
            elapsed_us: 0,
        })
    }

    fn absorb_sources(
        &mut self,
        mut ownership: Q4TokenBodySourceOwnership<T>,
        expected: usize,
        label: &str,
    ) -> Result<(), String> {
        if ownership.logical_len() != expected {
            return Err(format!(
                "q4_token_body_source_count:{label}:{}!={expected}",
                ownership.logical_len()
            ));
        }
        self.stable_source_identities
            .append(&mut ownership.stable_identities);
        self.owned_sources.append(&mut ownership.owned);
        if let Some(sources) = ownership.persistent {
            self.persistent_sources.push(sources);
        }
        Ok(())
    }

    fn validate_common(
        &mut self,
        block: usize,
        stream_address: u64,
        session_handle_address: u64,
        attention_norm_function_handle: u64,
        attention_norm_scale_device_address: u64,
        current_device_address: u64,
        output_device_address: u64,
    ) -> Result<(), String> {
        if block != self.blocks.len() || block >= Q4_TOKEN_BODY_BLOCK_COUNT as usize {
            return Err(format!(
                "q4_token_body_capture_order:{block}!={}",
                self.blocks.len()
            ));
        }
        if stream_address == 0
            || session_handle_address == 0
            || attention_norm_function_handle == 0
            || attention_norm_scale_device_address == 0
            || current_device_address == 0
            || output_device_address == 0
        {
            return Err(format!("q4_token_body_capture_address_missing:b{block}"));
        }
        if block == 0 {
            self.stream_address = stream_address;
            self.initial_hidden_device_address = current_device_address;
        } else {
            if self.stream_address != stream_address {
                return Err(format!("q4_token_body_capture_stream_changed:b{block}"));
            }
            if self.final_hidden_device_address != current_device_address {
                return Err(format!(
                    "q4_token_body_capture_hidden_chain:b{block}:{}!={current_device_address}",
                    self.final_hidden_device_address
                ));
            }
        }
        self.final_hidden_device_address = output_device_address;
        Ok(())
    }

    fn attention_norm_q8_plan_reserved(&self) -> [u64; 3] {
        if self.attention_norm_q8_function_handle == 0 {
            [0; 3]
        } else {
            [
                self.attention_norm_q8_function_handle,
                Q4_TOKEN_BODY_ATTENTION_NORM_Q8_PLAN_MARKER,
                0,
            ]
        }
    }
}

pub struct Q4TokenBodySession<T> {
    blocks: Vec<Q4TokenBodyBlockPlanV1>,
    linear_calls: Vec<Q4LinearBlockSessionExecuteV1>,
    full_calls: Vec<Q4FullBlockSessionExecuteV1>,
    _owned_sources: Vec<T>,
    _persistent_sources: Vec<Arc<Vec<T>>>,
    logical_source_count: usize,
    stream_address: u64,
    initial_hidden_device_address: u64,
    final_hidden_device_address: u64,
    active_hidden_device_address: u64,
    attention_input_mode: u32,
    fused_norm_q8: bool,
    cooperative_ffn: bool,
    gate_up_output_q8: bool,
    fused_full_attention_append: bool,
    primary_kv_bf16: bool,
    attention_norm_q8: bool,
    additional_cached_kernel_launches: u64,
    role_plan_fingerprint_sha256: [u8; 32],
    fingerprint_sha256: [u8; 32],
    activation_range_observer_address: u64,
    cache_rows: Option<u64>,
    executions: u64,
    elapsed_us: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Q4TokenBodyExecutionReceipt {
    pub cache_rows_before: u64,
    pub cache_rows_after: u64,
    pub elapsed_us: u64,
    pub linear_elapsed_us: u64,
    pub full_elapsed_us: u64,
    pub attention_norm_elapsed_us: u64,
    pub device_body_ns: u64,
    pub device_attention_norm_ns: u64,
    pub device_linear_block_ns: u64,
    pub device_full_block_ns: u64,
    pub device_event_record_count: u64,
    pub device_sync_count: u64,
    pub kernel_launch_count: u64,
    pub component_entry_count: u64,
    pub host_stage_returns_avoided: u64,
    pub static_plan_reuses: u64,
    pub executions: u64,
    pub cumulative_elapsed_us: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct Q4TokenBodyPreparedExecution {
    call: Q4TokenBodyExecuteCallV1,
    expected_launch_count: u64,
    expected_active_hidden_device_address: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct Q4TokenBodyPreparedPromptExecution {
    call: Q4TokenBodyExecuteCallV1,
    prompt_rows: u64,
}

impl Q4TokenBodyPreparedPromptExecution {
    pub fn call(&self) -> &Q4TokenBodyExecuteCallV1 {
        &self.call
    }

    pub fn prompt_rows(&self) -> u64 {
        self.prompt_rows
    }
}

impl Q4TokenBodyPreparedExecution {
    pub fn call(&self) -> &Q4TokenBodyExecuteCallV1 {
        &self.call
    }

    pub fn cache_rows_before(&self) -> u64 {
        self.call.cache_rows_before
    }
}

fn fused_norm_q8_requantize_enabled() -> bool {
    std::env::var("LOKAI_ENGINE_CUDA_Q4_FUSED_NORM_Q8_REQUANTIZE")
        .ok()
        .is_some_and(|value| matches!(value.trim(), "1" | "true" | "yes" | "on"))
}

fn q4_token_body_validation_flags(block_count: u64, total_blocks: u64) -> Result<u64, String> {
    if block_count == 0 || block_count > total_blocks {
        return Err(format!(
            "q4_token_body_validation_block_count:{block_count}/{total_blocks}"
        ));
    }
    let diagnostic_prefix_flags = if block_count == total_blocks {
        0
    } else {
        q4_token_body_diagnostic_prefix_flags(block_count)?
    };
    Ok(diagnostic_prefix_flags | Q4_TOKEN_BODY_EXECUTION_EXACT_PREFILL)
}

impl<T> Q4TokenBodySession<T> {
    #[doc(hidden)]
    pub fn set_activation_range_observer_for_validation(
        &mut self,
        observer_address: u64,
    ) -> Result<(), String> {
        if observer_address == 0 || self.cache_rows.is_some() || self.executions != 0 {
            return Err("q4_token_body_activation_observer_state_invalid".into());
        }
        self.activation_range_observer_address = observer_address;
        Ok(())
    }

    fn execution_extension_reserved(&self) -> [u64; 7] {
        [self.activation_range_observer_address, 0, 0, 0, 0, 0, 0]
    }

    pub fn stream_address(&self) -> u64 {
        self.stream_address
    }

    pub fn initial_hidden_device_address(&self) -> u64 {
        self.initial_hidden_device_address
    }

    pub fn final_hidden_device_address(&self) -> u64 {
        self.active_hidden_device_address
    }

    pub fn logical_source_count(&self) -> usize {
        self.logical_source_count
    }

    pub fn cache_rows(&self) -> Option<u64> {
        self.cache_rows
    }

    pub fn execution_count(&self) -> u64 {
        self.executions
    }

    pub fn rearm_request_accounting(&mut self) -> Result<(), String> {
        if self.cache_rows != Some(0) {
            return Err(format!("q4_token_body_rearm_rows:{:?}", self.cache_rows));
        }
        self.executions = 0;
        self.elapsed_us = 0;
        Ok(())
    }

    /// Adopt exact mutable state restored by the model owner into a fresh set
    /// of modular block sessions. The callback advances block-local logical
    /// row authority only after the device copies have completed.
    pub fn adopt_forked_cache_rows<F>(
        &mut self,
        cache_rows: u64,
        adopt: F,
    ) -> Result<Q4PromptBodyAdoptRowsResultV1, String>
    where
        F: FnOnce(&Q4PromptBodyAdoptRowsCallV1) -> Result<Q4PromptBodyAdoptRowsResultV1, String>,
    {
        let current_rows = self.cache_rows.unwrap_or(0);
        if cache_rows == 0 || current_rows != 0 {
            return Err(format!(
                "q4_token_body_adopt_forked_rows:rows={cache_rows}:current={:?}",
                self.cache_rows
            ));
        }
        let call = Q4PromptBodyAdoptRowsCallV1 {
            abi_version: Q4_PROMPT_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<Q4PromptBodyAdoptRowsCallV1>() as u32,
            block_plan_address: self.blocks.as_ptr() as usize as u64,
            block_count: self.blocks.len() as u64,
            expected_cache_rows: current_rows,
            target_cache_rows: cache_rows,
            token_plan_fingerprint_sha256: self.fingerprint_sha256,
            reserved: [0; 6],
        };
        if !call.is_well_formed() {
            return Err("q4_token_body_adopt_forked_rows_call_invalid".into());
        }
        let result = adopt(&call)?;
        if !result.is_well_formed()
            || result.status != Q4_PROMPT_BODY_COMPONENT_STATUS_OK
            || result.blocks_adopted != Q4_TOKEN_BODY_BLOCK_COUNT
            || result.linear_blocks_adopted != Q4_TOKEN_BODY_LINEAR_BLOCK_COUNT
            || result.full_blocks_adopted != Q4_TOKEN_BODY_FULL_BLOCK_COUNT
            || result.cache_rows_before != current_rows
            || result.cache_rows_after != cache_rows
        {
            return Err("q4_token_body_adopt_forked_rows_result_invalid".into());
        }
        self.cache_rows = Some(cache_rows);
        Ok(result)
    }

    pub fn rewind_cache_rows<F>(
        &mut self,
        expected_cache_rows: u64,
        target_cache_rows: u64,
        restored_hidden_device_address: u64,
        rewind: F,
    ) -> Result<Q4PromptBodyRewindResultV1, String>
    where
        F: FnOnce(&Q4PromptBodyRewindCallV1) -> Result<Q4PromptBodyRewindResultV1, String>,
    {
        if self.cache_rows != Some(expected_cache_rows)
            || target_cache_rows > expected_cache_rows
            || restored_hidden_device_address == 0
        {
            return Err(format!(
                "q4_token_body_rewind_state:rows={:?}:expected={expected_cache_rows}:target={target_cache_rows}:hidden={restored_hidden_device_address}",
                self.cache_rows
            ));
        }
        let call = Q4PromptBodyRewindCallV1 {
            abi_version: Q4_PROMPT_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<Q4PromptBodyRewindCallV1>() as u32,
            block_plan_address: self.blocks.as_ptr() as usize as u64,
            block_count: self.blocks.len() as u64,
            expected_cache_rows,
            target_cache_rows,
            token_plan_fingerprint_sha256: self.fingerprint_sha256,
            reserved: [0; 6],
        };
        if !call.is_well_formed() {
            return Err("q4_token_body_rewind_call_invalid".into());
        }
        let result = rewind(&call)?;
        if !result.is_well_formed()
            || result.status != Q4_PROMPT_BODY_COMPONENT_STATUS_OK
            || result.blocks_rewound != Q4_TOKEN_BODY_BLOCK_COUNT
            || result.linear_blocks_rewound != Q4_TOKEN_BODY_LINEAR_BLOCK_COUNT
            || result.full_blocks_rewound != Q4_TOKEN_BODY_FULL_BLOCK_COUNT
            || result.cache_rows_before != expected_cache_rows
            || result.cache_rows_after != target_cache_rows
        {
            return Err("q4_token_body_rewind_result_invalid".into());
        }
        self.cache_rows = Some(target_cache_rows);
        self.active_hidden_device_address = restored_hidden_device_address;
        Ok(result)
    }

    pub fn fingerprint_hex(&self) -> String {
        self.fingerprint_sha256
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    }

    pub fn execute<F>(
        &mut self,
        cache_rows_before: u64,
        diagnostic_flags: u64,
        execute: F,
    ) -> Result<Q4TokenBodyExecutionReceipt, String>
    where
        F: FnOnce(&Q4TokenBodyExecuteCallV1) -> Result<Q4TokenBodyComponentResultV1, String>,
    {
        self.execute_controlled(cache_rows_before, diagnostic_flags, false, execute)
    }

    pub fn execute_exact_prefill<F>(
        &mut self,
        cache_rows_before: u64,
        execute: F,
    ) -> Result<Q4TokenBodyExecutionReceipt, String>
    where
        F: FnOnce(&Q4TokenBodyExecuteCallV1) -> Result<Q4TokenBodyComponentResultV1, String>,
    {
        self.execute_controlled(
            cache_rows_before,
            Q4_TOKEN_BODY_EXECUTION_EXACT_PREFILL,
            true,
            execute,
        )
    }

    pub fn execute_exact_cached<F>(
        &mut self,
        cache_rows_before: u64,
        execute: F,
    ) -> Result<Q4TokenBodyExecutionReceipt, String>
    where
        F: FnOnce(&Q4TokenBodyExecuteCallV1) -> Result<Q4TokenBodyComponentResultV1, String>,
    {
        self.execute_controlled(
            cache_rows_before,
            Q4_TOKEN_BODY_EXECUTION_EXACT_CACHED,
            true,
            execute,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn execute_multimodal_cached<F>(
        &mut self,
        cache_rows_before: u64,
        logical_position: u64,
        rotary_cosine: &[f32],
        rotary_sine: &[f32],
        prompt_plan_fingerprint_sha256: [u8; 32],
        diagnostic_flags: u64,
        exact_f32: bool,
        execute: F,
    ) -> Result<Q4TokenBodyExecutionReceipt, String>
    where
        F: FnOnce(&Q4TokenBodyExecuteCallV2) -> Result<Q4TokenBodyComponentResultV1, String>,
    {
        if rotary_cosine.len() != 32
            || rotary_sine.len() != 32
            || rotary_cosine
                .iter()
                .chain(rotary_sine)
                .any(|value| !value.is_finite())
            || prompt_plan_fingerprint_sha256 == [0; 32]
            || diagnostic_flags
                & (Q4_TOKEN_BODY_EXECUTION_EXACT_PREFILL | Q4_TOKEN_BODY_EXECUTION_EXACT_CACHED)
                != 0
        {
            return Err("q4_token_body_multimodal_cached_rotary_invalid".into());
        }
        let controlled_flags = diagnostic_flags
            | if exact_f32 {
                Q4_TOKEN_BODY_EXECUTION_EXACT_CACHED
            } else {
                0
            };
        self.execute_controlled(
            cache_rows_before,
            controlled_flags,
            exact_f32,
            |base_call| {
                let call = Q4TokenBodyExecuteCallV2 {
                    abi_version: Q4_TOKEN_BODY_MULTIMODAL_ABI_V2,
                    struct_size: size_of::<Q4TokenBodyExecuteCallV2>() as u32,
                    base_call: *base_call,
                    rotary_cos_f32_host_address: rotary_cosine.as_ptr() as usize as u64,
                    rotary_sin_f32_host_address: rotary_sine.as_ptr() as usize as u64,
                    rotary_half_dim: 32,
                    logical_position,
                    prompt_plan_fingerprint_sha256,
                    reserved: [0; 6],
                };
                if !call.is_well_formed() {
                    return Err("q4_token_body_multimodal_cached_call_invalid".into());
                }
                execute(&call)
            },
        )
    }

    /// Prepare one cached token-body execution without entering the component
    /// or advancing host-visible session state. A row-set owner uses this to
    /// admit every lineage before beginning a block-major device lifecycle.
    pub fn prepare_cached_execution(
        &mut self,
        cache_rows_before: u64,
        exact_f32: bool,
    ) -> Result<Q4TokenBodyPreparedExecution, String> {
        if self
            .cache_rows
            .is_some_and(|rows| rows != cache_rows_before)
        {
            return Err(format!(
                "q4_token_body_prepare_rows_changed:{}!={cache_rows_before}",
                self.cache_rows.unwrap_or_default()
            ));
        }
        for call in &mut self.linear_calls {
            call.expected_cache_rows = cache_rows_before;
        }
        for call in &mut self.full_calls {
            call.expected_cache_rows = cache_rows_before;
        }
        let diagnostic_flags = if exact_f32 {
            Q4_TOKEN_BODY_EXECUTION_EXACT_CACHED
        } else {
            0
        };
        let call = Q4TokenBodyExecuteCallV1 {
            abi_version: Q4_TOKEN_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<Q4TokenBodyExecuteCallV1>() as u32,
            block_plan_address: self.blocks.as_ptr() as usize as u64,
            block_count: self.blocks.len() as u64,
            linear_calls_address: self.linear_calls.as_ptr() as usize as u64,
            linear_call_count: self.linear_calls.len() as u64,
            full_calls_address: self.full_calls.as_ptr() as usize as u64,
            full_call_count: self.full_calls.len() as u64,
            stream_address: self.stream_address,
            cache_rows_before,
            initial_hidden_device_address: self.initial_hidden_device_address,
            final_hidden_device_address: self.final_hidden_device_address,
            role_plan_fingerprint_sha256: self.role_plan_fingerprint_sha256,
            token_plan_fingerprint_sha256: self.fingerprint_sha256,
            diagnostic_flags,
            reserved: self.execution_extension_reserved(),
        };
        if !call.is_well_formed() {
            return Err("q4_token_body_prepare_call_invalid".into());
        }
        Ok(Q4TokenBodyPreparedExecution {
            call,
            expected_launch_count: self.expected_launch_count(exact_f32, diagnostic_flags),
            expected_active_hidden_device_address: if exact_f32 {
                self.exact_prefill_final_hidden_device_address()?
            } else {
                self.final_hidden_device_address
            },
        })
    }

    /// Commit the receipt returned for a previously prepared cached execution.
    /// Device state is owned by the component; this method advances only the
    /// session's validated cache, hidden-address, and accounting state.
    pub fn commit_cached_execution(
        &mut self,
        prepared: &Q4TokenBodyPreparedExecution,
        result: Q4TokenBodyComponentResultV1,
    ) -> Result<Q4TokenBodyExecutionReceipt, String> {
        self.commit_cached_execution_inner(prepared, result, false)
    }

    /// Commit one row whose physical kernels were shared with sibling rows.
    /// The aggregate row-set receipt owns the complete launch accounting; this
    /// row receipt carries only the launches attributed to this lineage.
    pub fn commit_shared_cached_execution(
        &mut self,
        prepared: &Q4TokenBodyPreparedExecution,
        result: Q4TokenBodyComponentResultV1,
    ) -> Result<Q4TokenBodyExecutionReceipt, String> {
        self.commit_cached_execution_inner(prepared, result, true)
    }

    fn commit_cached_execution_inner(
        &mut self,
        prepared: &Q4TokenBodyPreparedExecution,
        result: Q4TokenBodyComponentResultV1,
        shared_physical_launches: bool,
    ) -> Result<Q4TokenBodyExecutionReceipt, String> {
        let call = prepared.call;
        if self
            .cache_rows
            .is_some_and(|rows| rows != call.cache_rows_before)
            || call.stream_address != self.stream_address
            || call.block_plan_address != self.blocks.as_ptr() as usize as u64
            || call.linear_calls_address != self.linear_calls.as_ptr() as usize as u64
            || call.full_calls_address != self.full_calls.as_ptr() as usize as u64
            || call.role_plan_fingerprint_sha256 != self.role_plan_fingerprint_sha256
            || call.token_plan_fingerprint_sha256 != self.fingerprint_sha256
        {
            return Err("q4_token_body_commit_prepared_identity_changed".into());
        }
        let expected_rows_after = call
            .cache_rows_before
            .checked_add(1)
            .ok_or_else(|| "q4_token_body_commit_rows_overflow".to_string())?;
        if !result.is_well_formed(1)
            || result.status != Q4_TOKEN_BODY_COMPONENT_STATUS_OK
            || result.blocks_executed != Q4_TOKEN_BODY_BLOCK_COUNT
            || result.linear_blocks_executed != Q4_TOKEN_BODY_LINEAR_BLOCK_COUNT
            || result.full_blocks_executed != Q4_TOKEN_BODY_FULL_BLOCK_COUNT
            || result.cache_rows_after != expected_rows_after
            || if shared_physical_launches {
                result.kernel_launch_count == 0
                    || result.kernel_launch_count > prepared.expected_launch_count
            } else {
                result.kernel_launch_count != prepared.expected_launch_count
            }
        {
            return Err(format!(
                "q4_token_body_commit_result_invalid:shared={shared_physical_launches}:well_formed={}:status={}:blocks={}/{}:linear={}/{}:full={}/{}:cache={}/{}:launches={}/{}",
                result.is_well_formed(1),
                result.status,
                result.blocks_executed,
                Q4_TOKEN_BODY_BLOCK_COUNT,
                result.linear_blocks_executed,
                Q4_TOKEN_BODY_LINEAR_BLOCK_COUNT,
                result.full_blocks_executed,
                Q4_TOKEN_BODY_FULL_BLOCK_COUNT,
                result.cache_rows_after,
                expected_rows_after,
                result.kernel_launch_count,
                prepared.expected_launch_count,
            ));
        }
        self.active_hidden_device_address = prepared.expected_active_hidden_device_address;
        self.cache_rows = Some(expected_rows_after);
        self.executions = self.executions.saturating_add(1);
        self.elapsed_us = self.elapsed_us.saturating_add(result.elapsed_us);
        Ok(self.execution_receipt(call.cache_rows_before, result))
    }

    pub fn execute_exact_prompt<F>(
        &mut self,
        cache_rows_before: u64,
        prompt_rows: u64,
        buffers: &[Q4PromptBlockBuffersV1],
        linear_conv_rows_function_handle: u64,
        linear_recurrent_rows_function_handle: u64,
        q8_projection_tile4_function_handle: u64,
        q8_gate_up_tile4_function_handle: u64,
        q8_projection_tile8_function_handle: u64,
        q8_gate_up_tile8_function_handle: u64,
        q8_projection_vector_tile4_function_handle: u64,
        q8_gate_up_vector_tile4_function_handle: u64,
        q8_projection_vector_tile4_residual_function_handle: u64,
        q8_grouped_projection_function_handle: u64,
        full_attention_append_kv_rows4_host_parity_function_handle: u64,
        full_attention_source_order_rows4_host_parity_function_handle: u64,
        full_attention_append_kv_rows4_device_function_handle: u64,
        full_attention_segmented_rows4_function_handle: u64,
        execute: F,
    ) -> Result<Q4TokenBodyExecutionReceipt, String>
    where
        F: FnOnce(&Q4PromptBodyExecuteCallV1) -> Result<Q4PromptBodyComponentResultV1, String>,
    {
        if prompt_rows == 0
            || buffers.len() != Q4_TOKEN_BODY_BLOCK_COUNT as usize
            || self
                .cache_rows
                .is_some_and(|rows| rows != cache_rows_before)
        {
            return Err("q4_token_body_prompt_state_invalid".into());
        }
        for call in &mut self.linear_calls {
            call.expected_cache_rows = cache_rows_before;
        }
        for call in &mut self.full_calls {
            call.expected_cache_rows = cache_rows_before;
        }
        let token_call = Q4TokenBodyExecuteCallV1 {
            abi_version: Q4_TOKEN_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<Q4TokenBodyExecuteCallV1>() as u32,
            block_plan_address: self.blocks.as_ptr() as usize as u64,
            block_count: self.blocks.len() as u64,
            linear_calls_address: self.linear_calls.as_ptr() as usize as u64,
            linear_call_count: self.linear_calls.len() as u64,
            full_calls_address: self.full_calls.as_ptr() as usize as u64,
            full_call_count: self.full_calls.len() as u64,
            stream_address: self.stream_address,
            cache_rows_before,
            initial_hidden_device_address: self.initial_hidden_device_address,
            final_hidden_device_address: self.final_hidden_device_address,
            role_plan_fingerprint_sha256: self.role_plan_fingerprint_sha256,
            token_plan_fingerprint_sha256: self.fingerprint_sha256,
            diagnostic_flags: Q4_TOKEN_BODY_EXECUTION_EXACT_PREFILL,
            reserved: self.execution_extension_reserved(),
        };
        if !token_call.is_well_formed()
            || buffers
                .iter()
                .any(|buffer| !buffer.is_well_formed(prompt_rows))
        {
            return Err("q4_token_body_prompt_call_invalid".into());
        }
        let call = Q4PromptBodyExecuteCallV1 {
            abi_version: Q4_PROMPT_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<Q4PromptBodyExecuteCallV1>() as u32,
            token_body_call_address: (&token_call as *const Q4TokenBodyExecuteCallV1) as usize
                as u64,
            prompt_rows,
            block_buffers_address: buffers.as_ptr() as usize as u64,
            block_buffer_count: buffers.len() as u64,
            linear_conv_rows_function_handle,
            linear_recurrent_rows_function_handle,
            q8_projection_tile4_function_handle,
            q8_gate_up_tile4_function_handle,
            q8_projection_tile8_function_handle,
            q8_gate_up_tile8_function_handle,
            q8_projection_vector_tile4_function_handle,
            q8_gate_up_vector_tile4_function_handle,
            q8_projection_vector_tile4_residual_function_handle,
            q8_grouped_projection_function_handle,
            full_attention_append_kv_rows4_host_parity_function_handle,
            full_attention_source_order_rows4_host_parity_function_handle,
            full_attention_append_kv_rows4_device_function_handle,
            full_attention_segmented_rows4_function_handle,
        };
        if !call.is_well_formed() {
            return Err("q4_token_body_prompt_component_call_invalid".into());
        }
        let result = execute(&call)?;
        let expected_rows_after = cache_rows_before
            .checked_add(prompt_rows)
            .ok_or_else(|| "q4_token_body_prompt_rows_overflow".to_string())?;
        if !result.is_well_formed(1)
            || result.status != Q4_PROMPT_BODY_COMPONENT_STATUS_OK
            || result.prompt_rows != prompt_rows
            || result.blocks_executed != Q4_TOKEN_BODY_BLOCK_COUNT
            || result.linear_blocks_executed != Q4_TOKEN_BODY_LINEAR_BLOCK_COUNT
            || result.full_blocks_executed != Q4_TOKEN_BODY_FULL_BLOCK_COUNT
            || result.cache_rows_after != expected_rows_after
        {
            return Err("q4_token_body_prompt_result_invalid".into());
        }
        let terminal_row_offset = prompt_rows
            .saturating_sub(1)
            .checked_mul(Q4_PROMPT_HIDDEN_SIZE)
            .and_then(|values| values.checked_mul(size_of::<f32>() as u64))
            .ok_or_else(|| "q4_token_body_prompt_terminal_offset_overflow".to_string())?;
        self.active_hidden_device_address = result
            .output_rows_device_address
            .checked_add(terminal_row_offset)
            .ok_or_else(|| "q4_token_body_prompt_terminal_address_overflow".to_string())?;
        self.cache_rows = Some(expected_rows_after);
        self.executions = self.executions.saturating_add(1);
        self.elapsed_us = self.elapsed_us.saturating_add(result.elapsed_us);
        Ok(Q4TokenBodyExecutionReceipt {
            cache_rows_before,
            cache_rows_after: result.cache_rows_after,
            elapsed_us: result.elapsed_us,
            linear_elapsed_us: 0,
            full_elapsed_us: 0,
            attention_norm_elapsed_us: 0,
            device_body_ns: 0,
            device_attention_norm_ns: 0,
            device_linear_block_ns: 0,
            device_full_block_ns: 0,
            device_event_record_count: 0,
            device_sync_count: 0,
            kernel_launch_count: result.kernel_launch_count,
            component_entry_count: result.component_entry_count,
            host_stage_returns_avoided: prompt_rows.saturating_mul(Q4_TOKEN_BODY_BLOCK_COUNT),
            static_plan_reuses: Q4_TOKEN_BODY_PROJECTION_COUNT,
            executions: self.executions,
            cumulative_elapsed_us: self.elapsed_us,
        })
    }

    /// Execute one prompt chunk through the selected-block ABI in decoder
    /// order. This is a non-promoting equivalence path: a partial failure
    /// leaves block-local state divergent, so callers must discard the session.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn execute_exact_prompt_block_tile_for_validation<F>(
        &mut self,
        block_ordinal: usize,
        cache_rows_before: u64,
        prompt_rows: u64,
        buffers: &[Q4PromptBlockBuffersV1],
        linear_conv_rows_function_handle: u64,
        linear_recurrent_rows_function_handle: u64,
        q8_projection_tile4_function_handle: u64,
        q8_gate_up_tile4_function_handle: u64,
        q8_projection_tile8_function_handle: u64,
        q8_gate_up_tile8_function_handle: u64,
        q8_projection_vector_tile4_function_handle: u64,
        q8_gate_up_vector_tile4_function_handle: u64,
        q8_projection_vector_tile4_residual_function_handle: u64,
        q8_grouped_projection_function_handle: u64,
        full_attention_append_kv_rows4_host_parity_function_handle: u64,
        full_attention_source_order_rows4_host_parity_function_handle: u64,
        full_attention_append_kv_rows4_device_function_handle: u64,
        full_attention_segmented_rows4_function_handle: u64,
        mut execute: F,
    ) -> Result<Q4PromptBodyComponentResultV1, String>
    where
        F: FnMut(&Q4PromptBlockPrefillCallV1) -> Result<Q4PromptBodyComponentResultV1, String>,
    {
        if prompt_rows == 0 || buffers.len() != Q4_TOKEN_BODY_BLOCK_COUNT as usize {
            return Err("q4_token_body_block_tile_shape_invalid".into());
        }
        let block = *self
            .blocks
            .get(block_ordinal)
            .ok_or_else(|| format!("q4_token_body_block_tile_ordinal_invalid:{block_ordinal}"))?;
        match block.block_kind {
            Q4_TOKEN_BODY_BLOCK_KIND_LINEAR => {
                let call = self
                    .linear_calls
                    .get_mut(block.call_index as usize)
                    .ok_or_else(|| {
                        format!("q4_token_body_block_tile_linear_call_missing:{block_ordinal}")
                    })?;
                call.expected_cache_rows = cache_rows_before;
            }
            Q4_TOKEN_BODY_BLOCK_KIND_FULL => {
                let call = self
                    .full_calls
                    .get_mut(block.call_index as usize)
                    .ok_or_else(|| {
                        format!("q4_token_body_block_tile_full_call_missing:{block_ordinal}")
                    })?;
                call.expected_cache_rows = cache_rows_before;
            }
            _ => {
                return Err(format!(
                    "q4_token_body_block_tile_kind_invalid:{block_ordinal}:{}",
                    block.block_kind
                ));
            }
        }
        let token_call = Q4TokenBodyExecuteCallV1 {
            abi_version: Q4_TOKEN_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<Q4TokenBodyExecuteCallV1>() as u32,
            block_plan_address: self.blocks.as_ptr() as usize as u64,
            block_count: self.blocks.len() as u64,
            linear_calls_address: self.linear_calls.as_ptr() as usize as u64,
            linear_call_count: self.linear_calls.len() as u64,
            full_calls_address: self.full_calls.as_ptr() as usize as u64,
            full_call_count: self.full_calls.len() as u64,
            stream_address: self.stream_address,
            cache_rows_before,
            initial_hidden_device_address: self.initial_hidden_device_address,
            final_hidden_device_address: self.final_hidden_device_address,
            role_plan_fingerprint_sha256: self.role_plan_fingerprint_sha256,
            token_plan_fingerprint_sha256: self.fingerprint_sha256,
            diagnostic_flags: Q4_TOKEN_BODY_EXECUTION_EXACT_PREFILL,
            reserved: self.execution_extension_reserved(),
        };
        let base_call = Q4PromptBodyExecuteCallV1 {
            abi_version: Q4_PROMPT_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<Q4PromptBodyExecuteCallV1>() as u32,
            token_body_call_address: (&token_call as *const Q4TokenBodyExecuteCallV1) as usize
                as u64,
            prompt_rows,
            block_buffers_address: buffers.as_ptr() as usize as u64,
            block_buffer_count: buffers.len() as u64,
            linear_conv_rows_function_handle,
            linear_recurrent_rows_function_handle,
            q8_projection_tile4_function_handle,
            q8_gate_up_tile4_function_handle,
            q8_projection_tile8_function_handle,
            q8_gate_up_tile8_function_handle,
            q8_projection_vector_tile4_function_handle,
            q8_gate_up_vector_tile4_function_handle,
            q8_projection_vector_tile4_residual_function_handle,
            q8_grouped_projection_function_handle,
            full_attention_append_kv_rows4_host_parity_function_handle,
            full_attention_source_order_rows4_host_parity_function_handle,
            full_attention_append_kv_rows4_device_function_handle,
            full_attention_segmented_rows4_function_handle,
        };
        let call = Q4PromptBlockPrefillCallV1 {
            abi_version: Q4_PROMPT_BLOCK_PREFILL_ABI_V1,
            struct_size: size_of::<Q4PromptBlockPrefillCallV1>() as u32,
            base_call,
            block_ordinal: block_ordinal as u32,
            expected_block_kind: block.block_kind,
            expected_cache_rows: cache_rows_before,
            token_plan_fingerprint_sha256: self.fingerprint_sha256,
            reserved: [0; 4],
        };
        if !token_call.is_well_formed()
            || !call.is_well_formed()
            || buffers
                .iter()
                .any(|buffer| !buffer.is_well_formed(prompt_rows))
        {
            return Err(format!(
                "q4_token_body_block_tile_call_invalid:{block_ordinal}"
            ));
        }
        let result = execute(&call)?;
        let expected_rows_after = cache_rows_before
            .checked_add(prompt_rows)
            .ok_or_else(|| "q4_token_body_block_tile_rows_overflow".to_string())?;
        let expected_linear = u64::from(block.block_kind == Q4_TOKEN_BODY_BLOCK_KIND_LINEAR);
        let expected_full = u64::from(block.block_kind == Q4_TOKEN_BODY_BLOCK_KIND_FULL);
        if !result.is_well_formed(Q4_PROMPT_BLOCK_PREFILL_OPERATION)
            || result.status != Q4_PROMPT_BODY_COMPONENT_STATUS_OK
            || result.prompt_rows != prompt_rows
            || result.blocks_executed != 1
            || result.linear_blocks_executed != expected_linear
            || result.full_blocks_executed != expected_full
            || result.cache_rows_after != expected_rows_after
            || result.output_rows_device_address != buffers[block_ordinal].output_device_address
        {
            return Err(format!(
                "q4_token_body_block_tile_result_invalid:{block_ordinal}"
            ));
        }
        Ok(result)
    }

    /// Commit parent session authority only after every selected block has
    /// consumed every prompt tile. A failed traversal must discard the session.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn commit_exact_prompt_block_major_for_validation(
        &mut self,
        cache_rows_before: u64,
        prompt_rows: u64,
        terminal_hidden_device_address: u64,
        elapsed_us: u64,
        kernel_launch_count: u64,
        component_entry_count: u64,
    ) -> Result<Q4TokenBodyExecutionReceipt, String> {
        if prompt_rows == 0
            || terminal_hidden_device_address == 0
            || self
                .cache_rows
                .is_some_and(|rows| rows != cache_rows_before)
        {
            return Err("q4_token_body_block_major_commit_state_invalid".into());
        }
        let cache_rows_after = cache_rows_before
            .checked_add(prompt_rows)
            .ok_or_else(|| "q4_token_body_block_major_commit_rows_overflow".to_string())?;
        for call in &mut self.linear_calls {
            call.expected_cache_rows = cache_rows_after;
        }
        for call in &mut self.full_calls {
            call.expected_cache_rows = cache_rows_after;
        }
        self.active_hidden_device_address = terminal_hidden_device_address;
        self.cache_rows = Some(cache_rows_after);
        self.executions = self.executions.saturating_add(1);
        self.elapsed_us = self.elapsed_us.saturating_add(elapsed_us);
        Ok(Q4TokenBodyExecutionReceipt {
            cache_rows_before,
            cache_rows_after,
            elapsed_us,
            linear_elapsed_us: 0,
            full_elapsed_us: 0,
            attention_norm_elapsed_us: 0,
            device_body_ns: 0,
            device_attention_norm_ns: 0,
            device_linear_block_ns: 0,
            device_full_block_ns: 0,
            device_event_record_count: 0,
            device_sync_count: 0,
            kernel_launch_count,
            component_entry_count,
            host_stage_returns_avoided: prompt_rows.saturating_mul(Q4_TOKEN_BODY_BLOCK_COUNT),
            static_plan_reuses: Q4_TOKEN_BODY_PROJECTION_COUNT,
            executions: self.executions,
            cumulative_elapsed_us: self.elapsed_us,
        })
    }

    /// Execute one prompt chunk through the selected-block ABI in decoder
    /// order. This is a non-promoting equivalence path: a partial failure
    /// leaves block-local state divergent, so callers must discard the session.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn execute_exact_prompt_blocks_for_validation<F>(
        &mut self,
        cache_rows_before: u64,
        prompt_rows: u64,
        buffers: &[Q4PromptBlockBuffersV1],
        linear_conv_rows_function_handle: u64,
        linear_recurrent_rows_function_handle: u64,
        q8_projection_tile4_function_handle: u64,
        q8_gate_up_tile4_function_handle: u64,
        q8_projection_tile8_function_handle: u64,
        q8_gate_up_tile8_function_handle: u64,
        q8_projection_vector_tile4_function_handle: u64,
        q8_gate_up_vector_tile4_function_handle: u64,
        q8_projection_vector_tile4_residual_function_handle: u64,
        q8_grouped_projection_function_handle: u64,
        full_attention_append_kv_rows4_host_parity_function_handle: u64,
        full_attention_source_order_rows4_host_parity_function_handle: u64,
        full_attention_append_kv_rows4_device_function_handle: u64,
        full_attention_segmented_rows4_function_handle: u64,
        mut execute: F,
    ) -> Result<Q4TokenBodyExecutionReceipt, String>
    where
        F: FnMut(&Q4PromptBlockPrefillCallV1) -> Result<Q4PromptBodyComponentResultV1, String>,
    {
        if prompt_rows == 0
            || buffers.len() != Q4_TOKEN_BODY_BLOCK_COUNT as usize
            || self
                .cache_rows
                .is_some_and(|rows| rows != cache_rows_before)
        {
            return Err("q4_token_body_block_prefill_state_invalid".into());
        }
        for call in &mut self.linear_calls {
            call.expected_cache_rows = cache_rows_before;
        }
        for call in &mut self.full_calls {
            call.expected_cache_rows = cache_rows_before;
        }
        let token_call = Q4TokenBodyExecuteCallV1 {
            abi_version: Q4_TOKEN_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<Q4TokenBodyExecuteCallV1>() as u32,
            block_plan_address: self.blocks.as_ptr() as usize as u64,
            block_count: self.blocks.len() as u64,
            linear_calls_address: self.linear_calls.as_ptr() as usize as u64,
            linear_call_count: self.linear_calls.len() as u64,
            full_calls_address: self.full_calls.as_ptr() as usize as u64,
            full_call_count: self.full_calls.len() as u64,
            stream_address: self.stream_address,
            cache_rows_before,
            initial_hidden_device_address: self.initial_hidden_device_address,
            final_hidden_device_address: self.final_hidden_device_address,
            role_plan_fingerprint_sha256: self.role_plan_fingerprint_sha256,
            token_plan_fingerprint_sha256: self.fingerprint_sha256,
            diagnostic_flags: Q4_TOKEN_BODY_EXECUTION_EXACT_PREFILL,
            reserved: self.execution_extension_reserved(),
        };
        if !token_call.is_well_formed()
            || buffers
                .iter()
                .any(|buffer| !buffer.is_well_formed(prompt_rows))
        {
            return Err("q4_token_body_block_prefill_call_invalid".into());
        }
        let base_call = Q4PromptBodyExecuteCallV1 {
            abi_version: Q4_PROMPT_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<Q4PromptBodyExecuteCallV1>() as u32,
            token_body_call_address: (&token_call as *const Q4TokenBodyExecuteCallV1) as usize
                as u64,
            prompt_rows,
            block_buffers_address: buffers.as_ptr() as usize as u64,
            block_buffer_count: buffers.len() as u64,
            linear_conv_rows_function_handle,
            linear_recurrent_rows_function_handle,
            q8_projection_tile4_function_handle,
            q8_gate_up_tile4_function_handle,
            q8_projection_tile8_function_handle,
            q8_gate_up_tile8_function_handle,
            q8_projection_vector_tile4_function_handle,
            q8_gate_up_vector_tile4_function_handle,
            q8_projection_vector_tile4_residual_function_handle,
            q8_grouped_projection_function_handle,
            full_attention_append_kv_rows4_host_parity_function_handle,
            full_attention_source_order_rows4_host_parity_function_handle,
            full_attention_append_kv_rows4_device_function_handle,
            full_attention_segmented_rows4_function_handle,
        };
        let expected_rows_after = cache_rows_before
            .checked_add(prompt_rows)
            .ok_or_else(|| "q4_token_body_block_prefill_rows_overflow".to_string())?;
        let mut elapsed_us = 0u64;
        let mut kernel_launch_count = 0u64;
        let mut component_entry_count = 0u64;
        for (block_ordinal, block) in self.blocks.iter().enumerate() {
            let call = Q4PromptBlockPrefillCallV1 {
                abi_version: Q4_PROMPT_BLOCK_PREFILL_ABI_V1,
                struct_size: size_of::<Q4PromptBlockPrefillCallV1>() as u32,
                base_call,
                block_ordinal: block_ordinal as u32,
                expected_block_kind: block.block_kind,
                expected_cache_rows: cache_rows_before,
                token_plan_fingerprint_sha256: self.fingerprint_sha256,
                reserved: [0; 4],
            };
            if !call.is_well_formed() {
                return Err(format!(
                    "q4_token_body_block_prefill_component_call_invalid:{block_ordinal}"
                ));
            }
            let result = execute(&call)?;
            let expected_linear = u64::from(block.block_kind == Q4_TOKEN_BODY_BLOCK_KIND_LINEAR);
            let expected_full = u64::from(block.block_kind == Q4_TOKEN_BODY_BLOCK_KIND_FULL);
            if !result.is_well_formed(Q4_PROMPT_BLOCK_PREFILL_OPERATION)
                || result.status != Q4_PROMPT_BODY_COMPONENT_STATUS_OK
                || result.prompt_rows != prompt_rows
                || result.blocks_executed != 1
                || result.linear_blocks_executed != expected_linear
                || result.full_blocks_executed != expected_full
                || result.cache_rows_after != expected_rows_after
                || result.output_rows_device_address != buffers[block_ordinal].output_device_address
            {
                return Err(format!(
                    "q4_token_body_block_prefill_result_invalid:{block_ordinal}"
                ));
            }
            elapsed_us = elapsed_us.saturating_add(result.elapsed_us);
            kernel_launch_count = kernel_launch_count.saturating_add(result.kernel_launch_count);
            component_entry_count =
                component_entry_count.saturating_add(result.component_entry_count);
        }
        let terminal_row_offset = prompt_rows
            .saturating_sub(1)
            .checked_mul(Q4_PROMPT_HIDDEN_SIZE)
            .and_then(|values| values.checked_mul(size_of::<f32>() as u64))
            .ok_or_else(|| "q4_token_body_block_prefill_terminal_offset_overflow".to_string())?;
        self.active_hidden_device_address = buffers
            .last()
            .ok_or_else(|| "q4_token_body_block_prefill_output_missing".to_string())?
            .output_device_address
            .checked_add(terminal_row_offset)
            .ok_or_else(|| "q4_token_body_block_prefill_terminal_address_overflow".to_string())?;
        self.cache_rows = Some(expected_rows_after);
        self.executions = self.executions.saturating_add(1);
        self.elapsed_us = self.elapsed_us.saturating_add(elapsed_us);
        Ok(Q4TokenBodyExecutionReceipt {
            cache_rows_before,
            cache_rows_after: expected_rows_after,
            elapsed_us,
            linear_elapsed_us: 0,
            full_elapsed_us: 0,
            attention_norm_elapsed_us: 0,
            device_body_ns: 0,
            device_attention_norm_ns: 0,
            device_linear_block_ns: 0,
            device_full_block_ns: 0,
            device_event_record_count: 0,
            device_sync_count: 0,
            kernel_launch_count,
            component_entry_count,
            host_stage_returns_avoided: prompt_rows.saturating_mul(Q4_TOKEN_BODY_BLOCK_COUNT),
            static_plan_reuses: Q4_TOKEN_BODY_PROJECTION_COUNT,
            executions: self.executions,
            cumulative_elapsed_us: self.elapsed_us,
        })
    }

    /// Prepare one independent prompt lineage for a shared physical prompt
    /// transaction. Immutable model sources may be shared by the component,
    /// but this call keeps every mutable block-session identity distinct.
    pub fn prepare_exact_prompt_execution(
        &mut self,
        cache_rows_before: u64,
        prompt_rows: u64,
    ) -> Result<Q4TokenBodyPreparedPromptExecution, String> {
        if prompt_rows == 0
            || self
                .cache_rows
                .is_some_and(|rows| rows != cache_rows_before)
        {
            return Err("q4_token_body_prepare_prompt_state_invalid".into());
        }
        for call in &mut self.linear_calls {
            call.expected_cache_rows = cache_rows_before;
        }
        for call in &mut self.full_calls {
            call.expected_cache_rows = cache_rows_before;
        }
        let call = Q4TokenBodyExecuteCallV1 {
            abi_version: Q4_TOKEN_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<Q4TokenBodyExecuteCallV1>() as u32,
            block_plan_address: self.blocks.as_ptr() as usize as u64,
            block_count: self.blocks.len() as u64,
            linear_calls_address: self.linear_calls.as_ptr() as usize as u64,
            linear_call_count: self.linear_calls.len() as u64,
            full_calls_address: self.full_calls.as_ptr() as usize as u64,
            full_call_count: self.full_calls.len() as u64,
            stream_address: self.stream_address,
            cache_rows_before,
            initial_hidden_device_address: self.initial_hidden_device_address,
            final_hidden_device_address: self.final_hidden_device_address,
            role_plan_fingerprint_sha256: self.role_plan_fingerprint_sha256,
            token_plan_fingerprint_sha256: self.fingerprint_sha256,
            diagnostic_flags: Q4_TOKEN_BODY_EXECUTION_EXACT_PREFILL,
            reserved: self.execution_extension_reserved(),
        };
        if !call.is_well_formed() {
            return Err("q4_token_body_prepare_prompt_call_invalid".into());
        }
        Ok(Q4TokenBodyPreparedPromptExecution { call, prompt_rows })
    }

    /// Commit one lineage after an independently stateful prompt batch. The
    /// aggregate receipt owns physical launch accounting; this lineage receipt
    /// advances only its cache, terminal hidden address, and wall accounting.
    pub fn commit_shared_prompt_execution(
        &mut self,
        prepared: &Q4TokenBodyPreparedPromptExecution,
        sequence_ordinal: usize,
        sequence: Q4PromptBatchSequenceResultV1,
        aggregate: Q4PromptBatchResultV1,
    ) -> Result<Q4TokenBodyExecutionReceipt, String> {
        let call = prepared.call;
        let expected_rows_after = call
            .cache_rows_before
            .checked_add(prepared.prompt_rows)
            .ok_or_else(|| "q4_token_body_commit_prompt_rows_overflow".to_string())?;
        if self
            .cache_rows
            .is_some_and(|rows| rows != call.cache_rows_before)
            || call.stream_address != self.stream_address
            || call.block_plan_address != self.blocks.as_ptr() as usize as u64
            || call.linear_calls_address != self.linear_calls.as_ptr() as usize as u64
            || call.full_calls_address != self.full_calls.as_ptr() as usize as u64
            || call.role_plan_fingerprint_sha256 != self.role_plan_fingerprint_sha256
            || call.token_plan_fingerprint_sha256 != self.fingerprint_sha256
        {
            return Err("q4_token_body_commit_prompt_identity_changed".into());
        }
        if aggregate.status != Q4_PROMPT_BATCH_STATUS_OK
            || aggregate.sequences_executed == 0
            || aggregate.blocks_executed != Q4_TOKEN_BODY_BLOCK_COUNT
            || aggregate.linear_blocks_executed != Q4_TOKEN_BODY_LINEAR_BLOCK_COUNT
            || aggregate.full_blocks_executed != Q4_TOKEN_BODY_FULL_BLOCK_COUNT
            || !sequence.is_well_formed(sequence_ordinal)
            || sequence.status != Q4_PROMPT_BATCH_STATUS_OK
            || sequence.prompt_rows != prepared.prompt_rows
            || sequence.cache_rows_before != call.cache_rows_before
            || sequence.cache_rows_after != expected_rows_after
        {
            return Err("q4_token_body_commit_prompt_result_invalid".into());
        }
        self.active_hidden_device_address = sequence.terminal_output_device_address;
        self.cache_rows = Some(expected_rows_after);
        self.executions = self.executions.saturating_add(1);
        self.elapsed_us = self.elapsed_us.saturating_add(aggregate.elapsed_us);
        Ok(Q4TokenBodyExecutionReceipt {
            cache_rows_before: call.cache_rows_before,
            cache_rows_after: expected_rows_after,
            elapsed_us: aggregate.elapsed_us,
            linear_elapsed_us: 0,
            full_elapsed_us: 0,
            attention_norm_elapsed_us: 0,
            device_body_ns: 0,
            device_attention_norm_ns: 0,
            device_linear_block_ns: 0,
            device_full_block_ns: 0,
            device_event_record_count: 0,
            device_sync_count: 0,
            kernel_launch_count: 0,
            component_entry_count: 0,
            host_stage_returns_avoided: prepared
                .prompt_rows
                .saturating_mul(Q4_TOKEN_BODY_BLOCK_COUNT),
            static_plan_reuses: Q4_TOKEN_BODY_PROJECTION_COUNT,
            executions: self.executions,
            cumulative_elapsed_us: self.elapsed_us,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn execute_exact_multimodal_prompt<F>(
        &mut self,
        cache_rows_before: u64,
        prompt_rows: u64,
        buffers: &[Q4PromptBlockBuffersV1],
        linear_conv_rows_function_handle: u64,
        linear_recurrent_rows_function_handle: u64,
        q8_projection_tile4_function_handle: u64,
        q8_gate_up_tile4_function_handle: u64,
        q8_projection_tile8_function_handle: u64,
        q8_gate_up_tile8_function_handle: u64,
        q8_projection_vector_tile4_function_handle: u64,
        q8_gate_up_vector_tile4_function_handle: u64,
        q8_projection_vector_tile4_residual_function_handle: u64,
        q8_grouped_projection_function_handle: u64,
        full_attention_append_kv_rows4_host_parity_function_handle: u64,
        full_attention_source_order_rows4_host_parity_function_handle: u64,
        full_attention_append_kv_rows4_device_function_handle: u64,
        full_attention_segmented_rows4_function_handle: u64,
        rotary_cosine: &[f32],
        rotary_sine: &[f32],
        prompt_plan_fingerprint_sha256: [u8; 32],
        execute: F,
    ) -> Result<Q4TokenBodyExecutionReceipt, String>
    where
        F: FnOnce(&Q4PromptBodyExecuteCallV2) -> Result<Q4PromptBodyComponentResultV1, String>,
    {
        let expected_rotary_values = usize::try_from(prompt_rows)
            .ok()
            .and_then(|rows| rows.checked_mul(32))
            .ok_or_else(|| "q4_token_body_multimodal_rotary_size_overflow".to_string())?;
        if rotary_cosine.len() != expected_rotary_values
            || rotary_sine.len() != expected_rotary_values
            || rotary_cosine
                .iter()
                .chain(rotary_sine)
                .any(|value| !value.is_finite())
            || prompt_plan_fingerprint_sha256 == [0; 32]
        {
            return Err("q4_token_body_multimodal_rotary_invalid".into());
        }
        self.execute_exact_prompt(
            cache_rows_before,
            prompt_rows,
            buffers,
            linear_conv_rows_function_handle,
            linear_recurrent_rows_function_handle,
            q8_projection_tile4_function_handle,
            q8_gate_up_tile4_function_handle,
            q8_projection_tile8_function_handle,
            q8_gate_up_tile8_function_handle,
            q8_projection_vector_tile4_function_handle,
            q8_gate_up_vector_tile4_function_handle,
            q8_projection_vector_tile4_residual_function_handle,
            q8_grouped_projection_function_handle,
            full_attention_append_kv_rows4_host_parity_function_handle,
            full_attention_source_order_rows4_host_parity_function_handle,
            full_attention_append_kv_rows4_device_function_handle,
            full_attention_segmented_rows4_function_handle,
            |base_call| {
                let call = Q4PromptBodyExecuteCallV2 {
                    abi_version: Q4_PROMPT_BODY_MULTIMODAL_ABI_V2,
                    struct_size: size_of::<Q4PromptBodyExecuteCallV2>() as u32,
                    base_call: *base_call,
                    rotary_cos_f32_host_address: rotary_cosine.as_ptr() as usize as u64,
                    rotary_sin_f32_host_address: rotary_sine.as_ptr() as usize as u64,
                    rotary_rows: prompt_rows,
                    rotary_half_dim: 32,
                    prompt_plan_fingerprint_sha256,
                    reserved: [0; 6],
                };
                if !call.is_well_formed() {
                    return Err("q4_token_body_multimodal_component_call_invalid".into());
                }
                execute(&call)
            },
        )
    }

    fn execute_controlled<F>(
        &mut self,
        cache_rows_before: u64,
        diagnostic_flags: u64,
        exact_f32: bool,
        execute: F,
    ) -> Result<Q4TokenBodyExecutionReceipt, String>
    where
        F: FnOnce(&Q4TokenBodyExecuteCallV1) -> Result<Q4TokenBodyComponentResultV1, String>,
    {
        let requested_exact_f32 = diagnostic_flags
            & (Q4_TOKEN_BODY_EXECUTION_EXACT_PREFILL | Q4_TOKEN_BODY_EXECUTION_EXACT_CACHED)
            != 0;
        if exact_f32 != requested_exact_f32
            || ((diagnostic_flags & Q4_TOKEN_BODY_EXECUTION_EXACT_PREFILL != 0)
                && (diagnostic_flags & Q4_TOKEN_BODY_EXECUTION_EXACT_CACHED != 0))
        {
            return Err("q4_token_body_session_execution_mode_mismatch".into());
        }
        if self
            .cache_rows
            .is_some_and(|rows| rows != cache_rows_before)
        {
            return Err(format!(
                "q4_token_body_session_rows_changed:{}!={cache_rows_before}",
                self.cache_rows.unwrap_or_default()
            ));
        }
        for call in &mut self.linear_calls {
            call.expected_cache_rows = cache_rows_before;
        }
        for call in &mut self.full_calls {
            call.expected_cache_rows = cache_rows_before;
        }
        let call = Q4TokenBodyExecuteCallV1 {
            abi_version: Q4_TOKEN_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<Q4TokenBodyExecuteCallV1>() as u32,
            block_plan_address: self.blocks.as_ptr() as usize as u64,
            block_count: self.blocks.len() as u64,
            linear_calls_address: self.linear_calls.as_ptr() as usize as u64,
            linear_call_count: self.linear_calls.len() as u64,
            full_calls_address: self.full_calls.as_ptr() as usize as u64,
            full_call_count: self.full_calls.len() as u64,
            stream_address: self.stream_address,
            cache_rows_before,
            initial_hidden_device_address: self.initial_hidden_device_address,
            final_hidden_device_address: self.final_hidden_device_address,
            role_plan_fingerprint_sha256: self.role_plan_fingerprint_sha256,
            token_plan_fingerprint_sha256: self.fingerprint_sha256,
            diagnostic_flags,
            reserved: self.execution_extension_reserved(),
        };
        if !call.is_well_formed() {
            return Err("q4_token_body_session_call_invalid".into());
        }
        let result = execute(&call)?;
        let expected_rows_after = cache_rows_before.saturating_add(1);
        let expected_launch_count = self.expected_launch_count(exact_f32, diagnostic_flags);
        if !result.is_well_formed(1)
            || result.status != Q4_TOKEN_BODY_COMPONENT_STATUS_OK
            || result.blocks_executed != Q4_TOKEN_BODY_BLOCK_COUNT
            || result.linear_blocks_executed != Q4_TOKEN_BODY_LINEAR_BLOCK_COUNT
            || result.full_blocks_executed != Q4_TOKEN_BODY_FULL_BLOCK_COUNT
            || result.cache_rows_after != expected_rows_after
            || result.kernel_launch_count != expected_launch_count
        {
            return Err("q4_token_body_session_result_invalid".into());
        }
        self.active_hidden_device_address = if exact_f32 {
            self.exact_prefill_final_hidden_device_address()?
        } else {
            self.final_hidden_device_address
        };
        self.cache_rows = Some(expected_rows_after);
        self.executions = self.executions.saturating_add(1);
        self.elapsed_us = self.elapsed_us.saturating_add(result.elapsed_us);
        Ok(Q4TokenBodyExecutionReceipt {
            cache_rows_before,
            cache_rows_after: result.cache_rows_after,
            elapsed_us: result.elapsed_us,
            linear_elapsed_us: result.linear_elapsed_us,
            full_elapsed_us: result.full_elapsed_us,
            attention_norm_elapsed_us: result.attention_norm_elapsed_us,
            device_body_ns: result.device_body_ns,
            device_attention_norm_ns: result.device_attention_norm_ns,
            device_linear_block_ns: result.device_linear_block_ns,
            device_full_block_ns: result.device_full_block_ns,
            device_event_record_count: result.device_event_record_count,
            device_sync_count: result.device_sync_count,
            kernel_launch_count: result.kernel_launch_count,
            component_entry_count: result.component_entry_count,
            host_stage_returns_avoided: result.host_stage_returns_avoided,
            static_plan_reuses: result.static_plan_reuses,
            executions: self.executions,
            cumulative_elapsed_us: self.elapsed_us,
        })
    }

    fn expected_launch_count(&self, exact_f32: bool, diagnostic_flags: u64) -> u64 {
        let count = if exact_f32 {
            Q4_TOKEN_BODY_EXACT_PREFILL_KERNEL_LAUNCH_COUNT
        } else {
            Q4_TOKEN_BODY_KERNEL_LAUNCH_COUNT
        }
        .saturating_add(
            if self.attention_input_mode == Q4_ATTENTION_INPUT_GROUPED_Q8
                && (exact_f32 || !self.attention_norm_q8)
            {
                Q4_TOKEN_BODY_BLOCK_COUNT
            } else {
                0
            },
        )
        .saturating_sub(
            if !exact_f32 && self.fused_norm_q8 && !fused_norm_q8_requantize_enabled() {
                Q4_TOKEN_BODY_BLOCK_COUNT
            } else {
                0
            },
        )
        .saturating_sub(if !exact_f32 && self.cooperative_ffn {
            Q4_TOKEN_BODY_BLOCK_COUNT.saturating_mul(2)
        } else {
            0
        })
        .saturating_sub(if !exact_f32 && self.gate_up_output_q8 {
            Q4_TOKEN_BODY_BLOCK_COUNT
        } else {
            0
        })
        .saturating_add(
            if diagnostic_flags & Q4_TOKEN_BODY_EXECUTION_EXACT_PREFILL == 0 {
                self.additional_cached_kernel_launches
            } else {
                0
            },
        );
        count
            .saturating_sub(if self.fused_full_attention_append {
                Q4_TOKEN_BODY_FULL_BLOCK_COUNT
            } else {
                0
            })
            .saturating_add(q4_decode_bf16_gemm_attention_launch_delta(
                q4_decode_bf16_gemm_attention_requested(),
                self.primary_kv_bf16,
                q4_decode_full_attention_group_heads(),
                self.fused_full_attention_append,
                Q4_TOKEN_BODY_FULL_BLOCK_COUNT,
            ))
    }

    fn execution_receipt(
        &self,
        cache_rows_before: u64,
        result: Q4TokenBodyComponentResultV1,
    ) -> Q4TokenBodyExecutionReceipt {
        Q4TokenBodyExecutionReceipt {
            cache_rows_before,
            cache_rows_after: result.cache_rows_after,
            elapsed_us: result.elapsed_us,
            linear_elapsed_us: result.linear_elapsed_us,
            full_elapsed_us: result.full_elapsed_us,
            attention_norm_elapsed_us: result.attention_norm_elapsed_us,
            device_body_ns: result.device_body_ns,
            device_attention_norm_ns: result.device_attention_norm_ns,
            device_linear_block_ns: result.device_linear_block_ns,
            device_full_block_ns: result.device_full_block_ns,
            device_event_record_count: result.device_event_record_count,
            device_sync_count: result.device_sync_count,
            kernel_launch_count: result.kernel_launch_count,
            component_entry_count: result.component_entry_count,
            host_stage_returns_avoided: result.host_stage_returns_avoided,
            static_plan_reuses: result.static_plan_reuses,
            executions: self.executions,
            cumulative_elapsed_us: self.elapsed_us,
        }
    }

    fn exact_prefill_final_hidden_device_address(&self) -> Result<u64, String> {
        let block = self
            .blocks
            .last()
            .ok_or_else(|| "q4_token_body_session_final_block_missing".to_string())?;
        let address = match block.block_kind {
            Q4_TOKEN_BODY_BLOCK_KIND_LINEAR => self
                .linear_calls
                .get(block.call_index as usize)
                .map(|call| call.output_device_address),
            Q4_TOKEN_BODY_BLOCK_KIND_FULL => self
                .full_calls
                .get(block.call_index as usize)
                .map(|call| call.output_device_address),
            _ => None,
        }
        .ok_or_else(|| "q4_token_body_session_final_call_missing".to_string())?;
        (address != 0)
            .then_some(address)
            .ok_or_else(|| "q4_token_body_session_exact_final_missing".to_string())
    }

    /// Diagnostic-only prefix execution used to localize an exactness defect.
    /// It does not commit a coherent token cache and the caller must discard
    /// the session after inspecting the selected block output.
    #[doc(hidden)]
    pub fn execute_prefix_for_validation<F>(
        &mut self,
        cache_rows_before: u64,
        block_count: u64,
        exact_cached: bool,
        execute: F,
    ) -> Result<(Q4TokenBodyComponentResultV1, u64), String>
    where
        F: FnOnce(&Q4TokenBodyExecuteCallV1) -> Result<Q4TokenBodyComponentResultV1, String>,
    {
        let mut diagnostic_flags =
            q4_token_body_validation_flags(block_count, self.blocks.len() as u64)?;
        if exact_cached {
            diagnostic_flags &= !Q4_TOKEN_BODY_EXECUTION_EXACT_PREFILL;
            diagnostic_flags |= Q4_TOKEN_BODY_EXECUTION_EXACT_CACHED;
        }
        for call in &mut self.linear_calls {
            call.expected_cache_rows = cache_rows_before;
        }
        for call in &mut self.full_calls {
            call.expected_cache_rows = cache_rows_before;
        }
        let output_device_address = self.blocks[block_count as usize - 1].output_device_address;
        let call = Q4TokenBodyExecuteCallV1 {
            abi_version: Q4_TOKEN_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<Q4TokenBodyExecuteCallV1>() as u32,
            block_plan_address: self.blocks.as_ptr() as usize as u64,
            block_count: self.blocks.len() as u64,
            linear_calls_address: self.linear_calls.as_ptr() as usize as u64,
            linear_call_count: self.linear_calls.len() as u64,
            full_calls_address: self.full_calls.as_ptr() as usize as u64,
            full_call_count: self.full_calls.len() as u64,
            stream_address: self.stream_address,
            cache_rows_before,
            initial_hidden_device_address: self.initial_hidden_device_address,
            final_hidden_device_address: self.final_hidden_device_address,
            role_plan_fingerprint_sha256: self.role_plan_fingerprint_sha256,
            token_plan_fingerprint_sha256: self.fingerprint_sha256,
            diagnostic_flags,
            reserved: self.execution_extension_reserved(),
        };
        if !call.is_well_formed() {
            return Err("q4_token_body_prefix_call_invalid".into());
        }
        let result = execute(&call)?;
        let expected_linear = self.blocks[..block_count as usize]
            .iter()
            .filter(|block| block.block_kind == Q4_TOKEN_BODY_BLOCK_KIND_LINEAR)
            .count() as u64;
        let expected_full = block_count.saturating_sub(expected_linear);
        let expected_launch_count = block_count
            .saturating_mul(
                Q4_TOKEN_BODY_EXACT_PREFILL_KERNEL_LAUNCH_COUNT / Q4_TOKEN_BODY_BLOCK_COUNT,
            )
            .saturating_add(
                if self.attention_input_mode == Q4_ATTENTION_INPUT_GROUPED_Q8 {
                    block_count
                } else {
                    0
                },
            )
            .saturating_sub(if self.fused_full_attention_append {
                expected_full
            } else {
                0
            })
            .saturating_add(q4_decode_bf16_gemm_attention_launch_delta(
                q4_decode_bf16_gemm_attention_requested(),
                self.primary_kv_bf16,
                q4_decode_full_attention_group_heads(),
                self.fused_full_attention_append,
                expected_full,
            ));
        if result.status != Q4_TOKEN_BODY_COMPONENT_STATUS_OK
            || result.blocks_executed != block_count
            || result.linear_blocks_executed != expected_linear
            || result.full_blocks_executed != expected_full
            || result.kernel_launch_count != expected_launch_count
        {
            return Err("q4_token_body_prefix_result_invalid".into());
        }
        Ok((result, output_device_address))
    }
}

fn fingerprint_sources(identities: &[String]) -> [u8; 32] {
    let mut digest = Sha256::new();
    digest.update(b"lokai.q4_token_body.sources.v1\0");
    for identity in identities {
        digest.update((identity.len() as u64).to_le_bytes());
        digest.update(identity.as_bytes());
    }
    digest.finalize().into()
}

fn fingerprint_plan(
    blocks: &[Q4TokenBodyBlockPlanV1],
    linear_calls: &[Q4LinearBlockSessionExecuteV1],
    full_calls: &[Q4FullBlockSessionExecuteV1],
    role_plan: [u8; 32],
    attention_input_mode: u32,
    fused_norm_q8: bool,
    cooperative_ffn: bool,
    gate_up_output_q8: bool,
    fused_full_attention_append: bool,
    attention_norm_q8: bool,
    additional_cached_kernel_launches: u64,
) -> [u8; 32] {
    let mut digest = Sha256::new();
    digest.update(b"lokai.q4_token_body.plan.v1\0");
    digest.update(role_plan);
    digest.update(attention_input_mode.to_le_bytes());
    digest.update([u8::from(fused_norm_q8)]);
    if cooperative_ffn {
        digest.update(b"cooperative_ffn");
    }
    if gate_up_output_q8 {
        digest.update(b"gate_up_output_q8");
    }
    digest.update([u8::from(fused_full_attention_append)]);
    digest.update([u8::from(attention_norm_q8)]);
    digest.update(additional_cached_kernel_launches.to_le_bytes());
    for block in blocks {
        digest.update(block.block_ordinal.to_le_bytes());
        digest.update(block.block_kind.to_le_bytes());
        digest.update(block.call_index.to_le_bytes());
        digest.update(block.session_handle_address.to_le_bytes());
        digest.update(block.current_device_address.to_le_bytes());
        digest.update(block.output_device_address.to_le_bytes());
        digest.update(block.attention_norm_function_handle.to_le_bytes());
        digest.update(block.attention_norm_scale_device_address.to_le_bytes());
        for value in block.reserved {
            digest.update(value.to_le_bytes());
        }
    }
    for call in linear_calls {
        digest.update(call.block_ordinal.to_le_bytes());
        digest.update(call.state_identity_sha256);
        for address in call.attention_payload_device_addresses {
            digest.update(address.to_le_bytes());
        }
        digest.update(call.mixer_payload_device_address.to_le_bytes());
        digest.update(call.gate_payload_device_address.to_le_bytes());
        digest.update(call.up_payload_device_address.to_le_bytes());
        digest.update(call.down_payload_device_address.to_le_bytes());
    }
    for call in full_calls {
        digest.update(call.block_ordinal.to_le_bytes());
        digest.update(call.state_identity_sha256);
        for address in call.attention_payload_device_addresses {
            digest.update(address.to_le_bytes());
        }
        digest.update(call.mixer_payload_device_address.to_le_bytes());
        digest.update(call.gate_payload_device_address.to_le_bytes());
        digest.update(call.up_payload_device_address.to_le_bytes());
        digest.update(call.down_payload_device_address.to_le_bytes());
    }
    digest.finalize().into()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn incomplete_capture_fails_closed() {
        let capture = Q4TokenBodyCapture::<usize>::new();
        assert!(capture
            .finish()
            .err()
            .expect("incomplete capture must fail")
            .starts_with("q4_token_body_capture_incomplete"));
    }

    #[test]
    fn source_ownership_requires_one_identity_per_physical_source() {
        assert!(Q4TokenBodySourceOwnership::new(vec![1usize], None, Vec::new()).is_err());
        assert!(Q4TokenBodySourceOwnership::new(vec![1usize], None, vec!["source".into()]).is_ok());
    }

    #[test]
    fn packed_source_ownership_separates_arenas_from_tensor_identities() {
        let identities = (0..8).map(|index| format!("source-{index}")).collect();
        let packed = Q4TokenBodySourceOwnership::new_packed(vec![41usize], None, identities)
            .expect("one packed arena can retain eight logical sources");
        assert_eq!(packed.physical_owner_count(), 1);
        assert_eq!(packed.logical_len(), 8);
    }

    #[test]
    fn packed_source_ownership_fails_closed_without_owner_or_identity() {
        assert_eq!(
            Q4TokenBodySourceOwnership::<usize>::new_packed(
                Vec::new(),
                None,
                vec!["source".into()],
            )
            .err()
            .as_deref(),
            Some("q4_token_body_packed_source_owner_missing")
        );
        assert_eq!(
            Q4TokenBodySourceOwnership::new_packed(vec![1usize], None, Vec::new())
                .err()
                .as_deref(),
            Some("q4_token_body_packed_source_identity_missing")
        );
    }

    #[test]
    fn validation_flags_distinguish_prefix_from_full_depth() {
        assert_eq!(
            q4_token_body_validation_flags(17, Q4_TOKEN_BODY_BLOCK_COUNT).unwrap(),
            q4_token_body_diagnostic_prefix_flags(17).unwrap()
                | Q4_TOKEN_BODY_EXECUTION_EXACT_PREFILL
        );
        assert_eq!(
            q4_token_body_validation_flags(Q4_TOKEN_BODY_BLOCK_COUNT, Q4_TOKEN_BODY_BLOCK_COUNT)
                .unwrap(),
            Q4_TOKEN_BODY_EXECUTION_EXACT_PREFILL
        );
        assert!(q4_token_body_validation_flags(0, Q4_TOKEN_BODY_BLOCK_COUNT).is_err());
        assert!(q4_token_body_validation_flags(
            Q4_TOKEN_BODY_BLOCK_COUNT + 1,
            Q4_TOKEN_BODY_BLOCK_COUNT
        )
        .is_err());
    }

    #[test]
    fn decode_bf16_gemm_attention_accounts_for_exact_candidate_topology() {
        assert_eq!(
            q4_decode_bf16_gemm_attention_launch_delta(true, true, 1, false, 16),
            64
        );
        assert_eq!(
            q4_decode_bf16_gemm_attention_launch_delta(true, false, 1, false, 16),
            80
        );
        assert_eq!(
            q4_decode_bf16_gemm_attention_launch_delta(true, false, 1, false, 3),
            15
        );
    }

    #[test]
    fn decode_bf16_gemm_attention_keeps_other_topologies_unchanged() {
        assert_eq!(
            q4_decode_bf16_gemm_attention_launch_delta(false, false, 1, false, 16),
            0
        );
        assert_eq!(
            q4_decode_bf16_gemm_attention_launch_delta(true, false, 2, false, 16),
            0
        );
        assert_eq!(
            q4_decode_bf16_gemm_attention_launch_delta(true, false, 1, true, 16),
            0
        );
    }
}
