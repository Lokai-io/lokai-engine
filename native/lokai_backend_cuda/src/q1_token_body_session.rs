//! Persistent physical plan for one exact Q1 64-block token body.
//!
//! This owner retains source leases, block calls, device addresses, cache-row
//! progression, and execution accounting. It is intentionally independent of
//! the compatibility engine and can be held by a whole-session runtime module.

use crate::q1_full_block_contract::Q1FullBlockExecuteCallV1;
use crate::q1_linear_block_contract::Q1LinearBlockExecuteCallV1;
#[cfg(test)]
use crate::q1_prompt_prefill_contract::Q1_PROMPT_PREFILL_MAX_ROWS;
use crate::q1_token_body_contract::{
    Q1TokenBodyBlockPlanV1, Q1TokenBodyComponentResultV1, Q1TokenBodyExecuteCallV1,
    Q1_TOKEN_BODY_BLOCK_COUNT, Q1_TOKEN_BODY_BLOCK_KIND_FULL, Q1_TOKEN_BODY_BLOCK_KIND_LINEAR,
    Q1_TOKEN_BODY_COMPONENT_ABI_V1, Q1_TOKEN_BODY_COMPONENT_STATUS_OK,
    Q1_TOKEN_BODY_EXECUTION_POLICY_LINEAR_GRAPH, Q1_TOKEN_BODY_FULL_BLOCK_COUNT,
    Q1_TOKEN_BODY_LINEAR_BLOCK_COUNT, Q1_TOKEN_BODY_MAX_CONTEXT_ROWS,
    Q1_TOKEN_BODY_PROJECTION_COUNT,
};
use crate::q1_token_chain_contract::{
    Q1TokenChainComponentResultV1, Q1_TOKEN_CHAIN_COMPONENT_STATUS_OK, Q1_TOKEN_CHAIN_MAX_STEPS,
};
use crate::q1_token_execution_contract::{
    Q1TokenExecutionComponentResultV1, Q1_TOKEN_EXECUTION_COMPONENT_STATUS_OK,
};
use sha2::{Digest, Sha256};
use std::mem::size_of;
use std::sync::Arc;

pub struct Q1TokenBodySourceOwnership<T> {
    owned: Vec<T>,
    persistent: Option<Arc<Vec<T>>>,
    stable_identities: Vec<String>,
}

impl<T> Q1TokenBodySourceOwnership<T> {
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
                "q1_token_body_source_identity_count:{}!={}",
                stable_identities.len(),
                logical_len
            ));
        }
        if stable_identities.iter().any(|identity| identity.is_empty()) {
            return Err("q1_token_body_source_identity_empty".into());
        }
        Ok(Self {
            owned,
            persistent,
            stable_identities,
        })
    }

    /// Retains one or more physical arenas that jointly back several exact
    /// logical sources. The identities remain one-per-projection even when a
    /// block's payloads share a packed device allocation.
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
            return Err("q1_token_body_packed_source_owner_missing".into());
        }
        if stable_identities.is_empty() {
            return Err("q1_token_body_packed_source_identity_missing".into());
        }
        if stable_identities.iter().any(|identity| identity.is_empty()) {
            return Err("q1_token_body_source_identity_empty".into());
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

pub struct Q1TokenBodyCapture<T> {
    blocks: Vec<Q1TokenBodyBlockPlanV1>,
    linear_calls: Vec<Q1LinearBlockExecuteCallV1>,
    full_calls: Vec<Q1FullBlockExecuteCallV1>,
    owned_sources: Vec<T>,
    persistent_sources: Vec<Arc<Vec<T>>>,
    stable_source_identities: Vec<String>,
    stream_address: u64,
    initial_hidden_device_address: u64,
    final_hidden_device_address: u64,
}

impl<T> Default for Q1TokenBodyCapture<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> Q1TokenBodyCapture<T> {
    pub fn new() -> Self {
        Self {
            blocks: Vec::with_capacity(Q1_TOKEN_BODY_BLOCK_COUNT as usize),
            linear_calls: Vec::with_capacity(Q1_TOKEN_BODY_LINEAR_BLOCK_COUNT as usize),
            full_calls: Vec::with_capacity(Q1_TOKEN_BODY_FULL_BLOCK_COUNT as usize),
            owned_sources: Vec::with_capacity(Q1_TOKEN_BODY_PROJECTION_COUNT as usize),
            persistent_sources: Vec::with_capacity(Q1_TOKEN_BODY_BLOCK_COUNT as usize),
            stable_source_identities: Vec::with_capacity(Q1_TOKEN_BODY_PROJECTION_COUNT as usize),
            stream_address: 0,
            initial_hidden_device_address: 0,
            final_hidden_device_address: 0,
        }
    }

    pub fn block_count(&self) -> usize {
        self.blocks.len()
    }

    pub fn record_linear(
        &mut self,
        block: usize,
        attention_norm_device_address: u64,
        call: Q1LinearBlockExecuteCallV1,
        attention_sources: Q1TokenBodySourceOwnership<T>,
        body_sources: Q1TokenBodySourceOwnership<T>,
    ) -> Result<(), String> {
        if attention_sources.logical_len() != 4 {
            return Err(format!(
                "q1_token_body_source_count:b{block}.attention:{}!=4",
                attention_sources.logical_len()
            ));
        }
        if body_sources.logical_len() != 4 {
            return Err(format!(
                "q1_token_body_source_count:b{block}.body:{}!=4",
                body_sources.logical_len()
            ));
        }
        self.record_linear_call(block, attention_norm_device_address, call)?;
        self.absorb_sources(attention_sources, 4, &format!("b{block}.attention"))?;
        self.absorb_sources(body_sources, 4, &format!("b{block}.body"))
    }

    /// Record one linear block whose eight projection sources share one or
    /// more packed physical arenas. Logical source order remains
    /// attention[4], output projection, FFN gate/up/down.
    pub fn record_linear_packed(
        &mut self,
        block: usize,
        attention_norm_device_address: u64,
        call: Q1LinearBlockExecuteCallV1,
        sources: Q1TokenBodySourceOwnership<T>,
    ) -> Result<(), String> {
        if sources.logical_len() != 8 {
            return Err(format!(
                "q1_token_body_source_count:b{block}.packed:{}!=8",
                sources.logical_len()
            ));
        }
        self.record_linear_call(block, attention_norm_device_address, call)?;
        self.absorb_sources(sources, 8, &format!("b{block}.packed"))
    }

    fn record_linear_call(
        &mut self,
        block: usize,
        attention_norm_device_address: u64,
        call: Q1LinearBlockExecuteCallV1,
    ) -> Result<(), String> {
        if !call.is_well_formed() || call.block_ordinal as usize != block {
            return Err(format!("q1_token_body_linear_call_invalid:b{block}"));
        }
        self.validate_common(
            block,
            call.stream_address,
            call.residual_device_address,
            call.attention_input_device_address,
            call.output_device_address,
        )?;
        let call_index = self.linear_calls.len();
        self.blocks.push(Q1TokenBodyBlockPlanV1 {
            block_ordinal: block as u32,
            block_kind: Q1_TOKEN_BODY_BLOCK_KIND_LINEAR,
            call_index: call_index as u32,
            reserved_u32: 0,
            attention_norm_device_address,
            current_device_address: call.residual_device_address,
            attention_input_device_address: call.attention_input_device_address,
            reserved: [0; 4],
        });
        self.linear_calls.push(call);
        Ok(())
    }

    pub fn record_full(
        &mut self,
        block: usize,
        attention_norm_device_address: u64,
        call: Q1FullBlockExecuteCallV1,
        attention_sources: Q1TokenBodySourceOwnership<T>,
        body_sources: Q1TokenBodySourceOwnership<T>,
    ) -> Result<(), String> {
        if attention_sources.logical_len() != 3 {
            return Err(format!(
                "q1_token_body_source_count:b{block}.attention:{}!=3",
                attention_sources.logical_len()
            ));
        }
        if body_sources.logical_len() != 4 {
            return Err(format!(
                "q1_token_body_source_count:b{block}.body:{}!=4",
                body_sources.logical_len()
            ));
        }
        self.record_full_call(block, attention_norm_device_address, call)?;
        self.absorb_sources(attention_sources, 3, &format!("b{block}.attention"))?;
        self.absorb_sources(body_sources, 4, &format!("b{block}.body"))
    }

    /// Record one full-attention block whose seven projection sources share
    /// one or more packed physical arenas. Logical source order remains
    /// q/k/v, output projection, FFN gate/up/down.
    pub fn record_full_packed(
        &mut self,
        block: usize,
        attention_norm_device_address: u64,
        call: Q1FullBlockExecuteCallV1,
        sources: Q1TokenBodySourceOwnership<T>,
    ) -> Result<(), String> {
        if sources.logical_len() != 7 {
            return Err(format!(
                "q1_token_body_source_count:b{block}.packed:{}!=7",
                sources.logical_len()
            ));
        }
        self.record_full_call(block, attention_norm_device_address, call)?;
        self.absorb_sources(sources, 7, &format!("b{block}.packed"))
    }

    fn record_full_call(
        &mut self,
        block: usize,
        attention_norm_device_address: u64,
        call: Q1FullBlockExecuteCallV1,
    ) -> Result<(), String> {
        if !call.is_well_formed() || call.block_ordinal as usize != block {
            return Err(format!("q1_token_body_full_call_invalid:b{block}"));
        }
        self.validate_common(
            block,
            call.stream_address,
            call.residual_device_address,
            call.attention_input_device_address,
            call.output_device_address,
        )?;
        let call_index = self.full_calls.len();
        self.blocks.push(Q1TokenBodyBlockPlanV1 {
            block_ordinal: block as u32,
            block_kind: Q1_TOKEN_BODY_BLOCK_KIND_FULL,
            call_index: call_index as u32,
            reserved_u32: 0,
            attention_norm_device_address,
            current_device_address: call.residual_device_address,
            attention_input_device_address: call.attention_input_device_address,
            reserved: [0; 4],
        });
        self.full_calls.push(call);
        Ok(())
    }

    pub fn finish(self) -> Result<Q1TokenBodySession<T>, String> {
        if self.blocks.len() as u64 != Q1_TOKEN_BODY_BLOCK_COUNT
            || self.linear_calls.len() as u64 != Q1_TOKEN_BODY_LINEAR_BLOCK_COUNT
            || self.full_calls.len() as u64 != Q1_TOKEN_BODY_FULL_BLOCK_COUNT
            || self.stable_source_identities.len() as u64 != Q1_TOKEN_BODY_PROJECTION_COUNT
            || self.stream_address == 0
            || self.initial_hidden_device_address == 0
            || self.final_hidden_device_address == 0
        {
            return Err(format!(
                "q1_token_body_capture_incomplete:blocks={}:linear={}:full={}:sources={}:stream={}:initial={}:final={}",
                self.blocks.len(),
                self.linear_calls.len(),
                self.full_calls.len(),
                self.stable_source_identities.len(),
                self.stream_address,
                self.initial_hidden_device_address,
                self.final_hidden_device_address,
            ));
        }
        let role_plan_fingerprint = self.linear_calls[0].role_plan_fingerprint_sha256;
        if role_plan_fingerprint == [0; 32]
            || self
                .linear_calls
                .iter()
                .any(|call| call.role_plan_fingerprint_sha256 != role_plan_fingerprint)
            || self
                .full_calls
                .iter()
                .any(|call| call.role_plan_fingerprint_sha256 != role_plan_fingerprint)
        {
            return Err("q1_token_body_capture_role_plan_changed".into());
        }
        let fingerprint_sha256 = fingerprint(
            &self.blocks,
            &self.linear_calls,
            &self.full_calls,
            &self.stable_source_identities,
        );
        Ok(Q1TokenBodySession {
            blocks: self.blocks,
            linear_calls: self.linear_calls,
            full_calls: self.full_calls,
            _owned_sources: self.owned_sources,
            _persistent_sources: self.persistent_sources,
            logical_source_count: self.stable_source_identities.len(),
            stream_address: self.stream_address,
            initial_hidden_device_address: self.initial_hidden_device_address,
            final_hidden_device_address: self.final_hidden_device_address,
            fingerprint_sha256,
            cache_rows: None,
            execution_policy_flags: None,
            executions: 0,
            elapsed_us: 0,
        })
    }

    fn absorb_sources(
        &mut self,
        mut ownership: Q1TokenBodySourceOwnership<T>,
        expected: usize,
        label: &str,
    ) -> Result<(), String> {
        if ownership.logical_len() != expected {
            return Err(format!(
                "q1_token_body_source_count:{label}:{}!={expected}",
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
        current_device_address: u64,
        attention_input_device_address: u64,
        output_device_address: u64,
    ) -> Result<(), String> {
        if block != self.blocks.len() || block >= Q1_TOKEN_BODY_BLOCK_COUNT as usize {
            return Err(format!(
                "q1_token_body_capture_order:{block}!={}",
                self.blocks.len()
            ));
        }
        if stream_address == 0
            || current_device_address == 0
            || attention_input_device_address == 0
            || output_device_address == 0
        {
            return Err(format!("q1_token_body_capture_address_missing:b{block}"));
        }
        if block == 0 {
            self.stream_address = stream_address;
            self.initial_hidden_device_address = current_device_address;
        } else {
            if self.stream_address != stream_address {
                return Err(format!("q1_token_body_capture_stream_changed:b{block}"));
            }
            if self.final_hidden_device_address != current_device_address {
                return Err(format!(
                    "q1_token_body_capture_hidden_chain:b{block}:{}!={current_device_address}",
                    self.final_hidden_device_address
                ));
            }
        }
        self.final_hidden_device_address = output_device_address;
        Ok(())
    }
}

pub struct Q1TokenBodySession<T> {
    blocks: Vec<Q1TokenBodyBlockPlanV1>,
    linear_calls: Vec<Q1LinearBlockExecuteCallV1>,
    full_calls: Vec<Q1FullBlockExecuteCallV1>,
    _owned_sources: Vec<T>,
    _persistent_sources: Vec<Arc<Vec<T>>>,
    logical_source_count: usize,
    stream_address: u64,
    initial_hidden_device_address: u64,
    final_hidden_device_address: u64,
    fingerprint_sha256: [u8; 32],
    cache_rows: Option<u64>,
    execution_policy_flags: Option<u64>,
    executions: u64,
    elapsed_us: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Q1TokenBodyExecutionReceipt {
    pub cache_rows_before: u64,
    pub cache_rows_after: u64,
    pub elapsed_us: u64,
    pub requested_policy_flags: u64,
    pub effective_policy_flags: u64,
    pub host_submission_count: u64,
    pub graph_capture_count: u64,
    pub graph_launch_count: u64,
    pub graph_node_count: u64,
    pub executions: u64,
    pub cumulative_elapsed_us: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct Q1TokenBodyPreparedExecution {
    call: Q1TokenBodyExecuteCallV1,
}

impl Q1TokenBodyPreparedExecution {
    pub fn call(&self) -> &Q1TokenBodyExecuteCallV1 {
        &self.call
    }
}

impl<T> Q1TokenBodySession<T> {
    pub fn stream_address(&self) -> u64 {
        self.stream_address
    }

    pub fn initial_hidden_device_address(&self) -> u64 {
        self.initial_hidden_device_address
    }

    pub fn final_hidden_device_address(&self) -> u64 {
        self.final_hidden_device_address
    }

    pub fn cache_rows(&self) -> Option<u64> {
        self.cache_rows
    }

    pub fn logical_source_count(&self) -> usize {
        self.logical_source_count
    }

    pub fn execution_count(&self) -> u64 {
        self.executions
    }

    /// Release logical row ownership between independent work units while
    /// retaining the immutable body plan and physical source allocations.
    /// The model owner must restore recurrent device state before calling this.
    pub fn rearm_independent_work(&mut self) {
        self.cache_rows = None;
        self.execution_policy_flags = None;
        for call in &mut self.full_calls {
            call.cache_rows_before = 0;
        }
    }

    /// Move an exact-prefill session onto one qualified decode policy after
    /// the prompt transaction has committed. The backend transition callback
    /// runs before logical ownership changes so a rejected physical transition
    /// cannot leave the session contract ahead of the device runtime.
    pub fn transition_prefill_to_decode_policy<F>(
        &mut self,
        execution_policy_flags: u64,
        transition: F,
    ) -> Result<(), String>
    where
        F: FnOnce() -> Result<(), String>,
    {
        if self.cache_rows.is_none_or(|rows| rows == 0)
            || self.execution_policy_flags != Some(0)
            || execution_policy_flags != Q1_TOKEN_BODY_EXECUTION_POLICY_LINEAR_GRAPH
        {
            return Err(format!(
                "q1_token_body_prefill_decode_policy_transition_invalid:rows={:?}:current={:?}:requested={execution_policy_flags}",
                self.cache_rows, self.execution_policy_flags
            ));
        }
        transition()?;
        self.execution_policy_flags = Some(execution_policy_flags);
        Ok(())
    }

    /// Adopt cache-row authority after a qualified sibling-lineage state fork.
    /// No model-body execution is counted because only mutable device state was
    /// copied; subsequent suffix execution starts at the adopted row.
    pub fn adopt_forked_cache_rows(&mut self, cache_rows: u64) -> Result<(), String> {
        if cache_rows == 0 || self.cache_rows.is_some() || self.execution_policy_flags.is_some() {
            return Err(format!(
                "q1_token_body_adopt_forked_rows:rows={cache_rows}:current={:?}:policy={:?}",
                self.cache_rows, self.execution_policy_flags
            ));
        }
        if self
            .full_calls
            .iter()
            .any(|call| cache_rows >= call.cache_capacity_rows)
        {
            return Err(format!(
                "q1_token_body_adopt_forked_rows_capacity:{cache_rows}"
            ));
        }
        self.cache_rows = Some(cache_rows);
        self.execution_policy_flags = Some(0);
        Ok(())
    }

    pub fn fingerprint_sha256(&self) -> [u8; 32] {
        self.fingerprint_sha256
    }

    pub fn fingerprint_hex(&self) -> String {
        hex_digest(&self.fingerprint_sha256)
    }

    pub fn block_kind(&self, block_ordinal: usize) -> Result<u32, String> {
        let block = self
            .blocks
            .get(block_ordinal)
            .ok_or_else(|| format!("q1_token_body_block_ordinal_oob:{block_ordinal}"))?;
        if block.block_ordinal as usize != block_ordinal {
            return Err(format!(
                "q1_token_body_block_ordinal_mismatch:{block_ordinal}!={}",
                block.block_ordinal
            ));
        }
        Ok(block.block_kind)
    }

    /// Prepare a cached row for a block-major row-set execution without
    /// advancing host-visible state. Row-set execution deliberately excludes
    /// graph policies until a multi-row graph lifecycle is qualified.
    pub fn prepare_cached_row_set_execution(
        &mut self,
        cache_rows_before: u64,
    ) -> Result<Q1TokenBodyPreparedExecution, String> {
        if self
            .cache_rows
            .is_some_and(|rows| rows != cache_rows_before)
        {
            return Err(format!(
                "q1_token_body_prepare_rows_changed:{}!={cache_rows_before}",
                self.cache_rows.unwrap_or_default()
            ));
        }
        if self
            .execution_policy_flags
            .is_some_and(|policy| policy != 0)
        {
            return Err("q1_token_body_prepare_row_set_graph_policy_active".into());
        }
        for call in &mut self.full_calls {
            if cache_rows_before >= call.cache_capacity_rows {
                return Err(format!(
                    "q1_token_body_prepare_full_capacity:b{}:{cache_rows_before}>={}",
                    call.block_ordinal, call.cache_capacity_rows
                ));
            }
            call.cache_rows_before = cache_rows_before;
        }
        let call = Q1TokenBodyExecuteCallV1 {
            abi_version: Q1_TOKEN_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<Q1TokenBodyExecuteCallV1>() as u32,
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
            role_plan_fingerprint_sha256: self.linear_calls[0].role_plan_fingerprint_sha256,
            token_plan_fingerprint_sha256: self.fingerprint_sha256,
            execution_policy_flags: 0,
            reserved: [0; 7],
        };
        if !call.is_well_formed() {
            return Err("q1_token_body_prepare_row_set_call_invalid".into());
        }
        Ok(Q1TokenBodyPreparedExecution { call })
    }

    pub fn commit_cached_row_set_execution(
        &mut self,
        prepared: &Q1TokenBodyPreparedExecution,
        result: Q1TokenBodyComponentResultV1,
    ) -> Result<Q1TokenBodyExecutionReceipt, String> {
        let call = prepared.call;
        if self
            .cache_rows
            .is_some_and(|rows| rows != call.cache_rows_before)
            || call.block_plan_address != self.blocks.as_ptr() as usize as u64
            || call.linear_calls_address != self.linear_calls.as_ptr() as usize as u64
            || call.full_calls_address != self.full_calls.as_ptr() as usize as u64
            || call.stream_address != self.stream_address
            || call.token_plan_fingerprint_sha256 != self.fingerprint_sha256
        {
            return Err("q1_token_body_commit_row_set_identity_changed".into());
        }
        let expected_rows_after = call
            .cache_rows_before
            .checked_add(1)
            .ok_or_else(|| "q1_token_body_commit_row_set_rows_overflow".to_string())?;
        if !result.is_well_formed(1)
            || result.status != Q1_TOKEN_BODY_COMPONENT_STATUS_OK
            || result.blocks_executed != Q1_TOKEN_BODY_BLOCK_COUNT
            || result.linear_blocks_executed != Q1_TOKEN_BODY_LINEAR_BLOCK_COUNT
            || result.full_blocks_executed != Q1_TOKEN_BODY_FULL_BLOCK_COUNT
            || result.cache_rows_after != expected_rows_after
            || result.requested_policy_flags != 0
            || result.effective_policy_flags != 0
        {
            return Err("q1_token_body_commit_row_set_result_invalid".into());
        }
        self.cache_rows = Some(expected_rows_after);
        self.execution_policy_flags = Some(0);
        self.executions = self.executions.saturating_add(1);
        self.elapsed_us = self.elapsed_us.saturating_add(result.elapsed_us);
        Ok(Q1TokenBodyExecutionReceipt {
            cache_rows_before: call.cache_rows_before,
            cache_rows_after: result.cache_rows_after,
            elapsed_us: result.elapsed_us,
            requested_policy_flags: result.requested_policy_flags,
            effective_policy_flags: result.effective_policy_flags,
            host_submission_count: result.host_submission_count,
            graph_capture_count: result.graph_capture_count,
            graph_launch_count: result.graph_launch_count,
            graph_node_count: result.graph_node_count,
            executions: self.executions,
            cumulative_elapsed_us: self.elapsed_us,
        })
    }

    pub fn execute<F>(
        &mut self,
        cache_rows_before: u64,
        execution_policy_flags: u64,
        execute: F,
    ) -> Result<Q1TokenBodyExecutionReceipt, String>
    where
        F: FnOnce(&Q1TokenBodyExecuteCallV1) -> Result<Q1TokenBodyComponentResultV1, String>,
    {
        if self
            .cache_rows
            .is_some_and(|rows| rows != cache_rows_before)
        {
            return Err(format!(
                "q1_token_body_session_rows_changed:{}!={cache_rows_before}",
                self.cache_rows.unwrap_or_default()
            ));
        }
        if self
            .execution_policy_flags
            .is_some_and(|policy| policy != execution_policy_flags)
        {
            return Err(format!(
                "q1_token_body_session_policy_changed:{}!={execution_policy_flags}",
                self.execution_policy_flags.unwrap_or_default()
            ));
        }
        for call in &mut self.full_calls {
            if cache_rows_before >= call.cache_capacity_rows {
                return Err(format!(
                    "q1_token_body_full_capacity:b{}:{cache_rows_before}>={}",
                    call.block_ordinal, call.cache_capacity_rows
                ));
            }
            call.cache_rows_before = cache_rows_before;
        }
        let call = Q1TokenBodyExecuteCallV1 {
            abi_version: Q1_TOKEN_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<Q1TokenBodyExecuteCallV1>() as u32,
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
            role_plan_fingerprint_sha256: self.linear_calls[0].role_plan_fingerprint_sha256,
            token_plan_fingerprint_sha256: self.fingerprint_sha256,
            execution_policy_flags,
            reserved: [0; 7],
        };
        if !call.is_well_formed() {
            return Err("q1_token_body_session_call_invalid".into());
        }
        let result = execute(&call)?;
        let expected_rows_after = cache_rows_before.saturating_add(1);
        if !result.is_well_formed(1)
            || result.status != Q1_TOKEN_BODY_COMPONENT_STATUS_OK
            || result.blocks_executed != Q1_TOKEN_BODY_BLOCK_COUNT
            || result.linear_blocks_executed != Q1_TOKEN_BODY_LINEAR_BLOCK_COUNT
            || result.full_blocks_executed != Q1_TOKEN_BODY_FULL_BLOCK_COUNT
            || result.cache_rows_after != expected_rows_after
            || result.requested_policy_flags != execution_policy_flags
            || result.effective_policy_flags != execution_policy_flags
        {
            return Err("q1_token_body_session_result_invalid".into());
        }
        self.cache_rows = Some(expected_rows_after);
        self.execution_policy_flags = Some(execution_policy_flags);
        self.executions = self.executions.saturating_add(1);
        self.elapsed_us = self.elapsed_us.saturating_add(result.elapsed_us);
        Ok(Q1TokenBodyExecutionReceipt {
            cache_rows_before,
            cache_rows_after: result.cache_rows_after,
            elapsed_us: result.elapsed_us,
            requested_policy_flags: result.requested_policy_flags,
            effective_policy_flags: result.effective_policy_flags,
            host_submission_count: result.host_submission_count,
            graph_capture_count: result.graph_capture_count,
            graph_launch_count: result.graph_launch_count,
            graph_node_count: result.graph_node_count,
            executions: self.executions,
            cumulative_elapsed_us: self.elapsed_us,
        })
    }

    /// Execute a validation closure against the complete immutable body plan
    /// without advancing normal session accounting. The closure may execute
    /// only the first block; production always uses the complete body calls.
    pub fn execute_first_block_for_validation<F>(
        &mut self,
        cache_rows_before: u64,
        execute: F,
    ) -> Result<u64, String>
    where
        F: FnOnce(&Q1TokenBodyExecuteCallV1) -> Result<u64, String>,
    {
        let call = self.call_for_validation(cache_rows_before)?;
        execute(&call)
    }

    /// Borrow the immutable body plan for model-boundary qualification without
    /// advancing production cache or execution accounting.
    pub fn call_for_validation(
        &mut self,
        cache_rows_before: u64,
    ) -> Result<Q1TokenBodyExecuteCallV1, String> {
        for call in &mut self.full_calls {
            if cache_rows_before >= call.cache_capacity_rows {
                return Err(format!(
                    "q1_token_body_validation_full_capacity:b{}:{cache_rows_before}>={}",
                    call.block_ordinal, call.cache_capacity_rows
                ));
            }
            call.cache_rows_before = cache_rows_before;
        }
        let call = Q1TokenBodyExecuteCallV1 {
            abi_version: Q1_TOKEN_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<Q1TokenBodyExecuteCallV1>() as u32,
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
            role_plan_fingerprint_sha256: self.linear_calls[0].role_plan_fingerprint_sha256,
            token_plan_fingerprint_sha256: self.fingerprint_sha256,
            execution_policy_flags: 0,
            reserved: [0; 7],
        };
        if !call.is_well_formed() {
            return Err("q1_token_body_validation_call_invalid".into());
        }
        Ok(call)
    }

    pub fn execute_token<F>(
        &mut self,
        cache_rows_before: u64,
        execution_policy_flags: u64,
        execute: F,
    ) -> Result<
        (
            Q1TokenBodyExecutionReceipt,
            Q1TokenExecutionComponentResultV1,
        ),
        String,
    >
    where
        F: FnOnce(&Q1TokenBodyExecuteCallV1) -> Result<Q1TokenExecutionComponentResultV1, String>,
    {
        if self
            .cache_rows
            .is_some_and(|rows| rows != cache_rows_before)
        {
            return Err(format!(
                "q1_token_body_session_rows_changed:{}!={cache_rows_before}",
                self.cache_rows.unwrap_or_default()
            ));
        }
        if self
            .execution_policy_flags
            .is_some_and(|policy| policy != execution_policy_flags)
        {
            return Err(format!(
                "q1_token_body_session_policy_changed:{}!={execution_policy_flags}",
                self.execution_policy_flags.unwrap_or_default()
            ));
        }
        for call in &mut self.full_calls {
            if cache_rows_before >= call.cache_capacity_rows {
                return Err(format!(
                    "q1_token_body_full_capacity:b{}:{cache_rows_before}>={}",
                    call.block_ordinal, call.cache_capacity_rows
                ));
            }
            call.cache_rows_before = cache_rows_before;
        }
        let call = Q1TokenBodyExecuteCallV1 {
            abi_version: Q1_TOKEN_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<Q1TokenBodyExecuteCallV1>() as u32,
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
            role_plan_fingerprint_sha256: self.linear_calls[0].role_plan_fingerprint_sha256,
            token_plan_fingerprint_sha256: self.fingerprint_sha256,
            execution_policy_flags,
            reserved: [0; 7],
        };
        if !call.is_well_formed() {
            return Err("q1_token_body_session_call_invalid".into());
        }
        let result = execute(&call)?;
        let body = result.body;
        let expected_rows_after = cache_rows_before.saturating_add(1);
        if !result.is_well_formed(1)
            || result.status != Q1_TOKEN_EXECUTION_COMPONENT_STATUS_OK
            || body.status != Q1_TOKEN_BODY_COMPONENT_STATUS_OK
            || body.blocks_executed != Q1_TOKEN_BODY_BLOCK_COUNT
            || body.linear_blocks_executed != Q1_TOKEN_BODY_LINEAR_BLOCK_COUNT
            || body.full_blocks_executed != Q1_TOKEN_BODY_FULL_BLOCK_COUNT
            || body.cache_rows_after != expected_rows_after
            || body.requested_policy_flags != execution_policy_flags
            || body.effective_policy_flags != execution_policy_flags
        {
            return Err("q1_token_body_session_token_result_invalid".into());
        }
        self.cache_rows = Some(expected_rows_after);
        self.execution_policy_flags = Some(execution_policy_flags);
        self.executions = self.executions.saturating_add(1);
        self.elapsed_us = self.elapsed_us.saturating_add(body.elapsed_us);
        Ok((
            Q1TokenBodyExecutionReceipt {
                cache_rows_before,
                cache_rows_after: body.cache_rows_after,
                elapsed_us: body.elapsed_us,
                requested_policy_flags: body.requested_policy_flags,
                effective_policy_flags: body.effective_policy_flags,
                host_submission_count: body.host_submission_count,
                graph_capture_count: body.graph_capture_count,
                graph_launch_count: body.graph_launch_count,
                graph_node_count: body.graph_node_count,
                executions: self.executions,
                cumulative_elapsed_us: self.elapsed_us,
            },
            result,
        ))
    }

    /// Execute an exact multi-row prompt transaction and commit its cache
    /// progression only after the final-row output head returns a complete
    /// terminal receipt. The prompt body and output head remain caller-owned
    /// Rust work, while this session remains the sole row-accounting owner.
    pub fn execute_prompt_batch_token<F>(
        &mut self,
        cache_rows_before: u64,
        prompt_rows: u64,
        execution_policy_flags: u64,
        execute: F,
    ) -> Result<
        (
            Q1TokenBodyExecutionReceipt,
            Q1TokenExecutionComponentResultV1,
        ),
        String,
    >
    where
        F: FnOnce(&Q1TokenBodyExecuteCallV1) -> Result<Q1TokenExecutionComponentResultV1, String>,
    {
        // This owner commits a complete prompt transaction after its physical
        // executor has finished. The ordinary embedding/body tile remains
        // bounded by Q1_PROMPT_PREFILL_MAX_ROWS; a prompt-wide executor may
        // legally aggregate several such tiles up to the session KV lease.
        if prompt_rows == 0 || prompt_rows > Q1_TOKEN_BODY_MAX_CONTEXT_ROWS as u64 {
            return Err(format!(
                "q1_token_body_session_prompt_rows_invalid:{prompt_rows}"
            ));
        }
        if self
            .cache_rows
            .is_some_and(|rows| rows != cache_rows_before)
        {
            return Err(format!(
                "q1_token_body_session_rows_changed:{}!={cache_rows_before}",
                self.cache_rows.unwrap_or_default()
            ));
        }
        if self
            .execution_policy_flags
            .is_some_and(|policy| policy != execution_policy_flags)
        {
            return Err(format!(
                "q1_token_body_session_policy_changed:{}!={execution_policy_flags}",
                self.execution_policy_flags.unwrap_or_default()
            ));
        }
        let expected_rows_after = cache_rows_before
            .checked_add(prompt_rows)
            .ok_or_else(|| "q1_token_body_session_prompt_rows_overflow".to_string())?;
        for call in &mut self.full_calls {
            if expected_rows_after > call.cache_capacity_rows {
                return Err(format!(
                    "q1_token_body_full_prompt_capacity:b{}:{expected_rows_after}>{}",
                    call.block_ordinal, call.cache_capacity_rows
                ));
            }
            call.cache_rows_before = cache_rows_before;
        }
        let call = Q1TokenBodyExecuteCallV1 {
            abi_version: Q1_TOKEN_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<Q1TokenBodyExecuteCallV1>() as u32,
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
            role_plan_fingerprint_sha256: self.linear_calls[0].role_plan_fingerprint_sha256,
            token_plan_fingerprint_sha256: self.fingerprint_sha256,
            execution_policy_flags,
            reserved: [0; 7],
        };
        if !call.is_well_formed() {
            return Err("q1_token_body_session_prompt_call_invalid".into());
        }
        let result = execute(&call)?;
        let body = result.body;
        if !result.is_well_formed(1)
            || result.status != Q1_TOKEN_EXECUTION_COMPONENT_STATUS_OK
            || body.status != Q1_TOKEN_BODY_COMPONENT_STATUS_OK
            || body.blocks_executed != Q1_TOKEN_BODY_BLOCK_COUNT
            || body.linear_blocks_executed != Q1_TOKEN_BODY_LINEAR_BLOCK_COUNT
            || body.full_blocks_executed != Q1_TOKEN_BODY_FULL_BLOCK_COUNT
            || body.cache_rows_after != expected_rows_after
            || body.requested_policy_flags != execution_policy_flags
            || body.effective_policy_flags != execution_policy_flags
        {
            return Err("q1_token_body_session_prompt_result_invalid".into());
        }
        self.cache_rows = Some(expected_rows_after);
        self.execution_policy_flags = Some(execution_policy_flags);
        self.executions = self.executions.saturating_add(prompt_rows);
        self.elapsed_us = self.elapsed_us.saturating_add(body.elapsed_us);
        Ok((
            Q1TokenBodyExecutionReceipt {
                cache_rows_before,
                cache_rows_after: body.cache_rows_after,
                elapsed_us: body.elapsed_us,
                requested_policy_flags: body.requested_policy_flags,
                effective_policy_flags: body.effective_policy_flags,
                host_submission_count: body.host_submission_count,
                graph_capture_count: body.graph_capture_count,
                graph_launch_count: body.graph_launch_count,
                graph_node_count: body.graph_node_count,
                executions: self.executions,
                cumulative_elapsed_us: self.elapsed_us,
            },
            result,
        ))
    }

    pub fn execute_token_chain<F>(
        &mut self,
        cache_rows_before: u64,
        requested_steps: u64,
        execution_policy_flags: u64,
        execute: F,
    ) -> Result<Q1TokenChainComponentResultV1, String>
    where
        F: FnOnce(&Q1TokenBodyExecuteCallV1) -> Result<Q1TokenChainComponentResultV1, String>,
    {
        if requested_steps == 0 || requested_steps > Q1_TOKEN_CHAIN_MAX_STEPS {
            return Err(format!(
                "q1_token_body_session_chain_steps:{requested_steps}"
            ));
        }
        if self
            .cache_rows
            .is_some_and(|rows| rows != cache_rows_before)
        {
            return Err(format!(
                "q1_token_body_session_rows_changed:{}!={cache_rows_before}",
                self.cache_rows.unwrap_or_default()
            ));
        }
        if self
            .execution_policy_flags
            .is_some_and(|policy| policy != execution_policy_flags)
        {
            return Err(format!(
                "q1_token_body_session_policy_changed:{}!={execution_policy_flags}",
                self.execution_policy_flags.unwrap_or_default()
            ));
        }
        let expected_rows_after = cache_rows_before
            .checked_add(requested_steps)
            .ok_or_else(|| "q1_token_body_session_chain_rows_overflow".to_string())?;
        for call in &mut self.full_calls {
            if expected_rows_after > call.cache_capacity_rows {
                return Err(format!(
                    "q1_token_body_full_chain_capacity:b{}:{expected_rows_after}>{}",
                    call.block_ordinal, call.cache_capacity_rows
                ));
            }
            call.cache_rows_before = cache_rows_before;
        }
        let call = Q1TokenBodyExecuteCallV1 {
            abi_version: Q1_TOKEN_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<Q1TokenBodyExecuteCallV1>() as u32,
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
            role_plan_fingerprint_sha256: self.linear_calls[0].role_plan_fingerprint_sha256,
            token_plan_fingerprint_sha256: self.fingerprint_sha256,
            execution_policy_flags,
            reserved: [0; 7],
        };
        if !call.is_well_formed() {
            return Err("q1_token_body_session_chain_call_invalid".into());
        }
        let result = execute(&call)?;
        if !result.is_well_formed(1)
            || result.status != Q1_TOKEN_CHAIN_COMPONENT_STATUS_OK
            || result.physical_steps != requested_steps
            || result.cache_rows_after != expected_rows_after
            || result.token_execution_count != requested_steps
            || result.selected_token_history_count != requested_steps
        {
            return Err("q1_token_body_session_chain_result_invalid".into());
        }
        self.cache_rows = Some(expected_rows_after);
        self.execution_policy_flags = Some(execution_policy_flags);
        self.executions = self.executions.saturating_add(requested_steps);
        self.elapsed_us = self.elapsed_us.saturating_add(result.elapsed_us);
        Ok(result)
    }
}

fn fingerprint(
    blocks: &[Q1TokenBodyBlockPlanV1],
    linear_calls: &[Q1LinearBlockExecuteCallV1],
    full_calls: &[Q1FullBlockExecuteCallV1],
    stable_source_identities: &[String],
) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(b"lokai.qwen35.q1.token-body-plan.v1\0");
    for block in blocks {
        hasher.update(block.block_ordinal.to_le_bytes());
        hasher.update(block.block_kind.to_le_bytes());
        hasher.update(block.call_index.to_le_bytes());
    }
    for call in linear_calls {
        hasher.update(call.role_plan_fingerprint_sha256);
        hasher.update(call.tail_plan_fingerprint_sha256);
    }
    for call in full_calls {
        if call.is_primary_bf16() {
            if call.has_q8_history() {
                hasher.update(b"primary_kv.q8_page128_bf16_ring\0");
            } else {
                hasher.update(b"primary_kv.bf16\0");
            }
            hasher.update(call.cache_capacity_rows.to_le_bytes());
        }
        hasher.update(call.role_plan_fingerprint_sha256);
        hasher.update(call.tail_plan_fingerprint_sha256);
    }
    for identity in stable_source_identities {
        hasher.update((identity.len() as u64).to_le_bytes());
        hasher.update(identity.as_bytes());
    }
    hasher.finalize().into()
}

fn hex_digest(value: &[u8; 32]) -> String {
    let mut result = String::with_capacity(64);
    for byte in value {
        use std::fmt::Write;
        let _ = write!(result, "{byte:02x}");
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::q1_full_block_contract::Q1_FULL_BLOCK_COMPONENT_ABI_V1;
    use crate::q1_linear_block_contract::Q1_LINEAR_BLOCK_COMPONENT_ABI_V1;
    use crate::q1_token_body_contract::{
        Q1_TOKEN_BODY_EXECUTION_POLICY_LINEAR_GRAPH, Q1_TOKEN_BODY_KERNEL_LAUNCH_COUNT,
    };

    const STREAM: u64 = 900;
    const ROLE_PLAN: [u8; 32] = [31; 32];

    fn ownership(start: usize, count: usize) -> Q1TokenBodySourceOwnership<usize> {
        Q1TokenBodySourceOwnership::new(
            (start..start + count).collect(),
            None,
            (start..start + count)
                .map(|value| format!("source-{value}"))
                .collect(),
        )
        .expect("valid source ownership")
    }

    fn packed_ownership(
        owner: usize,
        start: usize,
        count: usize,
    ) -> Q1TokenBodySourceOwnership<usize> {
        Q1TokenBodySourceOwnership::new_packed(
            vec![owner],
            None,
            (start..start + count)
                .map(|value| format!("source-{value}"))
                .collect(),
        )
        .expect("valid packed source ownership")
    }

    fn linear_call(block: usize, role_plan: [u8; 32]) -> Q1LinearBlockExecuteCallV1 {
        let current = 1_000 + block as u64;
        Q1LinearBlockExecuteCallV1 {
            abi_version: Q1_LINEAR_BLOCK_COMPONENT_ABI_V1,
            struct_size: size_of::<Q1LinearBlockExecuteCallV1>() as u32,
            state_handle: 2_000 + block as u64,
            block_ordinal: block as u32,
            reserved_u32: 0,
            attention_payload_device_addresses: [3, 4, 5, 6],
            ssm_out_payload_device_address: 7,
            ffn_payload_device_addresses: [8, 9, 10],
            attention_input_device_address: 10_000 + block as u64,
            attention_core_output_device_address: 11,
            residual_device_address: current,
            post_attention_norm_device_address: 12,
            mixer_after_device_address: 13,
            ffn_input_device_address: 14,
            gate_output_device_address: 15,
            up_output_device_address: 16,
            output_device_address: current + 1,
            stream_address: STREAM,
            role_plan_fingerprint_sha256: role_plan,
            tail_plan_fingerprint_sha256: [17; 32],
            reserved: [0; 8],
        }
    }

    fn full_call(block: usize, role_plan: [u8; 32]) -> Q1FullBlockExecuteCallV1 {
        let current = 1_000 + block as u64;
        Q1FullBlockExecuteCallV1 {
            abi_version: Q1_FULL_BLOCK_COMPONENT_ABI_V1,
            struct_size: size_of::<Q1FullBlockExecuteCallV1>() as u32,
            block_ordinal: block as u32,
            reserved_u32: 0,
            attention_payload_device_addresses: [3, 4, 5],
            attention_output_payload_device_address: 6,
            ffn_payload_device_addresses: [7, 8, 9],
            attention_input_device_address: 10_000 + block as u64,
            attention_core_output_device_address: 10,
            residual_device_address: current,
            post_attention_norm_device_address: 11,
            mixer_after_device_address: 12,
            ffn_input_device_address: 13,
            gate_output_device_address: 14,
            up_output_device_address: 15,
            output_device_address: current + 1,
            q_norm_device_address: 16,
            k_norm_device_address: 17,
            k_cache_device_address: 18,
            v_cache_device_address: 19,
            cache_rows_before: 0,
            cache_capacity_rows: Q1_PROMPT_PREFILL_MAX_ROWS as u64,
            rope_theta: 10_000.0,
            eps: 1.0e-6,
            stream_address: STREAM,
            role_plan_fingerprint_sha256: role_plan,
            tail_plan_fingerprint_sha256: [20; 32],
            reserved: [0; 8],
        }
    }

    #[test]
    fn tagged_q8_calls_cannot_alias_the_flat_bf16_plan() {
        let mut call = full_call(3, ROLE_PLAN);
        call.cache_capacity_rows = 65_536;
        call.reserved_u32 = 2;
        assert!(call.is_well_formed());
        let identity = fingerprint(&[], &[], &[call], &[]);
        call.reserved_u32 = 3;
        assert!(call.is_well_formed() && call.is_primary_bf16() && call.has_q8_history());
        assert_ne!(identity, fingerprint(&[], &[], &[call], &[]));
        call.cache_capacity_rows = 65_535;
        assert!(!call.is_well_formed());
        call.reserved_u32 = 4;
        assert!(!call.is_well_formed());
    }

    fn complete_capture(role_for_block: impl Fn(usize) -> [u8; 32]) -> Q1TokenBodyCapture<usize> {
        let mut capture = Q1TokenBodyCapture::new();
        let mut source = 0usize;
        for block in 0..Q1_TOKEN_BODY_BLOCK_COUNT as usize {
            let role_plan = role_for_block(block);
            if block % 4 == 3 {
                capture
                    .record_full(
                        block,
                        20_000 + block as u64,
                        full_call(block, role_plan),
                        ownership(source, 3),
                        ownership(source + 3, 4),
                    )
                    .expect("record full block");
                source += 7;
            } else {
                capture
                    .record_linear(
                        block,
                        20_000 + block as u64,
                        linear_call(block, role_plan),
                        ownership(source, 4),
                        ownership(source + 4, 4),
                    )
                    .expect("record linear block");
                source += 8;
            }
        }
        assert_eq!(source as u64, Q1_TOKEN_BODY_PROJECTION_COUNT);
        capture
    }

    fn complete_packed_capture() -> Q1TokenBodyCapture<usize> {
        let mut capture = Q1TokenBodyCapture::new();
        let mut source = 0usize;
        for block in 0..Q1_TOKEN_BODY_BLOCK_COUNT as usize {
            if block % 4 == 3 {
                capture
                    .record_full_packed(
                        block,
                        20_000 + block as u64,
                        full_call(block, ROLE_PLAN),
                        packed_ownership(block, source, 7),
                    )
                    .expect("record packed full block");
                source += 7;
            } else {
                capture
                    .record_linear_packed(
                        block,
                        20_000 + block as u64,
                        linear_call(block, ROLE_PLAN),
                        packed_ownership(block, source, 8),
                    )
                    .expect("record packed linear block");
                source += 8;
            }
        }
        assert_eq!(source as u64, Q1_TOKEN_BODY_PROJECTION_COUNT);
        capture
    }

    fn successful_result(call: &Q1TokenBodyExecuteCallV1) -> Q1TokenBodyComponentResultV1 {
        Q1TokenBodyComponentResultV1 {
            abi_version: Q1_TOKEN_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<Q1TokenBodyComponentResultV1>() as u32,
            status: Q1_TOKEN_BODY_COMPONENT_STATUS_OK,
            operation: 1,
            blocks_executed: Q1_TOKEN_BODY_BLOCK_COUNT,
            linear_blocks_executed: Q1_TOKEN_BODY_LINEAR_BLOCK_COUNT,
            full_blocks_executed: Q1_TOKEN_BODY_FULL_BLOCK_COUNT,
            cache_rows_after: call.cache_rows_before + 1,
            elapsed_us: 123,
            projection_count: Q1_TOKEN_BODY_PROJECTION_COUNT,
            kernel_launch_count: Q1_TOKEN_BODY_KERNEL_LAUNCH_COUNT,
            completion_count: 1,
            requested_policy_flags: call.execution_policy_flags,
            effective_policy_flags: call.execution_policy_flags,
            host_submission_count: 1,
            graph_capture_count: 0,
            graph_launch_count: 0,
            graph_node_count: 0,
            reserved: [0; 2],
        }
    }

    fn successful_token_result(
        call: &Q1TokenBodyExecuteCallV1,
    ) -> Q1TokenExecutionComponentResultV1 {
        let mut result = Q1TokenExecutionComponentResultV1::empty(1);
        result.status = Q1_TOKEN_EXECUTION_COMPONENT_STATUS_OK;
        result.body = successful_result(call);
        result.stage_candidate_count = 2_000;
        result.selected_token_device_address = 44_000;
        result.elapsed_us = 177;
        result
    }

    fn successful_prompt_result(
        call: &Q1TokenBodyExecuteCallV1,
        prompt_rows: u64,
    ) -> Q1TokenExecutionComponentResultV1 {
        let mut result = successful_token_result(call);
        result.body.cache_rows_after = call.cache_rows_before + prompt_rows;
        result
    }

    fn successful_chain_result(
        call: &Q1TokenBodyExecuteCallV1,
        requested_steps: u64,
    ) -> Q1TokenChainComponentResultV1 {
        let mut result = Q1TokenChainComponentResultV1::empty(1);
        result.status = Q1_TOKEN_CHAIN_COMPONENT_STATUS_OK;
        result.physical_steps = requested_steps;
        result.cache_rows_after = call.cache_rows_before + requested_steps;
        result.token_execution_count = requested_steps;
        result.output_kernel_launch_count = requested_steps.saturating_mul(4);
        result.continuation_kernel_launch_count = requested_steps;
        result.host_submission_count = requested_steps;
        result.selected_token_history_device_address = 45_000;
        result.selected_token_history_count = requested_steps;
        result.selected_token_history_capacity = requested_steps;
        result.selected_token_device_address = 45_001;
        result.elapsed_us = requested_steps.saturating_mul(211);
        result
    }

    #[test]
    fn source_ownership_rejects_identity_drift() {
        assert!(
            Q1TokenBodySourceOwnership::new(vec![1usize, 2], None, vec!["one".into()]).is_err()
        );
        assert!(Q1TokenBodySourceOwnership::new(vec![1usize], None, vec![String::new()]).is_err());
    }

    #[test]
    fn packed_source_ownership_separates_physical_arenas_from_logical_sources() {
        let identities = (0..8).map(|index| format!("source-{index}")).collect();
        let packed = Q1TokenBodySourceOwnership::new_packed(vec![41usize], None, identities)
            .expect("one packed arena can back eight exact sources");
        assert_eq!(packed.physical_owner_count(), 1);
        assert_eq!(packed.logical_len(), 8);

        let shared = Arc::new(vec![42usize]);
        let attention = Q1TokenBodySourceOwnership::new_packed(
            Vec::new(),
            Some(Arc::clone(&shared)),
            (0..4).map(|index| format!("attention-{index}")).collect(),
        )
        .expect("attention retains shared packed arena");
        let body = Q1TokenBodySourceOwnership::new_packed(
            Vec::new(),
            Some(shared),
            (0..4).map(|index| format!("body-{index}")).collect(),
        )
        .expect("body retains shared packed arena");
        assert_eq!(attention.physical_owner_count(), 1);
        assert_eq!(body.physical_owner_count(), 1);
        assert_eq!(attention.logical_len() + body.logical_len(), 8);
    }

    #[test]
    fn packed_source_ownership_fails_closed_without_owners_or_identities() {
        assert_eq!(
            Q1TokenBodySourceOwnership::<usize>::new_packed(
                Vec::new(),
                None,
                vec!["source".into()],
            )
            .err()
            .as_deref(),
            Some("q1_token_body_packed_source_owner_missing")
        );
        assert_eq!(
            Q1TokenBodySourceOwnership::new_packed(vec![1usize], None, Vec::new())
                .err()
                .as_deref(),
            Some("q1_token_body_packed_source_identity_missing")
        );
        assert_eq!(
            Q1TokenBodySourceOwnership::new_packed(vec![1usize], None, vec![String::new()])
                .err()
                .as_deref(),
            Some("q1_token_body_source_identity_empty")
        );
    }

    #[test]
    fn packed_capture_retains_one_physical_owner_per_block() {
        let session = complete_packed_capture()
            .finish()
            .expect("packed capture preserves exact logical plan");
        assert_eq!(
            session.logical_source_count() as u64,
            Q1_TOKEN_BODY_PROJECTION_COUNT
        );
        assert_eq!(session.stream_address(), STREAM);
        assert_ne!(session.fingerprint_sha256(), [0; 32]);
    }

    #[test]
    fn capture_rejects_role_plan_drift_across_blocks() {
        let capture = complete_capture(|block| if block == 63 { [32; 32] } else { ROLE_PLAN });
        assert_eq!(
            capture.finish().err().as_deref(),
            Some("q1_token_body_capture_role_plan_changed")
        );
    }

    #[test]
    fn session_owns_row_policy_and_execution_accounting() {
        let mut session = complete_capture(|_| ROLE_PLAN)
            .finish()
            .expect("complete token body session");
        assert_eq!(
            session.logical_source_count() as u64,
            Q1_TOKEN_BODY_PROJECTION_COUNT
        );
        assert_eq!(session.stream_address(), STREAM);
        assert_eq!(session.initial_hidden_device_address(), 1_000);
        assert_eq!(session.final_hidden_device_address(), 1_064);
        assert_ne!(session.fingerprint_sha256(), [0; 32]);

        let first = session
            .execute(0, Q1_TOKEN_BODY_EXECUTION_POLICY_LINEAR_GRAPH, |call| {
                assert!(call.is_well_formed());
                assert_eq!(call.role_plan_fingerprint_sha256, ROLE_PLAN);
                Ok(successful_result(call))
            })
            .expect("first execution");
        assert_eq!(first.cache_rows_after, 1);
        assert_eq!(first.executions, 1);
        assert_eq!(first.cumulative_elapsed_us, 123);

        let second = session
            .execute(1, Q1_TOKEN_BODY_EXECUTION_POLICY_LINEAR_GRAPH, |call| {
                Ok(successful_result(call))
            })
            .expect("second execution");
        assert_eq!(second.cache_rows_after, 2);
        assert_eq!(second.executions, 2);
        assert_eq!(second.cumulative_elapsed_us, 246);

        assert!(session
            .execute(1, Q1_TOKEN_BODY_EXECUTION_POLICY_LINEAR_GRAPH, |call| {
                Ok(successful_result(call))
            })
            .is_err());
        assert!(session
            .execute(2, 0, |call| Ok(successful_result(call)))
            .is_err());

        session.rearm_independent_work();
        assert_eq!(session.cache_rows(), None);
        let independent = session
            .execute(0, 0, |call| Ok(successful_result(call)))
            .expect("independent work can reuse the immutable body plan");
        assert_eq!(independent.cache_rows_after, 1);
        assert_eq!(independent.executions, 3);
    }

    #[test]
    fn token_execution_advances_only_after_a_complete_terminal_receipt() {
        let mut session = complete_capture(|_| ROLE_PLAN)
            .finish()
            .expect("complete token body session");
        let (body, token) = session
            .execute_token(0, Q1_TOKEN_BODY_EXECUTION_POLICY_LINEAR_GRAPH, |call| {
                Ok(successful_token_result(call))
            })
            .expect("complete token execution");
        assert_eq!(body.cache_rows_after, 1);
        assert_eq!(body.executions, 1);
        assert_eq!(token.selected_token_device_address, 44_000);
        assert_eq!(token.host_sync_count, 0);

        let failed =
            session.execute_token(1, Q1_TOKEN_BODY_EXECUTION_POLICY_LINEAR_GRAPH, |call| {
                let mut result = successful_token_result(call);
                result.selected_token_device_address = 0;
                Ok(result)
            });
        assert_eq!(
            failed.unwrap_err(),
            "q1_token_body_session_token_result_invalid"
        );

        let (retry, _) = session
            .execute_token(1, Q1_TOKEN_BODY_EXECUTION_POLICY_LINEAR_GRAPH, |call| {
                Ok(successful_token_result(call))
            })
            .expect("failed terminal receipt did not advance rows");
        assert_eq!(retry.cache_rows_after, 2);
        assert_eq!(retry.executions, 2);
    }

    #[test]
    fn prompt_batch_commits_all_rows_only_after_final_output_receipt() {
        let mut session = complete_capture(|_| ROLE_PLAN)
            .finish()
            .expect("complete token body session");
        let failed = session.execute_prompt_batch_token(0, 29, 0, |call| {
            let mut result = successful_prompt_result(call, 29);
            result.selected_token_device_address = 0;
            Ok(result)
        });
        assert_eq!(
            failed.unwrap_err(),
            "q1_token_body_session_prompt_result_invalid"
        );
        assert_eq!(session.cache_rows(), None);
        assert_eq!(session.execution_count(), 0);

        let (receipt, token) = session
            .execute_prompt_batch_token(0, 29, 0, |call| Ok(successful_prompt_result(call, 29)))
            .expect("complete prompt transaction");
        assert_eq!(receipt.cache_rows_after, 29);
        assert_eq!(receipt.executions, 29);
        assert_eq!(session.cache_rows(), Some(29));
        assert_eq!(session.execution_count(), 29);
        assert_eq!(token.selected_token_device_address, 44_000);

        assert!(session
            .execute_prompt_batch_token(0, 1, 0, |call| { Ok(successful_prompt_result(call, 1)) })
            .is_err());
    }

    #[test]
    fn exact_prefill_can_transition_once_to_linear_decode_policy() {
        let mut session = complete_capture(|_| ROLE_PLAN)
            .finish()
            .expect("complete token body session");
        session
            .execute_prompt_batch_token(0, 29, 0, |call| Ok(successful_prompt_result(call, 29)))
            .expect("exact prompt commits under policy zero");

        assert!(session
            .transition_prefill_to_decode_policy(
                Q1_TOKEN_BODY_EXECUTION_POLICY_LINEAR_GRAPH,
                || Err("physical_transition_rejected".into()),
            )
            .unwrap_err()
            .contains("physical_transition_rejected"));

        session
            .transition_prefill_to_decode_policy(
                Q1_TOKEN_BODY_EXECUTION_POLICY_LINEAR_GRAPH,
                || Ok(()),
            )
            .expect("linear decode policy transition");
        let receipt = session
            .execute_token_chain(29, 1, Q1_TOKEN_BODY_EXECUTION_POLICY_LINEAR_GRAPH, |call| {
                Ok(successful_chain_result(call, 1))
            })
            .expect("decode continues under the transitioned policy");
        assert_eq!(receipt.cache_rows_after, 30);
        assert!(session
            .transition_prefill_to_decode_policy(
                Q1_TOKEN_BODY_EXECUTION_POLICY_LINEAR_GRAPH,
                || Ok(()),
            )
            .is_err());
    }

    #[test]
    fn grounded_prompt_batch_uses_shared_prefill_capacity() {
        let mut session = complete_capture(|_| ROLE_PLAN)
            .finish()
            .expect("complete token body session");
        let prompt_rows = 269;
        let (receipt, _) = session
            .execute_prompt_batch_token(0, prompt_rows, 0, |call| {
                Ok(successful_prompt_result(call, prompt_rows))
            })
            .expect("grounded prompt transaction");
        assert_eq!(receipt.cache_rows_after, prompt_rows);
        assert_eq!(session.execution_count(), prompt_rows);
    }

    #[test]
    fn token_chain_advances_rows_and_accounting_only_after_exact_terminal_receipt() {
        let mut session = complete_capture(|_| ROLE_PLAN)
            .finish()
            .expect("complete token body session");
        let first = session
            .execute_token_chain(0, 4, Q1_TOKEN_BODY_EXECUTION_POLICY_LINEAR_GRAPH, |call| {
                Ok(successful_chain_result(call, 4))
            })
            .expect("first bounded chain");
        assert_eq!(first.cache_rows_after, 4);
        assert_eq!(session.executions, 4);
        assert_eq!(session.elapsed_us, 844);

        let failed = session.execute_token_chain(
            4,
            3,
            Q1_TOKEN_BODY_EXECUTION_POLICY_LINEAR_GRAPH,
            |call| {
                let mut result = successful_chain_result(call, 3);
                result.selected_token_history_count = 2;
                Ok(result)
            },
        );
        assert_eq!(
            failed.unwrap_err(),
            "q1_token_body_session_chain_result_invalid"
        );
        assert_eq!(session.executions, 4);

        let retry = session
            .execute_token_chain(4, 3, Q1_TOKEN_BODY_EXECUTION_POLICY_LINEAR_GRAPH, |call| {
                Ok(successful_chain_result(call, 3))
            })
            .expect("failed terminal receipt did not advance the chain");
        assert_eq!(retry.cache_rows_after, 7);
        assert_eq!(session.executions, 7);
        assert_eq!(session.elapsed_us, 1_477);
    }
}
