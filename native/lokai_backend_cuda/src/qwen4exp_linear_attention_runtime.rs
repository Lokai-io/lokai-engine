//! CUDA lifecycle for Qwen4Exp gated-delta linear-attention bodies.
//!
//! Host projections or borrowed device projections feed the same convolution,
//! recurrent update, and sigmoid-gated normalization. The producer retains its
//! scratch lease until this synchronous consumer has completed.

use crate::cuda_device_timeline::CudaDeviceTimeline;
use crate::qwen35_block_tail_runtime::{
    allocate, bytes_f32, copy_device_to_device, copy_device_to_host, copy_host_to_device,
    pointer_at, synchronize_stream, take_region, zero_device_async, DeviceAllocation,
};
use crate::qwen35_linear_attention_runtime::{
    launch_linear_attention_rows, Qwen35LinearAttentionRowsRequest,
};
use crate::qwen35_shared_kernel_module_runtime::{
    bind_qwen35_linear_kernel_module, Qwen35LinearKernelModuleBinding,
};
use serde::Serialize;
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct Qwen4ExpLinearAttentionReceipt {
    pub launches: u32,
    pub h2d_bytes: u64,
    pub d2h_bytes: u64,
    pub scratch_allocated: bool,
    pub scratch_resident_bytes: u64,
    pub device_state_initialized: bool,
    pub device_state_reused: bool,
    pub device_state_resident_bytes: u64,
    pub host_state_materialized: bool,
    pub body_source_cache_enabled: bool,
    pub body_source_cache_hit: bool,
    pub body_source_cache_entries: u64,
    pub body_source_cache_resident_bytes: u64,
    pub body_source_bytes_uploaded: u64,
    pub body_source_bytes_avoided: u64,
    pub recurrent_update_output: bool,
    pub dynamic_source_device_input: bool,
    pub dynamic_source_bytes_avoided: u64,
    pub host_timeline: bool,
    pub host_source_prepare_us: u64,
    pub host_kernel_submit_us: u64,
    pub host_consumer_us: u64,
    pub host_state_finalize_us: u64,
    pub host_total_us: u64,
    pub device_timeline: bool,
    pub body_device_ns: u64,
    pub elapsed_us: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Layout {
    qkv_input: Option<usize>,
    qkv_output: usize,
    z: Option<usize>,
    alpha: Option<usize>,
    beta: Option<usize>,
    conv_tail: usize,
    recurrent_state: usize,
    conv: usize,
    ssm_a: usize,
    dt_bias: usize,
    norm: usize,
    output: usize,
    bytes: usize,
}

struct Arena {
    allocation: DeviceAllocation,
}

unsafe impl Send for Arena {}

struct DeviceState {
    kv_head_modulo_mapping: bool,
    allocation: DeviceAllocation,
    recurrent_offset: usize,
    conv_history_values: usize,
    recurrent_values: usize,
    tokens_seen: usize,
    last_stream_address: u64,
}

unsafe impl Send for DeviceState {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BodySourceIdentity {
    conv_address: usize,
    conv_values: usize,
    ssm_a_address: usize,
    ssm_a_values: usize,
    dt_bias_address: usize,
    dt_bias_values: usize,
    norm_address: usize,
    norm_values: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BodySourceLayout {
    conv: usize,
    ssm_a: usize,
    dt_bias: usize,
    norm: usize,
    bytes: usize,
}

struct DeviceBodySources {
    identity: BodySourceIdentity,
    layout: BodySourceLayout,
    allocation: DeviceAllocation,
}

unsafe impl Send for DeviceBodySources {}

pub struct Qwen4ExpLinearAttentionBinding {
    kernels: Qwen35LinearKernelModuleBinding,
    arena: Mutex<Option<Arena>>,
    pb1_rows_output_arena: Mutex<Option<Arena>>,
    device_states: Mutex<BTreeMap<u64, DeviceState>>,
    body_source_cache_enabled: bool,
    parallel_state_rows_enabled: bool,
    tiled_recurrent_rows_enabled: bool,
    recurrent_update_output_enabled: bool,
    body_source_cache: Mutex<BTreeMap<usize, DeviceBodySources>>,
    execution_stream_override: AtomicU64,
}

unsafe impl Send for Qwen4ExpLinearAttentionBinding {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Qwen4ExpLinearAttentionDeviceInputs {
    pub qkv_device_address: u64,
    pub qkv_values: usize,
    pub z_device_address: u64,
    pub z_values: usize,
    pub beta_device_address: u64,
    pub beta_values: usize,
    pub alpha_device_address: u64,
    pub alpha_values: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Qwen4ExpLinearAttentionDeviceOutput {
    pub device_address: u64,
    pub values: usize,
}

enum DynamicInputs<'a> {
    Host {
        qkv: &'a [f32],
        z: &'a [f32],
        beta: &'a [f32],
        alpha: &'a [f32],
    },
    Device(Qwen4ExpLinearAttentionDeviceInputs),
}

impl Qwen4ExpLinearAttentionBinding {
    pub fn bind(
        architecture: &str,
        body_source_cache_enabled: bool,
        parallel_state_rows_enabled: bool,
        tiled_recurrent_rows_enabled: bool,
        recurrent_update_output_enabled: bool,
    ) -> Result<Self, String> {
        Ok(Self {
            kernels: bind_qwen35_linear_kernel_module(architecture)?,
            arena: Mutex::new(None),
            pb1_rows_output_arena: Mutex::new(None),
            device_states: Mutex::new(BTreeMap::new()),
            body_source_cache_enabled,
            parallel_state_rows_enabled,
            tiled_recurrent_rows_enabled,
            recurrent_update_output_enabled,
            body_source_cache: Mutex::new(BTreeMap::new()),
            execution_stream_override: AtomicU64::new(0),
        })
    }

    pub fn set_execution_stream_override(&self, stream_address: u64) {
        self.execution_stream_override
            .store(stream_address, Ordering::Release);
    }

    /// Caller has synchronized consumers and retired graphs using this scratch.
    /// Persistent convolution/recurrent state and cached weights remain intact.
    pub fn release_prompt_scratch_after_stream_sync(&self) -> Result<usize, String> {
        let mut arena = self.arena.lock()
            .map_err(|_| "qwen4exp_linear_attention_arena_poisoned".to_string())?;
        let mut rows_arena = self.pb1_rows_output_arena.lock()
            .map_err(|_| "qwen4exp_linear_attention_pb1_arena_poisoned".to_string())?;
        Ok(arena.take().map_or(0, |value| value.allocation.bytes)
            .saturating_add(rows_arena.take().map_or(0, |value| value.allocation.bytes)))
    }

    pub fn rearm_independent_work(&self) -> Result<(), String> {
        self.device_states
            .lock()
            .map_err(|_| "qwen4exp_linear_attention_device_states_poisoned".to_string())?
            .clear();
        // Full-prompt scratch from the previous work unit otherwise overlaps
        // the next prompt's early-layer peak before it is needed again.
        self.arena.lock()
            .map_err(|_| "qwen4exp_linear_attention_arena_poisoned".to_string())?.take();
        self.pb1_rows_output_arena.lock()
            .map_err(|_| "qwen4exp_linear_attention_pb1_arena_poisoned".to_string())?.take();
        Ok(())
    }

    pub fn advance_device_state_tokens_seen(
        &self,
        state_key: u64,
        expected_tokens_seen: usize,
        next_tokens_seen: usize,
    ) -> Result<(), String> {
        self.advance_device_state_tokens_seen_batch(&[(
            state_key,
            expected_tokens_seen,
            next_tokens_seen,
        )])
    }

    pub fn advance_device_state_tokens_seen_batch(
        &self,
        updates: &[(u64, usize, usize)],
    ) -> Result<(), String> {
        let mut states = self
            .device_states
            .lock()
            .map_err(|_| "qwen4exp_linear_attention_device_states_poisoned".to_string())?;
        for (state_key, expected_tokens_seen, next_tokens_seen) in updates {
            let state = states.get(state_key).ok_or_else(|| {
                "qwen4exp_linear_attention_graph_device_state_missing".to_string()
            })?;
            if state.tokens_seen != *expected_tokens_seen || next_tokens_seen < expected_tokens_seen
            {
                return Err(format!(
                    "qwen4exp_linear_attention_graph_tokens_seen_mismatch:{}:{expected_tokens_seen}:{next_tokens_seen}",
                    state.tokens_seen
                ));
            }
        }
        for (state_key, _, next_tokens_seen) in updates {
            states
                .get_mut(state_key)
                .expect("validated Qwen4Exp linear state must remain present")
                .tokens_seen = *next_tokens_seen;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn execute_gated_norm(
        &self,
        layer_index: usize,
        qkv: &[f32],
        z: &[f32],
        beta: &[f32],
        alpha: &[f32],
        token_count: usize,
        num_k_heads: usize,
        num_v_heads: usize,
        head_k_dim: usize,
        head_v_dim: usize,
        conv_kernel: usize,
        conv: &[f32],
        ssm_a: &[f32],
        dt_bias: &[f32],
        norm: &[f32],
        eps: f32,
        kv_head_modulo_mapping: bool,
        device_state_key: Option<u64>,
        state_tokens_seen: usize,
        conv_history: &mut Vec<f32>,
        recurrent_state: &mut Vec<f32>,
    ) -> Result<(Vec<f32>, Qwen4ExpLinearAttentionReceipt), String> {
        self.execute_gated_norm_inner(
            layer_index,
            DynamicInputs::Host {
                qkv,
                z,
                beta,
                alpha,
            },
            token_count,
            num_k_heads,
            num_v_heads,
            head_k_dim,
            head_v_dim,
            conv_kernel,
            conv,
            ssm_a,
            dt_bias,
            norm,
            eps,
            kv_head_modulo_mapping,
            device_state_key,
            state_tokens_seen,
            conv_history,
            recurrent_state,
            true,
            false,
            false,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn execute_gated_norm_device_inputs(
        &self,
        layer_index: usize,
        inputs: Qwen4ExpLinearAttentionDeviceInputs,
        token_count: usize,
        num_k_heads: usize,
        num_v_heads: usize,
        head_k_dim: usize,
        head_v_dim: usize,
        conv_kernel: usize,
        conv: &[f32],
        ssm_a: &[f32],
        dt_bias: &[f32],
        norm: &[f32],
        eps: f32,
        kv_head_modulo_mapping: bool,
        device_state_key: Option<u64>,
        state_tokens_seen: usize,
        conv_history: &mut Vec<f32>,
        recurrent_state: &mut Vec<f32>,
    ) -> Result<(Vec<f32>, Qwen4ExpLinearAttentionReceipt), String> {
        self.execute_gated_norm_inner(
            layer_index,
            DynamicInputs::Device(inputs),
            token_count,
            num_k_heads,
            num_v_heads,
            head_k_dim,
            head_v_dim,
            conv_kernel,
            conv,
            ssm_a,
            dt_bias,
            norm,
            eps,
            kv_head_modulo_mapping,
            device_state_key,
            state_tokens_seen,
            conv_history,
            recurrent_state,
            true,
            false,
            false,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn execute_gated_norm_device_inputs_pb1_rows(
        &self,
        layer_index: usize,
        inputs: Qwen4ExpLinearAttentionDeviceInputs,
        token_count: usize,
        num_k_heads: usize,
        num_v_heads: usize,
        head_k_dim: usize,
        head_v_dim: usize,
        conv_kernel: usize,
        conv: &[f32],
        ssm_a: &[f32],
        dt_bias: &[f32],
        norm: &[f32],
        eps: f32,
        kv_head_modulo_mapping: bool,
        device_state_key: Option<u64>,
        state_tokens_seen: usize,
        conv_history: &mut Vec<f32>,
        recurrent_state: &mut Vec<f32>,
    ) -> Result<(Vec<f32>, Qwen4ExpLinearAttentionReceipt), String> {
        if token_count == 0 {
            return Err("qwen4exp_linear_attention_pb1_rows_empty".into());
        }
        let qkv_row_values = exact_row_values(inputs.qkv_values, token_count, "qkv")?;
        let z_row_values = exact_row_values(inputs.z_values, token_count, "z")?;
        let beta_row_values = exact_row_values(inputs.beta_values, token_count, "beta")?;
        let alpha_row_values = exact_row_values(inputs.alpha_values, token_count, "alpha")?;
        let output_row_values = checked_mul(num_v_heads, head_v_dim, "pb1_output_row")?;
        let mut output =
            Vec::with_capacity(checked_mul(token_count, output_row_values, "pb1_output")?);
        let started = Instant::now();
        let mut aggregate = None;
        for row in 0..token_count {
            let row_inputs = Qwen4ExpLinearAttentionDeviceInputs {
                qkv_device_address: device_row_address(
                    inputs.qkv_device_address,
                    row,
                    qkv_row_values,
                    "qkv",
                )?,
                qkv_values: qkv_row_values,
                z_device_address: device_row_address(
                    inputs.z_device_address,
                    row,
                    z_row_values,
                    "z",
                )?,
                z_values: z_row_values,
                beta_device_address: device_row_address(
                    inputs.beta_device_address,
                    row,
                    beta_row_values,
                    "beta",
                )?,
                beta_values: beta_row_values,
                alpha_device_address: device_row_address(
                    inputs.alpha_device_address,
                    row,
                    alpha_row_values,
                    "alpha",
                )?,
                alpha_values: alpha_row_values,
            };
            let row_tokens_seen = state_tokens_seen
                .checked_add(row)
                .ok_or_else(|| "qwen4exp_linear_attention_pb1_tokens_seen_overflow".to_string())?;
            let (row_output, row_receipt) = self.execute_gated_norm_device_inputs(
                layer_index,
                row_inputs,
                1,
                num_k_heads,
                num_v_heads,
                head_k_dim,
                head_v_dim,
                conv_kernel,
                conv,
                ssm_a,
                dt_bias,
                norm,
                eps,
                kv_head_modulo_mapping,
                device_state_key,
                row_tokens_seen,
                conv_history,
                recurrent_state,
            )?;
            if row_output.len() != output_row_values {
                return Err(format!(
                    "qwen4exp_linear_attention_pb1_output_length:{}!={output_row_values}",
                    row_output.len()
                ));
            }
            output.extend(row_output);
            if let Some(total) = aggregate.as_mut() {
                merge_linear_attention_receipt(total, row_receipt);
            } else {
                aggregate = Some(row_receipt);
            }
        }
        let mut receipt =
            aggregate.ok_or_else(|| "qwen4exp_linear_attention_pb1_receipt_missing".to_string())?;
        receipt.elapsed_us = started.elapsed().as_micros().min(u128::from(u64::MAX)) as u64;
        if receipt.host_timeline {
            receipt.host_total_us = receipt.elapsed_us;
        }
        Ok((output, receipt))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn execute_gated_norm_device_inputs_pb1_rows_with_device_consumer<T, F>(
        &self,
        layer_index: usize,
        inputs: Qwen4ExpLinearAttentionDeviceInputs,
        token_count: usize,
        num_k_heads: usize,
        num_v_heads: usize,
        head_k_dim: usize,
        head_v_dim: usize,
        conv_kernel: usize,
        conv: &[f32],
        ssm_a: &[f32],
        dt_bias: &[f32],
        norm: &[f32],
        eps: f32,
        kv_head_modulo_mapping: bool,
        device_state_key: Option<u64>,
        state_tokens_seen: usize,
        conv_history: &mut Vec<f32>,
        recurrent_state: &mut Vec<f32>,
        host_timeline: bool,
        device_timeline: bool,
        consumer: F,
    ) -> Result<(T, Qwen4ExpLinearAttentionReceipt), String>
    where
        F: FnOnce(Qwen4ExpLinearAttentionDeviceOutput) -> Result<T, String>,
    {
        if token_count == 0 {
            return Err("qwen4exp_linear_attention_pb1_rows_empty".into());
        }
        let qkv_row_values = exact_row_values(inputs.qkv_values, token_count, "qkv")?;
        let z_row_values = exact_row_values(inputs.z_values, token_count, "z")?;
        let beta_row_values = exact_row_values(inputs.beta_values, token_count, "beta")?;
        let alpha_row_values = exact_row_values(inputs.alpha_values, token_count, "alpha")?;
        let output_row_values = checked_mul(num_v_heads, head_v_dim, "pb1_output_row")?;
        let output_values = checked_mul(token_count, output_row_values, "pb1_output")?;
        let output_bytes = bytes_f32(output_values, "pb1_rows_output")?;
        let mut output_arena = self
            .pb1_rows_output_arena
            .lock()
            .map_err(|_| "qwen4exp_linear_attention_pb1_rows_arena_poisoned".to_string())?;
        let aggregate_allocated = output_arena
            .as_ref()
            .is_none_or(|current| current.allocation.bytes < output_bytes);
        if aggregate_allocated {
            *output_arena = Some(Arena {
                allocation: allocate(output_bytes, "qwen4exp_linear_attention_pb1_rows_output")?,
            });
        }
        let aggregate = &output_arena
            .as_ref()
            .ok_or_else(|| "qwen4exp_linear_attention_pb1_rows_arena_missing".to_string())?
            .allocation;
        let started = Instant::now();
        let mut aggregate_receipt = None;
        for row in 0..token_count {
            let row_inputs = Qwen4ExpLinearAttentionDeviceInputs {
                qkv_device_address: device_row_address(
                    inputs.qkv_device_address,
                    row,
                    qkv_row_values,
                    "qkv",
                )?,
                qkv_values: qkv_row_values,
                z_device_address: device_row_address(
                    inputs.z_device_address,
                    row,
                    z_row_values,
                    "z",
                )?,
                z_values: z_row_values,
                beta_device_address: device_row_address(
                    inputs.beta_device_address,
                    row,
                    beta_row_values,
                    "beta",
                )?,
                beta_values: beta_row_values,
                alpha_device_address: device_row_address(
                    inputs.alpha_device_address,
                    row,
                    alpha_row_values,
                    "alpha",
                )?,
                alpha_values: alpha_row_values,
            };
            let row_tokens_seen = state_tokens_seen
                .checked_add(row)
                .ok_or_else(|| "qwen4exp_linear_attention_pb1_tokens_seen_overflow".to_string())?;
            let (_, row_receipt) = self.execute_gated_norm_device_inputs_with_device_consumer(
                layer_index,
                row_inputs,
                1,
                num_k_heads,
                num_v_heads,
                head_k_dim,
                head_v_dim,
                conv_kernel,
                conv,
                ssm_a,
                dt_bias,
                norm,
                eps,
                kv_head_modulo_mapping,
                device_state_key,
                row_tokens_seen,
                conv_history,
                recurrent_state,
                host_timeline,
                device_timeline,
                |row_output| {
                    if row_output.values != output_row_values {
                        return Err(format!(
                            "qwen4exp_linear_attention_pb1_device_output_length:{}!={output_row_values}",
                            row_output.values
                        ));
                    }
                    let destination = pointer_at(
                        aggregate,
                        bytes_f32(
                            row.checked_mul(output_row_values).ok_or_else(|| {
                                "qwen4exp_linear_attention_pb1_output_offset_overflow".to_string()
                            })?,
                            "pb1_rows_output_offset",
                        )?,
                    )?;
                    copy_device_to_device(
                        destination,
                        row_output.device_address as usize as *const c_void,
                        bytes_f32(output_row_values, "pb1_rows_output_row")?,
                        "qwen4exp_linear_attention_pb1_rows_output",
                    )
                },
            )?;
            if let Some(total) = aggregate_receipt.as_mut() {
                merge_linear_attention_receipt(total, row_receipt);
            } else {
                aggregate_receipt = Some(row_receipt);
            }
        }
        let consumed = consumer(Qwen4ExpLinearAttentionDeviceOutput {
            device_address: address(aggregate.pointer),
            values: output_values,
        })?;
        let mut receipt = aggregate_receipt
            .ok_or_else(|| "qwen4exp_linear_attention_pb1_receipt_missing".to_string())?;
        receipt.scratch_allocated |= aggregate_allocated;
        receipt.scratch_resident_bytes = receipt
            .scratch_resident_bytes
            .saturating_add(aggregate.bytes as u64);
        receipt.elapsed_us = started.elapsed().as_micros().min(u128::from(u64::MAX)) as u64;
        if receipt.host_timeline {
            receipt.host_total_us = receipt.elapsed_us;
        }
        Ok((consumed, receipt))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn execute_gated_norm_device_inputs_with_device_consumer<T, F>(
        &self,
        layer_index: usize,
        inputs: Qwen4ExpLinearAttentionDeviceInputs,
        token_count: usize,
        num_k_heads: usize,
        num_v_heads: usize,
        head_k_dim: usize,
        head_v_dim: usize,
        conv_kernel: usize,
        conv: &[f32],
        ssm_a: &[f32],
        dt_bias: &[f32],
        norm: &[f32],
        eps: f32,
        kv_head_modulo_mapping: bool,
        device_state_key: Option<u64>,
        state_tokens_seen: usize,
        conv_history: &mut Vec<f32>,
        recurrent_state: &mut Vec<f32>,
        host_timeline: bool,
        device_timeline: bool,
        consumer: F,
    ) -> Result<(T, Qwen4ExpLinearAttentionReceipt), String>
    where
        F: FnOnce(Qwen4ExpLinearAttentionDeviceOutput) -> Result<T, String>,
    {
        let mut consumer = Some(consumer);
        let mut consumed = None;
        let mut adapter = |output| {
            let callback = consumer
                .take()
                .ok_or_else(|| "qwen4exp_linear_attention_consumer_reused".to_string())?;
            consumed = Some(callback(output)?);
            Ok(())
        };
        let (_, receipt) = self.execute_gated_norm_inner(
            layer_index,
            DynamicInputs::Device(inputs),
            token_count,
            num_k_heads,
            num_v_heads,
            head_k_dim,
            head_v_dim,
            conv_kernel,
            conv,
            ssm_a,
            dt_bias,
            norm,
            eps,
            kv_head_modulo_mapping,
            device_state_key,
            state_tokens_seen,
            conv_history,
            recurrent_state,
            false,
            host_timeline,
            device_timeline,
            Some(&mut adapter),
        )?;
        Ok((
            consumed.ok_or_else(|| "qwen4exp_linear_attention_consumer_not_called".to_string())?,
            receipt,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_gated_norm_inner(
        &self,
        layer_index: usize,
        inputs: DynamicInputs<'_>,
        token_count: usize,
        num_k_heads: usize,
        num_v_heads: usize,
        head_k_dim: usize,
        head_v_dim: usize,
        conv_kernel: usize,
        conv: &[f32],
        ssm_a: &[f32],
        dt_bias: &[f32],
        norm: &[f32],
        eps: f32,
        kv_head_modulo_mapping: bool,
        device_state_key: Option<u64>,
        state_tokens_seen: usize,
        conv_history: &mut Vec<f32>,
        recurrent_state: &mut Vec<f32>,
        materialize_output: bool,
        host_timeline: bool,
        device_timeline: bool,
        mut device_consumer: Option<
            &mut dyn FnMut(Qwen4ExpLinearAttentionDeviceOutput) -> Result<(), String>,
        >,
    ) -> Result<(Vec<f32>, Qwen4ExpLinearAttentionReceipt), String> {
        let started = Instant::now();
        let mut host_phase_started = host_timeline.then(Instant::now);
        let key_dim = checked_mul(num_k_heads, head_k_dim, "key_dim")?;
        let value_dim = checked_mul(num_v_heads, head_v_dim, "value_dim")?;
        let qkv_dim = checked_add(checked_mul(key_dim, 2, "qkv_keys")?, value_dim, "qkv_dim")?;
        let tail_rows = conv_kernel
            .checked_sub(1)
            .ok_or_else(|| "qwen4exp_linear_attention_zero_conv_kernel".to_string())?;
        let state_width = checked_mul(head_k_dim, head_v_dim, "state_width")?;
        if token_count == 0
            || num_k_heads == 0
            || num_v_heads == 0
            || num_v_heads % num_k_heads != 0
            || head_k_dim == 0
            || head_v_dim == 0
            || !eps.is_finite()
            || eps <= 0.0
        {
            return Err("qwen4exp_linear_attention_invalid_geometry".into());
        }
        let qkv_values = checked_mul(token_count, qkv_dim, "qkv")?;
        let z_values = checked_mul(token_count, value_dim, "z")?;
        let beta_values = checked_mul(token_count, num_v_heads, "beta")?;
        let alpha_values = checked_mul(token_count, num_v_heads, "alpha")?;
        match &inputs {
            DynamicInputs::Host {
                qkv,
                z,
                beta,
                alpha,
            } => {
                expect_len(qkv, qkv_values, "qkv")?;
                expect_len(z, z_values, "z")?;
                expect_len(beta, beta_values, "beta")?;
                expect_len(alpha, alpha_values, "alpha")?;
            }
            DynamicInputs::Device(device) => {
                if device.qkv_device_address == 0
                    || device.z_device_address == 0
                    || device.beta_device_address == 0
                    || device.alpha_device_address == 0
                    || device.qkv_values != qkv_values
                    || device.z_values != z_values
                    || device.beta_values != beta_values
                    || device.alpha_values != alpha_values
                {
                    return Err("qwen4exp_linear_attention_device_input_geometry".into());
                }
            }
        }
        expect_len(conv, checked_mul(qkv_dim, conv_kernel, "conv")?, "conv")?;
        expect_len(ssm_a, num_v_heads, "ssm_a")?;
        expect_len(dt_bias, num_v_heads, "dt_bias")?;
        expect_len(norm, head_v_dim, "norm")?;
        expect_len(
            conv_history,
            checked_mul(tail_rows, qkv_dim, "conv_history")?,
            "conv_history",
        )?;
        expect_len(
            recurrent_state,
            checked_mul(num_v_heads, state_width, "recurrent_state")?,
            "recurrent_state",
        )?;

        let layout = plan_layout(
            token_count,
            matches!(&inputs, DynamicInputs::Host { .. }),
            qkv_dim,
            value_dim,
            num_v_heads,
            head_v_dim,
            conv_kernel,
            conv_history.len(),
            recurrent_state.len(),
        )?;
        let mut arena = self
            .arena
            .lock()
            .map_err(|_| "qwen4exp_linear_attention_arena_poisoned".to_string())?;
        let scratch_allocated = arena
            .as_ref()
            .is_none_or(|current| current.allocation.bytes < layout.bytes);
        if scratch_allocated {
            *arena = Some(Arena {
                allocation: allocate(layout.bytes, "qwen4exp_linear_attention")?,
            });
        }
        let allocation = &arena
            .as_ref()
            .ok_or_else(|| "qwen4exp_linear_attention_missing_arena".to_string())?
            .allocation;

        let qkv_output = pointer_at(allocation, layout.qkv_output)?;
        let output_device = pointer_at(allocation, layout.output)?;

        let mut h2d_bytes = 0usize;
        let (qkv_input, z_device, alpha_device, beta_device, dynamic_source_device_input) =
            match inputs {
                DynamicInputs::Host {
                    qkv,
                    z,
                    beta,
                    alpha,
                } => {
                    let host_offset = |offset: Option<usize>| offset
                        .ok_or_else(|| "qwen4exp_linear_attention_host_input_region_missing".to_string());
                    let qkv_input = pointer_at(allocation, host_offset(layout.qkv_input)?)?;
                    let z_device = pointer_at(allocation, host_offset(layout.z)?)?;
                    let alpha_device = pointer_at(allocation, host_offset(layout.alpha)?)?;
                    let beta_device = pointer_at(allocation, host_offset(layout.beta)?)?;
                    for (destination, values, label) in [
                        (qkv_input, qkv, "qkv"),
                        (z_device, z, "z"),
                        (alpha_device, alpha, "alpha"),
                        (beta_device, beta, "beta"),
                    ] {
                        let bytes = bytes_f32(values.len(), label)?;
                        copy_host_to_device(destination, values.as_ptr().cast(), bytes, label)?;
                        h2d_bytes = checked_add(h2d_bytes, bytes, "h2d_bytes")?;
                    }
                    (qkv_input, z_device, alpha_device, beta_device, false)
                }
                DynamicInputs::Device(device) => (
                    device.qkv_device_address as usize as *mut c_void,
                    device.z_device_address as usize as *mut c_void,
                    device.alpha_device_address as usize as *mut c_void,
                    device.beta_device_address as usize as *mut c_void,
                    true,
                ),
            };

        let body_identity = BodySourceIdentity {
            conv_address: conv.as_ptr() as usize,
            conv_values: conv.len(),
            ssm_a_address: ssm_a.as_ptr() as usize,
            ssm_a_values: ssm_a.len(),
            dt_bias_address: dt_bias.as_ptr() as usize,
            dt_bias_values: dt_bias.len(),
            norm_address: norm.as_ptr() as usize,
            norm_values: norm.len(),
        };
        let body_layout = plan_body_sources(conv.len(), ssm_a.len(), dt_bias.len(), norm.len())?;
        let body_source_bytes = body_layout.bytes;
        let body_payload_bytes = [conv.len(), ssm_a.len(), dt_bias.len(), norm.len()]
            .into_iter()
            .try_fold(0usize, |sum, values| {
                checked_add(sum, bytes_f32(values, "body_payload")?, "body_payload")
            })?;
        let mut body_source_cache_hit = false;
        let mut body_source_bytes_uploaded = 0usize;
        let mut body_source_bytes_avoided = 0usize;
        let (conv_device, ssm_a_device, dt_bias_device, norm_device, cache_entries, cache_bytes) =
            if self.body_source_cache_enabled {
                let mut cache = self
                    .body_source_cache
                    .lock()
                    .map_err(|_| "qwen4exp_linear_attention_body_cache_poisoned".to_string())?;
                if let Some(existing) = cache.get(&layer_index) {
                    if existing.identity != body_identity || existing.layout != body_layout {
                        return Err(format!(
                            "qwen4exp_linear_attention_body_identity_changed:layer={layer_index}"
                        ));
                    }
                    body_source_cache_hit = true;
                    body_source_bytes_avoided = body_payload_bytes;
                } else {
                    let allocation =
                        allocate(body_source_bytes, "qwen4exp_linear_attention_body_sources")?;
                    for (offset, values, label) in [
                        (body_layout.conv, conv, "body_cache_conv"),
                        (body_layout.ssm_a, ssm_a, "body_cache_ssm_a"),
                        (body_layout.dt_bias, dt_bias, "body_cache_dt_bias"),
                        (body_layout.norm, norm, "body_cache_norm"),
                    ] {
                        let destination = pointer_at(&allocation, offset)?;
                        let bytes = bytes_f32(values.len(), label)?;
                        copy_host_to_device(destination, values.as_ptr().cast(), bytes, label)?;
                        h2d_bytes = checked_add(h2d_bytes, bytes, "h2d_bytes")?;
                        body_source_bytes_uploaded = checked_add(
                            body_source_bytes_uploaded,
                            bytes,
                            "body_source_bytes_uploaded",
                        )?;
                    }
                    cache.insert(
                        layer_index,
                        DeviceBodySources {
                            identity: body_identity,
                            layout: body_layout,
                            allocation,
                        },
                    );
                }
                let sources = cache.get(&layer_index).ok_or_else(|| {
                    "qwen4exp_linear_attention_body_cache_insert_lost".to_string()
                })?;
                let pointers = (
                    pointer_at(&sources.allocation, sources.layout.conv)?,
                    pointer_at(&sources.allocation, sources.layout.ssm_a)?,
                    pointer_at(&sources.allocation, sources.layout.dt_bias)?,
                    pointer_at(&sources.allocation, sources.layout.norm)?,
                );
                let entries = cache.len() as u64;
                let resident_bytes = cache
                    .values()
                    .map(|entry| entry.allocation.bytes as u64)
                    .sum::<u64>();
                (
                    pointers.0,
                    pointers.1,
                    pointers.2,
                    pointers.3,
                    entries,
                    resident_bytes,
                )
            } else {
                let pointers = (
                    pointer_at(allocation, layout.conv)?,
                    pointer_at(allocation, layout.ssm_a)?,
                    pointer_at(allocation, layout.dt_bias)?,
                    pointer_at(allocation, layout.norm)?,
                );
                for (destination, values, label) in [
                    (pointers.0, conv, "conv"),
                    (pointers.1, ssm_a, "ssm_a"),
                    (pointers.2, dt_bias, "dt_bias"),
                    (pointers.3, norm, "norm"),
                ] {
                    let bytes = bytes_f32(values.len(), label)?;
                    copy_host_to_device(destination, values.as_ptr().cast(), bytes, label)?;
                    h2d_bytes = checked_add(h2d_bytes, bytes, "h2d_bytes")?;
                    body_source_bytes_uploaded = checked_add(
                        body_source_bytes_uploaded,
                        bytes,
                        "body_source_bytes_uploaded",
                    )?;
                }
                (pointers.0, pointers.1, pointers.2, pointers.3, 0, 0)
            };

        let mut device_states = self
            .device_states
            .lock()
            .map_err(|_| "qwen4exp_linear_attention_device_states_poisoned".to_string())?;
        let execution_stream_address = self.execution_stream_override.load(Ordering::Acquire);
        let mut device_state_initialized = false;
        let mut device_state_reused = false;
        let (conv_tail, recurrent, device_state_resident_bytes) =
            if let Some(state_key) = device_state_key {
                if state_key == 0 {
                    return Err("qwen4exp_linear_attention_zero_device_state_key".into());
                }
                if !device_states.contains_key(&state_key) {
                    let (recurrent_offset, bytes) =
                        plan_device_state(conv_history.len(), recurrent_state.len())?;
                    device_states.insert(
                        state_key,
                        DeviceState {
                            kv_head_modulo_mapping,
                            allocation: allocate(bytes, "qwen4exp_linear_attention_device_state")?,
                            recurrent_offset,
                            conv_history_values: conv_history.len(),
                            recurrent_values: recurrent_state.len(),
                            tokens_seen: usize::MAX,
                            last_stream_address: execution_stream_address,
                        },
                    );
                    device_state_initialized = true;
                }
                let state = device_states
                    .get_mut(&state_key)
                    .ok_or_else(|| "qwen4exp_linear_attention_missing_device_state".to_string())?;
                if state.conv_history_values != conv_history.len()
                    || state.recurrent_values != recurrent_state.len()
                    || state.kv_head_modulo_mapping != kv_head_modulo_mapping
                {
                    return Err("qwen4exp_linear_attention_device_state_geometry_changed".into());
                }
                if state.last_stream_address != execution_stream_address {
                    synchronize_stream(
                        state.last_stream_address,
                        "qwen4exp_linear_attention_state_owner_transfer",
                    )?;
                    state.last_stream_address = execution_stream_address;
                }
                let conv_tail = state.allocation.pointer;
                let recurrent = pointer_at(&state.allocation, state.recurrent_offset)?;
                if state.tokens_seen != state_tokens_seen {
                    if f32_state_is_zero(conv_history) && f32_state_is_zero(recurrent_state) {
                        unsafe {
                            zero_device_async(
                                state.allocation.pointer,
                                state.allocation.bytes,
                                execution_stream_address as usize as *mut c_void,
                                "qwen4exp_linear_attention_device_state",
                            )?;
                        }
                    } else {
                        for (destination, values, label) in [
                            (conv_tail, conv_history.as_slice(), "device_state_conv_tail"),
                            (
                                recurrent,
                                recurrent_state.as_slice(),
                                "device_state_recurrent",
                            ),
                        ] {
                            let bytes = bytes_f32(values.len(), label)?;
                            copy_host_to_device(destination, values.as_ptr().cast(), bytes, label)?;
                            h2d_bytes = checked_add(h2d_bytes, bytes, "h2d_bytes")?;
                        }
                    }
                    state.tokens_seen = state_tokens_seen;
                    device_state_initialized = true;
                } else {
                    device_state_reused = true;
                }
                (conv_tail, recurrent, state.allocation.bytes as u64)
            } else {
                let conv_tail = pointer_at(allocation, layout.conv_tail)?;
                let recurrent = pointer_at(allocation, layout.recurrent_state)?;
                for (destination, values, label) in [
                    (conv_tail, conv_history.as_slice(), "conv_tail"),
                    (recurrent, recurrent_state.as_slice(), "recurrent_state"),
                ] {
                    let bytes = bytes_f32(values.len(), label)?;
                    copy_host_to_device(destination, values.as_ptr().cast(), bytes, label)?;
                    h2d_bytes = checked_add(h2d_bytes, bytes, "h2d_bytes")?;
                }
                (conv_tail, recurrent, 0)
            };

        // Diagnostic only: the host copies are stale when recurrent state is resident.
        if layer_index == 0 && token_count > 2
            && std::env::var("LOKAI_QWEN4EXP_DIAGNOSTIC_LINEAR_PREFILL").as_deref() == Ok("1")
        {
            synchronize_stream(execution_stream_address, "qwen4exp_linear_state_probe")?;
            for (name, ptr, len) in [
                ("conv", conv_tail, conv_history.len()),
                ("recurrent", recurrent, recurrent_state.len()),
            ] {
                let mut values = vec![0.0f32; len];
                let bytes = bytes_f32(len, name)?;
                copy_device_to_host(values.as_mut_ptr().cast(), ptr, bytes, name)?;
                let hash = values.iter().fold(0xcbf2_9ce4_8422_2325u64, |hash, x| {
                    hash.wrapping_mul(0x0000_0100_0000_01b3) ^ u64::from(x.to_bits())
                });
                eprintln!("qwen4exp_linear_prefill_state start={state_tokens_seen} rows={token_count} stage={name} fingerprint={hash:016x}");
            }
        }

        let host_source_prepare_us = host_phase_started
            .map(|phase| phase.elapsed().as_micros().min(u128::from(u64::MAX)) as u64)
            .unwrap_or(0);
        host_phase_started = host_timeline.then(Instant::now);
        let mut body_timeline = device_timeline
            .then(|| CudaDeviceTimeline::new(execution_stream_address, 2))
            .transpose()?;
        if let Some(timeline) = body_timeline.as_mut() {
            timeline.record()?;
        }
        let handles = self.kernels.handles();
        let launch = launch_linear_attention_rows(Qwen35LinearAttentionRowsRequest {
            conv_silu_qk_norm_rows_function_handle: handles.conv_silu_qk_norm_rows as usize,
            recurrent_rows_function_handle: handles.recurrent_rows as usize,
            qkv_input_device_address: address(qkv_input),
            qkv_output_device_address: address(qkv_output),
            z_device_address: address(z_device),
            alpha_device_address: address(alpha_device),
            beta_device_address: address(beta_device),
            conv_tail_device_address: address(conv_tail),
            recurrent_state_device_address: address(recurrent),
            conv_device_address: address(conv_device),
            a_state_device_address: address(ssm_a_device),
            dt_bias_device_address: address(dt_bias_device),
            linear_norm_device_address: address(norm_device),
            output_device_address: address(output_device),
            rows: token_count,
            qkv_dim,
            num_k_heads,
            num_v_heads,
            head_k_dim,
            head_v_dim,
            conv_kernel,
            tail_rows,
            direct_ssm_a: true,
            fast_silu: false,
            kv_head_modulo_mapping,
            layer_index: Some(layer_index),
            // The 128x128 recurrent kernel has a 1,024-thread state-parallel
            // path that is valid for decode as well as prompt rows. Keeping it
            // behind token_count > 1 forced every decode thread to walk the
            // complete state column serially.
            parallel_state: self.parallel_state_rows_enabled
                && !(self.tiled_recurrent_rows_enabled && token_count > 1)
                && head_k_dim == 128
                && head_v_dim == 128,
            tiled_recurrent_output: self.tiled_recurrent_rows_enabled && token_count > 1,
            recurrent_numeric_policy: if self.recurrent_update_output_enabled {
                13
            } else {
                9
            },
            conv_silu_numeric_policy: 0,
            epsilon: eps,
            stream_address: execution_stream_address,
            label: "qwen4exp.linear_attention",
        })
        .map_err(|error| format!("qwen4exp_linear_attention_launch:{error:?}"))?;
        if let Some(timeline) = body_timeline.as_mut() {
            timeline.record()?;
        }
        let host_kernel_submit_us = host_phase_started
            .map(|phase| phase.elapsed().as_micros().min(u128::from(u64::MAX)) as u64)
            .unwrap_or(0);
        host_phase_started = host_timeline.then(Instant::now);

        if let Some(consumer) = device_consumer.as_mut() {
            consumer(Qwen4ExpLinearAttentionDeviceOutput {
                device_address: address(output_device),
                values: token_count * value_dim,
            })?;
        }
        let host_consumer_us = host_phase_started
            .map(|phase| phase.elapsed().as_micros().min(u128::from(u64::MAX)) as u64)
            .unwrap_or(0);
        host_phase_started = host_timeline.then(Instant::now);
        let mut output = if materialize_output {
            vec![0.0f32; token_count * value_dim]
        } else {
            Vec::new()
        };
        let mut d2h_bytes = 0usize;
        if materialize_output {
            let output_bytes = bytes_f32(output.len(), "output")?;
            copy_device_to_host(
                output.as_mut_ptr().cast(),
                output_device,
                output_bytes,
                "output",
            )?;
            d2h_bytes = checked_add(d2h_bytes, output_bytes, "d2h_bytes")?;
            if output.iter().any(|value| !value.is_finite()) {
                return Err("qwen4exp_linear_attention_non_finite_output".into());
            }
        }
        let host_state_materialized = device_state_key.is_none();
        if host_state_materialized {
            let mut next_conv_history = vec![0.0f32; conv_history.len()];
            let mut next_recurrent_state = vec![0.0f32; recurrent_state.len()];
            for (values, source, label) in [
                (
                    next_conv_history.as_mut_slice(),
                    conv_tail,
                    "next_conv_history",
                ),
                (
                    next_recurrent_state.as_mut_slice(),
                    recurrent,
                    "next_recurrent_state",
                ),
            ] {
                let bytes = bytes_f32(values.len(), label)?;
                copy_device_to_host(values.as_mut_ptr().cast(), source, bytes, label)?;
                d2h_bytes = checked_add(d2h_bytes, bytes, "d2h_bytes")?;
            }
            if next_conv_history.iter().any(|value| !value.is_finite())
                || next_recurrent_state.iter().any(|value| !value.is_finite())
            {
                return Err("qwen4exp_linear_attention_non_finite_state".into());
            }
            *conv_history = next_conv_history;
            *recurrent_state = next_recurrent_state;
        } else {
            let state_key = device_state_key.expect("persistent branch checked");
            let state = device_states
                .get_mut(&state_key)
                .ok_or_else(|| "qwen4exp_linear_attention_lost_device_state".to_string())?;
            state.tokens_seen = state_tokens_seen
                .checked_add(token_count)
                .ok_or_else(|| "qwen4exp_linear_attention_tokens_seen_overflow".to_string())?;
        }
        let total_device_state_resident_bytes: u64 = device_states
            .values()
            .map(|state| state.allocation.bytes as u64)
            .sum();
        let body_device_ns = if let Some(timeline) = body_timeline.as_mut() {
            timeline.synchronize_last()?;
            timeline.elapsed_ns(0, 1)?
        } else {
            0
        };
        let host_state_finalize_us = host_phase_started
            .map(|phase| phase.elapsed().as_micros().min(u128::from(u64::MAX)) as u64)
            .unwrap_or(0);
        let host_total_us = if host_timeline {
            started.elapsed().as_micros().min(u128::from(u64::MAX)) as u64
        } else {
            0
        };

        Ok((
            output,
            Qwen4ExpLinearAttentionReceipt {
                launches: launch.launch_count,
                h2d_bytes: h2d_bytes as u64,
                d2h_bytes: d2h_bytes as u64,
                scratch_allocated,
                scratch_resident_bytes: allocation.bytes as u64,
                device_state_initialized,
                device_state_reused,
                device_state_resident_bytes: total_device_state_resident_bytes
                    .max(device_state_resident_bytes),
                host_state_materialized,
                body_source_cache_enabled: self.body_source_cache_enabled,
                body_source_cache_hit,
                body_source_cache_entries: cache_entries,
                body_source_cache_resident_bytes: cache_bytes,
                body_source_bytes_uploaded: body_source_bytes_uploaded as u64,
                body_source_bytes_avoided: body_source_bytes_avoided as u64,
                recurrent_update_output: self.recurrent_update_output_enabled,
                dynamic_source_device_input,
                dynamic_source_bytes_avoided: if dynamic_source_device_input {
                    bytes_f32(
                        qkv_values
                            .saturating_add(z_values)
                            .saturating_add(beta_values)
                            .saturating_add(alpha_values),
                        "dynamic_source_bytes_avoided",
                    )? as u64
                } else {
                    0
                },
                host_timeline,
                host_source_prepare_us,
                host_kernel_submit_us,
                host_consumer_us,
                host_state_finalize_us,
                host_total_us,
                device_timeline,
                body_device_ns,
                elapsed_us: started.elapsed().as_micros().min(u128::from(u64::MAX)) as u64,
            },
        ))
    }
}

fn exact_row_values(values: usize, rows: usize, label: &str) -> Result<usize, String> {
    if rows == 0 || values == 0 || values % rows != 0 {
        return Err(format!(
            "qwen4exp_linear_attention_pb1_row_geometry:{label}:{values}:{rows}"
        ));
    }
    Ok(values / rows)
}

fn device_row_address(
    base: u64,
    row: usize,
    row_values: usize,
    label: &str,
) -> Result<u64, String> {
    if base == 0 {
        return Err(format!(
            "qwen4exp_linear_attention_pb1_zero_address:{label}"
        ));
    }
    let value_offset = row
        .checked_mul(row_values)
        .ok_or_else(|| format!("qwen4exp_linear_attention_pb1_value_offset:{label}"))?;
    let byte_offset = value_offset
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| format!("qwen4exp_linear_attention_pb1_byte_offset:{label}"))?;
    base.checked_add(
        u64::try_from(byte_offset)
            .map_err(|_| format!("qwen4exp_linear_attention_pb1_offset_conversion:{label}"))?,
    )
    .ok_or_else(|| format!("qwen4exp_linear_attention_pb1_address_overflow:{label}"))
}

fn merge_linear_attention_receipt(
    total: &mut Qwen4ExpLinearAttentionReceipt,
    next: Qwen4ExpLinearAttentionReceipt,
) {
    total.launches = total.launches.saturating_add(next.launches);
    total.h2d_bytes = total.h2d_bytes.saturating_add(next.h2d_bytes);
    total.d2h_bytes = total.d2h_bytes.saturating_add(next.d2h_bytes);
    total.scratch_allocated |= next.scratch_allocated;
    total.scratch_resident_bytes = total
        .scratch_resident_bytes
        .max(next.scratch_resident_bytes);
    total.device_state_initialized |= next.device_state_initialized;
    total.device_state_reused |= next.device_state_reused;
    total.device_state_resident_bytes = total
        .device_state_resident_bytes
        .max(next.device_state_resident_bytes);
    total.host_state_materialized |= next.host_state_materialized;
    total.body_source_cache_enabled &= next.body_source_cache_enabled;
    total.body_source_cache_hit |= next.body_source_cache_hit;
    total.body_source_cache_entries = total
        .body_source_cache_entries
        .max(next.body_source_cache_entries);
    total.body_source_cache_resident_bytes = total
        .body_source_cache_resident_bytes
        .max(next.body_source_cache_resident_bytes);
    total.body_source_bytes_uploaded = total
        .body_source_bytes_uploaded
        .saturating_add(next.body_source_bytes_uploaded);
    total.body_source_bytes_avoided = total
        .body_source_bytes_avoided
        .saturating_add(next.body_source_bytes_avoided);
    total.dynamic_source_device_input &= next.dynamic_source_device_input;
    total.dynamic_source_bytes_avoided = total
        .dynamic_source_bytes_avoided
        .saturating_add(next.dynamic_source_bytes_avoided);
    total.host_timeline &= next.host_timeline;
    total.host_source_prepare_us = total
        .host_source_prepare_us
        .saturating_add(next.host_source_prepare_us);
    total.host_kernel_submit_us = total
        .host_kernel_submit_us
        .saturating_add(next.host_kernel_submit_us);
    total.host_consumer_us = total.host_consumer_us.saturating_add(next.host_consumer_us);
    total.host_state_finalize_us = total
        .host_state_finalize_us
        .saturating_add(next.host_state_finalize_us);
    total.host_total_us = total.host_total_us.saturating_add(next.host_total_us);
    total.device_timeline &= next.device_timeline;
    total.body_device_ns = total.body_device_ns.saturating_add(next.body_device_ns);
    total.elapsed_us = total.elapsed_us.saturating_add(next.elapsed_us);
}

fn plan_body_sources(
    conv_values: usize,
    ssm_a_values: usize,
    dt_bias_values: usize,
    norm_values: usize,
) -> Result<BodySourceLayout, String> {
    let mut cursor = 0usize;
    let conv = take_region(&mut cursor, bytes_f32(conv_values, "body_source_conv")?)?;
    let ssm_a = take_region(&mut cursor, bytes_f32(ssm_a_values, "body_source_ssm_a")?)?;
    let dt_bias = take_region(
        &mut cursor,
        bytes_f32(dt_bias_values, "body_source_dt_bias")?,
    )?;
    let norm = take_region(&mut cursor, bytes_f32(norm_values, "body_source_norm")?)?;
    Ok(BodySourceLayout {
        conv,
        ssm_a,
        dt_bias,
        norm,
        bytes: cursor,
    })
}

fn plan_device_state(
    conv_history_values: usize,
    recurrent_values: usize,
) -> Result<(usize, usize), String> {
    let mut cursor = bytes_f32(conv_history_values, "device_state_conv_history")?;
    let recurrent_offset = take_region(
        &mut cursor,
        bytes_f32(recurrent_values, "device_state_recurrent")?,
    )?;
    Ok((recurrent_offset, cursor))
}

#[allow(clippy::too_many_arguments)]
fn plan_layout(
    token_count: usize,
    host_dynamic_inputs: bool,
    qkv_dim: usize,
    value_dim: usize,
    num_v_heads: usize,
    head_v_dim: usize,
    conv_kernel: usize,
    conv_history_values: usize,
    recurrent_values: usize,
) -> Result<Layout, String> {
    let mut cursor = 0usize;
    let mut take = |values: usize, label: &str| take_region(&mut cursor, bytes_f32(values, label)?);
    // External device inputs are already owned by their producer. Reserving
    // unused host-upload slots here scales into gigabytes at large tiles.
    let qkv_input = if host_dynamic_inputs {
        Some(take(checked_mul(token_count, qkv_dim, "qkv_input")?, "qkv_input")?)
    } else { None };
    let qkv_output = take(
        checked_mul(token_count, qkv_dim, "qkv_output")?,
        "qkv_output",
    )?;
    let (z, alpha, beta) = if host_dynamic_inputs {
        (
            Some(take(checked_mul(token_count, value_dim, "z")?, "z")?),
            Some(take(checked_mul(token_count, num_v_heads, "alpha")?, "alpha")?),
            Some(take(checked_mul(token_count, num_v_heads, "beta")?, "beta")?),
        )
    } else { (None, None, None) };
    let conv_tail = take(conv_history_values, "conv_tail")?;
    let recurrent_state = take(recurrent_values, "recurrent_state")?;
    let conv = take(checked_mul(qkv_dim, conv_kernel, "conv")?, "conv")?;
    let ssm_a = take(num_v_heads, "ssm_a")?;
    let dt_bias = take(num_v_heads, "dt_bias")?;
    let norm = take(head_v_dim, "norm")?;
    let output = take(checked_mul(token_count, value_dim, "output")?, "output")?;
    Ok(Layout {
        qkv_input,
        qkv_output,
        z,
        alpha,
        beta,
        conv_tail,
        recurrent_state,
        conv,
        ssm_a,
        dt_bias,
        norm,
        output,
        bytes: cursor,
    })
}

fn expect_len(values: &[f32], expected: usize, label: &str) -> Result<(), String> {
    if values.len() != expected {
        return Err(format!(
            "qwen4exp_linear_attention_length:{label}:{}!={expected}",
            values.len()
        ));
    }
    Ok(())
}

fn f32_state_is_zero(values: &[f32]) -> bool {
    values.iter().all(|value| *value == 0.0)
}

fn checked_mul(left: usize, right: usize, label: &str) -> Result<usize, String> {
    left.checked_mul(right)
        .ok_or_else(|| format!("qwen4exp_linear_attention_overflow:{label}"))
}

fn checked_add(left: usize, right: usize, label: &str) -> Result<usize, String> {
    left.checked_add(right)
        .ok_or_else(|| format!("qwen4exp_linear_attention_overflow:{label}"))
}

fn address(pointer: *mut c_void) -> u64 {
    pointer as usize as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_is_bounded_and_disjoint() {
        let layout = plan_layout(11, true, 10_240, 6_144, 48, 128, 4, 30_720, 786_432).unwrap();
        assert_eq!(layout.qkv_input, Some(0));
        assert!(layout.qkv_output > layout.qkv_input.unwrap());
        assert!(layout.output > layout.norm);
        assert!(layout.bytes > bytes_f32(786_432, "state").unwrap());
        assert!(layout.bytes < 8 * 1024 * 1024);
    }

    #[test]
    fn device_input_layout_omits_only_the_host_upload_regions() {
        for rows in [8192, 16384, 32768] {
            let host = plan_layout(rows, true, 10240, 6144, 48, 128, 4, 30720, 786432).unwrap();
            let device = plan_layout(rows, false, 10240, 6144, 48, 128, 4, 30720, 786432).unwrap();
            assert_eq!((device.qkv_input, device.z, device.alpha, device.beta), (None, None, None, None));
            assert_eq!(device.qkv_output, 0);
            assert_eq!(host.bytes - device.bytes, rows * (10240 + 6144 + 48 * 2) * 4);
            assert!(device.output > device.norm);
            assert!(device.bytes >= device.output + rows * 6144 * 4);
        }
    }

    #[test]
    fn host_input_layout_keeps_distinct_upload_and_output_storage() {
        let layout = plan_layout(257, true, 10240, 6144, 48, 128, 4, 30720, 786432).unwrap();
        assert!(layout.qkv_input.unwrap() + 257 * 10240 * 4 <= layout.qkv_output);
        assert!(layout.z.unwrap() + 257 * 6144 * 4 <= layout.alpha.unwrap());
        assert!(layout.alpha.unwrap() + 257 * 48 * 4 <= layout.beta.unwrap());
        assert!(layout.beta.unwrap() + 257 * 48 * 4 <= layout.conv_tail);
    }

    #[test]
    fn zero_state_detection_preserves_nonzero_restore_path() {
        assert!(f32_state_is_zero(&[0.0, -0.0, 0.0]));
        assert!(!f32_state_is_zero(&[0.0, 1.0, 0.0]));
        assert!(!f32_state_is_zero(&[0.0, f32::NAN, 0.0]));
    }
}
