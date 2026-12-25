//! Session-owned recurrent state for the 48 Bonsai Q1 linear-attention blocks.

use crate::cuda_session_stream::CudaSessionStream;
use crate::q1_linear_attention_contract::{
    Q1LinearAttentionCreateCallV1, Q1LinearAttentionDestroyCallV1,
    Q1_LINEAR_ATTENTION_COMPONENT_ABI_V1, Q1_LINEAR_ATTENTION_SOURCE_HOST_MLF_NATIVE,
    Q1_LINEAR_CONV_KERNEL, Q1_LINEAR_HEAD_V_DIM, Q1_LINEAR_NUM_V_HEADS, Q1_LINEAR_QKV_DIM,
    Q1_LINEAR_RECURRENT_VALUES,
};
use crate::q1_q8_ffn_runtime::{
    adopt_linear_attention_state_rows, complete_linear_attention_state_activation,
    create_linear_attention_state, destroy_linear_attention_state,
    linear_attention_state_device_view, reset_linear_attention_states,
    restore_linear_attention_state_rows, Q1LinearAttentionDeviceStateView,
    Q1LinearAttentionResetReceipt,
};
use crate::q1_token_body_contract::Q1_TOKEN_BODY_LINEAR_BLOCK_COUNT;
use crate::qwen35_block_tail_runtime::{
    allocate, copy_device_to_device, copy_device_to_host, copy_host_to_device, pointer_at,
    take_region, DeviceAllocation,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::mem::size_of;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

const PORTABLE_LINEAR_MAGIC: [u8; 8] = *b"LKQ4LIN1";
const PORTABLE_LINEAR_VERSION: u32 = 1;
const PORTABLE_LINEAR_HEADER_BYTES: u64 = 8 + 4 + 4 + 8 + 8 + 8 + 8 + 32 + 32;
const PORTABLE_LINEAR_MAX_CACHE_ROWS: u64 = 32_768;

#[derive(Clone, Copy, Debug)]
pub struct Q1LinearAttentionHostSources<'a> {
    pub conv: &'a [f32],
    pub ssm_a: &'a [f32],
    pub dt_bias: &'a [f32],
    pub linear_norm: &'a [f32],
}

#[doc(hidden)]
pub struct Q1LinearAttentionStaticValidation {
    pub conv_tail: Vec<f32>,
    pub recurrent_state: Vec<f32>,
    pub conv: Vec<f32>,
    pub a_state: Vec<f32>,
    pub dt_bias: Vec<f32>,
    pub linear_norm: Vec<f32>,
}

impl Q1LinearAttentionHostSources<'_> {
    fn validate(&self, block: u32) -> Result<(), String> {
        let expected_conv = (Q1_LINEAR_CONV_KERNEL * Q1_LINEAR_QKV_DIM) as usize;
        if self.conv.len() != expected_conv
            || self.ssm_a.len() != Q1_LINEAR_NUM_V_HEADS as usize
            || self.dt_bias.len() != Q1_LINEAR_NUM_V_HEADS as usize
            || self.linear_norm.len() != Q1_LINEAR_HEAD_V_DIM as usize
        {
            return Err(format!(
                "q1_linear_state_source_shape:b{block}:conv={}!={expected_conv}:a={}!={}:dt={}!={}:norm={}!={}",
                self.conv.len(),
                self.ssm_a.len(),
                Q1_LINEAR_NUM_V_HEADS,
                self.dt_bias.len(),
                Q1_LINEAR_NUM_V_HEADS,
                self.linear_norm.len(),
                Q1_LINEAR_HEAD_V_DIM,
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Q1LinearStateRecord {
    block_ordinal: u32,
    state_handle: u64,
    state_bytes: u64,
    create_elapsed_us: u64,
}

/// Activation-time builder. It reuses one zero recurrent vector for all 48
/// states and transfers only native handles into the completed session owner.
pub struct Q1LinearAttentionStateSetBuilder {
    stream: Arc<CudaSessionStream>,
    role_plan_fingerprint_sha256: [u8; 32],
    zero_recurrent: Vec<f32>,
    states: Vec<Q1LinearStateRecord>,
    blocks: BTreeSet<u32>,
    finished: bool,
}

impl Q1LinearAttentionStateSetBuilder {
    pub fn new(
        stream: Arc<CudaSessionStream>,
        role_plan_fingerprint_sha256: [u8; 32],
    ) -> Result<Self, String> {
        if stream.address() == 0 {
            return Err("q1_linear_state_stream_missing".into());
        }
        if role_plan_fingerprint_sha256 == [0; 32] {
            return Err("q1_linear_state_role_plan_fingerprint_missing".into());
        }
        Ok(Self {
            stream,
            role_plan_fingerprint_sha256,
            zero_recurrent: vec![0.0; Q1_LINEAR_RECURRENT_VALUES as usize],
            states: Vec::with_capacity(Q1_TOKEN_BODY_LINEAR_BLOCK_COUNT as usize),
            blocks: BTreeSet::new(),
            finished: false,
        })
    }

    pub fn create_host_mlf_native(
        &mut self,
        block_ordinal: u32,
        sources: Q1LinearAttentionHostSources<'_>,
    ) -> Result<u64, String> {
        if block_ordinal >= 64 {
            return Err(format!(
                "q1_linear_state_block_out_of_range:{block_ordinal}"
            ));
        }
        if self.blocks.contains(&block_ordinal) {
            return Err(format!("q1_linear_state_block_duplicate:{block_ordinal}"));
        }
        sources.validate(block_ordinal)?;
        let call = Q1LinearAttentionCreateCallV1 {
            abi_version: Q1_LINEAR_ATTENTION_COMPONENT_ABI_V1,
            struct_size: size_of::<Q1LinearAttentionCreateCallV1>() as u32,
            block_ordinal,
            direct_ssm_a: 0,
            fast_silu: 0,
            source_memory: Q1_LINEAR_ATTENTION_SOURCE_HOST_MLF_NATIVE,
            cache_rows: 0,
            conv_tail_host_address: 0,
            conv_tail_values: 0,
            recurrent_host_address: self.zero_recurrent.as_ptr() as usize as u64,
            recurrent_values: self.zero_recurrent.len() as u64,
            conv_host_address: sources.conv.as_ptr() as usize as u64,
            conv_values: sources.conv.len() as u64,
            ssm_a_host_address: sources.ssm_a.as_ptr() as usize as u64,
            ssm_a_values: sources.ssm_a.len() as u64,
            dt_bias_host_address: sources.dt_bias.as_ptr() as usize as u64,
            dt_bias_values: sources.dt_bias.len() as u64,
            linear_norm_host_address: sources.linear_norm.as_ptr() as usize as u64,
            linear_norm_values: sources.linear_norm.len() as u64,
            stream_address: self.stream.address(),
            role_plan_fingerprint_sha256: self.role_plan_fingerprint_sha256,
            reserved: [0; 8],
        };
        if !call.is_well_formed() {
            return Err(format!("q1_linear_state_create_contract:b{block_ordinal}"));
        }
        let receipt = unsafe { create_linear_attention_state(&call) }
            .map_err(|error| format!("q1_linear_state_create:b{block_ordinal}:{error}"))?;
        self.blocks.insert(block_ordinal);
        self.states.push(Q1LinearStateRecord {
            block_ordinal,
            state_handle: receipt.state_handle,
            state_bytes: receipt.state_bytes,
            create_elapsed_us: receipt.elapsed_us,
        });
        Ok(receipt.state_handle)
    }

    pub fn state_count(&self) -> usize {
        self.states.len()
    }

    pub fn state_handle(&self, block_ordinal: u32) -> Result<u64, String> {
        self.states
            .iter()
            .find(|state| state.block_ordinal == block_ordinal)
            .map(|state| state.state_handle)
            .ok_or_else(|| format!("q1_linear_state_handle_missing:b{block_ordinal}"))
    }

    pub fn device_state_view(
        &self,
        block_ordinal: u32,
    ) -> Result<Q1LinearAttentionDeviceStateView, String> {
        let state_handle = self.state_handle(block_ordinal)?;
        linear_attention_state_device_view(
            state_handle,
            block_ordinal,
            self.role_plan_fingerprint_sha256,
        )
    }

    pub fn finish(mut self) -> Result<Q1LinearAttentionStateSet, String> {
        if self.states.len() != Q1_TOKEN_BODY_LINEAR_BLOCK_COUNT as usize {
            return Err(format!(
                "q1_linear_state_set_incomplete:{}!={}",
                self.states.len(),
                Q1_TOKEN_BODY_LINEAR_BLOCK_COUNT
            ));
        }
        self.states.sort_by_key(|state| state.block_ordinal);
        let state_handles = self
            .states
            .iter()
            .map(|state| state.state_handle)
            .collect::<Vec<_>>();
        let stream_address = usize::try_from(self.stream.address())
            .map_err(|_| "q1_linear_state_set_stream_address_overflow".to_string())?;
        unsafe {
            complete_linear_attention_state_activation(
                stream_address,
                self.role_plan_fingerprint_sha256,
                &state_handles,
            )
        }?;
        self.finished = true;
        Ok(Q1LinearAttentionStateSet {
            stream: Arc::clone(&self.stream),
            role_plan_fingerprint_sha256: self.role_plan_fingerprint_sha256,
            states: std::mem::take(&mut self.states),
            destroyed: false,
        })
    }
}

impl Drop for Q1LinearAttentionStateSetBuilder {
    fn drop(&mut self) {
        if !self.finished {
            destroy_records(&mut self.states, self.role_plan_fingerprint_sha256);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Q1LinearMatrixStateRecord {
    lineage_ordinal: u32,
    state: Q1LinearStateRecord,
}

/// Activation-time builder for a bounded physical wave of independent
/// recurrent lineages. Model sources are identical across lineages; mutable
/// convolution tails and recurrent matrices remain lineage-local.
pub struct Q1LinearAttentionStateMatrixBuilder {
    stream: Arc<CudaSessionStream>,
    role_plan_fingerprint_sha256: [u8; 32],
    lineage_count: u32,
    zero_recurrent: Vec<f32>,
    states: Vec<Q1LinearMatrixStateRecord>,
    keys: BTreeSet<(u32, u32)>,
    finished: bool,
}

impl Q1LinearAttentionStateMatrixBuilder {
    pub fn new(
        stream: Arc<CudaSessionStream>,
        role_plan_fingerprint_sha256: [u8; 32],
        lineage_count: u32,
    ) -> Result<Self, String> {
        if stream.address() == 0 || role_plan_fingerprint_sha256 == [0; 32] {
            return Err("q1_linear_state_matrix_identity_missing".into());
        }
        if lineage_count == 0 {
            return Err("q1_linear_state_matrix_lineages_zero".into());
        }
        let capacity = usize::try_from(lineage_count)
            .ok()
            .and_then(|lineages| lineages.checked_mul(Q1_TOKEN_BODY_LINEAR_BLOCK_COUNT as usize))
            .ok_or_else(|| "q1_linear_state_matrix_capacity_overflow".to_string())?;
        Ok(Self {
            stream,
            role_plan_fingerprint_sha256,
            lineage_count,
            zero_recurrent: vec![0.0; Q1_LINEAR_RECURRENT_VALUES as usize],
            states: Vec::with_capacity(capacity),
            keys: BTreeSet::new(),
            finished: false,
        })
    }

    pub fn create_host_mlf_native(
        &mut self,
        lineage_ordinal: u32,
        block_ordinal: u32,
        sources: Q1LinearAttentionHostSources<'_>,
    ) -> Result<u64, String> {
        if lineage_ordinal >= self.lineage_count || block_ordinal >= 64 {
            return Err(format!(
                "q1_linear_state_matrix_key_out_of_range:l{lineage_ordinal}:b{block_ordinal}"
            ));
        }
        if !self.keys.insert((lineage_ordinal, block_ordinal)) {
            return Err(format!(
                "q1_linear_state_matrix_key_duplicate:l{lineage_ordinal}:b{block_ordinal}"
            ));
        }
        if let Err(error) = sources.validate(block_ordinal) {
            self.keys.remove(&(lineage_ordinal, block_ordinal));
            return Err(error);
        }
        let call = Q1LinearAttentionCreateCallV1 {
            abi_version: Q1_LINEAR_ATTENTION_COMPONENT_ABI_V1,
            struct_size: size_of::<Q1LinearAttentionCreateCallV1>() as u32,
            block_ordinal,
            direct_ssm_a: 0,
            fast_silu: 0,
            source_memory: Q1_LINEAR_ATTENTION_SOURCE_HOST_MLF_NATIVE,
            cache_rows: 0,
            conv_tail_host_address: 0,
            conv_tail_values: 0,
            recurrent_host_address: self.zero_recurrent.as_ptr() as usize as u64,
            recurrent_values: self.zero_recurrent.len() as u64,
            conv_host_address: sources.conv.as_ptr() as usize as u64,
            conv_values: sources.conv.len() as u64,
            ssm_a_host_address: sources.ssm_a.as_ptr() as usize as u64,
            ssm_a_values: sources.ssm_a.len() as u64,
            dt_bias_host_address: sources.dt_bias.as_ptr() as usize as u64,
            dt_bias_values: sources.dt_bias.len() as u64,
            linear_norm_host_address: sources.linear_norm.as_ptr() as usize as u64,
            linear_norm_values: sources.linear_norm.len() as u64,
            stream_address: self.stream.address(),
            role_plan_fingerprint_sha256: self.role_plan_fingerprint_sha256,
            reserved: [0; 8],
        };
        if !call.is_well_formed() {
            self.keys.remove(&(lineage_ordinal, block_ordinal));
            return Err(format!(
                "q1_linear_state_matrix_create_contract:l{lineage_ordinal}:b{block_ordinal}"
            ));
        }
        let receipt = match unsafe { create_linear_attention_state(&call) } {
            Ok(receipt) => receipt,
            Err(error) => {
                self.keys.remove(&(lineage_ordinal, block_ordinal));
                return Err(format!(
                    "q1_linear_state_matrix_create:l{lineage_ordinal}:b{block_ordinal}:{error}"
                ));
            }
        };
        self.states.push(Q1LinearMatrixStateRecord {
            lineage_ordinal,
            state: Q1LinearStateRecord {
                block_ordinal,
                state_handle: receipt.state_handle,
                state_bytes: receipt.state_bytes,
                create_elapsed_us: receipt.elapsed_us,
            },
        });
        Ok(receipt.state_handle)
    }

    pub fn finish(mut self) -> Result<Q1LinearAttentionStateMatrix, String> {
        let expected = usize::try_from(self.lineage_count)
            .ok()
            .and_then(|lineages| lineages.checked_mul(Q1_TOKEN_BODY_LINEAR_BLOCK_COUNT as usize))
            .ok_or_else(|| "q1_linear_state_matrix_expected_overflow".to_string())?;
        if self.states.len() != expected {
            return Err(format!(
                "q1_linear_state_matrix_incomplete:{}!={expected}",
                self.states.len()
            ));
        }
        for lineage in 0..self.lineage_count {
            let count = self
                .states
                .iter()
                .filter(|record| record.lineage_ordinal == lineage)
                .count();
            if count != Q1_TOKEN_BODY_LINEAR_BLOCK_COUNT as usize {
                return Err(format!(
                    "q1_linear_state_matrix_lineage_incomplete:l{lineage}:{count}!={}",
                    Q1_TOKEN_BODY_LINEAR_BLOCK_COUNT
                ));
            }
        }
        self.states
            .sort_by_key(|record| (record.lineage_ordinal, record.state.block_ordinal));
        let state_handles = self
            .states
            .iter()
            .map(|record| record.state.state_handle)
            .collect::<Vec<_>>();
        let stream_address = usize::try_from(self.stream.address())
            .map_err(|_| "q1_linear_state_matrix_stream_address_overflow".to_string())?;
        unsafe {
            complete_linear_attention_state_activation(
                stream_address,
                self.role_plan_fingerprint_sha256,
                &state_handles,
            )
        }?;
        self.finished = true;
        Ok(Q1LinearAttentionStateMatrix {
            stream: Arc::clone(&self.stream),
            role_plan_fingerprint_sha256: self.role_plan_fingerprint_sha256,
            lineage_count: self.lineage_count,
            states: std::mem::take(&mut self.states),
            destroyed: false,
        })
    }
}

impl Drop for Q1LinearAttentionStateMatrixBuilder {
    fn drop(&mut self) {
        if !self.finished {
            while let Some(record) = self.states.pop() {
                let call = destroy_call(record.state, self.role_plan_fingerprint_sha256);
                let _ = unsafe { destroy_linear_attention_state(&call) };
            }
        }
    }
}

pub struct Q1LinearAttentionStateMatrix {
    stream: Arc<CudaSessionStream>,
    role_plan_fingerprint_sha256: [u8; 32],
    lineage_count: u32,
    states: Vec<Q1LinearMatrixStateRecord>,
    destroyed: bool,
}

unsafe impl Send for Q1LinearAttentionStateMatrix {}

impl Q1LinearAttentionStateMatrix {
    pub fn device_state_view(
        &self,
        lineage_ordinal: u32,
        block_ordinal: u32,
    ) -> Result<Q1LinearAttentionDeviceStateView, String> {
        if lineage_ordinal >= self.lineage_count {
            return Err(format!(
                "q1_linear_state_matrix_lineage_out_of_range:{lineage_ordinal}>={}",
                self.lineage_count
            ));
        }
        let index = self
            .states
            .binary_search_by_key(&(lineage_ordinal, block_ordinal), |record| {
                (record.lineage_ordinal, record.state.block_ordinal)
            })
            .map_err(|_| {
                format!("q1_linear_state_matrix_missing:l{lineage_ordinal}:b{block_ordinal}")
            })?;
        let handle = self.states[index].state.state_handle;
        linear_attention_state_device_view(handle, block_ordinal, self.role_plan_fingerprint_sha256)
    }

    pub fn lineage_count(&self) -> u32 {
        self.lineage_count
    }

    pub fn total_state_bytes(&self) -> u64 {
        self.states.iter().fold(0u64, |total, record| {
            total.saturating_add(record.state.state_bytes)
        })
    }

    pub fn receipt(&self) -> Value {
        json!({
            "schema_version": "lokai.q1_linear_attention_state_matrix.v1",
            "owner": "lokai_backend_cuda::q1_linear_state_set",
            "lineage_count": self.lineage_count,
            "states_per_lineage": Q1_TOKEN_BODY_LINEAR_BLOCK_COUNT,
            "state_count": self.states.len(),
            "state_bytes": self.total_state_bytes(),
            "create_elapsed_us": self.states.iter().fold(0u64, |total, record| total.saturating_add(record.state.create_elapsed_us)),
            "shared_zero_recurrent_values": Q1_LINEAR_RECURRENT_VALUES,
            "stream_owned": Arc::strong_count(&self.stream) > 0,
            "activation_completion_owned": true,
            "process_local_addresses_serialized": false,
            "destroyed": self.destroyed,
        })
    }

    pub fn destroy_all(&mut self) -> Result<(), String> {
        if self.destroyed {
            return Ok(());
        }
        self.stream.synchronize("q1_linear_state_matrix_destroy")?;
        let mut failure = None;
        while let Some(record) = self.states.pop() {
            let call = destroy_call(record.state, self.role_plan_fingerprint_sha256);
            if let Err(error) = unsafe { destroy_linear_attention_state(&call) } {
                failure.get_or_insert_with(|| {
                    format!(
                        "q1_linear_state_matrix_destroy:l{}:b{}:{error}",
                        record.lineage_ordinal, record.state.block_ordinal
                    )
                });
            }
        }
        self.destroyed = failure.is_none();
        match failure {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }
}

impl Drop for Q1LinearAttentionStateMatrix {
    fn drop(&mut self) {
        let _ = self.destroy_all();
    }
}

pub struct Q1LinearAttentionStateSet {
    stream: Arc<CudaSessionStream>,
    role_plan_fingerprint_sha256: [u8; 32],
    states: Vec<Q1LinearStateRecord>,
    destroyed: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Q1LinearCheckpointLayout {
    block_ordinal: u32,
    state_handle: u64,
    conv_tail_offset: usize,
    recurrent_offset: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Q1LinearAttentionCheckpointReceipt {
    pub operation: &'static str,
    pub cache_rows: u64,
    pub state_count: u64,
    pub copied_bytes: u64,
    pub copy_count: u64,
    pub elapsed_us: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Q1LinearAttentionPrefixForkReceipt {
    pub cache_rows: u64,
    pub state_count: u64,
    pub copied_bytes: u64,
    pub copy_count: u64,
    pub elapsed_us: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Q1LinearAttentionPrefixCheckpointReceipt {
    pub operation: &'static str,
    pub cache_rows: u64,
    pub state_count: u64,
    pub copied_bytes: u64,
    pub copy_count: u64,
    pub elapsed_us: u64,
}

/// Device-only reusable snapshot of one lineage's mutable linear-attention
/// prefix. Static model tensors are not duplicated.
pub struct Q1LinearAttentionPrefixCheckpoint {
    arena: DeviceAllocation,
    layouts: Vec<Q1LinearCheckpointLayout>,
    role_plan_fingerprint_sha256: [u8; 32],
    cache_rows: u64,
}

/// Host-owned, address-free recurrent state for one exact lineage.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Q1LinearAttentionPortableCheckpoint {
    block_ordinals: Vec<u32>,
    role_plan_fingerprint_sha256: [u8; 32],
    cache_rows: u64,
    conv_tail_bytes_per_block: u64,
    recurrent_bytes_per_block: u64,
    payload: Vec<u8>,
    payload_sha256: [u8; 32],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Q1LinearAttentionPortableCheckpointReceipt {
    pub operation: &'static str,
    pub cache_rows: u64,
    pub state_count: u64,
    pub copied_bytes: u64,
    pub copy_count: u64,
    pub payload_sha256: String,
    pub elapsed_us: u64,
}

unsafe impl Send for Q1LinearAttentionPrefixCheckpoint {}

impl Q1LinearAttentionPrefixCheckpoint {
    pub fn resident_bytes(&self) -> u64 {
        self.arena.bytes as u64
    }

    pub fn cache_rows(&self) -> u64 {
        self.cache_rows
    }
}

impl Q1LinearAttentionPortableCheckpoint {
    pub fn cache_rows(&self) -> u64 {
        self.cache_rows
    }

    pub fn payload_bytes(&self) -> u64 {
        self.payload.len() as u64
    }

    pub fn payload_sha256_hex(&self) -> String {
        hex_digest(&self.payload_sha256)
    }

    pub fn payload_sha256(&self) -> [u8; 32] {
        self.payload_sha256
    }

    pub fn role_plan_fingerprint_sha256(&self) -> [u8; 32] {
        self.role_plan_fingerprint_sha256
    }

    pub fn write_file(&self, path: &Path) -> Result<(), String> {
        self.validate()?;
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .map_err(|error| format!("q1_linear_portable_create:{}:{error}", path.display()))?;
        file.write_all(&PORTABLE_LINEAR_MAGIC)
            .and_then(|_| file.write_all(&PORTABLE_LINEAR_VERSION.to_le_bytes()))
            .and_then(|_| file.write_all(&(self.block_ordinals.len() as u32).to_le_bytes()))
            .and_then(|_| file.write_all(&self.cache_rows.to_le_bytes()))
            .and_then(|_| file.write_all(&self.conv_tail_bytes_per_block.to_le_bytes()))
            .and_then(|_| file.write_all(&self.recurrent_bytes_per_block.to_le_bytes()))
            .and_then(|_| file.write_all(&(self.payload.len() as u64).to_le_bytes()))
            .and_then(|_| file.write_all(&self.role_plan_fingerprint_sha256))
            .and_then(|_| file.write_all(&self.payload_sha256))
            .map_err(|error| format!("q1_linear_portable_header_write:{error}"))?;
        for block in &self.block_ordinals {
            file.write_all(&block.to_le_bytes())
                .map_err(|error| format!("q1_linear_portable_block_write:{error}"))?;
        }
        file.write_all(&self.payload)
            .and_then(|_| file.sync_all())
            .map_err(|error| format!("q1_linear_portable_payload_write:{error}"))
    }

    pub fn read_file(path: &Path) -> Result<Self, String> {
        let mut file = File::open(path)
            .map_err(|error| format!("q1_linear_portable_open:{}:{error}", path.display()))?;
        let magic = read_array::<8>(&mut file, "linear_magic")?;
        let version = u32::from_le_bytes(read_array::<4>(&mut file, "linear_version")?);
        let state_count = u32::from_le_bytes(read_array::<4>(&mut file, "linear_states")?);
        let cache_rows = u64::from_le_bytes(read_array::<8>(&mut file, "linear_rows")?);
        let conv_tail_bytes_per_block =
            u64::from_le_bytes(read_array::<8>(&mut file, "linear_conv_bytes")?);
        let recurrent_bytes_per_block =
            u64::from_le_bytes(read_array::<8>(&mut file, "linear_recurrent_bytes")?);
        let payload_bytes = u64::from_le_bytes(read_array::<8>(&mut file, "linear_payload_bytes")?);
        let role_plan_fingerprint_sha256 = read_array::<32>(&mut file, "linear_role_sha256")?;
        let payload_sha256 = read_array::<32>(&mut file, "linear_payload_sha256")?;
        let expected_conv =
            (Q1_LINEAR_CONV_KERNEL - 1) * Q1_LINEAR_QKV_DIM * size_of::<f32>() as u64;
        let expected_recurrent = Q1_LINEAR_RECURRENT_VALUES * size_of::<f32>() as u64;
        let expected_payload = u64::from(state_count)
            .checked_mul(expected_conv.saturating_add(expected_recurrent))
            .ok_or_else(|| "q1_linear_portable_payload_size_overflow".to_string())?;
        if magic != PORTABLE_LINEAR_MAGIC
            || version != PORTABLE_LINEAR_VERSION
            || state_count != Q1_TOKEN_BODY_LINEAR_BLOCK_COUNT as u32
            || cache_rows == 0
            || cache_rows > PORTABLE_LINEAR_MAX_CACHE_ROWS
            || conv_tail_bytes_per_block != expected_conv
            || recurrent_bytes_per_block != expected_recurrent
            || payload_bytes != expected_payload
        {
            return Err("q1_linear_portable_header_invalid".into());
        }
        let expected_file_bytes = PORTABLE_LINEAR_HEADER_BYTES
            .checked_add(u64::from(state_count) * size_of::<u32>() as u64)
            .and_then(|bytes| bytes.checked_add(payload_bytes))
            .ok_or_else(|| "q1_linear_portable_file_size_overflow".to_string())?;
        let actual_file_bytes = file
            .metadata()
            .map_err(|error| format!("q1_linear_portable_metadata:{error}"))?
            .len();
        if actual_file_bytes != expected_file_bytes {
            return Err(format!(
                "q1_linear_portable_file_size:{actual_file_bytes}!={expected_file_bytes}"
            ));
        }
        let mut block_ordinals = Vec::with_capacity(state_count as usize);
        for _ in 0..state_count {
            block_ordinals.push(u32::from_le_bytes(read_array::<4>(
                &mut file,
                "linear_block",
            )?));
        }
        let payload_len = usize::try_from(payload_bytes)
            .map_err(|_| "q1_linear_portable_payload_usize_overflow".to_string())?;
        let mut payload = vec![0u8; payload_len];
        file.read_exact(&mut payload)
            .map_err(|error| format!("q1_linear_portable_payload_read:{error}"))?;
        let mut trailing = [0u8; 1];
        if file
            .read(&mut trailing)
            .map_err(|error| format!("q1_linear_portable_trailing_read:{error}"))?
            != 0
        {
            return Err("q1_linear_portable_trailing_bytes".into());
        }
        let checkpoint = Self {
            block_ordinals,
            role_plan_fingerprint_sha256,
            cache_rows,
            conv_tail_bytes_per_block,
            recurrent_bytes_per_block,
            payload,
            payload_sha256,
        };
        checkpoint.validate()?;
        Ok(checkpoint)
    }

    fn validate(&self) -> Result<(), String> {
        let expected_conv =
            (Q1_LINEAR_CONV_KERNEL - 1) * Q1_LINEAR_QKV_DIM * size_of::<f32>() as u64;
        let expected_recurrent = Q1_LINEAR_RECURRENT_VALUES * size_of::<f32>() as u64;
        let expected_payload = self
            .block_ordinals
            .len()
            .checked_mul((expected_conv + expected_recurrent) as usize)
            .ok_or_else(|| "q1_linear_portable_size_overflow".to_string())?;
        if self.cache_rows == 0
            || self.cache_rows > PORTABLE_LINEAR_MAX_CACHE_ROWS
            || self.block_ordinals.len() != Q1_TOKEN_BODY_LINEAR_BLOCK_COUNT as usize
            || self
                .block_ordinals
                .windows(2)
                .any(|pair| pair[0] >= pair[1])
            || self.conv_tail_bytes_per_block != expected_conv
            || self.recurrent_bytes_per_block != expected_recurrent
            || self.payload.len() != expected_payload
            || Sha256::digest(&self.payload).as_slice() != self.payload_sha256
        {
            return Err("q1_linear_portable_payload_identity".into());
        }
        Ok(())
    }
}

/// Reusable device-local checkpoint for mutable recurrent state plus one
/// caller-owned committed row. Static model tensors are intentionally absent.
pub struct Q1LinearAttentionStateCheckpoint {
    arena: DeviceAllocation,
    layouts: Vec<Q1LinearCheckpointLayout>,
    extra_offset: usize,
    extra_bytes: usize,
    captured_cache_rows: Option<u64>,
    captured_extra_device_address: u64,
}

unsafe impl Send for Q1LinearAttentionStateCheckpoint {}

unsafe impl Send for Q1LinearAttentionStateSet {}

impl Q1LinearAttentionStateSet {
    pub fn state_handle(&self, block_ordinal: u32) -> Result<u64, String> {
        self.states
            .binary_search_by_key(&block_ordinal, |state| state.block_ordinal)
            .map(|index| self.states[index].state_handle)
            .map_err(|_| format!("q1_linear_state_handle_missing:b{block_ordinal}"))
    }

    pub fn state_count(&self) -> usize {
        self.states.len()
    }

    pub fn reset_to_zero(&self) -> Result<Q1LinearAttentionResetReceipt, String> {
        if self.destroyed || self.states.is_empty() {
            return Err("q1_linear_state_reset_contract".into());
        }
        let stream_address = usize::try_from(self.stream.address())
            .map_err(|_| "q1_linear_state_reset_stream_overflow".to_string())?;
        let state_handles = self
            .states
            .iter()
            .map(|state| state.state_handle)
            .collect::<Vec<_>>();
        unsafe {
            reset_linear_attention_states(
                stream_address,
                self.role_plan_fingerprint_sha256,
                &state_handles,
            )
        }
    }

    /// Seal cache-row authority after a qualified external component has
    /// advanced every bound linear-attention state on this set's CUDA stream.
    pub fn seal_external_row_advance(
        &self,
        expected_rows_before: u64,
        cache_rows_after: u64,
    ) -> Result<(), String> {
        if self.destroyed || self.states.is_empty() || cache_rows_after <= expected_rows_before {
            return Err("q1_linear_external_row_advance_contract".into());
        }
        let state_handles = self
            .states
            .iter()
            .map(|state| state.state_handle)
            .collect::<Vec<_>>();
        unsafe {
            adopt_linear_attention_state_rows(
                usize::try_from(self.stream.address())
                    .map_err(|_| "q1_linear_external_row_advance_stream_overflow".to_string())?,
                self.role_plan_fingerprint_sha256,
                &state_handles,
                expected_rows_before,
                cache_rows_after,
            )
        }
    }

    /// Copy only mutable recurrent state from a sibling lineage. Static
    /// convolution/normalization tensors remain independently owned and are
    /// not recopied.
    pub fn fork_prefix_from(
        &self,
        source: &Q1LinearAttentionStateSet,
        cache_rows: u64,
    ) -> Result<Q1LinearAttentionPrefixForkReceipt, String> {
        if self.destroyed
            || source.destroyed
            || cache_rows == 0
            || self.states.len() != source.states.len()
            || self.role_plan_fingerprint_sha256 != source.role_plan_fingerprint_sha256
            || self.stream.address() != source.stream.address()
        {
            return Err("q1_linear_prefix_fork_contract".into());
        }
        let started = Instant::now();
        let conv_tail_bytes =
            (Q1_LINEAR_CONV_KERNEL as usize - 1) * Q1_LINEAR_QKV_DIM as usize * size_of::<f32>();
        let recurrent_bytes = Q1_LINEAR_RECURRENT_VALUES as usize * size_of::<f32>();
        let mut copied_bytes = 0u64;
        let mut copy_count = 0u64;
        for (target_record, source_record) in self.states.iter().zip(&source.states) {
            if target_record.block_ordinal != source_record.block_ordinal {
                return Err(format!(
                    "q1_linear_prefix_fork_block_mismatch:{}!={}",
                    target_record.block_ordinal, source_record.block_ordinal
                ));
            }
            let target = self.device_state_view(target_record.block_ordinal)?;
            let source_view = source.device_state_view(source_record.block_ordinal)?;
            if target.cache_rows != 0 || source_view.cache_rows != cache_rows {
                return Err(format!(
                    "q1_linear_prefix_fork_rows:b{}:target={}:source={}!=expected={cache_rows}",
                    target_record.block_ordinal, target.cache_rows, source_view.cache_rows
                ));
            }
            for (target_address, source_address, bytes, role) in [
                (
                    target.conv_tail_device_address,
                    source_view.conv_tail_device_address,
                    conv_tail_bytes,
                    "conv_tail",
                ),
                (
                    target.recurrent_state_device_address,
                    source_view.recurrent_state_device_address,
                    recurrent_bytes,
                    "recurrent",
                ),
            ] {
                copy_device_to_device(
                    target_address as usize as *mut libc::c_void,
                    source_address as usize as *const libc::c_void,
                    bytes,
                    &format!(
                        "q1_linear_prefix_fork.b{}.{}",
                        target_record.block_ordinal, role
                    ),
                )?;
                copied_bytes = copied_bytes.saturating_add(bytes as u64);
                copy_count = copy_count.saturating_add(1);
            }
        }
        let target_handles = self
            .states
            .iter()
            .map(|state| state.state_handle)
            .collect::<Vec<_>>();
        unsafe {
            adopt_linear_attention_state_rows(
                usize::try_from(self.stream.address())
                    .map_err(|_| "q1_linear_prefix_fork_stream_overflow".to_string())?,
                self.role_plan_fingerprint_sha256,
                &target_handles,
                0,
                cache_rows,
            )
        }?;
        Ok(Q1LinearAttentionPrefixForkReceipt {
            cache_rows,
            state_count: self.states.len() as u64,
            copied_bytes,
            copy_count,
            elapsed_us: started.elapsed().as_micros().min(u64::MAX as u128) as u64,
        })
    }

    pub fn capture_prefix_checkpoint(
        &self,
        cache_rows: u64,
        label: &str,
    ) -> Result<
        (
            Q1LinearAttentionPrefixCheckpoint,
            Q1LinearAttentionPrefixCheckpointReceipt,
        ),
        String,
    > {
        if self.destroyed || self.states.is_empty() || cache_rows == 0 || label.is_empty() {
            return Err("q1_linear_prefix_checkpoint_capture_contract".into());
        }
        self.stream
            .synchronize("q1_linear_prefix_checkpoint.capture_ready")?;
        let started = Instant::now();
        let conv_tail_bytes = (Q1_LINEAR_CONV_KERNEL as usize - 1)
            .checked_mul(Q1_LINEAR_QKV_DIM as usize)
            .and_then(|values| values.checked_mul(size_of::<f32>()))
            .ok_or_else(|| "q1_linear_prefix_checkpoint_conv_bytes_overflow".to_string())?;
        let recurrent_bytes = (Q1_LINEAR_RECURRENT_VALUES as usize)
            .checked_mul(size_of::<f32>())
            .ok_or_else(|| "q1_linear_prefix_checkpoint_recurrent_bytes_overflow".to_string())?;
        let mut cursor = 0usize;
        let mut layouts = Vec::with_capacity(self.states.len());
        for state in &self.states {
            let view = self.device_state_view(state.block_ordinal)?;
            if view.cache_rows != cache_rows {
                return Err(format!(
                    "q1_linear_prefix_checkpoint_rows:b{}:{}!={cache_rows}",
                    state.block_ordinal, view.cache_rows
                ));
            }
            layouts.push(Q1LinearCheckpointLayout {
                block_ordinal: state.block_ordinal,
                state_handle: state.state_handle,
                conv_tail_offset: take_region(&mut cursor, conv_tail_bytes)?,
                recurrent_offset: take_region(&mut cursor, recurrent_bytes)?,
            });
        }
        let arena = allocate(cursor, &format!("{label}.linear_prefix_checkpoint"))?;
        let mut copied_bytes = 0u64;
        let mut copy_count = 0u64;
        for layout in &layouts {
            let view = self.device_state_view(layout.block_ordinal)?;
            for (offset, address, bytes, role) in [
                (
                    layout.conv_tail_offset,
                    view.conv_tail_device_address,
                    conv_tail_bytes,
                    "conv_tail",
                ),
                (
                    layout.recurrent_offset,
                    view.recurrent_state_device_address,
                    recurrent_bytes,
                    "recurrent",
                ),
            ] {
                copy_device_to_device(
                    pointer_at(&arena, offset)?,
                    address as usize as *const libc::c_void,
                    bytes,
                    &format!(
                        "q1_linear_prefix_checkpoint.capture.b{}.{}",
                        layout.block_ordinal, role
                    ),
                )?;
                copied_bytes = copied_bytes.saturating_add(bytes as u64);
                copy_count = copy_count.saturating_add(1);
            }
        }
        let checkpoint = Q1LinearAttentionPrefixCheckpoint {
            arena,
            layouts,
            role_plan_fingerprint_sha256: self.role_plan_fingerprint_sha256,
            cache_rows,
        };
        let receipt = Q1LinearAttentionPrefixCheckpointReceipt {
            operation: "capture",
            cache_rows,
            state_count: self.states.len() as u64,
            copied_bytes,
            copy_count,
            elapsed_us: started.elapsed().as_micros().min(u64::MAX as u128) as u64,
        };
        Ok((checkpoint, receipt))
    }

    pub fn restore_prefix_checkpoint(
        &self,
        checkpoint: &Q1LinearAttentionPrefixCheckpoint,
    ) -> Result<Q1LinearAttentionPrefixCheckpointReceipt, String> {
        if self.destroyed
            || checkpoint.cache_rows == 0
            || checkpoint.layouts.len() != self.states.len()
            || checkpoint.role_plan_fingerprint_sha256 != self.role_plan_fingerprint_sha256
            || checkpoint.arena.bytes == 0
        {
            return Err("q1_linear_prefix_checkpoint_restore_contract".into());
        }
        self.stream
            .synchronize("q1_linear_prefix_checkpoint.restore_ready")?;
        let started = Instant::now();
        let conv_tail_bytes =
            (Q1_LINEAR_CONV_KERNEL as usize - 1) * Q1_LINEAR_QKV_DIM as usize * size_of::<f32>();
        let recurrent_bytes = Q1_LINEAR_RECURRENT_VALUES as usize * size_of::<f32>();
        let mut copied_bytes = 0u64;
        let mut copy_count = 0u64;
        for (state, layout) in self.states.iter().zip(&checkpoint.layouts) {
            if state.block_ordinal != layout.block_ordinal
                || state.state_handle != layout.state_handle
            {
                return Err(format!(
                    "q1_linear_prefix_checkpoint_identity:b{}",
                    state.block_ordinal
                ));
            }
            let view = self.device_state_view(layout.block_ordinal)?;
            if view.cache_rows != 0 {
                return Err(format!(
                    "q1_linear_prefix_checkpoint_target_rows:b{}:{}",
                    layout.block_ordinal, view.cache_rows
                ));
            }
            for (address, offset, bytes, role) in [
                (
                    view.conv_tail_device_address,
                    layout.conv_tail_offset,
                    conv_tail_bytes,
                    "conv_tail",
                ),
                (
                    view.recurrent_state_device_address,
                    layout.recurrent_offset,
                    recurrent_bytes,
                    "recurrent",
                ),
            ] {
                copy_device_to_device(
                    address as usize as *mut libc::c_void,
                    pointer_at(&checkpoint.arena, offset)? as *const libc::c_void,
                    bytes,
                    &format!(
                        "q1_linear_prefix_checkpoint.restore.b{}.{}",
                        layout.block_ordinal, role
                    ),
                )?;
                copied_bytes = copied_bytes.saturating_add(bytes as u64);
                copy_count = copy_count.saturating_add(1);
            }
        }
        let state_handles = self
            .states
            .iter()
            .map(|state| state.state_handle)
            .collect::<Vec<_>>();
        unsafe {
            adopt_linear_attention_state_rows(
                usize::try_from(self.stream.address())
                    .map_err(|_| "q1_linear_prefix_checkpoint_stream_overflow".to_string())?,
                self.role_plan_fingerprint_sha256,
                &state_handles,
                0,
                checkpoint.cache_rows,
            )
        }?;
        Ok(Q1LinearAttentionPrefixCheckpointReceipt {
            operation: "restore",
            cache_rows: checkpoint.cache_rows,
            state_count: self.states.len() as u64,
            copied_bytes,
            copy_count,
            elapsed_us: started.elapsed().as_micros().min(u64::MAX as u128) as u64,
        })
    }

    pub fn capture_portable_prefix(
        &self,
        cache_rows: u64,
    ) -> Result<
        (
            Q1LinearAttentionPortableCheckpoint,
            Q1LinearAttentionPortableCheckpointReceipt,
        ),
        String,
    > {
        if self.destroyed || self.states.is_empty() || cache_rows == 0 {
            return Err("q1_linear_portable_capture_contract".into());
        }
        self.stream
            .synchronize("q1_linear_portable.capture_ready")?;
        let started = Instant::now();
        let conv_tail_bytes =
            (Q1_LINEAR_CONV_KERNEL as usize - 1) * Q1_LINEAR_QKV_DIM as usize * size_of::<f32>();
        let recurrent_bytes = Q1_LINEAR_RECURRENT_VALUES as usize * size_of::<f32>();
        let bytes_per_state = conv_tail_bytes
            .checked_add(recurrent_bytes)
            .ok_or_else(|| "q1_linear_portable_state_bytes_overflow".to_string())?;
        let mut payload = vec![0u8; bytes_per_state * self.states.len()];
        let mut cursor = 0usize;
        for state in &self.states {
            let view = self.device_state_view(state.block_ordinal)?;
            if view.cache_rows != cache_rows {
                return Err(format!(
                    "q1_linear_portable_capture_rows:b{}:{}!={cache_rows}",
                    state.block_ordinal, view.cache_rows
                ));
            }
            for (address, bytes, role) in [
                (view.conv_tail_device_address, conv_tail_bytes, "conv_tail"),
                (
                    view.recurrent_state_device_address,
                    recurrent_bytes,
                    "recurrent",
                ),
            ] {
                copy_device_to_host(
                    payload[cursor..cursor + bytes].as_mut_ptr().cast(),
                    address as usize as *const libc::c_void,
                    bytes,
                    &format!(
                        "q1_linear_portable.capture.b{}.{}",
                        state.block_ordinal, role
                    ),
                )?;
                cursor += bytes;
            }
        }
        let payload_sha256: [u8; 32] = Sha256::digest(&payload).into();
        let checkpoint = Q1LinearAttentionPortableCheckpoint {
            block_ordinals: self
                .states
                .iter()
                .map(|state| state.block_ordinal)
                .collect(),
            role_plan_fingerprint_sha256: self.role_plan_fingerprint_sha256,
            cache_rows,
            conv_tail_bytes_per_block: conv_tail_bytes as u64,
            recurrent_bytes_per_block: recurrent_bytes as u64,
            payload,
            payload_sha256,
        };
        checkpoint.validate()?;
        let receipt = Q1LinearAttentionPortableCheckpointReceipt {
            operation: "capture_host",
            cache_rows,
            state_count: self.states.len() as u64,
            copied_bytes: checkpoint.payload_bytes(),
            copy_count: (self.states.len() * 2) as u64,
            payload_sha256: checkpoint.payload_sha256_hex(),
            elapsed_us: started.elapsed().as_micros().min(u64::MAX as u128) as u64,
        };
        Ok((checkpoint, receipt))
    }

    pub fn restore_portable_prefix(
        &self,
        checkpoint: &Q1LinearAttentionPortableCheckpoint,
    ) -> Result<Q1LinearAttentionPortableCheckpointReceipt, String> {
        checkpoint.validate()?;
        if self.destroyed
            || checkpoint.role_plan_fingerprint_sha256 != self.role_plan_fingerprint_sha256
            || checkpoint.block_ordinals.len() != self.states.len()
        {
            return Err("q1_linear_portable_restore_contract".into());
        }
        self.stream
            .synchronize("q1_linear_portable.restore_ready")?;
        let started = Instant::now();
        let conv_tail_bytes = checkpoint.conv_tail_bytes_per_block as usize;
        let recurrent_bytes = checkpoint.recurrent_bytes_per_block as usize;
        let mut cursor = 0usize;
        for (state, block_ordinal) in self.states.iter().zip(&checkpoint.block_ordinals) {
            if state.block_ordinal != *block_ordinal {
                return Err("q1_linear_portable_block_identity".into());
            }
            let view = self.device_state_view(state.block_ordinal)?;
            if view.cache_rows != 0 {
                return Err(format!(
                    "q1_linear_portable_target_rows:b{}:{}",
                    state.block_ordinal, view.cache_rows
                ));
            }
            for (address, bytes, role) in [
                (view.conv_tail_device_address, conv_tail_bytes, "conv_tail"),
                (
                    view.recurrent_state_device_address,
                    recurrent_bytes,
                    "recurrent",
                ),
            ] {
                copy_host_to_device(
                    address as usize as *mut libc::c_void,
                    checkpoint.payload[cursor..cursor + bytes].as_ptr().cast(),
                    bytes,
                    &format!(
                        "q1_linear_portable.restore.b{}.{}",
                        state.block_ordinal, role
                    ),
                )?;
                cursor += bytes;
            }
        }
        let state_handles = self
            .states
            .iter()
            .map(|state| state.state_handle)
            .collect::<Vec<_>>();
        unsafe {
            adopt_linear_attention_state_rows(
                usize::try_from(self.stream.address())
                    .map_err(|_| "q1_linear_portable_stream_overflow".to_string())?,
                self.role_plan_fingerprint_sha256,
                &state_handles,
                0,
                checkpoint.cache_rows,
            )
        }?;
        Ok(Q1LinearAttentionPortableCheckpointReceipt {
            operation: "restore_host",
            cache_rows: checkpoint.cache_rows,
            state_count: self.states.len() as u64,
            copied_bytes: checkpoint.payload_bytes(),
            copy_count: (self.states.len() * 2) as u64,
            payload_sha256: checkpoint.payload_sha256_hex(),
            elapsed_us: started.elapsed().as_micros().min(u64::MAX as u128) as u64,
        })
    }

    pub fn allocate_checkpoint(
        &self,
        extra_bytes: usize,
        label: &str,
    ) -> Result<Q1LinearAttentionStateCheckpoint, String> {
        if self.destroyed || self.states.is_empty() || extra_bytes == 0 || label.is_empty() {
            return Err("q1_linear_checkpoint_allocation_contract".into());
        }
        let conv_tail_bytes = (Q1_LINEAR_CONV_KERNEL as usize - 1)
            .checked_mul(Q1_LINEAR_QKV_DIM as usize)
            .and_then(|values| values.checked_mul(size_of::<f32>()))
            .ok_or_else(|| "q1_linear_checkpoint_conv_tail_bytes_overflow".to_string())?;
        let recurrent_bytes = (Q1_LINEAR_RECURRENT_VALUES as usize)
            .checked_mul(size_of::<f32>())
            .ok_or_else(|| "q1_linear_checkpoint_recurrent_bytes_overflow".to_string())?;
        let mut cursor = 0usize;
        let mut layouts = Vec::with_capacity(self.states.len());
        for state in &self.states {
            let conv_tail_offset = take_region(&mut cursor, conv_tail_bytes)?;
            let recurrent_offset = take_region(&mut cursor, recurrent_bytes)?;
            layouts.push(Q1LinearCheckpointLayout {
                block_ordinal: state.block_ordinal,
                state_handle: state.state_handle,
                conv_tail_offset,
                recurrent_offset,
            });
        }
        let extra_offset = take_region(&mut cursor, extra_bytes)?;
        let arena = allocate(cursor, &format!("{label}.linear_transaction"))?;
        Ok(Q1LinearAttentionStateCheckpoint {
            arena,
            layouts,
            extra_offset,
            extra_bytes,
            captured_cache_rows: None,
            captured_extra_device_address: 0,
        })
    }

    pub fn capture_checkpoint(
        &self,
        checkpoint: &mut Q1LinearAttentionStateCheckpoint,
        cache_rows: u64,
        extra_device_address: u64,
    ) -> Result<Q1LinearAttentionCheckpointReceipt, String> {
        self.validate_checkpoint(checkpoint, extra_device_address)?;
        if checkpoint.captured_cache_rows.is_some() {
            return Err("q1_linear_checkpoint_already_active".into());
        }
        self.stream.synchronize("q1_linear_checkpoint_capture")?;
        let started = Instant::now();
        let (copied_bytes, copy_count) = self.copy_checkpoint_regions(checkpoint, true)?;
        copy_device_to_device(
            pointer_at(&checkpoint.arena, checkpoint.extra_offset)?,
            extra_device_address as usize as *const libc::c_void,
            checkpoint.extra_bytes,
            "q1_linear_checkpoint.capture_extra",
        )?;
        checkpoint.captured_cache_rows = Some(cache_rows);
        checkpoint.captured_extra_device_address = extra_device_address;
        Ok(Q1LinearAttentionCheckpointReceipt {
            operation: "capture",
            cache_rows,
            state_count: self.states.len() as u64,
            copied_bytes: copied_bytes.saturating_add(checkpoint.extra_bytes as u64),
            copy_count: copy_count.saturating_add(1),
            elapsed_us: started.elapsed().as_micros().min(u64::MAX as u128) as u64,
        })
    }

    pub fn restore_checkpoint(
        &self,
        checkpoint: &mut Q1LinearAttentionStateCheckpoint,
        expected_rows_before: u64,
    ) -> Result<(Q1LinearAttentionCheckpointReceipt, u64), String> {
        let cache_rows = checkpoint
            .captured_cache_rows
            .ok_or_else(|| "q1_linear_checkpoint_not_active".to_string())?;
        let extra_device_address = checkpoint.captured_extra_device_address;
        self.validate_checkpoint(checkpoint, extra_device_address)?;
        for layout in &checkpoint.layouts {
            let view = self.device_state_view(layout.block_ordinal)?;
            if view.cache_rows != expected_rows_before {
                return Err(format!(
                    "q1_linear_checkpoint_restore_live_rows:b{}:{}!={expected_rows_before}",
                    layout.block_ordinal, view.cache_rows
                ));
            }
        }
        self.stream.synchronize("q1_linear_checkpoint_restore")?;
        let started = Instant::now();
        let (copied_bytes, copy_count) = self.copy_checkpoint_regions(checkpoint, false)?;
        copy_device_to_device(
            extra_device_address as usize as *mut libc::c_void,
            pointer_at(&checkpoint.arena, checkpoint.extra_offset)? as *const libc::c_void,
            checkpoint.extra_bytes,
            "q1_linear_checkpoint.restore_extra",
        )?;
        let state_handles = self
            .states
            .iter()
            .map(|state| state.state_handle)
            .collect::<Vec<_>>();
        unsafe {
            restore_linear_attention_state_rows(
                usize::try_from(self.stream.address())
                    .map_err(|_| "q1_linear_checkpoint_restore_stream_overflow".to_string())?,
                self.role_plan_fingerprint_sha256,
                &state_handles,
                expected_rows_before,
                cache_rows,
            )
        }?;
        checkpoint.captured_cache_rows = None;
        checkpoint.captured_extra_device_address = 0;
        Ok((
            Q1LinearAttentionCheckpointReceipt {
                operation: "restore",
                cache_rows,
                state_count: self.states.len() as u64,
                copied_bytes: copied_bytes.saturating_add(checkpoint.extra_bytes as u64),
                copy_count: copy_count.saturating_add(1),
                elapsed_us: started.elapsed().as_micros().min(u64::MAX as u128) as u64,
            },
            extra_device_address,
        ))
    }

    pub fn commit_checkpoint(
        &self,
        checkpoint: &mut Q1LinearAttentionStateCheckpoint,
        expected_cache_rows: u64,
    ) -> Result<Q1LinearAttentionCheckpointReceipt, String> {
        let cache_rows = checkpoint
            .captured_cache_rows
            .ok_or_else(|| "q1_linear_checkpoint_not_active".to_string())?;
        if cache_rows != expected_cache_rows {
            return Err(format!(
                "q1_linear_checkpoint_commit_rows:{cache_rows}!={expected_cache_rows}"
            ));
        }
        checkpoint.captured_cache_rows = None;
        checkpoint.captured_extra_device_address = 0;
        Ok(Q1LinearAttentionCheckpointReceipt {
            operation: "commit",
            cache_rows,
            state_count: self.states.len() as u64,
            copied_bytes: 0,
            copy_count: 0,
            elapsed_us: 0,
        })
    }

    fn validate_checkpoint(
        &self,
        checkpoint: &Q1LinearAttentionStateCheckpoint,
        extra_device_address: u64,
    ) -> Result<(), String> {
        if self.destroyed
            || extra_device_address == 0
            || checkpoint.layouts.len() != self.states.len()
            || checkpoint.extra_bytes == 0
            || checkpoint.arena.bytes == 0
        {
            return Err("q1_linear_checkpoint_identity_contract".into());
        }
        for (state, layout) in self.states.iter().zip(&checkpoint.layouts) {
            if state.block_ordinal != layout.block_ordinal
                || state.state_handle != layout.state_handle
            {
                return Err(format!(
                    "q1_linear_checkpoint_identity_mismatch:b{}",
                    state.block_ordinal
                ));
            }
        }
        Ok(())
    }

    fn copy_checkpoint_regions(
        &self,
        checkpoint: &Q1LinearAttentionStateCheckpoint,
        capture: bool,
    ) -> Result<(u64, u64), String> {
        let conv_tail_bytes =
            (Q1_LINEAR_CONV_KERNEL as usize - 1) * Q1_LINEAR_QKV_DIM as usize * size_of::<f32>();
        let recurrent_bytes = Q1_LINEAR_RECURRENT_VALUES as usize * size_of::<f32>();
        let mut copied_bytes = 0u64;
        let mut copy_count = 0u64;
        for layout in &checkpoint.layouts {
            let state = self.device_state_view(layout.block_ordinal)?;
            for (offset, address, bytes, role) in [
                (
                    layout.conv_tail_offset,
                    state.conv_tail_device_address,
                    conv_tail_bytes,
                    "conv_tail",
                ),
                (
                    layout.recurrent_offset,
                    state.recurrent_state_device_address,
                    recurrent_bytes,
                    "recurrent",
                ),
            ] {
                let checkpoint_pointer = pointer_at(&checkpoint.arena, offset)?;
                let (destination, source) = if capture {
                    (checkpoint_pointer, address as usize as *const libc::c_void)
                } else {
                    (
                        address as usize as *mut libc::c_void,
                        checkpoint_pointer as *const libc::c_void,
                    )
                };
                copy_device_to_device(
                    destination,
                    source,
                    bytes,
                    &format!(
                        "q1_linear_checkpoint.{}.b{}.{}",
                        if capture { "capture" } else { "restore" },
                        layout.block_ordinal,
                        role
                    ),
                )?;
                copied_bytes = copied_bytes.saturating_add(bytes as u64);
                copy_count = copy_count.saturating_add(1);
            }
        }
        Ok((copied_bytes, copy_count))
    }

    #[doc(hidden)]
    pub fn device_state_view(
        &self,
        block_ordinal: u32,
    ) -> Result<Q1LinearAttentionDeviceStateView, String> {
        let state_handle = self.state_handle(block_ordinal)?;
        linear_attention_state_device_view(
            state_handle,
            block_ordinal,
            self.role_plan_fingerprint_sha256,
        )
    }

    #[doc(hidden)]
    pub fn materialize_static_for_validation(
        &self,
        block_ordinal: u32,
    ) -> Result<Q1LinearAttentionStaticValidation, String> {
        let state = self.device_state_view(block_ordinal)?;
        self.stream
            .synchronize("q1_linear_state_static_validation")?;
        let mut conv_tail =
            vec![0.0f32; (Q1_LINEAR_CONV_KERNEL as usize - 1) * Q1_LINEAR_QKV_DIM as usize];
        let mut recurrent_state = vec![0.0f32; Q1_LINEAR_RECURRENT_VALUES as usize];
        let mut conv = vec![0.0f32; Q1_LINEAR_CONV_KERNEL as usize * Q1_LINEAR_QKV_DIM as usize];
        let mut a_state = vec![0.0f32; Q1_LINEAR_NUM_V_HEADS as usize];
        let mut dt_bias = vec![0.0f32; Q1_LINEAR_NUM_V_HEADS as usize];
        let mut linear_norm = vec![0.0f32; Q1_LINEAR_HEAD_V_DIM as usize];
        copy_device_to_host(
            conv_tail.as_mut_ptr().cast(),
            state.conv_tail_device_address as usize as *const libc::c_void,
            conv_tail.len() * size_of::<f32>(),
            "q1_linear_state_validation.conv_tail",
        )?;
        copy_device_to_host(
            recurrent_state.as_mut_ptr().cast(),
            state.recurrent_state_device_address as usize as *const libc::c_void,
            recurrent_state.len() * size_of::<f32>(),
            "q1_linear_state_validation.recurrent_state",
        )?;
        copy_device_to_host(
            conv.as_mut_ptr().cast(),
            state.conv_device_address as usize as *const libc::c_void,
            conv.len() * size_of::<f32>(),
            "q1_linear_state_validation.conv",
        )?;
        copy_device_to_host(
            a_state.as_mut_ptr().cast(),
            state.a_state_device_address as usize as *const libc::c_void,
            a_state.len() * size_of::<f32>(),
            "q1_linear_state_validation.a_state",
        )?;
        copy_device_to_host(
            dt_bias.as_mut_ptr().cast(),
            state.dt_bias_device_address as usize as *const libc::c_void,
            dt_bias.len() * size_of::<f32>(),
            "q1_linear_state_validation.dt_bias",
        )?;
        copy_device_to_host(
            linear_norm.as_mut_ptr().cast(),
            state.linear_norm_device_address as usize as *const libc::c_void,
            linear_norm.len() * size_of::<f32>(),
            "q1_linear_state_validation.linear_norm",
        )?;
        Ok(Q1LinearAttentionStaticValidation {
            conv_tail,
            recurrent_state,
            conv,
            a_state,
            dt_bias,
            linear_norm,
        })
    }

    pub fn total_state_bytes(&self) -> u64 {
        self.states
            .iter()
            .fold(0u64, |total, state| total.saturating_add(state.state_bytes))
    }

    pub fn role_plan_fingerprint_sha256(&self) -> [u8; 32] {
        self.role_plan_fingerprint_sha256
    }

    pub fn receipt(&self) -> Value {
        json!({
            "schema_version": "lokai.q1_linear_attention_state_set.v1",
            "owner": "lokai_backend_cuda::q1_linear_state_set",
            "state_count": self.states.len(),
            "state_bytes": self.total_state_bytes(),
            "create_elapsed_us": self.states.iter().fold(0u64, |total, state| total.saturating_add(state.create_elapsed_us)),
            "cache_rows": 0,
            "shared_zero_recurrent_values": Q1_LINEAR_RECURRENT_VALUES,
            "stream_owned": Arc::strong_count(&self.stream) > 0,
            "activation_completion_owned": true,
            "ptx_cache": crate::nvrtc_ptx_cache::snapshot(),
            "destroyed": self.destroyed,
        })
    }

    pub fn destroy_all(&mut self) -> Result<(), String> {
        if self.destroyed {
            return Ok(());
        }
        self.stream.synchronize("q1_linear_state_destroy")?;
        let mut failure = None;
        while let Some(record) = self.states.pop() {
            let call = destroy_call(record, self.role_plan_fingerprint_sha256);
            if let Err(error) = unsafe { destroy_linear_attention_state(&call) } {
                failure.get_or_insert_with(|| {
                    format!("q1_linear_state_destroy:b{}:{error}", record.block_ordinal)
                });
            }
        }
        self.destroyed = failure.is_none();
        match failure {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }
}

impl Drop for Q1LinearAttentionStateSet {
    fn drop(&mut self) {
        let _ = self.destroy_all();
    }
}

fn destroy_call(
    record: Q1LinearStateRecord,
    role_plan_fingerprint_sha256: [u8; 32],
) -> Q1LinearAttentionDestroyCallV1 {
    Q1LinearAttentionDestroyCallV1 {
        abi_version: Q1_LINEAR_ATTENTION_COMPONENT_ABI_V1,
        struct_size: size_of::<Q1LinearAttentionDestroyCallV1>() as u32,
        state_handle: record.state_handle,
        block_ordinal: record.block_ordinal,
        reserved_u32: 0,
        role_plan_fingerprint_sha256,
        reserved: [0; 8],
    }
}

fn destroy_records(states: &mut Vec<Q1LinearStateRecord>, fingerprint: [u8; 32]) {
    while let Some(record) = states.pop() {
        let _ = unsafe { destroy_linear_attention_state(&destroy_call(record, fingerprint)) };
    }
}

fn read_array<const N: usize>(reader: &mut impl Read, label: &str) -> Result<[u8; N], String> {
    let mut bytes = [0u8; N];
    reader
        .read_exact(&mut bytes)
        .map_err(|error| format!("q1_linear_portable_{label}_read:{error}"))?;
    Ok(bytes)
}

fn hex_digest(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn portable_test_path(label: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!(
            "lokai_q1_linear_{label}_{}_{}.bin",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ))
    }

    #[test]
    fn host_source_shapes_fail_closed_before_cuda() {
        let invalid = Q1LinearAttentionHostSources {
            conv: &[0.0; 4],
            ssm_a: &[0.0; Q1_LINEAR_NUM_V_HEADS as usize],
            dt_bias: &[0.0; Q1_LINEAR_NUM_V_HEADS as usize],
            linear_norm: &[0.0; Q1_LINEAR_HEAD_V_DIM as usize],
        };
        assert!(invalid.validate(0).is_err());
    }

    #[test]
    fn destroy_call_preserves_exact_identity() {
        let record = Q1LinearStateRecord {
            block_ordinal: 17,
            state_handle: 91,
            state_bytes: 123,
            create_elapsed_us: 7,
        };
        let call = destroy_call(record, [3; 32]);
        assert!(call.is_well_formed());
        assert_eq!(call.block_ordinal, 17);
        assert_eq!(call.state_handle, 91);
        assert_eq!(call.role_plan_fingerprint_sha256, [3; 32]);
    }

    #[test]
    fn portable_checkpoint_rejects_truncation_before_payload_allocation() {
        let path = portable_test_path("truncated");
        let state_count = Q1_TOKEN_BODY_LINEAR_BLOCK_COUNT as u32;
        let conv_bytes = (Q1_LINEAR_CONV_KERNEL - 1) * Q1_LINEAR_QKV_DIM * size_of::<f32>() as u64;
        let recurrent_bytes = Q1_LINEAR_RECURRENT_VALUES * size_of::<f32>() as u64;
        let payload_bytes = u64::from(state_count) * (conv_bytes.saturating_add(recurrent_bytes));
        let mut file = File::create(&path).unwrap();
        file.write_all(&PORTABLE_LINEAR_MAGIC).unwrap();
        file.write_all(&PORTABLE_LINEAR_VERSION.to_le_bytes())
            .unwrap();
        file.write_all(&state_count.to_le_bytes()).unwrap();
        file.write_all(&1u64.to_le_bytes()).unwrap();
        file.write_all(&conv_bytes.to_le_bytes()).unwrap();
        file.write_all(&recurrent_bytes.to_le_bytes()).unwrap();
        file.write_all(&payload_bytes.to_le_bytes()).unwrap();
        file.write_all(&[7u8; 32]).unwrap();
        file.write_all(&[8u8; 32]).unwrap();
        file.sync_all().unwrap();

        let error = Q1LinearAttentionPortableCheckpoint::read_file(&path).unwrap_err();
        assert!(error.starts_with("q1_linear_portable_file_size:"));
        std::fs::remove_file(path).unwrap();
    }
}
