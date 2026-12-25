//! Backend-owned CUDA lifecycle for the Bonsai Q1/Q8 PB1 FFN island.
//!
//! Model policy and shape admission remain above this layer. This module owns
//! the persistent CUDA module, scratch, completion event, stream handoff, and
//! exact launch sequence so callers do not reconstruct that lifecycle per
//! projection or token.

use libc::{c_char, c_int, c_uint, c_void};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashSet};
use std::ffi::{CStr, CString};
use std::io::Write;
use std::mem::size_of;
use std::path::{Path, PathBuf};
use std::slice;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use crate::q1_full_block_contract::{
    Q1FullBlockExecuteCallV1, Q1_FULL_BLOCK_ATTENTION_OUTPUT_SIZE, Q1_FULL_BLOCK_HEADS,
    Q1_FULL_BLOCK_HEAD_DIM, Q1_FULL_BLOCK_HIDDEN_SIZE, Q1_FULL_BLOCK_INTERMEDIATE_SIZE,
    Q1_FULL_BLOCK_KV_HEADS, Q1_FULL_BLOCK_KV_SIZE, Q1_FULL_BLOCK_MAX_QUALIFIED_ROWS,
    Q1_FULL_BLOCK_QUERY_SIZE, Q1_FULL_BLOCK_ROPE_DIM, Q1_FULL_BLOCK_MAX_TILED_ROWS,
};
use crate::q1_linear_attention_contract::{
    Q1LinearAttentionCreateCallV1, Q1LinearAttentionDestroyCallV1, Q1LinearAttentionExecuteCallV1,
    Q1_LINEAR_ATTENTION_SOURCE_DEVICE_PREPARED, Q1_LINEAR_ATTENTION_SOURCE_HOST_CANONICAL,
    Q1_LINEAR_ATTENTION_SOURCE_HOST_MLF_NATIVE, Q1_LINEAR_CONV_KERNEL, Q1_LINEAR_HEAD_K_DIM,
    Q1_LINEAR_HEAD_V_DIM, Q1_LINEAR_HIDDEN_SIZE, Q1_LINEAR_NUM_K_HEADS, Q1_LINEAR_NUM_V_HEADS,
    Q1_LINEAR_PROJECTION_VALUES, Q1_LINEAR_QKV_DIM, Q1_LINEAR_VALUE_DIM,
};
use crate::q1_linear_block_contract::Q1LinearBlockExecuteCallV1;
use crate::q1_prompt_embedding_contract::Q1PromptEmbeddingCallV1;
use crate::q1_prompt_prefill_contract::{
    Q1PromptPrefillCallV1, Q1PromptPrefillReceipt, Q1_PROMPT_PREFILL_BASE_ROWS,
    Q1_PROMPT_PREFILL_MAX_ROWS,
};
use crate::q1_row_set_body_contract::{
    Q1RowSetBodyComponentResultV1, Q1RowSetBodyExecuteCallV1, Q1_ROW_SET_BODY_STATUS_OK,
};
use crate::q1_token_body_contract::{
    Q1TokenBodyBlockPlanV1, Q1TokenBodyExecuteCallV1, Q1_TOKEN_BODY_BLOCK_COUNT,
    Q1_TOKEN_BODY_BLOCK_KIND_FULL, Q1_TOKEN_BODY_BLOCK_KIND_LINEAR,
    Q1_TOKEN_BODY_EXECUTION_POLICY_LINEAR_GRAPH, Q1_TOKEN_BODY_EXECUTION_POLICY_MASK,
    Q1_TOKEN_BODY_EXECUTION_POLICY_WHOLE_GRAPH, Q1_TOKEN_BODY_FULL_BLOCK_COUNT,
    Q1_TOKEN_BODY_KERNEL_LAUNCH_COUNT, Q1_TOKEN_BODY_LINEAR_BLOCK_COUNT,
    Q1_TOKEN_BODY_PROJECTION_COUNT,
};
use crate::q1_token_chain_contract::Q1TokenChainCallV1;
use crate::q1_token_chain_profile_contract::{
    Q1TokenChainProfileCallV1, Q1_TOKEN_CHAIN_PROFILE_EVENTS_PER_STEP,
    Q1_TOKEN_CHAIN_PROFILE_OPERATION_ARM, Q1_TOKEN_CHAIN_PROFILE_OPERATION_COLLECT,
};
use crate::q1_token_execution_contract::Q1TokenExecutionCallV1;
use crate::qwen35_full_attention_runtime::{
    launch_full_attention_rows4_device_segmented, Qwen35FullAttentionRows4Request,
    QWEN35_FULL_ATTENTION_NUMERIC_POLICY_CUDA_EXPF,
};
use crate::qwen35_shared_kernel_module_runtime::{
    bind_qwen35_prompt_attention_kernel_modules, Qwen35PromptAttentionKernelModuleBinding,
};

const PROMPT_SEGMENTED_FULL_ATTENTION_GQA2_MINIMUM_CONTEXT_ROWS: u64 = 1_025;
const DECODE_SEGMENTED_FULL_ATTENTION_GQA2_MINIMUM_CONTEXT_ROWS: u64 = 256;
const DECODE_SPLIT_SOURCE_ATTENTION_MINIMUM_CONTEXT_ROWS: u64 = 256;
const DECODE_SPLIT_SOURCE_ATTENTION_DEFAULT_CHUNK_ROWS: usize = 128;
const DECODE_SPLIT_SOURCE_ATTENTION_MINIMUM_CHUNK_ROWS: usize = 64;
const DECODE_SPLIT_SOURCE_ATTENTION_MAX_CHUNKS: usize = (Q1_FULL_BLOCK_MAX_TILED_ROWS as usize
    + DECODE_SPLIT_SOURCE_ATTENTION_MINIMUM_CHUNK_ROWS
    - 1)
    / DECODE_SPLIT_SOURCE_ATTENTION_MINIMUM_CHUNK_ROWS;
const DECODE_SPLIT_SOURCE_PREPARED_VALUES: usize =
    Q1_FULL_BLOCK_HEADS as usize * Q1_FULL_BLOCK_HEAD_DIM as usize;
const fn split_source_bytes(chunks: usize) -> usize {
    (DECODE_SPLIT_SOURCE_PREPARED_VALUES
        + chunks * Q1_FULL_BLOCK_HEADS as usize * (Q1_FULL_BLOCK_HEAD_DIM as usize + 2))
        * size_of::<f32>()
}

fn split_workspace_chunks(chunks: usize) -> Result<usize, String> {
    if chunks == 0 || chunks > DECODE_SPLIT_SOURCE_ATTENTION_MAX_CHUNKS {
        return Err(format!("q1_decode_split_source_chunks_invalid:{chunks}"));
    }
    Ok(chunks.next_power_of_two().max(64))
}

pub use crate::q1_q8_ffn_contract::{
    plan_down, plan_pair, Q1Q8DownPlanRequest, Q1Q8FfnOperation, Q1Q8FfnPlan, Q1Q8FfnPlanError,
    Q1Q8PairPlanRequest, Q1_Q8_FFN_HIDDEN_SIZE, Q1_Q8_FFN_INTERMEDIATE_SIZE,
};

#[path = "q1_prompt_bf16.rs"]
mod prompt_bf16;

const SOURCE: &str = include_str!("q1_q8_ffn_runtime.cu");
const FULL_ATTENTION_SOURCE: &str = include_str!("q1_full_attention_runtime.cu");
const REQUIRED_PROJECTION_SOURCE_SYMBOLS: [&str; 58] = [
    "q1_q8_quantize",
    "q1_q8_quantize_row4",
    "q1_q8_pair",
    "q1_q8_down",
    "q1_q8_pair_split_k4",
    "q1_q8_down_split_k4",
    "q1_q8_pair_split_k4_packed_factors",
    "q1_q8_down_split_k4_packed_factors",
    "q1_q8_pair_split_k4_packed_factors_vector_activation",
    "q1_q8_pair_split_k4_packed_factors_vector_activation_occupancy12",
    "q1_q8_down_split_k4_packed_factors_vector_activation",
    "q1_q8_pair_split_k4_packed_factors_vector_activation_row2",
    "q1_q8_down_split_k4_packed_factors_vector_activation_row2",
    "q1_q8_pair_split_k4_packed_factors_vector_activation_row4",
    "q1_q8_down_split_k4_packed_factors_vector_activation_row4",
    "q1_q8_grouped_projection",
    "q1_q8_grouped_projection_flattened",
    "q1_grouped_projection_f32",
    "q1_grouped_projection_flattened_f32",
    "q1_grouped_projection_flattened_row_pair_f32",
    "q1_q8_grouped_projection_chunked_k4_row_pair",
    "q1_q8_grouped_projection_chunked_k4_row_pair_packed_factors",
    "q1_q8_grouped_projection_chunked_k4_row_pair_packed_factors_vector_activation",
    "q1_q8_grouped_projection_chunked_k4_row_pair_packed_factors_vector_activation_occupancy10",
    "q1_q8_static_linear_attention_input_row_pair_occupancy12",
    "q1_q8_static_full_attention_input_row_pair_occupancy12",
    "q1_q8_prompt_attention_input_tile4_cols5120_f32",
    "q1_q8_prompt_down_tile4_cols17408_residual_f32",
    "q1_grouped_projection_static_tile8_cols5120_f32",
    "q1_prompt_attention_output_tile8_cols6144_f32",
    "q1_q8_prompt_gate_up_tile4_cols5120_f32",
    "q1_down_from_gate_up_silu_residual_f32",
    "q1_silu_gate_mul_up_inplace_f32",
    "q1_down_activated_silu_residual_static_tile8_f32",
    "q1_linear_conv_silu_qk_norm_f32",
    "q1_linear_recurrent_f32",
    "q1_linear_recurrent_cached_shared_qk_f32",
    "q1_linear_recurrent_cached_shared_qk_update_output_f32",
    "q1_linear_recurrent_cached_shared_qk_update_output_parallel_state_f32",
    "q1_linear_recurrent_cached_shared_qk_update_output_cooperative_split64_f32",
    "q1_linear_recurrent_cached_shared_qk_update_output_rendezvous_split64_f32",
    "q1_linear_recurrent_cached_shared_q_f32",
    "q1_linear_recurrent_cached_shared_k_f32",
    "q1_linear_recurrent_cached_update_output_f32",
    "q1_linear_conv_silu_qk_norm_rows_f32",
    "q1_linear_recurrent_rows_f32",
    "q1_residual_rmsnorm_pair_inplace_f32",
    "q1_residual_rmsnorm_pair_inplace_q8_f32",
    "q1_residual_rmsnorm_pair_rows_f32",
    "q1_token_input_rmsnorm_f32",
    "q1_token_input_rmsnorm_q8_f32",
    "q1_token_input_rmsnorm_rows_f32",
    "q1_output_head_reset_top2_f32",
    "q1_output_head_top2_stage_q8",
    "q1_output_head_top2_finalize_f32",
    "q1_output_head_top2_finalize_exact_repair_f32",
    "q1_token_chain_commit_embedding_f32",
    "q1_prompt_embedding_f32",
];
const STRICT_LINEAR_RECURRENT_CANDIDATES: [(usize, &str); 7] = [
    (45, "q1_linear_recurrent_cached_shared_qk_f32"),
    (46, "q1_linear_recurrent_cached_shared_q_f32"),
    (47, "q1_linear_recurrent_cached_shared_k_f32"),
    (49, "q1_linear_recurrent_cached_shared_qk_update_output_f32"),
    (
        54,
        "q1_linear_recurrent_cached_shared_qk_update_output_parallel_state_f32",
    ),
    (
        51,
        "q1_linear_recurrent_cached_shared_qk_update_output_cooperative_split64_f32",
    ),
    (
        52,
        "q1_linear_recurrent_cached_shared_qk_update_output_rendezvous_split64_f32",
    ),
];
const CUDA_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
const CUDA_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH: c_int = 95;
const FULL_ATTENTION_FUNCTION_SLOTS: [usize; 15] = [8, 9, 11, 12, 13, 24, 25, 32, 33, 59, 60, 61, 62, 63, 64];
const Q1_SCRATCH_BYTES: usize = 17_408;
const SCALE_SCRATCH_BYTES: usize = 17_408 / 32 * 4;
const SHADOW_SCRATCH_BYTES: usize = 34_816 * 4;
pub const SCRATCH_BYTES: usize = Q1_SCRATCH_BYTES + SCALE_SCRATCH_BYTES + SHADOW_SCRATCH_BYTES;
const ROW_SET_Q8_SCRATCH_STRIDE: usize = Q1_SCRATCH_BYTES + SCALE_SCRATCH_BYTES;
#[cfg(feature = "q1-wide-row-set")]
const ROW_SET_Q8_SCRATCH_SLOTS: usize = 4;
#[cfg(not(feature = "q1-wide-row-set"))]
const ROW_SET_Q8_SCRATCH_SLOTS: usize =
    crate::q1_row_set_body_contract::Q1_ROW_SET_BODY_MAX_ROWS as usize;
const ROW_SET_Q8_SCRATCH_BYTES: usize = ROW_SET_Q8_SCRATCH_STRIDE * ROW_SET_Q8_SCRATCH_SLOTS;
const PROMPT_Q8_VALUES: usize = Q1_PROMPT_PREFILL_BASE_ROWS * Q1_Q8_FFN_HIDDEN_SIZE;
const PROMPT_Q8_SCRATCH_BYTES: usize = PROMPT_Q8_VALUES + (PROMPT_Q8_VALUES / 32 * 4);
const PROMPT_Q8_DOWN_VALUES: usize = Q1_PROMPT_PREFILL_BASE_ROWS * Q1_Q8_FFN_INTERMEDIATE_SIZE;
const PROMPT_Q8_DOWN_SCRATCH_BYTES: usize =
    PROMPT_Q8_DOWN_VALUES + (PROMPT_Q8_DOWN_VALUES / 32 * 4);

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Q1Q8FfnLaunchReceipt {
    pub schema_version: &'static str,
    pub control_owner: &'static str,
    pub plan: Q1Q8FfnPlan,
    pub source_origin: &'static str,
    pub source_sha256: String,
    pub source_pack_artifact_sha256: Option<String>,
    pub elapsed_us: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q1PromptBlockBuffers {
    pub input_device_address: u64,
    pub normalized_device_address: u64,
    pub normalized_capacity_values: usize,
    pub projection_device_address: u64,
    pub projection_capacity_values: usize,
    pub work_device_address: u64,
    pub work_capacity_values: usize,
    pub core_device_address: u64,
    pub core_capacity_values: usize,
    pub mixer_after_device_address: u64,
    pub mixer_after_capacity_values: usize,
    pub ffn_input_device_address: u64,
    pub ffn_input_capacity_values: usize,
    pub gate_up_device_address: u64,
    pub gate_up_capacity_values: usize,
    pub output_device_address: u64,
    pub output_capacity_values: usize,
}

static PAIRS: AtomicU64 = AtomicU64::new(0);
static DOWNS: AtomicU64 = AtomicU64::new(0);
static BODIES: AtomicU64 = AtomicU64::new(0);
static GROUPED_PROJECTIONS: AtomicU64 = AtomicU64::new(0);
static FLAT_GROUPED_PROJECTION_REQUESTS: AtomicU64 = AtomicU64::new(0);
static FLAT_GROUPED_PROJECTION_USES: AtomicU64 = AtomicU64::new(0);
static FLAT_GROUPED_PROJECTION_LOGICAL_ROWS: AtomicU64 = AtomicU64::new(0);
static FLAT_GROUPED_PROJECTION_RECTANGULAR_ROWS: AtomicU64 = AtomicU64::new(0);
static FLAT_GROUPED_PROJECTION_ROWS_AVOIDED: AtomicU64 = AtomicU64::new(0);
static EXACT_GROUPED_F32_PROJECTIONS: AtomicU64 = AtomicU64::new(0);
static FLAT_GROUPED_F32_PROJECTION_REQUESTS: AtomicU64 = AtomicU64::new(0);
static FLAT_GROUPED_F32_PROJECTION_USES: AtomicU64 = AtomicU64::new(0);
static FLAT_GROUPED_F32_PROJECTION_LOGICAL_ROWS: AtomicU64 = AtomicU64::new(0);
static FLAT_GROUPED_F32_PROJECTION_RECTANGULAR_ROWS: AtomicU64 = AtomicU64::new(0);
static FLAT_GROUPED_F32_PROJECTION_ROWS_AVOIDED: AtomicU64 = AtomicU64::new(0);
static FLAT_ROW_PAIR_F32_PROJECTION_REQUESTS: AtomicU64 = AtomicU64::new(0);
static FLAT_ROW_PAIR_F32_PROJECTION_USES: AtomicU64 = AtomicU64::new(0);
static FLAT_ROW_PAIR_F32_PROJECTION_LOGICAL_ROWS: AtomicU64 = AtomicU64::new(0);
static FLAT_ROW_PAIR_F32_PROJECTION_WARPS_AVOIDED: AtomicU64 = AtomicU64::new(0);
static CHUNKED_Q8_ATTENTION_INPUT_REQUESTS: AtomicU64 = AtomicU64::new(0);
static CHUNKED_Q8_ATTENTION_INPUT_USES: AtomicU64 = AtomicU64::new(0);
static CHUNKED_Q8_ATTENTION_INPUT_LOGICAL_ROWS: AtomicU64 = AtomicU64::new(0);
static CHUNKED_Q8_ATTENTION_OUTPUT_REQUESTS: AtomicU64 = AtomicU64::new(0);
static CHUNKED_Q8_ATTENTION_OUTPUT_USES: AtomicU64 = AtomicU64::new(0);
static CHUNKED_Q8_ATTENTION_OUTPUT_LOGICAL_ROWS: AtomicU64 = AtomicU64::new(0);
static CHUNKED_Q8_ATTENTION_PACKED_INPUT_REQUESTS: AtomicU64 = AtomicU64::new(0);
static CHUNKED_Q8_ATTENTION_PACKED_INPUT_USES: AtomicU64 = AtomicU64::new(0);
static CHUNKED_Q8_ATTENTION_PACKED_OUTPUT_REQUESTS: AtomicU64 = AtomicU64::new(0);
static CHUNKED_Q8_ATTENTION_PACKED_OUTPUT_USES: AtomicU64 = AtomicU64::new(0);
static CHUNKED_Q8_ATTENTION_VECTOR_INPUT_REQUESTS: AtomicU64 = AtomicU64::new(0);
static CHUNKED_Q8_ATTENTION_VECTOR_INPUT_USES: AtomicU64 = AtomicU64::new(0);
static CHUNKED_Q8_ATTENTION_VECTOR_OUTPUT_REQUESTS: AtomicU64 = AtomicU64::new(0);
static CHUNKED_Q8_ATTENTION_VECTOR_OUTPUT_USES: AtomicU64 = AtomicU64::new(0);
static CHUNKED_Q8_ATTENTION_OCCUPANCY10_INPUT_REQUESTS: AtomicU64 = AtomicU64::new(0);
static CHUNKED_Q8_ATTENTION_OCCUPANCY10_INPUT_USES: AtomicU64 = AtomicU64::new(0);
static CHUNKED_Q8_ATTENTION_OCCUPANCY10_OUTPUT_REQUESTS: AtomicU64 = AtomicU64::new(0);
static CHUNKED_Q8_ATTENTION_OCCUPANCY10_OUTPUT_USES: AtomicU64 = AtomicU64::new(0);
static STATIC_ATTENTION_INPUT_REQUESTS: AtomicU64 = AtomicU64::new(0);
static STATIC_ATTENTION_INPUT_LINEAR_USES: AtomicU64 = AtomicU64::new(0);
static STATIC_ATTENTION_INPUT_FULL_USES: AtomicU64 = AtomicU64::new(0);
static STATIC_ATTENTION_INPUT_GENERIC_LOOKUPS_AVOIDED: AtomicU64 = AtomicU64::new(0);
static STATIC_ATTENTION_INPUT_TAIL_BRANCHES_AVOIDED: AtomicU64 = AtomicU64::new(0);
static FUSED_FFN_NORM_Q8_REQUESTS: AtomicU64 = AtomicU64::new(0);
static FUSED_FFN_NORM_Q8_USES: AtomicU64 = AtomicU64::new(0);
static FUSED_ATTENTION_NORM_Q8_REQUESTS: AtomicU64 = AtomicU64::new(0);
static FUSED_ATTENTION_NORM_Q8_USES: AtomicU64 = AtomicU64::new(0);
static FUSED_ATTENTION_NORM_Q8_QUANTIZER_LAUNCHES_AVOIDED: AtomicU64 = AtomicU64::new(0);
static FUSED_FFN_NORM_Q8_QUANTIZER_LAUNCHES_AVOIDED: AtomicU64 = AtomicU64::new(0);
static FUSED_LINEAR_RECURRENT_REQUESTS: AtomicU64 = AtomicU64::new(0);
static FUSED_LINEAR_RECURRENT_USES: AtomicU64 = AtomicU64::new(0);
static FUSED_LINEAR_RECURRENT_STATE_PASSES_AVOIDED: AtomicU64 = AtomicU64::new(0);
static SHARED_QK_LINEAR_RECURRENT_REQUESTS: AtomicU64 = AtomicU64::new(0);
static SHARED_QK_LINEAR_RECURRENT_USES: AtomicU64 = AtomicU64::new(0);
static SHARED_QK_LINEAR_RECURRENT_LANE_LOADS_AVOIDED: AtomicU64 = AtomicU64::new(0);
static SHARED_QK_UPDATE_OUTPUT_REQUESTS: AtomicU64 = AtomicU64::new(0);
static SHARED_QK_UPDATE_OUTPUT_USES: AtomicU64 = AtomicU64::new(0);
static SHARED_QK_UPDATE_OUTPUT_STATE_PASSES_AVOIDED: AtomicU64 = AtomicU64::new(0);
static SHARED_QK_UPDATE_OUTPUT_LANE_LOADS_AVOIDED: AtomicU64 = AtomicU64::new(0);
static PARALLEL_STATE_RECURRENT_REQUESTS: AtomicU64 = AtomicU64::new(0);
static PARALLEL_STATE_RECURRENT_USES: AtomicU64 = AtomicU64::new(0);
static PARALLEL_STATE_RECURRENT_CELL_UPDATES: AtomicU64 = AtomicU64::new(0);
static OUTPUT_HEAD_Q8_CANDIDATE_REPAIR_REQUESTS: AtomicU64 = AtomicU64::new(0);
static OUTPUT_HEAD_Q8_CANDIDATE_REPAIR_USES: AtomicU64 = AtomicU64::new(0);
static OUTPUT_HEAD_Q8_CANDIDATE_ROWS_REPAIRED: AtomicU64 = AtomicU64::new(0);
static COOPERATIVE_SPLIT64_RECURRENT_REQUESTS: AtomicU64 = AtomicU64::new(0);
static COOPERATIVE_SPLIT64_RECURRENT_USES: AtomicU64 = AtomicU64::new(0);
static COOPERATIVE_SPLIT64_BLOCKS_PER_SM: AtomicU64 = AtomicU64::new(0);
static COOPERATIVE_SPLIT64_SM_COUNT: AtomicU64 = AtomicU64::new(0);
static RENDEZVOUS_SPLIT64_RECURRENT_REQUESTS: AtomicU64 = AtomicU64::new(0);
static RENDEZVOUS_SPLIT64_RECURRENT_USES: AtomicU64 = AtomicU64::new(0);
static RENDEZVOUS_SPLIT64_BLOCKS_PER_SM: AtomicU64 = AtomicU64::new(0);
static RENDEZVOUS_SPLIT64_SM_COUNT: AtomicU64 = AtomicU64::new(0);
static SHARED_Q_LINEAR_RECURRENT_REQUESTS: AtomicU64 = AtomicU64::new(0);
static SHARED_Q_LINEAR_RECURRENT_USES: AtomicU64 = AtomicU64::new(0);
static SHARED_Q_LINEAR_RECURRENT_LANE_LOADS_AVOIDED: AtomicU64 = AtomicU64::new(0);
static SHARED_K_LINEAR_RECURRENT_REQUESTS: AtomicU64 = AtomicU64::new(0);
static SHARED_K_LINEAR_RECURRENT_USES: AtomicU64 = AtomicU64::new(0);
static SHARED_K_LINEAR_RECURRENT_LANE_LOADS_AVOIDED: AtomicU64 = AtomicU64::new(0);
static Q1_Q8_SPLIT_K4_PAIR_REQUESTS: AtomicU64 = AtomicU64::new(0);
static Q1_Q8_SPLIT_K4_PAIR_USES: AtomicU64 = AtomicU64::new(0);
static Q1_Q8_SPLIT_K4_DOWN_REQUESTS: AtomicU64 = AtomicU64::new(0);
static Q1_Q8_SPLIT_K4_DOWN_USES: AtomicU64 = AtomicU64::new(0);
static Q1_Q8_PACKED_FACTORS_PAIR_REQUESTS: AtomicU64 = AtomicU64::new(0);
static Q1_Q8_PACKED_FACTORS_PAIR_USES: AtomicU64 = AtomicU64::new(0);
static Q1_Q8_PACKED_FACTORS_DOWN_REQUESTS: AtomicU64 = AtomicU64::new(0);
static Q1_Q8_PACKED_FACTORS_DOWN_USES: AtomicU64 = AtomicU64::new(0);
static Q1_Q8_VECTOR_ACTIVATION_PAIR_REQUESTS: AtomicU64 = AtomicU64::new(0);
static Q1_Q8_VECTOR_ACTIVATION_PAIR_USES: AtomicU64 = AtomicU64::new(0);
static Q1_Q8_VECTOR_ACTIVATION_DOWN_REQUESTS: AtomicU64 = AtomicU64::new(0);
static Q1_Q8_VECTOR_ACTIVATION_DOWN_USES: AtomicU64 = AtomicU64::new(0);
static Q1_Q8_PAIR_OCCUPANCY12_REQUESTS: AtomicU64 = AtomicU64::new(0);
static Q1_Q8_PAIR_OCCUPANCY12_USES: AtomicU64 = AtomicU64::new(0);
static HARDWARE_SKIPS: AtomicU64 = AtomicU64::new(0);
static FAILS: AtomicU64 = AtomicU64::new(0);
static ALLOCATIONS: AtomicU64 = AtomicU64::new(0);
static STREAM_HANDOFFS: AtomicU64 = AtomicU64::new(0);
static IDLE_STREAM_RELEASES: AtomicU64 = AtomicU64::new(0);
static IDLE_STREAM_REBINDS: AtomicU64 = AtomicU64::new(0);
static COMPLETION_EVENT_RECORDS: AtomicU64 = AtomicU64::new(0);
static HANDOFF_COMPLETION_EVENT_RECORDS: AtomicU64 = AtomicU64::new(0);
static DEFERRED_COMPLETION_EVENT_RECORDS_AVOIDED: AtomicU64 = AtomicU64::new(0);
static SHADOW_SAMPLES: AtomicU64 = AtomicU64::new(0);
static LINEAR_STATE_CREATES: AtomicU64 = AtomicU64::new(0);
static LINEAR_EXECUTIONS: AtomicU64 = AtomicU64::new(0);
static LINEAR_STATE_DESTROYS: AtomicU64 = AtomicU64::new(0);
static LINEAR_BLOCK_EXECUTIONS: AtomicU64 = AtomicU64::new(0);
static FULL_BLOCK_EXECUTIONS: AtomicU64 = AtomicU64::new(0);
static ROW_SET_PAIRED_FFN_REQUESTS: AtomicU64 = AtomicU64::new(0);
static ROW_SET_PAIRED_FFN_USES: AtomicU64 = AtomicU64::new(0);
static ROW_SET_PAIRED_FFN_PAIR_LAUNCHES: AtomicU64 = AtomicU64::new(0);
static ROW_SET_PAIRED_FFN_DOWN_LAUNCHES: AtomicU64 = AtomicU64::new(0);
static ROW_SET_PAIRED_FFN_PROJECTION_LAUNCHES_AVOIDED: AtomicU64 = AtomicU64::new(0);
static ROW_SET_GROUP4_FFN_REQUESTS: AtomicU64 = AtomicU64::new(0);
static ROW_SET_GROUP4_FFN_USES: AtomicU64 = AtomicU64::new(0);
static ROW_SET_GROUP4_FFN_PAIR_LAUNCHES: AtomicU64 = AtomicU64::new(0);
static ROW_SET_GROUP4_FFN_DOWN_LAUNCHES: AtomicU64 = AtomicU64::new(0);
static ROW_SET_GROUP4_FFN_QUANTIZE_LAUNCHES: AtomicU64 = AtomicU64::new(0);
static ROW_SET_GROUP4_FFN_QUANTIZE_LAUNCHES_AVOIDED: AtomicU64 = AtomicU64::new(0);
static ROW_SET_GROUP4_FFN_PROJECTION_LAUNCHES_AVOIDED: AtomicU64 = AtomicU64::new(0);
static FULL_APPEND_KV_PARALLEL_REQUESTS: AtomicU64 = AtomicU64::new(0);
static FULL_APPEND_KV_PARALLEL_USES: AtomicU64 = AtomicU64::new(0);
static FULL_QUERY_PARALLEL_REQUESTS: AtomicU64 = AtomicU64::new(0);
static FULL_QUERY_PARALLEL_USES: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy)]
enum ChunkedQ8ProjectionKind {
    AttentionInput,
    AttentionOutput,
}
static TOKEN_BODY_EXECUTIONS: AtomicU64 = AtomicU64::new(0);
static EXACT_PREFILL_TOKEN_BODY_EXECUTIONS: AtomicU64 = AtomicU64::new(0);
static EXACT_PREFILL_FFN_BODIES: AtomicU64 = AtomicU64::new(0);
static PROMPT_PREFILL_CALLS: AtomicU64 = AtomicU64::new(0);
static PROMPT_PREFILL_ROWS: AtomicU64 = AtomicU64::new(0);
static EXACT_PREFILL_ACTIVATED_DOWN_TILE8_REQUESTS: AtomicU64 = AtomicU64::new(0);
static EXACT_PREFILL_ACTIVATED_DOWN_TILE8_USES: AtomicU64 = AtomicU64::new(0);
static EXACT_PREFILL_ACTIVATED_DOWN_TILE8_ROWS: AtomicU64 = AtomicU64::new(0);
static PROMPT_Q8_GATE_UP_REQUESTS: AtomicU64 = AtomicU64::new(0);
static PROMPT_Q8_GATE_UP_USES: AtomicU64 = AtomicU64::new(0);
static PROMPT_Q8_GATE_UP_ROWS: AtomicU64 = AtomicU64::new(0);
static PROMPT_Q8_GATE_UP_QUANTIZE_LAUNCHES: AtomicU64 = AtomicU64::new(0);
static PROMPT_Q8_GATE_UP_F32_LAUNCHES_AVOIDED: AtomicU64 = AtomicU64::new(0);
static PROMPT_Q8_ATTENTION_INPUT_REQUESTS: AtomicU64 = AtomicU64::new(0);
static PROMPT_Q8_ATTENTION_INPUT_USES: AtomicU64 = AtomicU64::new(0);
static PROMPT_Q8_ATTENTION_INPUT_ROWS: AtomicU64 = AtomicU64::new(0);
static PROMPT_Q8_ATTENTION_INPUT_QUANTIZE_LAUNCHES: AtomicU64 = AtomicU64::new(0);
static PROMPT_Q8_ATTENTION_INPUT_F32_LAUNCHES_AVOIDED: AtomicU64 = AtomicU64::new(0);
static PROMPT_Q8_DOWN_REQUESTS: AtomicU64 = AtomicU64::new(0);
static PROMPT_Q8_DOWN_USES: AtomicU64 = AtomicU64::new(0);
static PROMPT_Q8_DOWN_ROWS: AtomicU64 = AtomicU64::new(0);
static PROMPT_Q8_DOWN_QUANTIZE_LAUNCHES: AtomicU64 = AtomicU64::new(0);
static PROMPT_Q8_DOWN_F32_LAUNCHES_AVOIDED: AtomicU64 = AtomicU64::new(0);
static PROMPT_Q8_DOWN_SILU_LAUNCHES_AVOIDED: AtomicU64 = AtomicU64::new(0);
static PROMPT_ATTENTION_OUTPUT_TILE8_REQUESTS: AtomicU64 = AtomicU64::new(0);
static PROMPT_ATTENTION_OUTPUT_TILE8_USES: AtomicU64 = AtomicU64::new(0);
static PROMPT_ATTENTION_OUTPUT_TILE8_ROWS: AtomicU64 = AtomicU64::new(0);
static PROMPT_ATTENTION_OUTPUT_TILE8_GENERIC_F32_LAUNCHES_AVOIDED: AtomicU64 = AtomicU64::new(0);
static PROMPT_SEGMENTED_FULL_ATTENTION_REQUESTS: AtomicU64 = AtomicU64::new(0);
static PROMPT_SEGMENTED_FULL_ATTENTION_USES: AtomicU64 = AtomicU64::new(0);
static PROMPT_SEGMENTED_FULL_ATTENTION_ROWS: AtomicU64 = AtomicU64::new(0);
static PROMPT_SEGMENTED_FULL_ATTENTION_LAUNCHES: AtomicU64 = AtomicU64::new(0);
static DECODE_SEGMENTED_FULL_ATTENTION_REQUESTS: AtomicU64 = AtomicU64::new(0);
static DECODE_SEGMENTED_FULL_ATTENTION_USES: AtomicU64 = AtomicU64::new(0);
static DECODE_SEGMENTED_FULL_ATTENTION_ROWS: AtomicU64 = AtomicU64::new(0);
static DECODE_SEGMENTED_FULL_ATTENTION_LAUNCHES: AtomicU64 = AtomicU64::new(0);
static DECODE_SPLIT_SOURCE_ATTENTION_REQUESTS: AtomicU64 = AtomicU64::new(0);
static DECODE_SPLIT_SOURCE_ATTENTION_USES: AtomicU64 = AtomicU64::new(0);
static DECODE_SPLIT_SOURCE_ATTENTION_ROWS: AtomicU64 = AtomicU64::new(0);
static DECODE_SPLIT_SOURCE_ATTENTION_LAUNCHES: AtomicU64 = AtomicU64::new(0);
static TOKEN_BODY_LINEAR_GRAPH_CAPTURES: AtomicU64 = AtomicU64::new(0);
static TOKEN_BODY_LINEAR_GRAPH_LAUNCHES: AtomicU64 = AtomicU64::new(0);
static TOKEN_BODY_LINEAR_GRAPH_NODES: AtomicU64 = AtomicU64::new(0);
static TOKEN_BODY_WHOLE_GRAPH_CAPTURES: AtomicU64 = AtomicU64::new(0);
static TOKEN_BODY_WHOLE_GRAPH_LAUNCHES: AtomicU64 = AtomicU64::new(0);
static TOKEN_BODY_WHOLE_GRAPH_NODES: AtomicU64 = AtomicU64::new(0);
static TOKEN_BODY_GRAPH_IDLE_RETIRES: AtomicU64 = AtomicU64::new(0);
static TOKEN_EXECUTIONS: AtomicU64 = AtomicU64::new(0);

type CudaStream = *mut c_void;
type CudaEvent = *mut c_void;
type CudaModule = *mut c_void;
type CudaFunction = *mut c_void;
type NvrtcProgram = *mut c_void;

type CuCtxGetCurrent = unsafe extern "C" fn(*mut *mut c_void) -> c_int;
type CuCtxGetDevice = unsafe extern "C" fn(*mut c_int) -> c_int;
type CuDeviceComputeCapability = unsafe extern "C" fn(*mut c_int, *mut c_int, c_int) -> c_int;
type CuModuleLoadData = unsafe extern "C" fn(*mut CudaModule, *const c_void) -> c_int;
type CuModuleGetFunction =
    unsafe extern "C" fn(*mut CudaFunction, CudaModule, *const c_char) -> c_int;
type CuLaunchKernel = unsafe extern "C" fn(
    CudaFunction,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    CudaStream,
    *mut *mut c_void,
    *mut *mut c_void,
) -> c_int;
type CuDeviceGetAttribute = unsafe extern "C" fn(*mut c_int, c_int, c_int) -> c_int;
type CuOccupancyMaxActiveBlocksPerMultiprocessor =
    unsafe extern "C" fn(*mut c_int, CudaFunction, c_int, usize) -> c_int;
type CuLaunchCooperativeKernel = unsafe extern "C" fn(
    CudaFunction,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    CudaStream,
    *mut *mut c_void,
) -> c_int;
type CuStreamSynchronize = unsafe extern "C" fn(CudaStream) -> c_int;
type CuStreamWaitEvent = unsafe extern "C" fn(CudaStream, CudaEvent, c_uint) -> c_int;
type CuEventRecord = unsafe extern "C" fn(CudaEvent, CudaStream) -> c_int;

type CudaMalloc = unsafe extern "C" fn(*mut *mut c_void, usize) -> c_int;
type CudaFree = unsafe extern "C" fn(*mut c_void) -> c_int;
type CudaMemcpy = unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> c_int;
type CudaMemsetAsync = unsafe extern "C" fn(*mut c_void, c_int, usize, CudaStream) -> c_int;
type CudaEventCreateWithFlags = unsafe extern "C" fn(*mut CudaEvent, c_uint) -> c_int;
type CudaEventDestroy = unsafe extern "C" fn(CudaEvent) -> c_int;
type CudaEventRecord = unsafe extern "C" fn(CudaEvent, CudaStream) -> c_int;
type CudaEventQuery = unsafe extern "C" fn(CudaEvent) -> c_int;
type CudaEventElapsedTime = unsafe extern "C" fn(*mut f32, CudaEvent, CudaEvent) -> c_int;

type NvrtcCreateProgram = unsafe extern "C" fn(
    *mut NvrtcProgram,
    *const c_char,
    *const c_char,
    c_int,
    *const *const c_char,
    *const *const c_char,
) -> c_int;
type NvrtcCompileProgram = unsafe extern "C" fn(NvrtcProgram, c_int, *const *const c_char) -> c_int;
type NvrtcGetSize = unsafe extern "C" fn(NvrtcProgram, *mut usize) -> c_int;
type NvrtcGetBytes = unsafe extern "C" fn(NvrtcProgram, *mut c_char) -> c_int;
type NvrtcDestroyProgram = unsafe extern "C" fn(*mut NvrtcProgram) -> c_int;

#[derive(Clone, Copy)]
struct DriverApi {
    _handle: usize,
    ctx_get_current: CuCtxGetCurrent,
    ctx_get_device: CuCtxGetDevice,
    compute_capability: CuDeviceComputeCapability,
    module_load_data: CuModuleLoadData,
    module_get_function: CuModuleGetFunction,
    launch_kernel: CuLaunchKernel,
    device_get_attribute: CuDeviceGetAttribute,
    occupancy_max_active_blocks_per_multiprocessor: CuOccupancyMaxActiveBlocksPerMultiprocessor,
    launch_cooperative_kernel: CuLaunchCooperativeKernel,
    stream_synchronize: CuStreamSynchronize,
    stream_wait_event: CuStreamWaitEvent,
    event_record: CuEventRecord,
}

#[derive(Clone, Copy)]
struct RuntimeApi {
    _handle: usize,
    malloc: CudaMalloc,
    free: CudaFree,
    memcpy: CudaMemcpy,
    memset_async: CudaMemsetAsync,
    event_create_with_flags: CudaEventCreateWithFlags,
    event_destroy: CudaEventDestroy,
    event_record: CudaEventRecord,
    event_query: CudaEventQuery,
    event_elapsed_time: CudaEventElapsedTime,
}

#[derive(Clone, Copy)]
struct NvrtcApi {
    _handle: usize,
    create_program: NvrtcCreateProgram,
    compile_program: NvrtcCompileProgram,
    get_ptx_size: NvrtcGetSize,
    get_ptx: NvrtcGetBytes,
    get_log_size: NvrtcGetSize,
    get_log: NvrtcGetBytes,
    destroy_program: NvrtcDestroyProgram,
}

unsafe impl Send for DriverApi {}
unsafe impl Sync for DriverApi {}
unsafe impl Send for RuntimeApi {}
unsafe impl Sync for RuntimeApi {}
unsafe impl Send for NvrtcApi {}
unsafe impl Sync for NvrtcApi {}

struct DeviceAllocation {
    pointer: *mut c_void,
    bytes: usize,
    free: CudaFree,
}

unsafe impl Send for DeviceAllocation {}

impl Drop for DeviceAllocation {
    fn drop(&mut self) {
        if !self.pointer.is_null() {
            unsafe {
                let _ = (self.free)(self.pointer);
            }
            self.pointer = std::ptr::null_mut();
        }
    }
}

struct Event {
    pointer: CudaEvent,
    destroy: CudaEventDestroy,
}

unsafe impl Send for Event {}

impl Drop for Event {
    fn drop(&mut self) {
        if !self.pointer.is_null() {
            unsafe {
                let _ = (self.destroy)(self.pointer);
            }
            self.pointer = std::ptr::null_mut();
        }
    }
}

#[derive(Clone, Copy)]
struct PromptLinearColumns {
    conv: usize,
    tail: usize,
    columns: usize,
    norm: usize,
}

static PROMPT_LINEAR_COLUMNS: AtomicU64 = AtomicU64::new(0);

fn prompt_linear_columns_requested() -> bool {
    std::env::var("LOKAI_Q1_PROMPT_LINEAR_COLUMNS").as_deref() == Ok("1")
}

fn bind_prompt_linear_columns(
    driver: DriverApi,
    module: CudaModule,
    architecture: &str,
) -> Result<Option<PromptLinearColumns>, String> {
    if !prompt_linear_columns_requested() || architecture != "compute_86" {
        return Ok(None);
    }
    const {
        assert!(Q1_LINEAR_NUM_K_HEADS == 16 && Q1_LINEAR_NUM_V_HEADS == 48);
        assert!(Q1_LINEAR_HEAD_K_DIM == 128 && Q1_LINEAR_HEAD_V_DIM == 128);
        assert!(
            Q1_LINEAR_QKV_DIM == 10240 && Q1_LINEAR_VALUE_DIM == 6144 && Q1_LINEAR_CONV_KERNEL == 4
        );
    }
    let bind = |name: &str| -> Result<usize, String> {
        let symbol = CString::new(name).map_err(|e| e.to_string())?;
        let mut f = std::ptr::null_mut();
        let status = unsafe { (driver.module_get_function)(&mut f, module, symbol.as_ptr()) };
        if status != 0 || f.is_null() {
            return Err(format!("q1_prompt_linear_load:{name}:{status}"));
        }
        Ok(f as usize)
    };
    Ok(Some(PromptLinearColumns {
        conv: bind("q1_prompt_parallel_conv")?,
        tail: bind("q1_prompt_commit_tail")?,
        columns: bind("q1_prompt_column_state")?,
        norm: bind("q1_prompt_normalize_columns")?,
    }))
}

use crate::q1_full_attention_kv_set::{Q1_EXACT_TAIL, Q1_HISTORY_PAGE, Q1_RING_ROWS};
use crate::qwen35_tiled_bf16_gemm_attention_runtime::{
    Q1HistoryPages,
    Qwen35TiledAttentionOperandMode as TiledMode,
    Qwen35TiledBf16GemmAttentionRequest as TiledRequest,
    Qwen35TiledBf16GemmAttentionSession as TiledSession,
};

fn tiled_prompt_mode() -> Option<TiledMode> {
    match std::env::var("LOKAI_Q1_PROMPT_TILED_ATTENTION").as_deref() {
        Ok("bf16") => Some(TiledMode::Bf16),
        Ok("f32") => Some(TiledMode::F32),
        _ => None,
    }
}

use crate::kv_cache_dtype::KvCacheDtype;

struct PromptAttention {
    primary: KvCacheDtype,
    online: bool,
    session: TiledSession,
    stream: u64,
    mode: TiledMode,
    tiles: u64,
    rows: u64,
    peak_workspace: u64,
    gemms: u64,
}

impl PromptAttention {
    fn receipt(&self) -> Value {
        json!({"uses":self.tiles,"rows":self.rows,"workspace_bytes":self.peak_workspace,
               "gemms":self.gemms,"operands":format!("{:?}",self.mode),"primary_kv":self.primary.name(),
               "source_sha256":self.session.identity().source_sha256})
    }
}

// The archive never reads a partial page. With an odd retained prefix,
// the live tail can have up to another Q1_HISTORY_PAGE - 1 rows.
fn sealed_q8_rows(rows: u64) -> u32 {
    (rows as u32).saturating_sub(Q1_EXACT_TAIL) / Q1_HISTORY_PAGE * Q1_HISTORY_PAGE
}

fn q8_append_window(before: u64, pending: usize) -> usize {
    let live = before as usize - sealed_q8_rows(before) as usize;
    pending.min(Q1_RING_ROWS as usize - live)
}

#[derive(Clone, Copy)]
struct HistoryKernels {
    pages: usize,
    split: usize,
}

impl HistoryKernels {
    fn bind(driver: DriverApi, module: CudaModule) -> Option<Self> {
        let find = |name: &str| {
            let name = CString::new(name).ok()?;
            let mut function = std::ptr::null_mut();
            let status = unsafe { (driver.module_get_function)(&mut function, module, name.as_ptr()) };
            (status == 0 && !function.is_null()).then_some(function as usize)
        };
        Some(Self {
            pages: find("lokai_q1_history_pages")?,
            split: find("lokai_q1_history_split")?,
        })
    }
}

// Seal only newly complete pages, on the same stream as the append.
// The next append can reuse those ring slots without a host barrier.
#[allow(clippy::too_many_arguments)]
unsafe fn seal_range(
    driver: DriverApi,
    kernels: HistoryKernels,
    stream: CudaStream,
    mut keys: *mut f32,
    mut values: *mut f32,
    before: u64,
    after: u64,
) -> Result<(), String> {
    let mut start = sealed_q8_rows(before);
    let mut rows = sealed_q8_rows(after) - start;
    if rows == 0 {
        return Ok(());
    }
    let mut first = 0u32;
    let mut scratch = std::ptr::null_mut::<c_void>();
    unsafe {
        launch_config(
            driver, kernels.pages, (rows / Q1_HISTORY_PAGE) * 8, 256, 0, stream,
            &mut [
                (&mut keys as *mut *mut f32).cast(),
                (&mut values as *mut *mut f32).cast(),
                (&mut start as *mut u32).cast(),
                (&mut first as *mut u32).cast(),
                (&mut scratch as *mut *mut c_void).cast(),
                (&mut rows as *mut u32).cast(),
            ],
        )?;
    }
    SubmissionCounts::record(|counts| counts.seal_rows += u64::from(rows));
    Ok(())
}

struct State {
    history: Option<HistoryKernels>,
    prompt_linear: Option<PromptLinearColumns>,
    tiled_attention: Option<PromptAttention>,
    context: usize,
    stream: usize,
    architecture: String,
    poisoned: bool,
    recorded: bool,
    pending_submission: bool,
    supported: bool,
    _modules: [usize; 3],
    functions: [usize; 65],
    q8_norm_threads: u32,
    warp_ffn: bool,
    warp_projections: Option<[usize; 3]>,
    decode_column: Option<usize>,
    packed_head: bool,
    quad_head: Option<usize>,
    cooperative_linear_split64: Option<CooperativeLinearSplit64Plan>,
    rendezvous_linear_split64: Option<CooperativeLinearSplit64Plan>,
    rendezvous_ready_epochs: Option<DeviceAllocation>,
    rendezvous_launch_epoch: u64,
    scratch: Option<DeviceAllocation>,
    projection_q8_scratch: Option<DeviceAllocation>,
    row_set_q8_scratch: Option<DeviceAllocation>,
    prompt_bf16: Option<prompt_bf16::Session>,
    prompt_q8_scratch: Option<DeviceAllocation>,
    prompt_q8_down_scratch: Option<DeviceAllocation>,
    prompt_q8_gate_up_function: usize,
    prompt_q8_attention_input_function: usize,
    prompt_q8_down_function: usize,
    prompt_attention_output_tile8_function: usize,
    prompt_attention_kernels: Option<Qwen35PromptAttentionKernelModuleBinding>,
    decode_split_source_workspace: Option<DeviceAllocation>,
    split_schedule: SplitSchedule,
    paired_decode: Option<PairedDecode>,
    row_set_pair_function: usize,
    row_set_down_function: usize,
    row_set_group4_pair_function: usize,
    row_set_group4_down_function: usize,
    row_set_group4_quantize_function: usize,
    token_chain_history: Option<DeviceAllocation>,
    token_chain_history_capacity: u64,
    completion: Option<Event>,
    linear_states: BTreeMap<u64, LinearAttentionState>,
    next_linear_state_handle: u64,
    token_body_policy_flags: Option<u64>,
    token_body_linear_graph: Option<TokenBodyLinearGraphPlan>,
    token_body_whole_graph: Option<TokenBodyWholeGraphPlan>,
    token_chain_profile: Option<TokenChainProfileCapture>,
    prompt_prefill_profile: Option<PromptPrefillProfileCapture>,
}

#[derive(Clone, Copy)]
struct DecodeSplitSourceWorkspaceView {
    prepared_query: *mut f32,
    partial_values: *mut f32,
    partial_max: *mut f32,
    partial_sum: *mut f32,
}

#[derive(Clone, Copy)]
struct CooperativeLinearSplit64Plan {
    grid_blocks: u32,
    blocks_per_multiprocessor: u32,
    multiprocessor_count: u32,
}

unsafe impl Send for State {}

struct LinearAttentionState {
    block_ordinal: u32,
    role_plan_fingerprint_sha256: [u8; 32],
    cache_rows: u64,
    conv_tail: DeviceAllocation,
    recurrent: DeviceAllocation,
    conv: DeviceAllocation,
    a_state: DeviceAllocation,
    dt_bias: DeviceAllocation,
    linear_norm: DeviceAllocation,
}

impl LinearAttentionState {
    fn bytes(&self) -> u64 {
        [
            &self.conv_tail,
            &self.recurrent,
            &self.conv,
            &self.a_state,
            &self.dt_bias,
            &self.linear_norm,
        ]
        .iter()
        .map(|allocation| allocation.bytes as u64)
        .sum()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q1LinearAttentionStateReceipt {
    pub state_handle: u64,
    pub state_bytes: u64,
    pub cache_rows: u64,
    pub elapsed_us: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q1LinearAttentionResetReceipt {
    pub state_count: u64,
    pub reset_bytes: u64,
    pub memset_count: u64,
    pub elapsed_us: u64,
}

/// Process-local device addresses for an identity-checked recurrent state.
/// These values are consumed only while the owning state handle remains live;
/// they are never serialized into an ASR plan or durable receipt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q1LinearAttentionDeviceStateView {
    pub state_handle: u64,
    pub block_ordinal: u32,
    pub cache_rows: u64,
    pub conv_tail_device_address: u64,
    pub recurrent_state_device_address: u64,
    pub conv_device_address: u64,
    pub a_state_device_address: u64,
    pub dt_bias_device_address: u64,
    pub linear_norm_device_address: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q1LinearBlockReceipt {
    pub state_handle: u64,
    pub state_bytes: u64,
    pub cache_rows: u64,
    pub elapsed_us: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q1FullBlockReceipt {
    pub cache_rows_after: u64,
    pub elapsed_us: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q1TokenBodyReceipt {
    pub blocks_executed: u64,
    pub linear_blocks_executed: u64,
    pub full_blocks_executed: u64,
    pub cache_rows_after: u64,
    pub elapsed_us: u64,
    pub requested_policy_flags: u64,
    pub effective_policy_flags: u64,
    pub host_submission_count: u64,
    pub graph_capture_count: u64,
    pub graph_launch_count: u64,
    pub graph_node_count: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q1TokenExecutionReceipt {
    pub body: Q1TokenBodyReceipt,
    pub output_kernel_launch_count: u64,
    pub stage_candidate_count: u64,
    pub selected_token_device_address: u64,
    pub elapsed_us: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q1TokenChainReceipt {
    pub physical_steps: u64,
    pub cache_rows_after: u64,
    pub token_execution_count: u64,
    pub output_kernel_launch_count: u64,
    pub continuation_kernel_launch_count: u64,
    pub host_submission_count: u64,
    pub selected_token_history_device_address: u64,
    pub selected_token_history_count: u64,
    pub selected_token_history_capacity: u64,
    pub selected_token_device_address: u64,
    pub elapsed_us: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q1TokenChainProfileReceipt {
    pub expected_steps: u64,
    pub recorded_steps: u64,
    pub event_record_count: u64,
    pub body_device_ns: u64,
    pub output_head_device_ns: u64,
    pub continuation_device_ns: u64,
    pub inter_step_gap_device_ns: u64,
    pub chain_device_ns: u64,
}

struct TokenChainProfileCapture {
    stream_address: usize,
    expected_steps: u64,
    recorded_steps: u64,
    event_record_count: u64,
    chain_plan_fingerprint_sha256: [u8; 32],
    events: Vec<Event>,
}

const Q1_PROMPT_PREFILL_PROFILE_EVENTS_PER_BLOCK: u64 = 7;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q1PromptPrefillProfileReceipt {
    pub expected_blocks: u64,
    pub recorded_blocks: u64,
    pub event_record_count: u64,
    pub attention_input_device_ns: u64,
    pub linear_attention_input_device_ns: u64,
    pub full_attention_input_device_ns: u64,
    pub attention_core_device_ns: u64,
    pub linear_attention_core_device_ns: u64,
    pub full_attention_core_device_ns: u64,
    pub attention_output_device_ns: u64,
    pub linear_attention_output_device_ns: u64,
    pub full_attention_output_device_ns: u64,
    pub residual_norm_device_ns: u64,
    pub linear_residual_norm_device_ns: u64,
    pub full_residual_norm_device_ns: u64,
    pub ffn_gate_up_device_ns: u64,
    pub linear_ffn_gate_up_device_ns: u64,
    pub full_ffn_gate_up_device_ns: u64,
    pub ffn_down_residual_device_ns: u64,
    pub linear_ffn_down_residual_device_ns: u64,
    pub full_ffn_down_residual_device_ns: u64,
    pub linear_block_device_ns: u64,
    pub full_block_device_ns: u64,
    pub inter_block_gap_device_ns: u64,
    pub body_device_ns: u64,
    pub activated_down_static_tile8_requested: bool,
    pub activated_down_static_tile8_uses: u64,
    pub activated_down_static_tile8_rows: u64,
    pub prompt_q8_down_tile4_requested: bool,
    pub prompt_q8_down_tile4_requests: u64,
    pub prompt_q8_down_tile4_uses: u64,
    pub prompt_q8_down_tile4_rows: u64,
    pub prompt_q8_down_tile4_quantize_launches: u64,
    pub prompt_q8_down_tile4_f32_projection_launches_avoided: u64,
    pub prompt_q8_down_tile4_standalone_silu_launches_avoided: u64,
}

struct PromptPrefillProfileCapture {
    stream_address: usize,
    expected_blocks: u64,
    recorded_blocks: u64,
    event_record_count: u64,
    activated_down_static_tile8_requested: bool,
    activated_down_static_tile8_uses_before: u64,
    activated_down_static_tile8_rows_before: u64,
    prompt_q8_down_tile4_requested: bool,
    prompt_q8_down_tile4_requests_before: u64,
    prompt_q8_down_tile4_uses_before: u64,
    prompt_q8_down_tile4_rows_before: u64,
    prompt_q8_down_tile4_quantize_launches_before: u64,
    prompt_q8_down_tile4_f32_projection_launches_avoided_before: u64,
    prompt_q8_down_tile4_standalone_silu_launches_avoided_before: u64,
    block_kinds: Vec<u32>,
    events: Vec<Event>,
}

struct TokenBodyLinearGraphPlan {
    token_plan_fingerprint_sha256: [u8; 32],
    stream_address: usize,
    segments: Vec<crate::graph_runtime::NativeCudaGraphExec>,
    node_count: u64,
}

struct TokenBodyWholeGraphPlan {
    token_plan_fingerprint_sha256: [u8; 32],
    stream_address: usize,
    executable: crate::graph_runtime::NativeCudaGraphExec,
    row_device: DeviceAllocation,
    rows_before: u64,
    node_count: u64,
}

#[derive(Clone)]
struct SourceSelection {
    source: String,
    source_sha256: String,
    origin: &'static str,
    artifact_sha256: Option<String>,
}

pub struct ShadowCapture<'a> {
    pub directory: &'a Path,
    pub label: &'a str,
    pub reference: *const c_void,
}

static DRIVER: OnceLock<Result<DriverApi, String>> = OnceLock::new();
static RUNTIME: OnceLock<Result<RuntimeApi, String>> = OnceLock::new();
static NVRTC: OnceLock<Result<NvrtcApi, String>> = OnceLock::new();
static SOURCE_SELECTION: OnceLock<Result<SourceSelection, String>> = OnceLock::new();
static STATE: OnceLock<Mutex<Option<State>>> = OnceLock::new();

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Q1Q8FfnEventLifecycleSnapshot {
    pub deferred_completion_enabled: bool,
    pub completion_event_records: u64,
    pub handoff_completion_event_records: u64,
    pub deferred_completion_event_records_avoided: u64,
    pub stream_handoffs: u64,
    pub pending_submission: bool,
}

pub fn event_lifecycle_snapshot() -> Q1Q8FfnEventLifecycleSnapshot {
    let pending_submission = STATE
        .get()
        .and_then(|state| state.lock().ok())
        .and_then(|state| state.as_ref().map(|state| state.pending_submission))
        .unwrap_or(false);
    Q1Q8FfnEventLifecycleSnapshot {
        deferred_completion_enabled: defer_completion_event_enabled(),
        completion_event_records: COMPLETION_EVENT_RECORDS.load(Ordering::Relaxed),
        handoff_completion_event_records: HANDOFF_COMPLETION_EVENT_RECORDS.load(Ordering::Relaxed),
        deferred_completion_event_records_avoided: DEFERRED_COMPLETION_EVENT_RECORDS_AVOIDED
            .load(Ordering::Relaxed),
        stream_handoffs: STREAM_HANDOFFS.load(Ordering::Relaxed),
        pending_submission,
    }
}

pub fn body_supported() -> Result<bool, String> {
    let (_, major, minor) = device_identity(driver_api()?)?;
    Ok((major, minor) >= (6, 1))
}

// All Q1 submissions for a module execute call are synchronous on its
// calling thread. Count successful submissions, not GPU events. A snapshot
// excludes earlier calls and work on other host threads without a device sync.
#[derive(Clone, Copy, Default)]
pub struct SubmissionCounts {
    projections: u64,
    column_blocks: u64,
    attention_tiles: u64,
    direct_tiles: u64,
    online_tiles: u64,
    repacked_bytes: u64,
    mixed_blocks: u64,
    q8_direct_blocks: u64,
    cold_pages: u64,
    seal_rows: u64,
    restored_rows: u64,
    bf16_split_blocks: u64,
    split_blocks: u64,
    fused_qkv_blocks: u64,
    striped_kv_blocks: u64,
    paired_value_blocks: u64,
    warp_projection_inputs: u64,
    warp_projection_outputs: u64,
    recurrent_column_steps: u64,
    q8_head_steps: u64,
    quad_head_steps: u64,
    group: u32,
    chunk_rows: usize,
    register_merge: bool,
    warp_merge: bool,
    cache_query: bool,
    chunk_softmax: bool,
}

thread_local! {
    static SUBMISSIONS: std::cell::Cell<SubmissionCounts> =
        std::cell::Cell::new(SubmissionCounts::default());
}

impl SubmissionCounts {
    pub fn snapshot() -> Self {
        SUBMISSIONS.with(|v| v.get())
    }

    #[inline]
    fn record(f: impl FnOnce(&mut Self)) {
        SUBMISSIONS.with(|v| {
            let mut counts = v.get();
            f(&mut counts);
            v.set(counts);
        });
    }

    pub fn since(self, initial: Self) -> Value {
        let splits = self.split_blocks.saturating_sub(initial.split_blocks);
        let mut paths = json!({
            "schema_version": "lokai.q1.executed_paths.v1",
            "counter_scope": "current_call",
            "bf16_projections": self.projections.saturating_sub(initial.projections),
            "linear_column_blocks": self.column_blocks.saturating_sub(initial.column_blocks),
            "attention_tiles": self.attention_tiles.saturating_sub(initial.attention_tiles),
            "split_blocks": splits,
            "fused_qkv_blocks": self.fused_qkv_blocks.saturating_sub(initial.fused_qkv_blocks),
            "striped_kv_blocks": self.striped_kv_blocks.saturating_sub(initial.striped_kv_blocks),
            "paired_value_blocks": self.paired_value_blocks.saturating_sub(initial.paired_value_blocks),
            "warp_projection_inputs": self.warp_projection_inputs.saturating_sub(initial.warp_projection_inputs),
            "warp_projection_outputs": self.warp_projection_outputs.saturating_sub(initial.warp_projection_outputs),
            "recurrent_column_steps": self.recurrent_column_steps.saturating_sub(initial.recurrent_column_steps),
            "q8_head_steps": self.q8_head_steps.saturating_sub(initial.q8_head_steps),
            "quad_head_steps": self.quad_head_steps.saturating_sub(initial.quad_head_steps),
            "bf16_split_blocks": self.bf16_split_blocks.saturating_sub(initial.bf16_split_blocks),
            "direct_kv_tiles": self.direct_tiles.saturating_sub(initial.direct_tiles),
            "online_tiles": self.online_tiles.saturating_sub(initial.online_tiles),
            "packed_kv_bytes": self.repacked_bytes.saturating_sub(initial.repacked_bytes),
            "q8_prefix_blocks": self.mixed_blocks.saturating_sub(initial.mixed_blocks),
            "q8_direct_blocks": self.q8_direct_blocks.saturating_sub(initial.q8_direct_blocks),
            "q8_prefix_pages": self.cold_pages.saturating_sub(initial.cold_pages),
            "q8_sealed_rows": self.seal_rows.saturating_sub(initial.seal_rows),
            "q8_expanded_rows": self.restored_rows.saturating_sub(initial.restored_rows),
        });
        if splits != 0 {
            paths["query_group"] = json!(self.group);
            paths["source_chunk_rows"] = json!(self.chunk_rows);
            paths["register_merge"] = json!(self.register_merge);
            paths["warp_merge"] = json!(self.warp_merge);
            paths["cache_query"] = json!(self.cache_query);
            paths["chunk_softmax"] = json!(self.chunk_softmax);
        }
        paths
    }
}

pub fn report() -> Value {
    let source = source_selection();
    let ptx_cache = crate::nvrtc_ptx_cache::snapshot();
    let prompt_q8_scratch_allocated = STATE
        .get()
        .and_then(|state| state.lock().ok())
        .and_then(|state| {
            state
                .as_ref()
                .map(|state| state.prompt_q8_scratch.is_some())
        })
        .unwrap_or(false);
    let prompt_q8_down_scratch_allocated = STATE
        .get()
        .and_then(|state| state.lock().ok())
        .and_then(|state| {
            state
                .as_ref()
                .map(|state| state.prompt_q8_down_scratch.is_some())
        })
        .unwrap_or(false);
    let (q8_norm_threads, warp_ffn, packed_head) = STATE
        .get()
        .and_then(|state| state.lock().ok())
        .and_then(|state| state.as_ref().map(|s| (s.q8_norm_threads, s.warp_ffn, s.packed_head)))
        .unwrap_or_default();
    let active_token_body_policy_flags = STATE
        .get()
        .and_then(|state| state.lock().ok())
        .and_then(|state| {
            state
                .as_ref()
                .and_then(|state| state.token_body_policy_flags)
        })
        .unwrap_or(0);
    let active_token_body_policy = match active_token_body_policy_flags {
        0 => "none",
        Q1_TOKEN_BODY_EXECUTION_POLICY_LINEAR_GRAPH => "linear_segments",
        Q1_TOKEN_BODY_EXECUTION_POLICY_WHOLE_GRAPH => "whole_body",
        _ => "unsupported",
    };
    let mut report = json!({
        "owner": "lokai_backend_cuda",
        "pairs": PAIRS.load(Ordering::Relaxed),
        "downs": DOWNS.load(Ordering::Relaxed),
        "bodies": BODIES.load(Ordering::Relaxed),
        "grouped_projections": GROUPED_PROJECTIONS.load(Ordering::Relaxed),
        "exact_grouped_f32_projections": EXACT_GROUPED_F32_PROJECTIONS.load(Ordering::Relaxed),
        "hardware_skips": HARDWARE_SKIPS.load(Ordering::Relaxed),
        "fails": FAILS.load(Ordering::Relaxed),
        "allocations": ALLOCATIONS.load(Ordering::Relaxed),
        "stream_handoffs": STREAM_HANDOFFS.load(Ordering::Relaxed),
        "idle_stream_releases": IDLE_STREAM_RELEASES.load(Ordering::Relaxed),
        "idle_stream_rebinds": IDLE_STREAM_REBINDS.load(Ordering::Relaxed),
        "completion_event_records": COMPLETION_EVENT_RECORDS.load(Ordering::Relaxed),
        "handoff_completion_event_records": HANDOFF_COMPLETION_EVENT_RECORDS.load(Ordering::Relaxed),
        "deferred_completion_event_records_avoided": DEFERRED_COMPLETION_EVENT_RECORDS_AVOIDED.load(Ordering::Relaxed),
        "deferred_completion_enabled": defer_completion_event_enabled(),
        "shadow_samples": SHADOW_SAMPLES.load(Ordering::Relaxed),
        "linear_state_creates": LINEAR_STATE_CREATES.load(Ordering::Relaxed),
        "linear_executions": LINEAR_EXECUTIONS.load(Ordering::Relaxed),
        "linear_state_destroys": LINEAR_STATE_DESTROYS.load(Ordering::Relaxed),
        "linear_block_executions": LINEAR_BLOCK_EXECUTIONS.load(Ordering::Relaxed),
        "full_block_executions": FULL_BLOCK_EXECUTIONS.load(Ordering::Relaxed),
        "token_body_executions": TOKEN_BODY_EXECUTIONS.load(Ordering::Relaxed),
        "exact_prefill_token_body_executions": EXACT_PREFILL_TOKEN_BODY_EXECUTIONS.load(Ordering::Relaxed),
        "exact_prefill_ffn_bodies": EXACT_PREFILL_FFN_BODIES.load(Ordering::Relaxed),
        "exact_prefill_activated_down_static_tile8": {
            "enabled": exact_prefill_activated_down_static_tile8_enabled(),
            "requests": EXACT_PREFILL_ACTIVATED_DOWN_TILE8_REQUESTS.load(Ordering::Relaxed),
            "uses": EXACT_PREFILL_ACTIVATED_DOWN_TILE8_USES.load(Ordering::Relaxed),
            "rows": EXACT_PREFILL_ACTIVATED_DOWN_TILE8_ROWS.load(Ordering::Relaxed),
        },
        "token_body_linear_graph_captures": TOKEN_BODY_LINEAR_GRAPH_CAPTURES.load(Ordering::Relaxed),
        "token_body_linear_graph_launches": TOKEN_BODY_LINEAR_GRAPH_LAUNCHES.load(Ordering::Relaxed),
        "token_body_linear_graph_nodes": TOKEN_BODY_LINEAR_GRAPH_NODES.load(Ordering::Relaxed),
        "token_body_whole_graph_captures": TOKEN_BODY_WHOLE_GRAPH_CAPTURES.load(Ordering::Relaxed),
        "token_body_whole_graph_launches": TOKEN_BODY_WHOLE_GRAPH_LAUNCHES.load(Ordering::Relaxed),
        "token_body_whole_graph_nodes": TOKEN_BODY_WHOLE_GRAPH_NODES.load(Ordering::Relaxed),
        "token_body_graph_idle_retires": TOKEN_BODY_GRAPH_IDLE_RETIRES.load(Ordering::Relaxed),
        "token_executions": TOKEN_EXECUTIONS.load(Ordering::Relaxed),
        "scratch_bytes": SCRATCH_BYTES,
        "source_origin": source.as_ref().map(|value| value.origin).unwrap_or("selection_failed"),
        "source_sha256": source.as_ref().map(|value| value.source_sha256.as_str()).unwrap_or(""),
        "source_pack_artifact_sha256": source.as_ref().ok().and_then(|value| value.artifact_sha256.as_deref()),
        "source_selection_error": source.as_ref().err(),
        "ptx_disk_cache": ptx_cache,
        "compute": "Q1_group128_weights_Q8_block32_activations_F32_accumulation"
    });
    if let Some(object) = report.as_object_mut() {
        let prompt_bf16 = STATE.get().and_then(|state| state.lock().ok());
        object.insert(
            "prompt_linear_columns".into(),
            json!({"requested":prompt_linear_columns_requested(),"uses":PROMPT_LINEAR_COLUMNS.load(Ordering::Relaxed),"minimum_rows":3}),
        );
        object.insert(
            "prompt_bf16_gemm".into(),
            prompt_bf16::receipt(
                prompt_bf16
                    .as_deref()
                    .and_then(Option::as_ref)
                    .and_then(|state| state.prompt_bf16.as_ref()),
            ),
        );
        if let Some(tiled) = prompt_bf16
            .as_deref()
            .and_then(Option::as_ref)
            .and_then(|s| s.tiled_attention.as_ref())
        {
            object.insert("prompt_tiled_attention".into(), tiled.receipt());
        }
        let split_schedule = prompt_bf16.as_deref().and_then(Option::as_ref)
            .map(|s| s.split_schedule).unwrap_or_default();
        let split_bytes = prompt_bf16.as_deref().and_then(Option::as_ref)
            .and_then(|s| s.decode_split_source_workspace.as_ref()).map_or(0, |a| a.bytes);
        drop(prompt_bf16);
        object.insert(
            "prompt_q8_gate_up_tile4".into(),
            json!({
                "enabled": prompt_q8_gate_up_tile4_enabled(),
                "scratch_allocated": prompt_q8_scratch_allocated,
                "scratch_bytes": if prompt_q8_scratch_allocated { PROMPT_Q8_SCRATCH_BYTES } else { 0 },
                "requests": PROMPT_Q8_GATE_UP_REQUESTS.load(Ordering::Relaxed),
                "uses": PROMPT_Q8_GATE_UP_USES.load(Ordering::Relaxed),
                "rows": PROMPT_Q8_GATE_UP_ROWS.load(Ordering::Relaxed),
                "quantize_launches": PROMPT_Q8_GATE_UP_QUANTIZE_LAUNCHES.load(Ordering::Relaxed),
                "f32_projection_launches_avoided": PROMPT_Q8_GATE_UP_F32_LAUNCHES_AVOIDED.load(Ordering::Relaxed),
            }),
        );
        object.insert(
            "prompt_q8_attention_input_tile4".into(),
            json!({
                "enabled": prompt_q8_attention_input_tile4_enabled(),
                "scratch_allocated": prompt_q8_scratch_allocated,
                "scratch_bytes": if prompt_q8_scratch_allocated { PROMPT_Q8_SCRATCH_BYTES } else { 0 },
                "requests": PROMPT_Q8_ATTENTION_INPUT_REQUESTS.load(Ordering::Relaxed),
                "uses": PROMPT_Q8_ATTENTION_INPUT_USES.load(Ordering::Relaxed),
                "rows": PROMPT_Q8_ATTENTION_INPUT_ROWS.load(Ordering::Relaxed),
                "quantize_launches": PROMPT_Q8_ATTENTION_INPUT_QUANTIZE_LAUNCHES.load(Ordering::Relaxed),
                "f32_projection_launches_avoided": PROMPT_Q8_ATTENTION_INPUT_F32_LAUNCHES_AVOIDED.load(Ordering::Relaxed),
            }),
        );
        object.insert(
            "prompt_attention_output_tile8".into(),
            json!({
                "enabled": prompt_attention_output_tile8_enabled(),
                "scratch_allocated": false,
                "scratch_bytes": 0,
                "requests": PROMPT_ATTENTION_OUTPUT_TILE8_REQUESTS.load(Ordering::Relaxed),
                "uses": PROMPT_ATTENTION_OUTPUT_TILE8_USES.load(Ordering::Relaxed),
                "rows": PROMPT_ATTENTION_OUTPUT_TILE8_ROWS.load(Ordering::Relaxed),
                "generic_f32_projection_launches_avoided": PROMPT_ATTENTION_OUTPUT_TILE8_GENERIC_F32_LAUNCHES_AVOIDED.load(Ordering::Relaxed),
            }),
        );
        let prompt_attention_provider_bound = STATE
            .get()
            .and_then(|state| state.lock().ok())
            .and_then(|state| {
                state
                    .as_ref()
                    .map(|state| state.prompt_attention_kernels.is_some())
            })
            .unwrap_or(false);
        let prompt_attention_provider_requested = prompt_segmented_full_attention_gqa2_requested();
        object.insert(
            "prompt_segmented_full_attention_gqa2".into(),
            json!({
                "requested": prompt_attention_provider_requested,
                "enabled": prompt_attention_provider_requested && prompt_attention_provider_bound,
                "provider_bound": prompt_attention_provider_bound,
                "requests": PROMPT_SEGMENTED_FULL_ATTENTION_REQUESTS.load(Ordering::Relaxed),
                "uses": PROMPT_SEGMENTED_FULL_ATTENTION_USES.load(Ordering::Relaxed),
                "rows": PROMPT_SEGMENTED_FULL_ATTENTION_ROWS.load(Ordering::Relaxed),
                "kernel_launches": PROMPT_SEGMENTED_FULL_ATTENTION_LAUNCHES.load(Ordering::Relaxed),
                "attention_group_heads": 2,
                "query_rows_per_block": 1,
                "minimum_context_rows": PROMPT_SEGMENTED_FULL_ATTENTION_GQA2_MINIMUM_CONTEXT_ROWS,
                "numeric_policy": "cuda_expf_source_order",
            }),
        );
        object.insert(
            "prompt_q8_down_tile4".into(),
            json!({
                "enabled": prompt_q8_down_tile4_enabled(),
                "scratch_allocated": prompt_q8_down_scratch_allocated,
                "scratch_bytes": if prompt_q8_down_scratch_allocated { PROMPT_Q8_DOWN_SCRATCH_BYTES } else { 0 },
                "requests": PROMPT_Q8_DOWN_REQUESTS.load(Ordering::Relaxed),
                "uses": PROMPT_Q8_DOWN_USES.load(Ordering::Relaxed),
                "rows": PROMPT_Q8_DOWN_ROWS.load(Ordering::Relaxed),
                "quantize_launches": PROMPT_Q8_DOWN_QUANTIZE_LAUNCHES.load(Ordering::Relaxed),
                "f32_projection_launches_avoided": PROMPT_Q8_DOWN_F32_LAUNCHES_AVOIDED.load(Ordering::Relaxed),
                "standalone_silu_launches_avoided": PROMPT_Q8_DOWN_SILU_LAUNCHES_AVOIDED.load(Ordering::Relaxed),
            }),
        );
        object.insert(
            "projection_q8_scratch_bytes".into(),
            ((Q1_SCRATCH_BYTES + SCALE_SCRATCH_BYTES) as u64).into(),
        );
        object.insert(
            "row_set_paired_ffn".into(),
            json!({
                "enabled": row_set_paired_ffn_enabled(),
                "scratch_bytes": ROW_SET_Q8_SCRATCH_BYTES,
                "requests": ROW_SET_PAIRED_FFN_REQUESTS.load(Ordering::Relaxed),
                "uses": ROW_SET_PAIRED_FFN_USES.load(Ordering::Relaxed),
                "pair_launches": ROW_SET_PAIRED_FFN_PAIR_LAUNCHES.load(Ordering::Relaxed),
                "down_launches": ROW_SET_PAIRED_FFN_DOWN_LAUNCHES.load(Ordering::Relaxed),
                "projection_launches_avoided": ROW_SET_PAIRED_FFN_PROJECTION_LAUNCHES_AVOIDED.load(Ordering::Relaxed),
            }),
        );
        object.insert(
            "row_set_group4_ffn".into(),
            json!({
                "enabled": row_set_group4_ffn_enabled(),
                "requests": ROW_SET_GROUP4_FFN_REQUESTS.load(Ordering::Relaxed),
                "uses": ROW_SET_GROUP4_FFN_USES.load(Ordering::Relaxed),
                "pair_launches": ROW_SET_GROUP4_FFN_PAIR_LAUNCHES.load(Ordering::Relaxed),
                "down_launches": ROW_SET_GROUP4_FFN_DOWN_LAUNCHES.load(Ordering::Relaxed),
                "quantize_launches": ROW_SET_GROUP4_FFN_QUANTIZE_LAUNCHES.load(Ordering::Relaxed),
                "quantize_launches_avoided": ROW_SET_GROUP4_FFN_QUANTIZE_LAUNCHES_AVOIDED.load(Ordering::Relaxed),
                "projection_launches_avoided": ROW_SET_GROUP4_FFN_PROJECTION_LAUNCHES_AVOIDED.load(Ordering::Relaxed),
            }),
        );
        object.insert(
            "flat_grouped_projection".into(),
            json!({
                "enabled": flat_grouped_projection_enabled(),
                "requests": FLAT_GROUPED_PROJECTION_REQUESTS.load(Ordering::Relaxed),
                "uses": FLAT_GROUPED_PROJECTION_USES.load(Ordering::Relaxed),
                "logical_rows": FLAT_GROUPED_PROJECTION_LOGICAL_ROWS.load(Ordering::Relaxed),
                "rectangular_rows": FLAT_GROUPED_PROJECTION_RECTANGULAR_ROWS.load(Ordering::Relaxed),
                "rows_avoided": FLAT_GROUPED_PROJECTION_ROWS_AVOIDED.load(Ordering::Relaxed),
            }),
        );
        object.insert(
            "flat_grouped_f32_projection".into(),
            json!({
                "enabled": flat_grouped_f32_projection_enabled(),
                "requests": FLAT_GROUPED_F32_PROJECTION_REQUESTS.load(Ordering::Relaxed),
                "uses": FLAT_GROUPED_F32_PROJECTION_USES.load(Ordering::Relaxed),
                "logical_rows": FLAT_GROUPED_F32_PROJECTION_LOGICAL_ROWS.load(Ordering::Relaxed),
                "rectangular_rows": FLAT_GROUPED_F32_PROJECTION_RECTANGULAR_ROWS.load(Ordering::Relaxed),
                "rows_avoided": FLAT_GROUPED_F32_PROJECTION_ROWS_AVOIDED.load(Ordering::Relaxed),
            }),
        );
        object.insert(
            "flat_row_pair_f32_projection".into(),
            json!({
                "enabled": flat_row_pair_f32_projection_enabled(),
                "requests": FLAT_ROW_PAIR_F32_PROJECTION_REQUESTS.load(Ordering::Relaxed),
                "uses": FLAT_ROW_PAIR_F32_PROJECTION_USES.load(Ordering::Relaxed),
                "logical_rows": FLAT_ROW_PAIR_F32_PROJECTION_LOGICAL_ROWS.load(Ordering::Relaxed),
                "warps_avoided": FLAT_ROW_PAIR_F32_PROJECTION_WARPS_AVOIDED.load(Ordering::Relaxed),
            }),
        );
        object.insert(
            "chunked_q8_attention_input".into(),
            json!({
                "enabled": chunked_q8_attention_input_enabled(),
                "requests": CHUNKED_Q8_ATTENTION_INPUT_REQUESTS.load(Ordering::Relaxed),
                "uses": CHUNKED_Q8_ATTENTION_INPUT_USES.load(Ordering::Relaxed),
                "logical_rows": CHUNKED_Q8_ATTENTION_INPUT_LOGICAL_ROWS.load(Ordering::Relaxed),
            }),
        );
        object.insert(
            "chunked_q8_attention_output".into(),
            json!({
                "enabled": chunked_q8_attention_output_enabled(),
                "requests": CHUNKED_Q8_ATTENTION_OUTPUT_REQUESTS.load(Ordering::Relaxed),
                "uses": CHUNKED_Q8_ATTENTION_OUTPUT_USES.load(Ordering::Relaxed),
                "logical_rows": CHUNKED_Q8_ATTENTION_OUTPUT_LOGICAL_ROWS.load(Ordering::Relaxed),
            }),
        );
        object.insert(
            "chunked_q8_attention_packed_factors".into(),
            json!({
                "enabled": chunked_q8_attention_packed_factors_enabled(),
                "input_requests": CHUNKED_Q8_ATTENTION_PACKED_INPUT_REQUESTS.load(Ordering::Relaxed),
                "input_uses": CHUNKED_Q8_ATTENTION_PACKED_INPUT_USES.load(Ordering::Relaxed),
                "output_requests": CHUNKED_Q8_ATTENTION_PACKED_OUTPUT_REQUESTS.load(Ordering::Relaxed),
                "output_uses": CHUNKED_Q8_ATTENTION_PACKED_OUTPUT_USES.load(Ordering::Relaxed),
            }),
        );
        object.insert(
            "chunked_q8_attention_vector_activation".into(),
            json!({
                "enabled": chunked_q8_attention_vector_activation_enabled(),
                "input_requests": CHUNKED_Q8_ATTENTION_VECTOR_INPUT_REQUESTS.load(Ordering::Relaxed),
                "input_uses": CHUNKED_Q8_ATTENTION_VECTOR_INPUT_USES.load(Ordering::Relaxed),
                "output_requests": CHUNKED_Q8_ATTENTION_VECTOR_OUTPUT_REQUESTS.load(Ordering::Relaxed),
                "output_uses": CHUNKED_Q8_ATTENTION_VECTOR_OUTPUT_USES.load(Ordering::Relaxed),
            }),
        );
        object.insert(
            "chunked_q8_attention_occupancy10".into(),
            json!({
                "enabled": chunked_q8_attention_occupancy10_enabled(),
                "input_requests": CHUNKED_Q8_ATTENTION_OCCUPANCY10_INPUT_REQUESTS.load(Ordering::Relaxed),
                "input_uses": CHUNKED_Q8_ATTENTION_OCCUPANCY10_INPUT_USES.load(Ordering::Relaxed),
                "output_requests": CHUNKED_Q8_ATTENTION_OCCUPANCY10_OUTPUT_REQUESTS.load(Ordering::Relaxed),
                "output_uses": CHUNKED_Q8_ATTENTION_OCCUPANCY10_OUTPUT_USES.load(Ordering::Relaxed),
            }),
        );
        object.insert(
            "static_attention_input".into(),
            json!({
                "enabled": static_attention_input_enabled(),
                "requests": STATIC_ATTENTION_INPUT_REQUESTS.load(Ordering::Relaxed),
                "linear_uses": STATIC_ATTENTION_INPUT_LINEAR_USES.load(Ordering::Relaxed),
                "full_uses": STATIC_ATTENTION_INPUT_FULL_USES.load(Ordering::Relaxed),
                "generic_row_lookups_avoided": STATIC_ATTENTION_INPUT_GENERIC_LOOKUPS_AVOIDED.load(Ordering::Relaxed),
                "impossible_tail_branches_avoided": STATIC_ATTENTION_INPUT_TAIL_BRANCHES_AVOIDED.load(Ordering::Relaxed),
            }),
        );
        object.insert(
            "fused_ffn_norm_q8".into(),
            json!({
                "enabled": fused_ffn_norm_q8_enabled(),
                "block_threads": q8_norm_threads,
                "requests": FUSED_FFN_NORM_Q8_REQUESTS.load(Ordering::Relaxed),
                "uses": FUSED_FFN_NORM_Q8_USES.load(Ordering::Relaxed),
                "quantizer_launches_avoided": FUSED_FFN_NORM_Q8_QUANTIZER_LAUNCHES_AVOIDED.load(Ordering::Relaxed),
            }),
        );
        object.insert(
            "fused_attention_norm_q8".into(),
            json!({
                "enabled": fused_attention_norm_q8_enabled(),
                "block_threads": q8_norm_threads,
                "requests": FUSED_ATTENTION_NORM_Q8_REQUESTS.load(Ordering::Relaxed),
                "uses": FUSED_ATTENTION_NORM_Q8_USES.load(Ordering::Relaxed),
                "quantizer_launches_avoided": FUSED_ATTENTION_NORM_Q8_QUANTIZER_LAUNCHES_AVOIDED.load(Ordering::Relaxed),
            }),
        );
        object.insert(
            "fused_linear_recurrent_update_output".into(),
            json!({
                "enabled": fused_linear_recurrent_update_output_enabled(),
                "requests": FUSED_LINEAR_RECURRENT_REQUESTS.load(Ordering::Relaxed),
                "uses": FUSED_LINEAR_RECURRENT_USES.load(Ordering::Relaxed),
                "state_passes_avoided": FUSED_LINEAR_RECURRENT_STATE_PASSES_AVOIDED.load(Ordering::Relaxed),
            }),
        );
        object.insert(
            "shared_qk_linear_recurrent".into(),
            json!({
                "enabled": shared_qk_linear_recurrent_enabled(),
                "requests": SHARED_QK_LINEAR_RECURRENT_REQUESTS.load(Ordering::Relaxed),
                "uses": SHARED_QK_LINEAR_RECURRENT_USES.load(Ordering::Relaxed),
                "logical_qk_lane_loads_avoided": SHARED_QK_LINEAR_RECURRENT_LANE_LOADS_AVOIDED.load(Ordering::Relaxed),
            }),
        );
        object.insert(
            "shared_qk_update_output_linear_recurrent".into(),
            json!({
                "enabled": shared_qk_update_output_enabled(),
                "requests": SHARED_QK_UPDATE_OUTPUT_REQUESTS.load(Ordering::Relaxed),
                "uses": SHARED_QK_UPDATE_OUTPUT_USES.load(Ordering::Relaxed),
                "state_passes_avoided": SHARED_QK_UPDATE_OUTPUT_STATE_PASSES_AVOIDED.load(Ordering::Relaxed),
                "logical_qk_lane_loads_avoided": SHARED_QK_UPDATE_OUTPUT_LANE_LOADS_AVOIDED.load(Ordering::Relaxed),
            }),
        );
        object.insert(
            "parallel_state_linear_recurrent".into(),
            json!({
                "enabled": parallel_state_linear_recurrent_enabled(),
                "requests": PARALLEL_STATE_RECURRENT_REQUESTS.load(Ordering::Relaxed),
                "uses": PARALLEL_STATE_RECURRENT_USES.load(Ordering::Relaxed),
                "state_cell_updates": PARALLEL_STATE_RECURRENT_CELL_UPDATES.load(Ordering::Relaxed),
            }),
        );
        object.insert(
            "output_head_q8_candidate_repair".into(),
            json!({
                "enabled": output_head_q8_candidate_repair_enabled(),
                "packed_head_bound": packed_head,
                "requests": OUTPUT_HEAD_Q8_CANDIDATE_REPAIR_REQUESTS.load(Ordering::Relaxed),
                "uses": OUTPUT_HEAD_Q8_CANDIDATE_REPAIR_USES.load(Ordering::Relaxed),
                "candidate_rows_repaired": OUTPUT_HEAD_Q8_CANDIDATE_ROWS_REPAIRED.load(Ordering::Relaxed),
            }),
        );
        object.insert(
            "cooperative_split64_linear_recurrent".into(),
            json!({
                "enabled": cooperative_split64_linear_recurrent_enabled(),
                "requests": COOPERATIVE_SPLIT64_RECURRENT_REQUESTS.load(Ordering::Relaxed),
                "uses": COOPERATIVE_SPLIT64_RECURRENT_USES.load(Ordering::Relaxed),
                "blocks_per_multiprocessor": COOPERATIVE_SPLIT64_BLOCKS_PER_SM.load(Ordering::Relaxed),
                "multiprocessor_count": COOPERATIVE_SPLIT64_SM_COUNT.load(Ordering::Relaxed),
            }),
        );
        object.insert(
            "rendezvous_split64_linear_recurrent".into(),
            json!({
                "enabled": rendezvous_split64_linear_recurrent_enabled(),
                "requests": RENDEZVOUS_SPLIT64_RECURRENT_REQUESTS.load(Ordering::Relaxed),
                "uses": RENDEZVOUS_SPLIT64_RECURRENT_USES.load(Ordering::Relaxed),
                "blocks_per_multiprocessor": RENDEZVOUS_SPLIT64_BLOCKS_PER_SM.load(Ordering::Relaxed),
                "multiprocessor_count": RENDEZVOUS_SPLIT64_SM_COUNT.load(Ordering::Relaxed),
            }),
        );
        object.insert(
            "shared_q_linear_recurrent".into(),
            json!({
                "enabled": shared_q_linear_recurrent_enabled(),
                "requests": SHARED_Q_LINEAR_RECURRENT_REQUESTS.load(Ordering::Relaxed),
                "uses": SHARED_Q_LINEAR_RECURRENT_USES.load(Ordering::Relaxed),
                "logical_q_lane_loads_avoided": SHARED_Q_LINEAR_RECURRENT_LANE_LOADS_AVOIDED.load(Ordering::Relaxed),
            }),
        );
        object.insert(
            "shared_k_linear_recurrent".into(),
            json!({
                "enabled": shared_k_linear_recurrent_enabled(),
                "requests": SHARED_K_LINEAR_RECURRENT_REQUESTS.load(Ordering::Relaxed),
                "uses": SHARED_K_LINEAR_RECURRENT_USES.load(Ordering::Relaxed),
                "logical_k_lane_loads_avoided": SHARED_K_LINEAR_RECURRENT_LANE_LOADS_AVOIDED.load(Ordering::Relaxed),
            }),
        );
        object.insert(
            "full_append_kv_parallel".into(),
            json!({
                "enabled": full_append_kv_parallel_enabled(),
                "requests": FULL_APPEND_KV_PARALLEL_REQUESTS.load(Ordering::Relaxed),
                "uses": FULL_APPEND_KV_PARALLEL_USES.load(Ordering::Relaxed),
            }),
        );
        object.insert(
            "q1_q8_split_k4".into(),
            json!({
                "pair_enabled": q1_q8_split_k4_pair_enabled(),
                "pair_requests": Q1_Q8_SPLIT_K4_PAIR_REQUESTS.load(Ordering::Relaxed),
                "pair_uses": Q1_Q8_SPLIT_K4_PAIR_USES.load(Ordering::Relaxed),
                "down_enabled": q1_q8_split_k4_down_enabled(),
                "down_requests": Q1_Q8_SPLIT_K4_DOWN_REQUESTS.load(Ordering::Relaxed),
                "down_uses": Q1_Q8_SPLIT_K4_DOWN_USES.load(Ordering::Relaxed),
            }),
        );
        object.insert(
            "q1_q8_split_k4_packed_factors".into(),
            json!({
                "enabled": q1_q8_split_k4_packed_factors_enabled(),
                "pair_requests": Q1_Q8_PACKED_FACTORS_PAIR_REQUESTS.load(Ordering::Relaxed),
                "pair_uses": Q1_Q8_PACKED_FACTORS_PAIR_USES.load(Ordering::Relaxed),
                "down_requests": Q1_Q8_PACKED_FACTORS_DOWN_REQUESTS.load(Ordering::Relaxed),
                "down_uses": Q1_Q8_PACKED_FACTORS_DOWN_USES.load(Ordering::Relaxed),
            }),
        );
        object.insert(
            "q1_q8_split_k4_vector_activation".into(),
            json!({
                "enabled": q1_q8_split_k4_vector_activation_enabled(),
                "warp_row_bound": warp_ffn,
                "pair_requests": Q1_Q8_VECTOR_ACTIVATION_PAIR_REQUESTS.load(Ordering::Relaxed),
                "pair_uses": Q1_Q8_VECTOR_ACTIVATION_PAIR_USES.load(Ordering::Relaxed),
                "down_requests": Q1_Q8_VECTOR_ACTIVATION_DOWN_REQUESTS.load(Ordering::Relaxed),
                "down_uses": Q1_Q8_VECTOR_ACTIVATION_DOWN_USES.load(Ordering::Relaxed),
            }),
        );
        object.insert(
            "q1_q8_split_k4_pair_occupancy12".into(),
            json!({
                "enabled": q1_q8_split_k4_pair_occupancy12_enabled(),
                "requests": Q1_Q8_PAIR_OCCUPANCY12_REQUESTS.load(Ordering::Relaxed),
                "uses": Q1_Q8_PAIR_OCCUPANCY12_USES.load(Ordering::Relaxed),
            }),
        );
        object.insert(
            "full_query_parallel".into(),
            json!({
                "enabled": full_query_parallel_enabled(),
                "requests": FULL_QUERY_PARALLEL_REQUESTS.load(Ordering::Relaxed),
                "uses": FULL_QUERY_PARALLEL_USES.load(Ordering::Relaxed),
            }),
        );
        object.insert(
            "prompt_prefill".into(),
            json!({
                "calls": PROMPT_PREFILL_CALLS.load(Ordering::Relaxed),
                "rows": PROMPT_PREFILL_ROWS.load(Ordering::Relaxed),
            }),
        );
        object.insert(
            "decode_split_source_attention".into(),
            json!({
                "requested": decode_split_source_attention_requested(),
                "enabled": decode_split_source_attention_requested()
                    && state_architecture_is_decode_split_source_admitted(),
                "requests": DECODE_SPLIT_SOURCE_ATTENTION_REQUESTS.load(Ordering::Relaxed),
                "uses": DECODE_SPLIT_SOURCE_ATTENTION_USES.load(Ordering::Relaxed),
                "context_rows": DECODE_SPLIT_SOURCE_ATTENTION_ROWS.load(Ordering::Relaxed),
                "kernel_launches": DECODE_SPLIT_SOURCE_ATTENTION_LAUNCHES.load(Ordering::Relaxed),
                "source_chunk_rows": decode_split_source_attention_chunk_rows(),
                "maximum_chunks": DECODE_SPLIT_SOURCE_ATTENTION_MAX_CHUNKS,
                "group_size": split_schedule.heads_per_cta(),
                "register_merge": split_schedule.register_merge,
                "chunk_softmax": split_schedule.chunk_softmax,
                "fused_qkv_requested": split_schedule.fused_qkv,
                "striped_kv": split_schedule.striped_kv,
                "workspace_bytes": split_bytes,
                "maximum_workspace_bytes": split_source_bytes(DECODE_SPLIT_SOURCE_ATTENTION_MAX_CHUNKS),
                "minimum_context_rows": DECODE_SPLIT_SOURCE_ATTENTION_MINIMUM_CONTEXT_ROWS,
                "numeric_policy": if split_schedule.chunk_softmax {
                    "f64_query_norm_cuda_expf_chunk_max_warp_sum"
                } else {
                    "f64_query_norm_cuda_expf_split_online_softmax"
                },
                "graph_policy_compatible": decode_dynamic_attention_policy_admitted(
                    active_token_body_policy_flags,
                ),
                "graph_policy_active": active_token_body_policy_flags
                    == Q1_TOKEN_BODY_EXECUTION_POLICY_LINEAR_GRAPH,
                "active_graph_policy": active_token_body_policy,
                "compatible_graph_policy": "linear_segments_only",
            }),
        );
        object.insert(
            "decode_segmented_full_attention_gqa2".into(),
            json!({
                "requested": decode_segmented_full_attention_gqa2_requested(),
                "enabled": decode_segmented_full_attention_gqa2_requested()
                    && state_architecture_is_decode_segmented_admitted(),
                "requests": DECODE_SEGMENTED_FULL_ATTENTION_REQUESTS.load(Ordering::Relaxed),
                "uses": DECODE_SEGMENTED_FULL_ATTENTION_USES.load(Ordering::Relaxed),
                "context_rows": DECODE_SEGMENTED_FULL_ATTENTION_ROWS.load(Ordering::Relaxed),
                "kernel_launches": DECODE_SEGMENTED_FULL_ATTENTION_LAUNCHES.load(Ordering::Relaxed),
                "attention_group_heads": 2,
                "query_rows_per_block": 1,
                "minimum_context_rows": DECODE_SEGMENTED_FULL_ATTENTION_GQA2_MINIMUM_CONTEXT_ROWS,
                "numeric_policy": "cuda_expf_online_softmax",
                "graph_policy_compatible": decode_dynamic_attention_policy_admitted(
                    active_token_body_policy_flags,
                ),
                "graph_policy_active": active_token_body_policy_flags
                    == Q1_TOKEN_BODY_EXECUTION_POLICY_LINEAR_GRAPH,
                "active_graph_policy": active_token_body_policy,
                "compatible_graph_policy": "linear_segments_only",
            }),
        );
    }
    report
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn pair(
    gate: *const u8,
    up: *const u8,
    input: *const c_void,
    output: *mut c_void,
    stream_address: usize,
    shadow: Option<ShadowCapture<'_>>,
) -> Result<u64, String> {
    let plan = plan_pair(Q1Q8PairPlanRequest {
        batch_size: 1,
        rows: Q1_Q8_FFN_INTERMEDIATE_SIZE,
        cols: Q1_Q8_FFN_HIDDEN_SIZE,
        gate_offset: 0,
        up_offset: Q1_Q8_FFN_INTERMEDIATE_SIZE,
        alpha: 1.0,
        beta: 0.0,
        activated_output: false,
    })
    .map_err(|error| format!("q1_q8_pair_plan:{error}"))?
    .ok_or_else(|| "q1_q8_pair_plan_not_applicable".to_string())?;
    execute_pair(plan, gate, up, input, output, stream_address, shadow)
        .map(|receipt| receipt.elapsed_us)
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn execute_pair(
    plan: Q1Q8FfnPlan,
    gate: *const u8,
    up: *const u8,
    input: *const c_void,
    output: *mut c_void,
    stream_address: usize,
    shadow: Option<ShadowCapture<'_>>,
) -> Result<Q1Q8FfnLaunchReceipt, String> {
    validate_plan(plan, Q1Q8FfnOperation::GateUpPair)?;
    let elapsed_us = run(
        input,
        std::ptr::null(),
        gate,
        up,
        std::ptr::null(),
        output,
        1.0,
        true,
        stream_address,
        shadow,
    )?;
    launch_receipt(plan, elapsed_us)
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn down(
    weight: *const u8,
    gate: *const c_void,
    up: *const c_void,
    residual: *const c_void,
    output: *mut c_void,
    scale: f32,
    stream_address: usize,
    shadow: Option<ShadowCapture<'_>>,
) -> Result<u64, String> {
    let plan = plan_down(Q1Q8DownPlanRequest {
        batch_size: 1,
        rows: Q1_Q8_FFN_HIDDEN_SIZE,
        cols: Q1_Q8_FFN_INTERMEDIATE_SIZE,
        scale,
    })
    .map_err(|error| format!("q1_q8_down_plan:{error}"))?
    .ok_or_else(|| "q1_q8_down_plan_not_applicable".to_string())?;
    execute_down(
        plan,
        weight,
        gate,
        up,
        residual,
        output,
        stream_address,
        shadow,
    )
    .map(|receipt| receipt.elapsed_us)
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn execute_down(
    plan: Q1Q8FfnPlan,
    weight: *const u8,
    gate: *const c_void,
    up: *const c_void,
    residual: *const c_void,
    output: *mut c_void,
    stream_address: usize,
    shadow: Option<ShadowCapture<'_>>,
) -> Result<Q1Q8FfnLaunchReceipt, String> {
    validate_plan(plan, Q1Q8FfnOperation::DownSiluResidual)?;
    let elapsed_us = run(
        gate,
        up,
        weight,
        std::ptr::null(),
        residual,
        output,
        plan.scale,
        false,
        stream_address,
        shadow,
    )?;
    launch_receipt(plan, elapsed_us)
}

/// Execute one complete FFN body beneath one backend-owned lifecycle. The
/// qualified pair and down kernels retain their exact launch order while the
/// state lock, stream handoff, and completion event span both stages.
#[allow(clippy::too_many_arguments)]
pub unsafe fn execute_body(
    gate_weight: *const u8,
    up_weight: *const u8,
    down_weight: *const u8,
    input: *const c_void,
    gate_output: *mut c_void,
    up_output: *mut c_void,
    residual: *const c_void,
    output: *mut c_void,
    scale: f32,
    stream_address: usize,
) -> Result<u64, String> {
    if gate_output.is_null() {
        return Err("q1_q8_body_gate_output_null".into());
    }
    let expected_up = unsafe {
        (gate_output as *mut u8).add(Q1_Q8_FFN_INTERMEDIATE_SIZE * size_of::<f32>()) as *mut c_void
    };
    if up_output != expected_up {
        return Err("q1_q8_body_gate_up_outputs_not_contiguous".into());
    }
    let pair_plan = plan_pair(Q1Q8PairPlanRequest {
        batch_size: 1,
        rows: Q1_Q8_FFN_INTERMEDIATE_SIZE,
        cols: Q1_Q8_FFN_HIDDEN_SIZE,
        gate_offset: 0,
        up_offset: Q1_Q8_FFN_INTERMEDIATE_SIZE,
        alpha: 1.0,
        beta: 0.0,
        activated_output: false,
    })
    .map_err(|error| format!("q1_q8_body_pair_plan:{error}"))?
    .ok_or_else(|| "q1_q8_body_pair_plan_not_applicable".to_string())?;
    let down_plan = plan_down(Q1Q8DownPlanRequest {
        batch_size: 1,
        rows: Q1_Q8_FFN_HIDDEN_SIZE,
        cols: Q1_Q8_FFN_INTERMEDIATE_SIZE,
        scale,
    })
    .map_err(|error| format!("q1_q8_body_down_plan:{error}"))?
    .ok_or_else(|| "q1_q8_body_down_plan_not_applicable".to_string())?;
    validate_plan(pair_plan, Q1Q8FfnOperation::GateUpPair)?;
    validate_plan(down_plan, Q1Q8FfnOperation::DownSiluResidual)?;
    unsafe {
        run_body(
            gate_weight,
            up_weight,
            down_weight,
            input,
            gate_output,
            up_output,
            residual,
            output,
            scale,
            stream_address,
        )
    }
}

/// Quantize one PB1 hidden row once and project it through two to four Q1
/// matrices on the caller's stream. Model-specific admission remains above
/// this backend-owned CUDA lifecycle.
#[allow(clippy::too_many_arguments)]
pub unsafe fn grouped_projection(
    weights: &[*const u8],
    output_offsets: &[u64],
    output_rows: &[u64],
    input: *const c_void,
    output: *mut c_void,
    cols: usize,
    stream_address: usize,
) -> Result<u64, String> {
    if !(2..=4).contains(&weights.len())
        || weights.len() != output_offsets.len()
        || weights.len() != output_rows.len()
    {
        return Err("q1_q8_grouped_projection_spec_shape".into());
    }
    if cols != Q1_Q8_FFN_HIDDEN_SIZE || input.is_null() || output.is_null() {
        return Err("q1_q8_grouped_projection_input_shape".into());
    }
    if weights.iter().any(|weight| weight.is_null()) || output_rows.iter().any(|rows| *rows == 0) {
        return Err("q1_q8_grouped_projection_invalid_spec".into());
    }

    let started = Instant::now();
    let driver = driver_api()?;
    let runtime = runtime_api()?;
    let (context, major, minor) = device_identity(driver)?;
    let stream = stream_address as CudaStream;
    let mut guard = STATE
        .get_or_init(|| Mutex::new(None))
        .lock()
        .map_err(|_| "q1_q8_backend_lock".to_string())?;
    if guard.is_none() {
        *guard = Some(initialize(runtime, driver, context, major, minor, stream)?);
    }
    let state = guard.as_mut().expect("state initialized above");
    if state.context != context || state.poisoned {
        return Err("q1_q8_backend_owner_or_context_changed".into());
    }
    if !state.supported {
        HARDWARE_SKIPS.fetch_add(1, Ordering::Relaxed);
        return Err("q1_q8_backend_sm61_required".into());
    }
    let result = unsafe {
        bind_stream(driver, state, stream, stream_address)
            .and_then(|_| {
                launch_grouped_projection(
                    driver,
                    state,
                    stream,
                    weights,
                    output_offsets,
                    output_rows,
                    input,
                    output,
                    cols,
                    None,
                )
            })
            .and_then(|_| finish_submission(driver, state, stream))
    };
    if let Err(error) = result {
        state.poisoned = true;
        FAILS.fetch_add(1, Ordering::Relaxed);
        return Err(error);
    }
    GROUPED_PROJECTIONS.fetch_add(1, Ordering::Relaxed);
    Ok(started.elapsed().as_micros().min(u64::MAX as u128) as u64)
}

/// Execute the exact F32-activation grouped Q1 projection used by cached PB1
/// attention. This preserves the monolithic kernel's accumulation order.
#[allow(clippy::too_many_arguments)]
pub unsafe fn grouped_projection_f32(
    weights: &[*const u8],
    output_offsets: &[u64],
    output_rows: &[u64],
    input: *const c_void,
    output: *mut c_void,
    max_rows: usize,
    cols: usize,
    alpha: f32,
    beta: f32,
    stream_address: usize,
) -> Result<u64, String> {
    if !(2..=4).contains(&weights.len())
        || weights.len() != output_offsets.len()
        || weights.len() != output_rows.len()
    {
        return Err("q1_projection_grouped_f32_spec_shape".into());
    }
    if cols != Q1_Q8_FFN_HIDDEN_SIZE
        || max_rows == 0
        || input.is_null()
        || output.is_null()
        || !alpha.is_finite()
        || !beta.is_finite()
    {
        return Err("q1_projection_grouped_f32_input_shape".into());
    }
    if weights.iter().any(|weight| weight.is_null())
        || output_rows
            .iter()
            .any(|rows| *rows == 0 || *rows > max_rows as u64)
    {
        return Err("q1_projection_grouped_f32_invalid_spec".into());
    }
    let started = Instant::now();
    let driver = driver_api()?;
    let runtime = runtime_api()?;
    let (context, major, minor) = device_identity(driver)?;
    let stream = stream_address as CudaStream;
    let mut guard = STATE
        .get_or_init(|| Mutex::new(None))
        .lock()
        .map_err(|_| "q1_projection_backend_lock".to_string())?;
    if guard.is_none() {
        *guard = Some(initialize(runtime, driver, context, major, minor, stream)?);
    }
    let state = guard.as_mut().expect("state initialized above");
    if state.context != context || state.poisoned {
        return Err("q1_projection_backend_owner_or_context_changed".into());
    }
    if !state.supported {
        HARDWARE_SKIPS.fetch_add(1, Ordering::Relaxed);
        return Err("q1_projection_backend_sm61_required".into());
    }
    let result = unsafe {
        bind_stream(driver, state, stream, stream_address)
            .and_then(|_| {
                launch_grouped_projection_f32(
                    driver,
                    state,
                    stream,
                    weights,
                    output_offsets,
                    output_rows,
                    input,
                    output,
                    max_rows,
                    cols,
                    alpha,
                    beta,
                )
            })
            .and_then(|_| finish_submission(driver, state, stream))
    };
    if let Err(error) = result {
        state.poisoned = true;
        FAILS.fetch_add(1, Ordering::Relaxed);
        return Err(error);
    }
    EXACT_GROUPED_F32_PROJECTIONS.fetch_add(1, Ordering::Relaxed);
    Ok(started.elapsed().as_micros().min(u64::MAX as u128) as u64)
}

pub unsafe fn create_linear_attention_state(
    call: &Q1LinearAttentionCreateCallV1,
) -> Result<Q1LinearAttentionStateReceipt, String> {
    if !call.is_well_formed() {
        return Err("q1_linear_attention_create_contract".into());
    }
    let started = Instant::now();
    let driver = driver_api()?;
    let runtime = runtime_api()?;
    let (context, major, minor) = device_identity(driver)?;
    let stream_address = usize::try_from(call.stream_address)
        .map_err(|_| "q1_linear_attention_create_stream_overflow".to_string())?;
    let stream = stream_address as CudaStream;
    let mut guard = STATE
        .get_or_init(|| Mutex::new(None))
        .lock()
        .map_err(|_| "q1_linear_attention_backend_lock".to_string())?;
    if guard.is_none() {
        *guard = Some(initialize(runtime, driver, context, major, minor, stream)?);
    }
    let state = guard.as_mut().expect("state initialized above");
    if state.context != context || state.poisoned {
        return Err("q1_linear_attention_backend_owner_or_context_changed".into());
    }
    if !state.supported {
        HARDWARE_SKIPS.fetch_add(1, Ordering::Relaxed);
        return Err("q1_linear_attention_backend_sm61_required".into());
    }
    unsafe { bind_stream(driver, state, stream, stream_address)? };
    // Block identity is unique within a session-owned state set, not across
    // independent sessions of the same model. Opaque handles remain the
    // process-wide identity used for execution and destruction.
    let linear_state = match call.source_memory {
        Q1_LINEAR_ATTENTION_SOURCE_HOST_CANONICAL => unsafe {
            build_linear_attention_state(runtime, call)?
        },
        Q1_LINEAR_ATTENTION_SOURCE_HOST_MLF_NATIVE => unsafe {
            build_mlf_native_linear_attention_state(runtime, call)?
        },
        Q1_LINEAR_ATTENTION_SOURCE_DEVICE_PREPARED => unsafe {
            copy_linear_attention_state_from_device(runtime, call)?
        },
        source => {
            return Err(format!(
                "q1_linear_attention_source_memory_invalid:{source}"
            ))
        }
    };
    let state_handle = state.next_linear_state_handle;
    state.next_linear_state_handle = state
        .next_linear_state_handle
        .checked_add(1)
        .ok_or_else(|| "q1_linear_attention_state_handle_overflow".to_string())?;
    let state_bytes = linear_state.bytes();
    let cache_rows = linear_state.cache_rows;
    if state
        .linear_states
        .insert(state_handle, linear_state)
        .is_some()
    {
        return Err("q1_linear_attention_state_handle_collision".into());
    }
    LINEAR_STATE_CREATES.fetch_add(1, Ordering::Relaxed);
    Ok(Q1LinearAttentionStateReceipt {
        state_handle,
        state_bytes,
        cache_rows,
        elapsed_us: started.elapsed().as_micros().min(u64::MAX as u128) as u64,
    })
}

pub unsafe fn complete_linear_attention_state_activation(
    stream_address: usize,
    role_plan_fingerprint_sha256: [u8; 32],
    state_handles: &[u64],
) -> Result<(), String> {
    if stream_address == 0 || role_plan_fingerprint_sha256 == [0; 32] || state_handles.is_empty() {
        return Err("q1_linear_attention_activation_contract".into());
    }
    let driver = driver_api()?;
    let (context, _, _) = device_identity(driver)?;
    let mut guard = STATE
        .get_or_init(|| Mutex::new(None))
        .lock()
        .map_err(|_| "q1_linear_attention_activation_lock".to_string())?;
    let state = guard
        .as_mut()
        .ok_or_else(|| "q1_linear_attention_backend_not_initialized".to_string())?;
    if state.context != context || state.poisoned {
        return Err("q1_linear_attention_backend_owner_or_context_changed".into());
    }
    let synchronize_stream = linear_attention_activation_stream_policy(
        state.stream,
        stream_address,
        state.pending_submission,
        state.recorded,
    )?;
    for handle in state_handles {
        let linear = state
            .linear_states
            .get(handle)
            .ok_or_else(|| "q1_linear_attention_activation_state_missing".to_string())?;
        if linear.role_plan_fingerprint_sha256 != role_plan_fingerprint_sha256 {
            return Err("q1_linear_attention_activation_identity_mismatch".into());
        }
    }
    if synchronize_stream {
        let status = unsafe { (driver.stream_synchronize)(stream_address as CudaStream) };
        if status != 0 {
            return Err(format!(
                "q1_linear_attention_activation_stream_sync:{status}"
            ));
        }
        state.pending_submission = false;
        state.recorded = false;
        state.stream = 0;
        IDLE_STREAM_RELEASES.fetch_add(1, Ordering::Relaxed);
    }
    Ok(())
}

pub unsafe fn reset_linear_attention_states(
    stream_address: usize,
    role_plan_fingerprint_sha256: [u8; 32],
    state_handles: &[u64],
) -> Result<Q1LinearAttentionResetReceipt, String> {
    if stream_address == 0 || role_plan_fingerprint_sha256 == [0; 32] || state_handles.is_empty() {
        return Err("q1_linear_attention_reset_contract".into());
    }
    let started = Instant::now();
    let driver = driver_api()?;
    let runtime = runtime_api()?;
    let (context, _, _) = device_identity(driver)?;
    let stream = stream_address as CudaStream;
    let mut guard = STATE
        .get_or_init(|| Mutex::new(None))
        .lock()
        .map_err(|_| "q1_linear_attention_reset_lock".to_string())?;
    let state = guard
        .as_mut()
        .ok_or_else(|| "q1_linear_attention_backend_not_initialized".to_string())?;
    if state.context != context || state.poisoned {
        return Err("q1_linear_attention_backend_owner_or_context_changed".into());
    }
    let result = (|| {
        unsafe { bind_stream(driver, state, stream, stream_address)? };
        let mut reset_bytes = 0u64;
        let mut memset_count = 0u64;
        for state_handle in state_handles {
            let linear = state
                .linear_states
                .get_mut(state_handle)
                .ok_or_else(|| "q1_linear_attention_reset_state_missing".to_string())?;
            if linear.role_plan_fingerprint_sha256 != role_plan_fingerprint_sha256 {
                return Err("q1_linear_attention_reset_identity_mismatch".into());
            }
            for (allocation, label) in [
                (&linear.conv_tail, "conv_tail"),
                (&linear.recurrent, "recurrent"),
            ] {
                let status = unsafe {
                    (runtime.memset_async)(allocation.pointer, 0, allocation.bytes, stream)
                };
                if status != 0 {
                    return Err(format!(
                        "q1_linear_attention_reset_{label}:status={status}:bytes={}",
                        allocation.bytes
                    ));
                }
                reset_bytes = reset_bytes.saturating_add(allocation.bytes as u64);
                memset_count = memset_count.saturating_add(1);
            }
        }
        let status = unsafe { (driver.stream_synchronize)(stream) };
        if status != 0 {
            return Err(format!("q1_linear_attention_reset_stream_sync:{status}"));
        }
        for state_handle in state_handles {
            state
                .linear_states
                .get_mut(state_handle)
                .expect("validated above")
                .cache_rows = 0;
        }
        state.pending_submission = false;
        state.recorded = false;
        state.stream = 0;
        IDLE_STREAM_RELEASES.fetch_add(1, Ordering::Relaxed);
        Ok(Q1LinearAttentionResetReceipt {
            state_count: state_handles.len() as u64,
            reset_bytes,
            memset_count,
            elapsed_us: started.elapsed().as_micros().min(u64::MAX as u128) as u64,
        })
    })();
    if result.is_err() {
        state.poisoned = true;
        FAILS.fetch_add(1, Ordering::Relaxed);
    }
    result
}

/// Transfer logical cache-row authority after device state has been copied
/// from a qualified sibling lineage. The caller owns the actual D2D copies;
/// this function only seals the corresponding backend state transition.
pub unsafe fn adopt_linear_attention_state_rows(
    stream_address: usize,
    role_plan_fingerprint_sha256: [u8; 32],
    state_handles: &[u64],
    expected_rows_before: u64,
    cache_rows_after: u64,
) -> Result<(), String> {
    if stream_address == 0
        || role_plan_fingerprint_sha256 == [0; 32]
        || state_handles.is_empty()
        || cache_rows_after == 0
        || cache_rows_after < expected_rows_before
    {
        return Err("q1_linear_attention_adopt_rows_contract".into());
    }
    let driver = driver_api()?;
    let (context, _, _) = device_identity(driver)?;
    let stream = stream_address as CudaStream;
    let mut guard = STATE
        .get_or_init(|| Mutex::new(None))
        .lock()
        .map_err(|_| "q1_linear_attention_adopt_rows_lock".to_string())?;
    let state = guard
        .as_mut()
        .ok_or_else(|| "q1_linear_attention_backend_not_initialized".to_string())?;
    if state.context != context || state.poisoned {
        return Err("q1_linear_attention_backend_owner_or_context_changed".into());
    }
    for handle in state_handles {
        let linear = state
            .linear_states
            .get(handle)
            .ok_or_else(|| "q1_linear_attention_adopt_rows_state_missing".to_string())?;
        if linear.role_plan_fingerprint_sha256 != role_plan_fingerprint_sha256
            || linear.cache_rows != expected_rows_before
        {
            return Err("q1_linear_attention_adopt_rows_identity_mismatch".into());
        }
    }
    let status = unsafe { (driver.stream_synchronize)(stream) };
    if status != 0 {
        return Err(format!(
            "q1_linear_attention_adopt_rows_stream_sync:{status}"
        ));
    }
    for handle in state_handles {
        state
            .linear_states
            .get_mut(handle)
            .expect("validated above")
            .cache_rows = cache_rows_after;
    }
    state.pending_submission = false;
    state.recorded = false;
    state.stream = 0;
    IDLE_STREAM_RELEASES.fetch_add(1, Ordering::Relaxed);
    Ok(())
}

/// Seal logical cache-row authority after a caller has restored an older
/// qualified device-state checkpoint on the same CUDA stream.
pub unsafe fn restore_linear_attention_state_rows(
    stream_address: usize,
    role_plan_fingerprint_sha256: [u8; 32],
    state_handles: &[u64],
    expected_rows_before: u64,
    cache_rows_after: u64,
) -> Result<(), String> {
    if stream_address == 0
        || role_plan_fingerprint_sha256 == [0; 32]
        || state_handles.is_empty()
        || cache_rows_after > expected_rows_before
    {
        return Err("q1_linear_attention_restore_rows_contract".into());
    }
    let driver = driver_api()?;
    let (context, _, _) = device_identity(driver)?;
    let stream = stream_address as CudaStream;
    let mut guard = STATE
        .get_or_init(|| Mutex::new(None))
        .lock()
        .map_err(|_| "q1_linear_attention_restore_rows_lock".to_string())?;
    let state = guard
        .as_mut()
        .ok_or_else(|| "q1_linear_attention_backend_not_initialized".to_string())?;
    if state.context != context || state.poisoned {
        return Err("q1_linear_attention_backend_owner_or_context_changed".into());
    }
    for handle in state_handles {
        let linear = state
            .linear_states
            .get(handle)
            .ok_or_else(|| "q1_linear_attention_restore_rows_state_missing".to_string())?;
        if linear.role_plan_fingerprint_sha256 != role_plan_fingerprint_sha256
            || linear.cache_rows != expected_rows_before
        {
            return Err("q1_linear_attention_restore_rows_identity_mismatch".into());
        }
    }
    let status = unsafe { (driver.stream_synchronize)(stream) };
    if status != 0 {
        return Err(format!(
            "q1_linear_attention_restore_rows_stream_sync:{status}"
        ));
    }
    for handle in state_handles {
        state
            .linear_states
            .get_mut(handle)
            .expect("validated above")
            .cache_rows = cache_rows_after;
    }
    state.pending_submission = false;
    state.recorded = false;
    state.stream = 0;
    IDLE_STREAM_RELEASES.fetch_add(1, Ordering::Relaxed);
    Ok(())
}

fn linear_attention_activation_stream_policy(
    active_stream: usize,
    requested_stream: usize,
    pending_submission: bool,
    recorded: bool,
) -> Result<bool, String> {
    if requested_stream == 0 {
        return Err("q1_linear_attention_activation_contract".into());
    }
    if active_stream == requested_stream {
        return Ok(true);
    }
    if active_stream != 0 {
        return Err("q1_linear_attention_activation_stream_changed".into());
    }
    if pending_submission || recorded {
        return Err("q1_linear_attention_activation_idle_state_inconsistent".into());
    }
    Ok(false)
}

pub fn linear_attention_state_device_view(
    state_handle: u64,
    block_ordinal: u32,
    role_plan_fingerprint_sha256: [u8; 32],
) -> Result<Q1LinearAttentionDeviceStateView, String> {
    if state_handle == 0 || block_ordinal >= 64 || role_plan_fingerprint_sha256 == [0; 32] {
        return Err("q1_linear_attention_device_view_contract".into());
    }
    let driver = driver_api()?;
    let (context, _, _) = device_identity(driver)?;
    let guard = STATE
        .get_or_init(|| Mutex::new(None))
        .lock()
        .map_err(|_| "q1_linear_attention_device_view_lock".to_string())?;
    let state = guard
        .as_ref()
        .ok_or_else(|| "q1_linear_attention_backend_not_initialized".to_string())?;
    if state.context != context || state.poisoned {
        return Err("q1_linear_attention_backend_owner_or_context_changed".into());
    }
    let linear = state
        .linear_states
        .get(&state_handle)
        .ok_or_else(|| "q1_linear_attention_device_view_state_missing".to_string())?;
    if linear.block_ordinal != block_ordinal
        || linear.role_plan_fingerprint_sha256 != role_plan_fingerprint_sha256
    {
        return Err("q1_linear_attention_device_view_identity_mismatch".into());
    }
    Ok(Q1LinearAttentionDeviceStateView {
        state_handle,
        block_ordinal,
        cache_rows: linear.cache_rows,
        conv_tail_device_address: linear.conv_tail.pointer as usize as u64,
        recurrent_state_device_address: linear.recurrent.pointer as usize as u64,
        conv_device_address: linear.conv.pointer as usize as u64,
        a_state_device_address: linear.a_state.pointer as usize as u64,
        dt_bias_device_address: linear.dt_bias.pointer as usize as u64,
        linear_norm_device_address: linear.linear_norm.pointer as usize as u64,
    })
}

pub unsafe fn execute_linear_attention(
    call: &Q1LinearAttentionExecuteCallV1,
) -> Result<Q1LinearAttentionStateReceipt, String> {
    if !call.is_well_formed() {
        return Err("q1_linear_attention_execute_contract".into());
    }
    let started = Instant::now();
    let driver = driver_api()?;
    let (context, _, _) = device_identity(driver)?;
    let stream_address = usize::try_from(call.stream_address)
        .map_err(|_| "q1_linear_attention_execute_stream_overflow".to_string())?;
    let stream = stream_address as CudaStream;
    let mut guard = STATE
        .get_or_init(|| Mutex::new(None))
        .lock()
        .map_err(|_| "q1_linear_attention_backend_lock".to_string())?;
    let state = guard
        .as_mut()
        .ok_or_else(|| "q1_linear_attention_backend_not_initialized".to_string())?;
    if state.context != context || state.poisoned {
        return Err("q1_linear_attention_backend_owner_or_context_changed".into());
    }
    let result = (|| {
        unsafe { bind_stream(driver, state, stream, stream_address)? };
        let projection_output = state
            .scratch
            .as_ref()
            .ok_or_else(|| "q1_linear_attention_shared_projection_scratch_missing".to_string())?
            .pointer;
        let linear = state
            .linear_states
            .get(&call.state_handle)
            .ok_or_else(|| "q1_linear_attention_state_missing".to_string())?;
        if linear.block_ordinal != call.block_ordinal
            || linear.role_plan_fingerprint_sha256 != call.role_plan_fingerprint_sha256
        {
            return Err("q1_linear_attention_state_identity_mismatch".into());
        }
        let weights = call
            .payload_device_addresses
            .iter()
            .map(|address| *address as usize as *const u8)
            .collect::<Vec<_>>();
        unsafe {
            launch_grouped_projection_f32(
                driver,
                state,
                stream,
                &weights,
                &[0, 10_240, 16_384, 16_432],
                &[10_240, 6_144, 48, 48],
                call.input_device_address as usize as *const c_void,
                projection_output,
                Q1_LINEAR_QKV_DIM as usize,
                Q1_LINEAR_HIDDEN_SIZE as usize,
                1.0,
                0.0,
            )?;
        }

        let use_fused_recurrent = fused_linear_recurrent_update_output_enabled();
        let use_shared_qk_recurrent = shared_qk_linear_recurrent_enabled();
        let use_shared_qk_update_output = shared_qk_update_output_enabled();
        let use_parallel_state = parallel_state_linear_recurrent_enabled();
        let use_cooperative_split64 = cooperative_split64_linear_recurrent_enabled();
        let use_rendezvous_split64 = rendezvous_split64_linear_recurrent_enabled();
        let use_shared_q_recurrent = shared_q_linear_recurrent_enabled();
        let use_shared_k_recurrent = shared_k_linear_recurrent_enabled();
        let recurrent_candidate_count = usize::from(use_fused_recurrent)
            + usize::from(use_shared_qk_recurrent)
            + usize::from(use_shared_qk_update_output)
            + usize::from(use_shared_q_recurrent)
            + usize::from(use_shared_k_recurrent);
        if recurrent_candidate_count > 1 {
            return Err("q1_linear_recurrent_candidate_conflict".into());
        }
        if use_cooperative_split64 && !use_shared_qk_update_output {
            return Err("q1_linear_cooperative_split64_requires_shared_qk_update_output".into());
        }
        if use_rendezvous_split64 && !use_shared_qk_update_output {
            return Err("q1_linear_rendezvous_split64_requires_shared_qk_update_output".into());
        }
        if use_parallel_state && !use_shared_qk_update_output {
            return Err("q1_linear_parallel_state_requires_shared_qk_update_output".into());
        }
        if use_cooperative_split64 && use_rendezvous_split64 {
            return Err("q1_linear_split64_candidate_conflict".into());
        }
        if use_parallel_state && (use_cooperative_split64 || use_rendezvous_split64) {
            return Err("q1_linear_parallel_state_split64_conflict".into());
        }
        if recurrent_candidate_count != 0 && state.token_body_policy_flags.unwrap_or(0) != 0 {
            return Err("q1_linear_recurrent_candidate_graph_policy_unsupported".into());
        }
        if use_fused_recurrent {
            FUSED_LINEAR_RECURRENT_REQUESTS.fetch_add(1, Ordering::Relaxed);
        }
        if use_shared_qk_recurrent {
            SHARED_QK_LINEAR_RECURRENT_REQUESTS.fetch_add(1, Ordering::Relaxed);
        }
        if use_shared_qk_update_output {
            SHARED_QK_UPDATE_OUTPUT_REQUESTS.fetch_add(1, Ordering::Relaxed);
        }
        if use_parallel_state {
            PARALLEL_STATE_RECURRENT_REQUESTS.fetch_add(1, Ordering::Relaxed);
        }
        if use_cooperative_split64 {
            COOPERATIVE_SPLIT64_RECURRENT_REQUESTS.fetch_add(1, Ordering::Relaxed);
        }
        if use_rendezvous_split64 {
            RENDEZVOUS_SPLIT64_RECURRENT_REQUESTS.fetch_add(1, Ordering::Relaxed);
        }
        if use_shared_q_recurrent {
            SHARED_Q_LINEAR_RECURRENT_REQUESTS.fetch_add(1, Ordering::Relaxed);
        }
        if use_shared_k_recurrent {
            SHARED_K_LINEAR_RECURRENT_REQUESTS.fetch_add(1, Ordering::Relaxed);
        }
        let functions = state.functions;
        let cooperative_linear_split64 = state.cooperative_linear_split64;
        let rendezvous_linear_split64 = state.rendezvous_linear_split64;
        let (mut rendezvous_ready_epochs, mut rendezvous_launch_epoch) = if use_rendezvous_split64 {
            let pointer = state
                .rendezvous_ready_epochs
                .as_ref()
                .ok_or_else(|| "q1_linear_rendezvous_ready_epochs_missing".to_string())?
                .pointer as *mut u64;
            let epoch = state
                .rendezvous_launch_epoch
                .checked_add(1)
                .ok_or_else(|| "q1_linear_rendezvous_epoch_exhausted".to_string())?;
            state.rendezvous_launch_epoch = epoch;
            (pointer, epoch)
        } else {
            (std::ptr::null_mut(), 0)
        };
        let linear = state
            .linear_states
            .get_mut(&call.state_handle)
            .expect("state identity was verified above");
        let mut qkv = projection_output as *mut f32;
        let mut conv_tail = linear.conv_tail.pointer as *mut f32;
        let mut conv = linear.conv.pointer as *const f32;
        let mut qkv_dim = Q1_LINEAR_QKV_DIM;
        let mut conv_kernel = Q1_LINEAR_CONV_KERNEL;
        let mut tail_rows = Q1_LINEAR_CONV_KERNEL - 1;
        let mut key_dim = Q1_LINEAR_NUM_K_HEADS * Q1_LINEAR_HEAD_K_DIM;
        let mut num_k_heads = Q1_LINEAR_NUM_K_HEADS;
        let mut num_v_heads = Q1_LINEAR_NUM_V_HEADS;
        let mut head_k_dim = Q1_LINEAR_HEAD_K_DIM;
        let mut head_v_dim = Q1_LINEAR_HEAD_V_DIM;
        unsafe {
            launch_config(
                driver,
                functions[5],
                (2 * Q1_LINEAR_NUM_K_HEADS + Q1_LINEAR_NUM_V_HEADS) as u32,
                Q1_LINEAR_HEAD_K_DIM.max(Q1_LINEAR_HEAD_V_DIM) as u32,
                Q1_LINEAR_HEAD_K_DIM.max(Q1_LINEAR_HEAD_V_DIM) as u32 * 4,
                stream,
                &mut [
                    (&mut qkv as *mut *mut f32).cast(),
                    (&mut conv_tail as *mut *mut f32).cast(),
                    (&mut conv as *mut *const f32).cast(),
                    (&mut qkv_dim as *mut u64).cast(),
                    (&mut conv_kernel as *mut u64).cast(),
                    (&mut tail_rows as *mut u64).cast(),
                    (&mut key_dim as *mut u64).cast(),
                    (&mut num_k_heads as *mut u64).cast(),
                    (&mut num_v_heads as *mut u64).cast(),
                    (&mut head_k_dim as *mut u64).cast(),
                    (&mut head_v_dim as *mut u64).cast(),
                ],
            )?;
        }

        let mut qkv_input = qkv as *const f32;
        let mut z = unsafe { qkv.add(Q1_LINEAR_QKV_DIM as usize) } as *const f32;
        let mut alpha = unsafe { qkv.add(16_384) } as *const f32;
        let mut beta = unsafe { qkv.add(16_432) } as *const f32;
        let mut recurrent = linear.recurrent.pointer as *mut f32;
        let mut a_state = linear.a_state.pointer as *const f32;
        let mut dt_bias = linear.dt_bias.pointer as *const f32;
        let mut linear_norm = linear.linear_norm.pointer as *const f32;
        let mut output = call.output_device_address as usize as *mut f32;
        let mut eps = 1.0e-6f32;
        let mut recurrent_args = [
            (&mut qkv_input as *mut *const f32).cast(),
            (&mut z as *mut *const f32).cast(),
            (&mut alpha as *mut *const f32).cast(),
            (&mut beta as *mut *const f32).cast(),
            (&mut recurrent as *mut *mut f32).cast(),
            (&mut a_state as *mut *const f32).cast(),
            (&mut dt_bias as *mut *const f32).cast(),
            (&mut linear_norm as *mut *const f32).cast(),
            (&mut output as *mut *mut f32).cast(),
            (&mut num_k_heads as *mut u64).cast(),
            (&mut num_v_heads as *mut u64).cast(),
            (&mut head_k_dim as *mut u64).cast(),
            (&mut head_v_dim as *mut u64).cast(),
            (&mut eps as *mut f32).cast(),
            (&mut rendezvous_ready_epochs as *mut *mut u64).cast(),
            (&mut rendezvous_launch_epoch as *mut u64).cast(),
        ];
        let recurrent_result = if use_cooperative_split64 {
            let plan = cooperative_linear_split64
                .ok_or_else(|| "q1_linear_cooperative_split64_plan_missing".to_string())?;
            unsafe {
                launch_cooperative_config(
                    driver,
                    functions[51],
                    plan.grid_blocks,
                    64,
                    ((2 * Q1_LINEAR_HEAD_K_DIM + 3) * 4) as u32,
                    stream,
                    &mut recurrent_args,
                )
            }
        } else if use_rendezvous_split64 {
            let plan = rendezvous_linear_split64
                .ok_or_else(|| "q1_linear_rendezvous_split64_plan_missing".to_string())?;
            unsafe {
                launch_config(
                    driver,
                    functions[52],
                    plan.grid_blocks,
                    64,
                    ((2 * Q1_LINEAR_HEAD_K_DIM + 3) * 4) as u32,
                    stream,
                    &mut recurrent_args,
                )
            }
        } else {
            unsafe {
                launch_config(
                    driver,
                    functions[if use_parallel_state {
                        54
                    } else if use_shared_qk_update_output {
                        49
                    } else if use_shared_qk_recurrent {
                        45
                    } else if use_shared_q_recurrent {
                        46
                    } else if use_shared_k_recurrent {
                        47
                    } else if use_fused_recurrent {
                        38
                    } else {
                        6
                    }],
                    Q1_LINEAR_NUM_V_HEADS as u32,
                    if use_parallel_state {
                        1024
                    } else {
                        Q1_LINEAR_HEAD_V_DIM as u32
                    },
                    (Q1_LINEAR_HEAD_V_DIM
                        + if use_shared_qk_recurrent || use_shared_qk_update_output {
                            2 * Q1_LINEAR_HEAD_K_DIM
                        } else if use_shared_q_recurrent || use_shared_k_recurrent {
                            Q1_LINEAR_HEAD_K_DIM
                        } else {
                            0
                        }
                        + if use_parallel_state {
                            Q1_LINEAR_HEAD_V_DIM
                        } else {
                            0
                        }
                        + 3) as u32
                        * 4,
                    stream,
                    &mut recurrent_args,
                )
            }
        };
        if recurrent_result.is_ok() && use_fused_recurrent {
            FUSED_LINEAR_RECURRENT_USES.fetch_add(1, Ordering::Relaxed);
            FUSED_LINEAR_RECURRENT_STATE_PASSES_AVOIDED.fetch_add(1, Ordering::Relaxed);
        }
        if recurrent_result.is_ok() && use_shared_qk_recurrent {
            SHARED_QK_LINEAR_RECURRENT_USES.fetch_add(1, Ordering::Relaxed);
            SHARED_QK_LINEAR_RECURRENT_LANE_LOADS_AVOIDED.fetch_add(
                Q1_LINEAR_NUM_V_HEADS * Q1_LINEAR_HEAD_K_DIM * (3 * Q1_LINEAR_HEAD_V_DIM - 2),
                Ordering::Relaxed,
            );
        }
        if recurrent_result.is_ok() && use_shared_qk_update_output {
            SHARED_QK_UPDATE_OUTPUT_USES.fetch_add(1, Ordering::Relaxed);
            SHARED_QK_UPDATE_OUTPUT_STATE_PASSES_AVOIDED.fetch_add(1, Ordering::Relaxed);
            SHARED_QK_UPDATE_OUTPUT_LANE_LOADS_AVOIDED.fetch_add(
                Q1_LINEAR_NUM_V_HEADS * Q1_LINEAR_HEAD_K_DIM * (3 * Q1_LINEAR_HEAD_V_DIM - 2),
                Ordering::Relaxed,
            );
        }
        if recurrent_result.is_ok() && use_parallel_state {
            PARALLEL_STATE_RECURRENT_USES.fetch_add(1, Ordering::Relaxed);
            PARALLEL_STATE_RECURRENT_CELL_UPDATES.fetch_add(
                2 * Q1_LINEAR_NUM_V_HEADS * Q1_LINEAR_HEAD_K_DIM * Q1_LINEAR_HEAD_V_DIM,
                Ordering::Relaxed,
            );
        }
        if recurrent_result.is_ok() && use_cooperative_split64 {
            COOPERATIVE_SPLIT64_RECURRENT_USES.fetch_add(1, Ordering::Relaxed);
        }
        if recurrent_result.is_ok() && use_rendezvous_split64 {
            RENDEZVOUS_SPLIT64_RECURRENT_USES.fetch_add(1, Ordering::Relaxed);
        }
        if recurrent_result.is_ok() && use_shared_q_recurrent {
            SHARED_Q_LINEAR_RECURRENT_USES.fetch_add(1, Ordering::Relaxed);
            SHARED_Q_LINEAR_RECURRENT_LANE_LOADS_AVOIDED.fetch_add(
                Q1_LINEAR_NUM_V_HEADS * Q1_LINEAR_HEAD_K_DIM * (Q1_LINEAR_HEAD_V_DIM - 1),
                Ordering::Relaxed,
            );
        }
        if recurrent_result.is_ok() && use_shared_k_recurrent {
            SHARED_K_LINEAR_RECURRENT_USES.fetch_add(1, Ordering::Relaxed);
            SHARED_K_LINEAR_RECURRENT_LANE_LOADS_AVOIDED.fetch_add(
                Q1_LINEAR_NUM_V_HEADS * Q1_LINEAR_HEAD_K_DIM * (2 * Q1_LINEAR_HEAD_V_DIM - 1),
                Ordering::Relaxed,
            );
        }
        recurrent_result?;
        linear.cache_rows = linear.cache_rows.saturating_add(1);
        let state_bytes = linear.bytes();
        let cache_rows = linear.cache_rows;
        unsafe { finish_submission(driver, state, stream)? };
        Ok((state_bytes, cache_rows))
    })();
    let (state_bytes, cache_rows) = match result {
        Ok(value) => value,
        Err(error) => {
            state.poisoned = true;
            FAILS.fetch_add(1, Ordering::Relaxed);
            return Err(error);
        }
    };
    LINEAR_EXECUTIONS.fetch_add(1, Ordering::Relaxed);
    Ok(Q1LinearAttentionStateReceipt {
        state_handle: call.state_handle,
        state_bytes,
        cache_rows,
        elapsed_us: started.elapsed().as_micros().min(u64::MAX as u128) as u64,
    })
}

pub unsafe fn execute_linear_block(
    call: &Q1LinearBlockExecuteCallV1,
) -> Result<Q1LinearBlockReceipt, String> {
    validate_linear_block_call(call)?;

    let started = Instant::now();
    let driver = driver_api()?;
    let (context, _, _) = device_identity(driver)?;
    let stream_address = usize::try_from(call.stream_address)
        .map_err(|_| "q1_linear_block_stream_overflow".to_string())?;
    let stream = stream_address as CudaStream;
    let mut guard = STATE
        .get_or_init(|| Mutex::new(None))
        .lock()
        .map_err(|_| "q1_linear_block_backend_lock".to_string())?;
    let state = guard
        .as_mut()
        .ok_or_else(|| "q1_linear_block_backend_not_initialized".to_string())?;
    if state.context != context || state.poisoned {
        return Err("q1_linear_block_backend_owner_or_context_changed".into());
    }

    let result = (|| {
        unsafe { bind_stream(driver, state, stream, stream_address)? };
        let value = unsafe { launch_linear_block_stages(driver, state, stream, call)? };
        unsafe { finish_submission(driver, state, stream)? };
        Ok(value)
    })();
    let (state_bytes, cache_rows) = match result {
        Ok(value) => value,
        Err(error) => {
            state.poisoned = true;
            FAILS.fetch_add(1, Ordering::Relaxed);
            return Err(error);
        }
    };
    LINEAR_EXECUTIONS.fetch_add(1, Ordering::Relaxed);
    PAIRS.fetch_add(1, Ordering::Relaxed);
    DOWNS.fetch_add(1, Ordering::Relaxed);
    BODIES.fetch_add(1, Ordering::Relaxed);
    LINEAR_BLOCK_EXECUTIONS.fetch_add(1, Ordering::Relaxed);
    Ok(Q1LinearBlockReceipt {
        state_handle: call.state_handle,
        state_bytes,
        cache_rows,
        elapsed_us: started.elapsed().as_micros().min(u64::MAX as u128) as u64,
    })
}

pub unsafe fn execute_full_block(
    call: &Q1FullBlockExecuteCallV1,
) -> Result<Q1FullBlockReceipt, String> {
    validate_full_block_call(call)?;

    let started = Instant::now();
    let driver = driver_api()?;
    let runtime = runtime_api()?;
    let (context, major, minor) = device_identity(driver)?;
    let stream_address = usize::try_from(call.stream_address)
        .map_err(|_| "q1_full_block_stream_overflow".to_string())?;
    let stream = stream_address as CudaStream;
    let mut guard = STATE
        .get_or_init(|| Mutex::new(None))
        .lock()
        .map_err(|_| "q1_full_block_backend_lock".to_string())?;
    if guard.is_none() {
        *guard = Some(initialize(runtime, driver, context, major, minor, stream)?);
    }
    let state = guard
        .as_mut()
        .expect("full block backend initialized above");
    if state.context != context || state.poisoned {
        return Err("q1_full_block_backend_owner_or_context_changed".into());
    }
    if !state.supported {
        HARDWARE_SKIPS.fetch_add(1, Ordering::Relaxed);
        return Err("q1_full_block_backend_sm61_required".into());
    }
    let architecture = format!("compute_{major}{minor}");
    ensure_full_attention_runtime(driver, state, &architecture)?;

    let result = (|| {
        unsafe { bind_stream(driver, state, stream, stream_address)? };
        let value = unsafe { launch_full_block_stages(driver, state, stream, call)? };
        unsafe { finish_submission(driver, state, stream)? };
        Ok(value)
    })();
    let cache_rows_after = match result {
        Ok(value) => value,
        Err(error) => {
            state.poisoned = true;
            FAILS.fetch_add(1, Ordering::Relaxed);
            return Err(error);
        }
    };
    FULL_BLOCK_EXECUTIONS.fetch_add(1, Ordering::Relaxed);
    PAIRS.fetch_add(1, Ordering::Relaxed);
    DOWNS.fetch_add(1, Ordering::Relaxed);
    BODIES.fetch_add(1, Ordering::Relaxed);
    Ok(Q1FullBlockReceipt {
        cache_rows_after,
        elapsed_us: started.elapsed().as_micros().min(u64::MAX as u128) as u64,
    })
}

/// Switch a committed exact-prefill owner onto the qualified linear-segment
/// decode graph. This is a host-side scheduler transition at an existing
/// synchronized prompt/decode boundary; it does not launch or synchronize CUDA.
pub fn transition_prefill_to_linear_graph_decode() -> Result<(), String> {
    let mut guard = STATE
        .get()
        .ok_or_else(|| "q1_prefill_decode_policy_backend_not_initialized".to_string())?
        .lock()
        .map_err(|_| "q1_prefill_decode_policy_backend_lock".to_string())?;
    let state = guard
        .as_mut()
        .ok_or_else(|| "q1_prefill_decode_policy_backend_not_initialized".to_string())?;
    if state.poisoned || state.pending_submission || state.token_chain_profile.is_some() {
        return Err("q1_prefill_decode_policy_backend_busy".into());
    }
    if state.token_body_policy_flags != Some(0) {
        return Err(format!(
            "q1_prefill_decode_policy_transition_invalid:{:?}",
            state.token_body_policy_flags
        ));
    }
    state.token_body_policy_flags = Some(Q1_TOKEN_BODY_EXECUTION_POLICY_LINEAR_GRAPH);
    Ok(())
}

/// Return a completed linear-graph work unit to exact-prefill policy before an
/// unrelated prompt reuses the warm owner. Captured immutable graph plans stay
/// resident and can be reused by the next decode transition.
pub fn reset_token_body_policy_for_exact_prefill() -> Result<(), String> {
    let Some(lock) = STATE.get() else {
        return Ok(());
    };
    let mut guard = lock
        .lock()
        .map_err(|_| "q1_prefill_policy_reset_backend_lock".to_string())?;
    let Some(state) = guard.as_mut() else {
        return Ok(());
    };
    if state.poisoned || state.pending_submission || state.token_chain_profile.is_some() {
        return Err("q1_prefill_policy_reset_backend_busy".into());
    }
    match state.token_body_policy_flags {
        None | Some(0) | Some(Q1_TOKEN_BODY_EXECUTION_POLICY_LINEAR_GRAPH) => {
            state.token_body_policy_flags = Some(0);
            Ok(())
        }
        other => Err(format!("q1_prefill_policy_reset_unsupported:{other:?}")),
    }
}

pub unsafe fn execute_token_body(
    call: &Q1TokenBodyExecuteCallV1,
) -> Result<Q1TokenBodyReceipt, String> {
    let (block_plan, linear_calls, full_calls) = unsafe { validate_token_body_call(call)? };
    let started = Instant::now();
    let driver = driver_api()?;
    let runtime = runtime_api()?;
    let (context, major, minor) = device_identity(driver)?;
    let stream_address = usize::try_from(call.stream_address)
        .map_err(|_| "q1_token_body_stream_overflow".to_string())?;
    let stream = stream_address as CudaStream;
    let mut guard = STATE
        .get_or_init(|| Mutex::new(None))
        .lock()
        .map_err(|_| "q1_token_body_backend_lock".to_string())?;
    if guard.is_none() {
        *guard = Some(initialize(runtime, driver, context, major, minor, stream)?);
    }
    let state = guard
        .as_mut()
        .expect("token body backend initialized above");
    if state.context != context || state.poisoned {
        return Err("q1_token_body_backend_owner_or_context_changed".into());
    }
    if !state.supported {
        HARDWARE_SKIPS.fetch_add(1, Ordering::Relaxed);
        return Err("q1_token_body_backend_sm61_required".into());
    }
    let architecture = format!("compute_{major}{minor}");
    ensure_full_attention_runtime(driver, state, &architecture)?;
    if let Some(active_policy) = state.token_body_policy_flags {
        if active_policy != call.execution_policy_flags {
            return Err(format!(
                "q1_token_body_execution_policy_changed:{active_policy}!={}",
                call.execution_policy_flags
            ));
        }
    } else {
        state.token_body_policy_flags = Some(call.execution_policy_flags);
    }

    let result = (|| {
        let graph_receipt = unsafe {
            launch_token_body_owned(
                runtime,
                driver,
                state,
                stream,
                stream_address,
                call,
                block_plan,
                linear_calls,
                full_calls,
            )?
        };
        unsafe { finish_submission(driver, state, stream)? };
        Ok((call.cache_rows_before.saturating_add(1), graph_receipt))
    })();
    let (cache_rows_after, graph_receipt) = match result {
        Ok(value) => value,
        Err(error) => {
            state.poisoned = true;
            FAILS.fetch_add(1, Ordering::Relaxed);
            return Err(error);
        }
    };

    let receipt = Q1TokenBodyReceipt {
        blocks_executed: Q1_TOKEN_BODY_BLOCK_COUNT,
        linear_blocks_executed: Q1_TOKEN_BODY_LINEAR_BLOCK_COUNT,
        full_blocks_executed: Q1_TOKEN_BODY_FULL_BLOCK_COUNT,
        cache_rows_after,
        elapsed_us: started.elapsed().as_micros().min(u64::MAX as u128) as u64,
        requested_policy_flags: call.execution_policy_flags,
        effective_policy_flags: graph_receipt.effective_policy_flags,
        host_submission_count: graph_receipt.host_submission_count,
        graph_capture_count: graph_receipt.graph_capture_count,
        graph_launch_count: graph_receipt.graph_launch_count,
        graph_node_count: graph_receipt.graph_node_count,
    };
    record_token_body_execution(&receipt);
    Ok(receipt)
}

/// Execute a bounded set of independent cached Q1 rows under one backend
/// lifecycle. Immutable model sources must be identical across rows, while
/// every mutable state and scratch address remains lineage-local.
pub unsafe fn execute_token_body_row_set(
    call: &Q1RowSetBodyExecuteCallV1,
) -> Result<(Q1RowSetBodyComponentResultV1, Vec<Q1TokenBodyReceipt>), String> {
    if !call.is_well_formed() {
        return Err("q1_row_set_body_execute_contract".into());
    }
    let row_calls = unsafe {
        slice::from_raw_parts(
            call.row_calls_address as usize as *const Q1TokenBodyExecuteCallV1,
            call.row_count as usize,
        )
    };
    let mut views = Vec::with_capacity(row_calls.len());
    for (row, row_call) in row_calls.iter().enumerate() {
        if row_call.stream_address != call.stream_address
            || row_call.role_plan_fingerprint_sha256 != call.role_plan_fingerprint_sha256
            || row_call.execution_policy_flags != 0
        {
            return Err(format!("q1_row_set_body_row_header_invalid:{row}"));
        }
        views.push(unsafe { validate_token_body_call(row_call)? });
    }
    validate_q1_row_set_ownership(row_calls, &views)?;

    let started = Instant::now();
    let driver = driver_api()?;
    let runtime = runtime_api()?;
    let (context, major, minor) = device_identity(driver)?;
    let stream_address = usize::try_from(call.stream_address)
        .map_err(|_| "q1_row_set_body_stream_overflow".to_string())?;
    let stream = stream_address as CudaStream;
    let mut guard = STATE
        .get_or_init(|| Mutex::new(None))
        .lock()
        .map_err(|_| "q1_row_set_body_backend_lock".to_string())?;
    if guard.is_none() {
        *guard = Some(initialize(runtime, driver, context, major, minor, stream)?);
    }
    let state = guard.as_mut().expect("row-set backend initialized above");
    if state.context != context || state.poisoned {
        return Err("q1_row_set_body_backend_owner_or_context_changed".into());
    }
    if !state.supported {
        HARDWARE_SKIPS.fetch_add(1, Ordering::Relaxed);
        return Err("q1_row_set_body_backend_sm61_required".into());
    }
    ensure_full_attention_runtime(driver, state, &format!("compute_{major}{minor}"))?;
    if state
        .token_body_policy_flags
        .is_some_and(|policy| policy != 0)
    {
        return Err("q1_row_set_body_graph_policy_active".into());
    }
    state.token_body_policy_flags = Some(0);

    let paired_ffn = row_set_paired_ffn_enabled();
    let group4_ffn = row_set_group4_ffn_enabled();
    let use_group4_ffn = group4_ffn && row_calls.len() >= 4;
    if group4_ffn {
        ROW_SET_GROUP4_FFN_REQUESTS.fetch_add(1, Ordering::Relaxed);
        if !paired_ffn {
            return Err("q1_row_set_group4_ffn_requires_paired_profile".into());
        }
        if state.row_set_group4_pair_function == 0 || state.row_set_group4_down_function == 0 {
            return Err("q1_row_set_group4_ffn_runtime_missing".into());
        }
        if state.row_set_group4_quantize_function == 0 {
            return Err("q1_row_set_group4_ffn_quantize_runtime_missing".into());
        }
    }
    if paired_ffn {
        ROW_SET_PAIRED_FFN_REQUESTS.fetch_add(1, Ordering::Relaxed);
        if row_calls.len() % 2 != 0 {
            return Err(format!(
                "q1_row_set_paired_ffn_requires_even_rows:{}",
                row_calls.len()
            ));
        }
        if !q1_q8_split_k4_pair_enabled()
            || !q1_q8_split_k4_down_enabled()
            || !q1_q8_split_k4_packed_factors_enabled()
            || !q1_q8_split_k4_vector_activation_enabled()
            || !fused_ffn_norm_q8_enabled()
        {
            return Err("q1_row_set_paired_ffn_qualified_profile_required".into());
        }
        if state.row_set_pair_function == 0
            || state.row_set_down_function == 0
            || state.row_set_q8_scratch.is_none()
        {
            return Err("q1_row_set_paired_ffn_runtime_missing".into());
        }
    }

    let result = (|| {
        unsafe { bind_stream(driver, state, stream, stream_address)? };
        for block_ordinal in 0..Q1_TOKEN_BODY_BLOCK_COUNT as usize {
            if use_group4_ffn {
                let grouped_rows = views.len() / 4 * 4;
                for first_row in (0..grouped_rows).step_by(4) {
                    let reference = &views[first_row].0[block_ordinal];
                    let mut prepared = [None; 4];
                    for offset in 0..4 {
                        let row = first_row + offset;
                        let (block_plan, linear_calls, full_calls) = &views[row];
                        let block = &block_plan[block_ordinal];
                        if block.block_kind != reference.block_kind
                            || block.call_index != reference.call_index
                        {
                            return Err(format!(
                                "q1_row_set_group4_ffn_block_plan_changed:{block_ordinal}:{first_row}:{row}"
                            ));
                        }
                        unsafe {
                            launch_token_body_input_norm(driver, state, stream, block, true)?
                        };
                        prepared[offset] = Some(match block.block_kind {
                            Q1_TOKEN_BODY_BLOCK_KIND_LINEAR => unsafe {
                                launch_linear_block_prefix_for_paired_ffn(
                                    driver,
                                    state,
                                    stream,
                                    &linear_calls[block.call_index as usize],
                                    row,
                                )?
                            },
                            Q1_TOKEN_BODY_BLOCK_KIND_FULL => unsafe {
                                launch_full_block_prefix_for_paired_ffn(
                                    driver,
                                    state,
                                    stream,
                                    &full_calls[block.call_index as usize],
                                    row,
                                )?
                            },
                            _ => {
                                return Err(format!(
                                    "q1_row_set_body_block_kind_invalid:{block_ordinal}"
                                ))
                            }
                        });
                    }
                    let rows = prepared.map(|row| row.expect("complete group4 FFN preparation"));
                    unsafe { launch_group4_ffn_body(driver, state, stream, &rows)? };
                }
                for first_row in (grouped_rows..views.len()).step_by(2) {
                    let second_row = first_row + 1;
                    let (block_plan0, linear_calls0, full_calls0) = &views[first_row];
                    let (block_plan1, linear_calls1, full_calls1) = &views[second_row];
                    let block0 = &block_plan0[block_ordinal];
                    let block1 = &block_plan1[block_ordinal];
                    if block0.block_kind != block1.block_kind
                        || block0.call_index != block1.call_index
                    {
                        return Err(format!(
                            "q1_row_set_paired_ffn_block_plan_changed:{block_ordinal}:{first_row}:{second_row}"
                        ));
                    }
                    unsafe { launch_token_body_input_norm(driver, state, stream, block0, true)? };
                    let row0 = match block0.block_kind {
                        Q1_TOKEN_BODY_BLOCK_KIND_LINEAR => unsafe {
                            launch_linear_block_prefix_for_paired_ffn(
                                driver,
                                state,
                                stream,
                                &linear_calls0[block0.call_index as usize],
                                first_row,
                            )?
                        },
                        Q1_TOKEN_BODY_BLOCK_KIND_FULL => unsafe {
                            launch_full_block_prefix_for_paired_ffn(
                                driver,
                                state,
                                stream,
                                &full_calls0[block0.call_index as usize],
                                first_row,
                            )?
                        },
                        _ => {
                            return Err(format!(
                                "q1_row_set_body_block_kind_invalid:{block_ordinal}"
                            ))
                        }
                    };
                    unsafe { launch_token_body_input_norm(driver, state, stream, block1, true)? };
                    let row1 = match block1.block_kind {
                        Q1_TOKEN_BODY_BLOCK_KIND_LINEAR => unsafe {
                            launch_linear_block_prefix_for_paired_ffn(
                                driver,
                                state,
                                stream,
                                &linear_calls1[block1.call_index as usize],
                                second_row,
                            )?
                        },
                        Q1_TOKEN_BODY_BLOCK_KIND_FULL => unsafe {
                            launch_full_block_prefix_for_paired_ffn(
                                driver,
                                state,
                                stream,
                                &full_calls1[block1.call_index as usize],
                                second_row,
                            )?
                        },
                        _ => {
                            return Err(format!(
                                "q1_row_set_body_block_kind_invalid:{block_ordinal}"
                            ))
                        }
                    };
                    unsafe { launch_paired_ffn_body(driver, state, stream, &[row0, row1])? };
                }
            } else if paired_ffn {
                for first_row in (0..views.len()).step_by(2) {
                    let second_row = first_row + 1;
                    let (block_plan0, linear_calls0, full_calls0) = &views[first_row];
                    let (block_plan1, linear_calls1, full_calls1) = &views[second_row];
                    let block0 = &block_plan0[block_ordinal];
                    let block1 = &block_plan1[block_ordinal];
                    if block0.block_kind != block1.block_kind
                        || block0.call_index != block1.call_index
                    {
                        return Err(format!(
                            "q1_row_set_paired_ffn_block_plan_changed:{block_ordinal}:{first_row}:{second_row}"
                        ));
                    }
                    unsafe { launch_token_body_input_norm(driver, state, stream, block0, true)? };
                    let row0 = match block0.block_kind {
                        Q1_TOKEN_BODY_BLOCK_KIND_LINEAR => unsafe {
                            launch_linear_block_prefix_for_paired_ffn(
                                driver,
                                state,
                                stream,
                                &linear_calls0[block0.call_index as usize],
                                first_row,
                            )?
                        },
                        Q1_TOKEN_BODY_BLOCK_KIND_FULL => unsafe {
                            launch_full_block_prefix_for_paired_ffn(
                                driver,
                                state,
                                stream,
                                &full_calls0[block0.call_index as usize],
                                first_row,
                            )?
                        },
                        _ => {
                            return Err(format!(
                                "q1_row_set_body_block_kind_invalid:{block_ordinal}"
                            ))
                        }
                    };
                    unsafe { launch_token_body_input_norm(driver, state, stream, block1, true)? };
                    let row1 = match block1.block_kind {
                        Q1_TOKEN_BODY_BLOCK_KIND_LINEAR => unsafe {
                            launch_linear_block_prefix_for_paired_ffn(
                                driver,
                                state,
                                stream,
                                &linear_calls1[block1.call_index as usize],
                                second_row,
                            )?
                        },
                        Q1_TOKEN_BODY_BLOCK_KIND_FULL => unsafe {
                            launch_full_block_prefix_for_paired_ffn(
                                driver,
                                state,
                                stream,
                                &full_calls1[block1.call_index as usize],
                                second_row,
                            )?
                        },
                        _ => {
                            return Err(format!(
                                "q1_row_set_body_block_kind_invalid:{block_ordinal}"
                            ))
                        }
                    };
                    unsafe { launch_paired_ffn_body(driver, state, stream, &[row0, row1])? };
                }
            } else {
                for (block_plan, linear_calls, full_calls) in &views {
                    let block = &block_plan[block_ordinal];
                    unsafe { launch_token_body_input_norm(driver, state, stream, block, true)? };
                    match block.block_kind {
                        Q1_TOKEN_BODY_BLOCK_KIND_LINEAR => {
                            let nested = &linear_calls[block.call_index as usize];
                            unsafe { launch_linear_block_stages(driver, state, stream, nested)? };
                        }
                        Q1_TOKEN_BODY_BLOCK_KIND_FULL => {
                            let nested = &full_calls[block.call_index as usize];
                            unsafe { launch_full_block_stages(driver, state, stream, nested)? };
                        }
                        _ => {
                            return Err(format!(
                                "q1_row_set_body_block_kind_invalid:{block_ordinal}"
                            ))
                        }
                    }
                }
            }
        }
        unsafe { finish_submission(driver, state, stream)? };
        Ok(())
    })();
    if let Err(error) = result {
        state.poisoned = true;
        FAILS.fetch_add(1, Ordering::Relaxed);
        return Err(error);
    }
    if paired_ffn {
        ROW_SET_PAIRED_FFN_USES.fetch_add(1, Ordering::Relaxed);
    }
    if use_group4_ffn {
        ROW_SET_GROUP4_FFN_USES.fetch_add(1, Ordering::Relaxed);
    }

    let elapsed_us = started.elapsed().as_micros().min(u64::MAX as u128) as u64;
    let per_row_elapsed_us = elapsed_us / row_calls.len().max(1) as u64;
    let mut row_receipts = Vec::with_capacity(row_calls.len());
    for row_call in row_calls {
        let receipt = Q1TokenBodyReceipt {
            blocks_executed: Q1_TOKEN_BODY_BLOCK_COUNT,
            linear_blocks_executed: Q1_TOKEN_BODY_LINEAR_BLOCK_COUNT,
            full_blocks_executed: Q1_TOKEN_BODY_FULL_BLOCK_COUNT,
            cache_rows_after: row_call.cache_rows_before.saturating_add(1),
            elapsed_us: per_row_elapsed_us,
            requested_policy_flags: 0,
            effective_policy_flags: 0,
            host_submission_count: Q1_TOKEN_BODY_KERNEL_LAUNCH_COUNT,
            graph_capture_count: 0,
            graph_launch_count: 0,
            graph_node_count: 0,
        };
        record_token_body_execution(&receipt);
        row_receipts.push(receipt);
    }
    let row_count = row_calls.len() as u64;
    let aggregate_kernel_launch_count = if paired_ffn {
        let paired_launch_count = Q1_TOKEN_BODY_KERNEL_LAUNCH_COUNT
            .saturating_mul(row_count)
            .saturating_sub(Q1_TOKEN_BODY_BLOCK_COUNT.saturating_mul(row_count));
        if use_group4_ffn {
            paired_launch_count.saturating_sub(
                Q1_TOKEN_BODY_BLOCK_COUNT
                    .saturating_mul(5)
                    .saturating_mul(row_count / 4),
            )
        } else {
            paired_launch_count
        }
    } else {
        Q1_TOKEN_BODY_KERNEL_LAUNCH_COUNT.saturating_mul(row_count)
    };
    let shared_reuses = Q1_TOKEN_BODY_PROJECTION_COUNT.saturating_mul(row_count.saturating_sub(1));
    let aggregate = Q1RowSetBodyComponentResultV1 {
        status: Q1_ROW_SET_BODY_STATUS_OK,
        rows_executed: row_count,
        blocks_executed: Q1_TOKEN_BODY_BLOCK_COUNT.saturating_mul(row_count),
        linear_blocks_executed: Q1_TOKEN_BODY_LINEAR_BLOCK_COUNT.saturating_mul(row_count),
        full_blocks_executed: Q1_TOKEN_BODY_FULL_BLOCK_COUNT.saturating_mul(row_count),
        elapsed_us,
        kernel_launch_count: aggregate_kernel_launch_count,
        host_submission_count: aggregate_kernel_launch_count,
        shared_weight_row_reuses: shared_reuses,
        static_plan_reuses: Q1_TOKEN_BODY_BLOCK_COUNT.saturating_mul(row_count.saturating_sub(1)),
        host_stage_returns_avoided: shared_reuses,
        ..Q1RowSetBodyComponentResultV1::empty()
    };
    Ok((aggregate, row_receipts))
}

/// Execute one prompt-prefill token with exact F32 activations through every
/// Q1 FFN. Cached decode uses `execute_token_body`; prefill must not inherit
/// its Q8 activation approximation because approximation error compounds over
/// the prompt before the first sampled token.
pub unsafe fn execute_exact_prefill_token_body(
    call: &Q1TokenBodyExecuteCallV1,
) -> Result<Q1TokenBodyReceipt, String> {
    let (block_plan, linear_calls, full_calls) = unsafe { validate_token_body_call(call)? };
    if call.execution_policy_flags != 0 {
        return Err("q1_exact_prefill_graph_policy_unsupported".into());
    }
    let started = Instant::now();
    let driver = driver_api()?;
    let runtime = runtime_api()?;
    let (context, major, minor) = device_identity(driver)?;
    let stream_address = usize::try_from(call.stream_address)
        .map_err(|_| "q1_exact_prefill_stream_overflow".to_string())?;
    let stream = stream_address as CudaStream;
    let mut guard = STATE
        .get_or_init(|| Mutex::new(None))
        .lock()
        .map_err(|_| "q1_exact_prefill_backend_lock".to_string())?;
    if guard.is_none() {
        *guard = Some(initialize(runtime, driver, context, major, minor, stream)?);
    }
    let state = guard
        .as_mut()
        .expect("exact prefill backend initialized above");
    if state.context != context || state.poisoned {
        return Err("q1_exact_prefill_backend_owner_or_context_changed".into());
    }
    if !state.supported {
        HARDWARE_SKIPS.fetch_add(1, Ordering::Relaxed);
        return Err("q1_exact_prefill_backend_sm61_required".into());
    }
    ensure_full_attention_runtime(driver, state, &format!("compute_{major}{minor}"))?;
    if let Some(active_policy) = state.token_body_policy_flags {
        if active_policy != 0 {
            return Err(format!(
                "q1_exact_prefill_execution_policy_changed:{active_policy}!=0"
            ));
        }
    } else {
        state.token_body_policy_flags = Some(0);
    }

    let result = (|| {
        unsafe { bind_stream(driver, state, stream, stream_address)? };
        unsafe {
            launch_token_body_exact_prefill_blocks(
                driver,
                state,
                stream,
                block_plan,
                linear_calls,
                full_calls,
            )?
        };
        unsafe { finish_submission(driver, state, stream)? };
        Ok(call.cache_rows_before.saturating_add(1))
    })();
    let cache_rows_after = match result {
        Ok(value) => value,
        Err(error) => {
            state.poisoned = true;
            FAILS.fetch_add(1, Ordering::Relaxed);
            return Err(error);
        }
    };
    let receipt = Q1TokenBodyReceipt {
        blocks_executed: Q1_TOKEN_BODY_BLOCK_COUNT,
        linear_blocks_executed: Q1_TOKEN_BODY_LINEAR_BLOCK_COUNT,
        full_blocks_executed: Q1_TOKEN_BODY_FULL_BLOCK_COUNT,
        cache_rows_after,
        elapsed_us: started.elapsed().as_micros().min(u64::MAX as u128) as u64,
        requested_policy_flags: 0,
        effective_policy_flags: 0,
        host_submission_count: Q1_TOKEN_BODY_BLOCK_COUNT * 8,
        graph_capture_count: 0,
        graph_launch_count: 0,
        graph_node_count: 0,
    };
    record_exact_prefill_token_body_execution();
    Ok(receipt)
}

/// Execute only block zero for a qualification canary. This deliberately
/// consumes the complete validated body plan but never participates in normal
/// token execution or session accounting.
pub unsafe fn execute_first_token_body_block_for_validation(
    call: &Q1TokenBodyExecuteCallV1,
) -> Result<u64, String> {
    let (block_plan, linear_calls, full_calls) = unsafe { validate_token_body_call(call)? };
    let driver = driver_api()?;
    let runtime = runtime_api()?;
    let (context, major, minor) = device_identity(driver)?;
    let stream_address = usize::try_from(call.stream_address)
        .map_err(|_| "q1_token_body_validation_stream_overflow".to_string())?;
    let stream = stream_address as CudaStream;
    let mut guard = STATE
        .get_or_init(|| Mutex::new(None))
        .lock()
        .map_err(|_| "q1_token_body_validation_backend_lock".to_string())?;
    if guard.is_none() {
        *guard = Some(initialize(runtime, driver, context, major, minor, stream)?);
    }
    let state = guard
        .as_mut()
        .expect("validation backend initialized above");
    if state.context != context || state.poisoned {
        return Err("q1_token_body_validation_owner_or_context_changed".into());
    }
    if !state.supported {
        return Err("q1_token_body_validation_sm61_required".into());
    }
    ensure_full_attention_runtime(driver, state, &format!("compute_{major}{minor}"))?;
    let block = block_plan
        .first()
        .ok_or_else(|| "q1_token_body_validation_block_missing".to_string())?;
    let output_device_address = match block.block_kind {
        Q1_TOKEN_BODY_BLOCK_KIND_LINEAR => {
            let nested = linear_calls
                .get(block.call_index as usize)
                .ok_or_else(|| "q1_token_body_validation_linear_call_missing".to_string())?;
            unsafe { bind_stream(driver, state, stream, stream_address)? };
            unsafe { launch_token_body_input_norm(driver, state, stream, block, true)? };
            unsafe { launch_linear_block_stages(driver, state, stream, nested)? };
            nested.output_device_address
        }
        Q1_TOKEN_BODY_BLOCK_KIND_FULL => {
            let nested = full_calls
                .get(block.call_index as usize)
                .ok_or_else(|| "q1_token_body_validation_full_call_missing".to_string())?;
            unsafe { bind_stream(driver, state, stream, stream_address)? };
            unsafe { launch_token_body_input_norm(driver, state, stream, block, true)? };
            unsafe { launch_full_block_stages(driver, state, stream, nested)? };
            nested.output_device_address
        }
        _ => return Err("q1_token_body_validation_block_kind_invalid".into()),
    };
    unsafe { finish_submission(driver, state, stream)? };
    Ok(output_device_address)
}

/// Project a resident prompt matrix through block zero's four linear-attention
/// input tensors. This qualification boundary consumes the complete immutable
/// body plan but does not mutate recurrent state or production accounting.
pub unsafe fn execute_first_block_attention_projection_batch_for_validation(
    call: &Q1TokenBodyExecuteCallV1,
    batch: usize,
    input_device_address: u64,
    normalized_device_address: u64,
    normalized_capacity_values: usize,
    output_device_address: u64,
    output_capacity_values: usize,
) -> Result<u64, String> {
    let (block_plan, linear_calls, _) = unsafe { validate_token_body_call(call)? };
    if batch == 0
        || batch > Q1_PROMPT_PREFILL_MAX_ROWS
        || input_device_address == 0
        || normalized_device_address == 0
        || output_device_address == 0
    {
        return Err(format!(
            "q1_prefill_projection_validation_invalid:batch={batch}:input={input_device_address}:normalized={normalized_device_address}:output={output_device_address}"
        ));
    }
    let required_normalized_values = batch
        .checked_mul(Q1_LINEAR_HIDDEN_SIZE as usize)
        .ok_or_else(|| "q1_prefill_projection_validation_norm_values_overflow".to_string())?;
    if normalized_capacity_values < required_normalized_values {
        return Err(format!(
            "q1_prefill_projection_validation_norm_capacity:{normalized_capacity_values}<{required_normalized_values}"
        ));
    }
    let required_values = batch
        .checked_mul(Q1_LINEAR_PROJECTION_VALUES as usize)
        .ok_or_else(|| "q1_prefill_projection_validation_values_overflow".to_string())?;
    if output_capacity_values < required_values {
        return Err(format!(
            "q1_prefill_projection_validation_capacity:{output_capacity_values}<{required_values}"
        ));
    }
    let block = block_plan
        .first()
        .ok_or_else(|| "q1_prefill_projection_validation_block_missing".to_string())?;
    if block.block_kind != Q1_TOKEN_BODY_BLOCK_KIND_LINEAR || block.block_ordinal != 0 {
        return Err(format!(
            "q1_prefill_projection_validation_block_kind:{}:{}",
            block.block_ordinal, block.block_kind
        ));
    }
    let nested = linear_calls
        .get(block.call_index as usize)
        .ok_or_else(|| "q1_prefill_projection_validation_linear_call_missing".to_string())?;

    let driver = driver_api()?;
    let runtime = runtime_api()?;
    let (context, major, minor) = device_identity(driver)?;
    let stream_address = usize::try_from(call.stream_address)
        .map_err(|_| "q1_prefill_projection_validation_stream_overflow".to_string())?;
    let stream = stream_address as CudaStream;
    let mut guard = STATE
        .get_or_init(|| Mutex::new(None))
        .lock()
        .map_err(|_| "q1_prefill_projection_validation_backend_lock".to_string())?;
    if guard.is_none() {
        *guard = Some(initialize(runtime, driver, context, major, minor, stream)?);
    }
    let state = guard
        .as_mut()
        .expect("prefill projection validation backend initialized above");
    if state.context != context || state.poisoned {
        return Err("q1_prefill_projection_validation_owner_or_context_changed".into());
    }
    if !state.supported {
        return Err("q1_prefill_projection_validation_sm61_required".into());
    }
    unsafe { bind_stream(driver, state, stream, stream_address)? };
    unsafe {
        launch_first_linear_prompt_projection(
            driver,
            state,
            stream,
            block,
            nested,
            batch,
            input_device_address as usize as *const c_void,
            normalized_device_address as usize as *mut c_void,
            output_device_address as usize as *mut c_void,
        )?;
        finish_submission(driver, state, stream)?;
    }
    Ok(output_device_address)
}

/// Execute block zero through its row-sequential linear-attention core. This
/// is the first stateful block-major prefill boundary owned by the module.
#[allow(clippy::too_many_arguments)]
pub unsafe fn execute_first_block_linear_core_batch_for_validation(
    call: &Q1TokenBodyExecuteCallV1,
    batch: usize,
    input_device_address: u64,
    normalized_device_address: u64,
    normalized_capacity_values: usize,
    projection_device_address: u64,
    projection_capacity_values: usize,
    work_device_address: u64,
    work_capacity_values: usize,
    core_device_address: u64,
    core_capacity_values: usize,
) -> Result<u64, String> {
    let (block_plan, linear_calls, _) = unsafe { validate_token_body_call(call)? };
    if batch == 0
        || batch > Q1_PROMPT_PREFILL_MAX_ROWS
        || input_device_address == 0
        || normalized_device_address == 0
        || projection_device_address == 0
        || work_device_address == 0
        || core_device_address == 0
    {
        return Err(format!(
            "q1_prefill_linear_core_invalid:batch={batch}:input={input_device_address}:normalized={normalized_device_address}:projection={projection_device_address}:work={work_device_address}:core={core_device_address}"
        ));
    }
    for (name, actual, per_row) in [
        (
            "normalized",
            normalized_capacity_values,
            Q1_LINEAR_HIDDEN_SIZE as usize,
        ),
        (
            "projection",
            projection_capacity_values,
            Q1_LINEAR_PROJECTION_VALUES as usize,
        ),
        ("work", work_capacity_values, Q1_LINEAR_QKV_DIM as usize),
        ("core", core_capacity_values, Q1_LINEAR_VALUE_DIM as usize),
    ] {
        let required = batch
            .checked_mul(per_row)
            .ok_or_else(|| format!("q1_prefill_linear_core_{name}_overflow"))?;
        if actual < required {
            return Err(format!(
                "q1_prefill_linear_core_{name}_capacity:{actual}<{required}"
            ));
        }
    }
    let block = block_plan
        .first()
        .ok_or_else(|| "q1_prefill_linear_core_block_missing".to_string())?;
    if block.block_kind != Q1_TOKEN_BODY_BLOCK_KIND_LINEAR || block.block_ordinal != 0 {
        return Err(format!(
            "q1_prefill_linear_core_block_kind:{}:{}",
            block.block_ordinal, block.block_kind
        ));
    }
    let nested = linear_calls
        .get(block.call_index as usize)
        .ok_or_else(|| "q1_prefill_linear_core_call_missing".to_string())?;

    let driver = driver_api()?;
    let runtime = runtime_api()?;
    let (context, major, minor) = device_identity(driver)?;
    let stream_address = usize::try_from(call.stream_address)
        .map_err(|_| "q1_prefill_linear_core_stream_overflow".to_string())?;
    let stream = stream_address as CudaStream;
    let mut guard = STATE
        .get_or_init(|| Mutex::new(None))
        .lock()
        .map_err(|_| "q1_prefill_linear_core_backend_lock".to_string())?;
    if guard.is_none() {
        *guard = Some(initialize(runtime, driver, context, major, minor, stream)?);
    }
    let state = guard
        .as_mut()
        .expect("prefill linear core backend initialized above");
    if state.context != context || state.poisoned {
        return Err("q1_prefill_linear_core_owner_or_context_changed".into());
    }
    if !state.supported {
        return Err("q1_prefill_linear_core_sm61_required".into());
    }
    let state_rows = state
        .linear_states
        .get(&nested.state_handle)
        .ok_or_else(|| "q1_prefill_linear_core_state_missing".to_string())?
        .cache_rows;
    if state_rows != call.cache_rows_before {
        return Err(format!(
            "q1_prefill_linear_core_rows:{state_rows}!={}",
            call.cache_rows_before
        ));
    }
    unsafe {
        bind_stream(driver, state, stream, stream_address)?;
        launch_first_linear_prompt_projection(
            driver,
            state,
            stream,
            block,
            nested,
            batch,
            input_device_address as usize as *const c_void,
            normalized_device_address as usize as *mut c_void,
            projection_device_address as usize as *mut c_void,
        )?;
        launch_linear_attention_rows(
            driver,
            state,
            stream,
            nested,
            batch,
            projection_device_address as usize as *const f32,
            work_device_address as usize as *mut f32,
            core_device_address as usize as *mut f32,
        )?;
        finish_submission(driver, state, stream)?;
    }
    Ok(core_device_address)
}

/// Execute block zero through its SSM output projection without applying the
/// residual/RMSNorm or FFN tail. This narrow validation boundary identifies
/// whether a parity defect lives in linear attention or after its projection;
/// production continues to use the complete block lifecycle below.
pub unsafe fn execute_first_block_ssm_output_batch_for_validation(
    call: &Q1TokenBodyExecuteCallV1,
    batch: usize,
    buffers: Q1PromptBlockBuffers,
) -> Result<u64, String> {
    let (block_plan, linear_calls, _) = unsafe { validate_token_body_call(call)? };
    if batch == 0 || batch > Q1_PROMPT_PREFILL_MAX_ROWS {
        return Err(format!("q1_prefill_ssm_output_batch_invalid:{batch}"));
    }
    for (name, address) in [
        ("input", buffers.input_device_address),
        ("normalized", buffers.normalized_device_address),
        ("projection", buffers.projection_device_address),
        ("work", buffers.work_device_address),
        ("core", buffers.core_device_address),
        ("ssm_output", buffers.mixer_after_device_address),
    ] {
        if address == 0 {
            return Err(format!("q1_prefill_ssm_output_{name}_address_missing"));
        }
    }
    for (name, actual, per_row) in [
        (
            "normalized",
            buffers.normalized_capacity_values,
            Q1_LINEAR_HIDDEN_SIZE as usize,
        ),
        (
            "projection",
            buffers.projection_capacity_values,
            Q1_LINEAR_PROJECTION_VALUES as usize,
        ),
        (
            "work",
            buffers.work_capacity_values,
            Q1_LINEAR_QKV_DIM as usize,
        ),
        (
            "core",
            buffers.core_capacity_values,
            Q1_LINEAR_VALUE_DIM as usize,
        ),
        (
            "ssm_output",
            buffers.mixer_after_capacity_values,
            Q1_Q8_FFN_HIDDEN_SIZE,
        ),
    ] {
        let required = batch
            .checked_mul(per_row)
            .ok_or_else(|| format!("q1_prefill_ssm_output_{name}_overflow"))?;
        if actual < required {
            return Err(format!(
                "q1_prefill_ssm_output_{name}_capacity:{actual}<{required}"
            ));
        }
    }
    let block = block_plan
        .first()
        .ok_or_else(|| "q1_prefill_ssm_output_block_missing".to_string())?;
    if block.block_kind != Q1_TOKEN_BODY_BLOCK_KIND_LINEAR || block.block_ordinal != 0 {
        return Err(format!(
            "q1_prefill_ssm_output_block_kind:{}:{}",
            block.block_ordinal, block.block_kind
        ));
    }
    let nested = linear_calls
        .get(block.call_index as usize)
        .ok_or_else(|| "q1_prefill_ssm_output_call_missing".to_string())?;

    let driver = driver_api()?;
    let runtime = runtime_api()?;
    let (context, major, minor) = device_identity(driver)?;
    let stream_address = usize::try_from(call.stream_address)
        .map_err(|_| "q1_prefill_ssm_output_stream_overflow".to_string())?;
    let stream = stream_address as CudaStream;
    let mut guard = STATE
        .get_or_init(|| Mutex::new(None))
        .lock()
        .map_err(|_| "q1_prefill_ssm_output_backend_lock".to_string())?;
    if guard.is_none() {
        *guard = Some(initialize(runtime, driver, context, major, minor, stream)?);
    }
    let state = guard
        .as_mut()
        .expect("prefill SSM output backend initialized above");
    if state.context != context || state.poisoned {
        return Err("q1_prefill_ssm_output_owner_or_context_changed".into());
    }
    if !state.supported {
        return Err("q1_prefill_ssm_output_sm61_required".into());
    }
    let state_rows = state
        .linear_states
        .get(&nested.state_handle)
        .ok_or_else(|| "q1_prefill_ssm_output_state_missing".to_string())?
        .cache_rows;
    if state_rows != call.cache_rows_before {
        return Err(format!(
            "q1_prefill_ssm_output_rows:{state_rows}!={}",
            call.cache_rows_before
        ));
    }

    unsafe {
        bind_stream(driver, state, stream, stream_address)?;
        launch_first_linear_prompt_projection(
            driver,
            state,
            stream,
            block,
            nested,
            batch,
            buffers.input_device_address as usize as *const c_void,
            buffers.normalized_device_address as usize as *mut c_void,
            buffers.projection_device_address as usize as *mut c_void,
        )?;
        launch_linear_attention_rows(
            driver,
            state,
            stream,
            nested,
            batch,
            buffers.projection_device_address as usize as *const f32,
            buffers.work_device_address as usize as *mut f32,
            buffers.core_device_address as usize as *mut f32,
        )?;
        launch_prompt_attention_output_projection_batch(
            driver,
            state,
            stream,
            nested.ssm_out_payload_device_address as usize as *const u8,
            buffers.core_device_address as usize as *const c_void,
            buffers.mixer_after_device_address as usize as *mut c_void,
            batch,
        )?;
        finish_submission(driver, state, stream)?;
    }
    Ok(buffers.mixer_after_device_address)
}

/// Execute block zero as one block-major exact-prefill lifecycle. The prompt
/// matrix remains device-resident from input normalization through Q1 down and
/// the backend exposes only the completed block output.
pub unsafe fn execute_linear_block_exact_prefill_batch_for_validation(
    call: &Q1TokenBodyExecuteCallV1,
    block_ordinal: usize,
    batch: usize,
    buffers: Q1PromptBlockBuffers,
) -> Result<u64, String> {
    let (block_plan, linear_calls, _) = unsafe { validate_token_body_call(call)? };
    if batch == 0 || batch > Q1_PROMPT_PREFILL_MAX_ROWS {
        return Err(format!("q1_prefill_linear_block_batch_invalid:{batch}"));
    }
    for (name, address) in [
        ("input", buffers.input_device_address),
        ("normalized", buffers.normalized_device_address),
        ("projection", buffers.projection_device_address),
        ("work", buffers.work_device_address),
        ("core", buffers.core_device_address),
        ("mixer_after", buffers.mixer_after_device_address),
        ("ffn_input", buffers.ffn_input_device_address),
        ("gate_up", buffers.gate_up_device_address),
        ("output", buffers.output_device_address),
    ] {
        if address == 0 {
            return Err(format!("q1_prefill_linear_block_{name}_address_missing"));
        }
    }
    for (name, actual, per_row) in [
        (
            "normalized",
            buffers.normalized_capacity_values,
            Q1_LINEAR_HIDDEN_SIZE as usize,
        ),
        (
            "projection",
            buffers.projection_capacity_values,
            Q1_LINEAR_PROJECTION_VALUES as usize,
        ),
        (
            "work",
            buffers.work_capacity_values,
            Q1_LINEAR_QKV_DIM as usize,
        ),
        (
            "core",
            buffers.core_capacity_values,
            Q1_LINEAR_VALUE_DIM as usize,
        ),
        (
            "mixer_after",
            buffers.mixer_after_capacity_values,
            Q1_Q8_FFN_HIDDEN_SIZE,
        ),
        (
            "ffn_input",
            buffers.ffn_input_capacity_values,
            Q1_Q8_FFN_HIDDEN_SIZE,
        ),
        (
            "gate_up",
            buffers.gate_up_capacity_values,
            2 * Q1_Q8_FFN_INTERMEDIATE_SIZE,
        ),
        (
            "output",
            buffers.output_capacity_values,
            Q1_Q8_FFN_HIDDEN_SIZE,
        ),
    ] {
        let required = batch
            .checked_mul(per_row)
            .ok_or_else(|| format!("q1_prefill_linear_block_{name}_overflow"))?;
        if actual < required {
            return Err(format!(
                "q1_prefill_linear_block_{name}_capacity:{actual}<{required}"
            ));
        }
    }
    let block = block_plan
        .get(block_ordinal)
        .ok_or_else(|| format!("q1_prefill_linear_block_missing:{block_ordinal}"))?;
    if block.block_kind != Q1_TOKEN_BODY_BLOCK_KIND_LINEAR
        || block.block_ordinal as usize != block_ordinal
    {
        return Err(format!(
            "q1_prefill_linear_block_kind:{block_ordinal}:{}:{}",
            block.block_ordinal, block.block_kind,
        ));
    }
    let nested = linear_calls
        .get(block.call_index as usize)
        .ok_or_else(|| "q1_prefill_linear_block_call_missing".to_string())?;

    let driver = driver_api()?;
    let runtime = runtime_api()?;
    let (context, major, minor) = device_identity(driver)?;
    let stream_address = usize::try_from(call.stream_address)
        .map_err(|_| "q1_prefill_linear_block_stream_overflow".to_string())?;
    let stream = stream_address as CudaStream;
    let mut guard = STATE
        .get_or_init(|| Mutex::new(None))
        .lock()
        .map_err(|_| "q1_prefill_linear_block_backend_lock".to_string())?;
    if guard.is_none() {
        *guard = Some(initialize(runtime, driver, context, major, minor, stream)?);
    }
    let state = guard
        .as_mut()
        .expect("prefill linear block backend initialized above");
    if state.context != context || state.poisoned {
        return Err("q1_prefill_linear_block_owner_or_context_changed".into());
    }
    if !state.supported {
        return Err("q1_prefill_linear_block_sm61_required".into());
    }
    let state_rows = state
        .linear_states
        .get(&nested.state_handle)
        .ok_or_else(|| "q1_prefill_linear_block_state_missing".to_string())?
        .cache_rows;
    if state_rows != call.cache_rows_before {
        return Err(format!(
            "q1_prefill_linear_block_rows:{state_rows}!={}",
            call.cache_rows_before
        ));
    }

    unsafe {
        bind_stream(driver, state, stream, stream_address)?;
        launch_first_linear_prompt_projection(
            driver,
            state,
            stream,
            block,
            nested,
            batch,
            buffers.input_device_address as usize as *const c_void,
            buffers.normalized_device_address as usize as *mut c_void,
            buffers.projection_device_address as usize as *mut c_void,
        )?;
        launch_linear_attention_rows(
            driver,
            state,
            stream,
            nested,
            batch,
            buffers.projection_device_address as usize as *const f32,
            buffers.work_device_address as usize as *mut f32,
            buffers.core_device_address as usize as *mut f32,
        )?;
        launch_prompt_attention_output_projection_batch(
            driver,
            state,
            stream,
            nested.ssm_out_payload_device_address as usize as *const u8,
            buffers.core_device_address as usize as *const c_void,
            buffers.mixer_after_device_address as usize as *mut c_void,
            batch,
        )?;
        launch_residual_rmsnorm_pair_rows(
            driver,
            state,
            stream,
            buffers.input_device_address as usize as *const c_void,
            buffers.mixer_after_device_address as usize as *mut c_void,
            nested.post_attention_norm_device_address as usize as *const c_void,
            buffers.ffn_input_device_address as usize as *mut c_void,
            batch,
        )?;
        launch_exact_prefill_ffn_body_stages_batch(
            driver,
            state,
            stream,
            nested.ffn_payload_device_addresses[0] as usize as *const u8,
            nested.ffn_payload_device_addresses[1] as usize as *const u8,
            nested.ffn_payload_device_addresses[2] as usize as *const u8,
            buffers.ffn_input_device_address as usize as *const c_void,
            buffers.gate_up_device_address as usize as *mut c_void,
            buffers.mixer_after_device_address as usize as *const c_void,
            buffers.output_device_address as usize as *mut c_void,
            batch,
            1.0,
            None,
        )?;
        finish_submission(driver, state, stream)?;
    }
    Ok(buffers.output_device_address)
}

/// Execute one full-attention block over a resident prompt matrix. K/V append,
/// causal attention, output projection, normalization, and exact Q1 FFN stay
/// under one backend-owned stream lifecycle.
pub unsafe fn execute_full_block_exact_prefill_batch_for_validation(
    call: &Q1TokenBodyExecuteCallV1,
    block_ordinal: usize,
    batch: usize,
    buffers: Q1PromptBlockBuffers,
) -> Result<u64, String> {
    let (block_plan, _, full_calls) = unsafe { validate_token_body_call(call)? };
    if batch == 0 || batch > Q1_FULL_BLOCK_MAX_QUALIFIED_ROWS as usize {
        return Err(format!("q1_prefill_full_block_batch_invalid:{batch}"));
    }
    for (name, address) in [
        ("input", buffers.input_device_address),
        ("normalized", buffers.normalized_device_address),
        ("projection", buffers.projection_device_address),
        ("core", buffers.core_device_address),
        ("mixer_after", buffers.mixer_after_device_address),
        ("ffn_input", buffers.ffn_input_device_address),
        ("gate_up", buffers.gate_up_device_address),
        ("output", buffers.output_device_address),
    ] {
        if address == 0 {
            return Err(format!("q1_prefill_full_block_{name}_address_missing"));
        }
    }
    let projection_values_per_row = (Q1_FULL_BLOCK_QUERY_SIZE + 2 * Q1_FULL_BLOCK_KV_SIZE) as usize;
    for (name, actual, per_row) in [
        (
            "normalized",
            buffers.normalized_capacity_values,
            Q1_FULL_BLOCK_HIDDEN_SIZE as usize,
        ),
        (
            "projection",
            buffers.projection_capacity_values,
            projection_values_per_row,
        ),
        (
            "core",
            buffers.core_capacity_values,
            Q1_FULL_BLOCK_ATTENTION_OUTPUT_SIZE as usize,
        ),
        (
            "mixer_after",
            buffers.mixer_after_capacity_values,
            Q1_FULL_BLOCK_HIDDEN_SIZE as usize,
        ),
        (
            "ffn_input",
            buffers.ffn_input_capacity_values,
            Q1_FULL_BLOCK_HIDDEN_SIZE as usize,
        ),
        (
            "gate_up",
            buffers.gate_up_capacity_values,
            2 * Q1_FULL_BLOCK_INTERMEDIATE_SIZE as usize,
        ),
        (
            "output",
            buffers.output_capacity_values,
            Q1_FULL_BLOCK_HIDDEN_SIZE as usize,
        ),
    ] {
        let required = batch
            .checked_mul(per_row)
            .ok_or_else(|| format!("q1_prefill_full_block_{name}_overflow"))?;
        if actual < required {
            return Err(format!(
                "q1_prefill_full_block_{name}_capacity:{actual}<{required}"
            ));
        }
    }
    let block = block_plan
        .get(block_ordinal)
        .ok_or_else(|| format!("q1_prefill_full_block_missing:{block_ordinal}"))?;
    if block.block_kind != Q1_TOKEN_BODY_BLOCK_KIND_FULL
        || block.block_ordinal as usize != block_ordinal
    {
        return Err(format!(
            "q1_prefill_full_block_kind:{block_ordinal}:{}:{}",
            block.block_ordinal, block.block_kind,
        ));
    }
    let nested = full_calls
        .get(block.call_index as usize)
        .ok_or_else(|| "q1_prefill_full_block_call_missing".to_string())?;
    let cache_rows_after = nested
        .cache_rows_before
        .checked_add(batch as u64)
        .ok_or_else(|| "q1_prefill_full_block_cache_rows_overflow".to_string())?;
    if cache_rows_after > nested.cache_capacity_rows
        || cache_rows_after > Q1_FULL_BLOCK_MAX_TILED_ROWS
    {
        return Err(format!(
            "q1_prefill_full_block_cache_capacity:{cache_rows_after}>{}",
            nested.cache_capacity_rows
        ));
    }

    let driver = driver_api()?;
    let runtime = runtime_api()?;
    let (context, major, minor) = device_identity(driver)?;
    let stream_address = usize::try_from(call.stream_address)
        .map_err(|_| "q1_prefill_full_block_stream_overflow".to_string())?;
    let stream = stream_address as CudaStream;
    let mut guard = STATE
        .get_or_init(|| Mutex::new(None))
        .lock()
        .map_err(|_| "q1_prefill_full_block_backend_lock".to_string())?;
    if guard.is_none() {
        *guard = Some(initialize(runtime, driver, context, major, minor, stream)?);
    }
    let state = guard
        .as_mut()
        .expect("prefill full block backend initialized above");
    if state.context != context || state.poisoned {
        return Err("q1_prefill_full_block_owner_or_context_changed".into());
    }
    if !state.supported {
        return Err("q1_prefill_full_block_sm61_required".into());
    }
    let architecture = format!("compute_{major}{minor}");
    ensure_full_attention_runtime(driver, state, &architecture)?;

    let q_values = batch
        .checked_mul(Q1_FULL_BLOCK_QUERY_SIZE as usize)
        .ok_or_else(|| "q1_prefill_full_block_q_values_overflow".to_string())?;
    let kv_values = batch
        .checked_mul(Q1_FULL_BLOCK_KV_SIZE as usize)
        .ok_or_else(|| "q1_prefill_full_block_kv_values_overflow".to_string())?;
    let projection = buffers.projection_device_address as usize as *mut f32;
    let q_ptr = projection as *const f32;
    let k_ptr = unsafe { projection.add(q_values) } as *const f32;
    let v_ptr = unsafe { projection.add(q_values + kv_values) } as *const f32;
    unsafe {
        bind_stream(driver, state, stream, stream_address)?;
        launch_token_input_rmsnorm_rows(
            driver,
            state,
            stream,
            buffers.input_device_address as usize as *const c_void,
            block.attention_norm_device_address as usize as *const c_void,
            buffers.normalized_device_address as usize as *mut c_void,
            batch,
            1.0e-6,
        )?;
        launch_prompt_attention_input_projection_batch(
            driver,
            state,
            stream,
            &nested
                .attention_payload_device_addresses
                .map(|address| address as usize as *const u8),
            &[0, q_values as u64, (q_values + kv_values) as u64],
            &[
                Q1_FULL_BLOCK_QUERY_SIZE,
                Q1_FULL_BLOCK_KV_SIZE,
                Q1_FULL_BLOCK_KV_SIZE,
            ],
            buffers.normalized_device_address as usize as *const c_void,
            buffers.projection_device_address as usize as *mut c_void,
            batch,
            Q1_FULL_BLOCK_QUERY_SIZE as usize,
        )?;
        launch_full_attention_rows(
            driver,
            state,
            &architecture,
            stream,
            nested.is_primary_bf16(),
            nested.has_q8_history(),
            q_ptr,
            k_ptr,
            v_ptr,
            nested.q_norm_device_address as usize as *const f32,
            nested.k_norm_device_address as usize as *const f32,
            nested.k_cache_device_address as usize as *mut f32,
            nested.v_cache_device_address as usize as *mut f32,
            buffers.core_device_address as usize as *mut f32,
            nested.cache_rows_before,
            batch,
            nested.rope_theta,
            nested.eps,
        )?;
        launch_grouped_projection_f32_batch(
            driver,
            state,
            stream,
            &[nested.attention_output_payload_device_address as usize as *const u8],
            &[0],
            &[Q1_FULL_BLOCK_HIDDEN_SIZE],
            buffers.core_device_address as usize as *const c_void,
            buffers.mixer_after_device_address as usize as *mut c_void,
            batch,
            Q1_FULL_BLOCK_HIDDEN_SIZE as usize,
            Q1_FULL_BLOCK_ATTENTION_OUTPUT_SIZE as usize,
            1.0,
            0.0,
        )?;
        launch_residual_rmsnorm_pair_rows(
            driver,
            state,
            stream,
            buffers.input_device_address as usize as *const c_void,
            buffers.mixer_after_device_address as usize as *mut c_void,
            nested.post_attention_norm_device_address as usize as *const c_void,
            buffers.ffn_input_device_address as usize as *mut c_void,
            batch,
        )?;
        launch_exact_prefill_ffn_body_stages_batch(
            driver,
            state,
            stream,
            nested.ffn_payload_device_addresses[0] as usize as *const u8,
            nested.ffn_payload_device_addresses[1] as usize as *const u8,
            nested.ffn_payload_device_addresses[2] as usize as *const u8,
            buffers.ffn_input_device_address as usize as *const c_void,
            buffers.gate_up_device_address as usize as *mut c_void,
            buffers.mixer_after_device_address as usize as *const c_void,
            buffers.output_device_address as usize as *mut c_void,
            batch,
            1.0,
            None,
        )?;
        finish_submission(driver, state, stream)?;
    }
    Ok(buffers.output_device_address)
}

/// Execute the complete captured prompt body under one Rust-owned backend
/// lifecycle. Callers provide a prevalidated device buffer plan; hidden-state
/// handoff between adjacent blocks must be exact and no block may surface a
/// host completion boundary.
pub unsafe fn execute_prompt_body_exact_prefill_batch(
    call: &Q1TokenBodyExecuteCallV1,
    batch: usize,
    buffers: &[Q1PromptBlockBuffers],
) -> Result<u64, String> {
    let (block_plan, linear_calls, full_calls) = unsafe { validate_token_body_call(call)? };
    if call.execution_policy_flags != 0 {
        return Err("q1_prefill_body_graph_policy_unsupported".into());
    }
    if batch == 0 || batch > Q1_FULL_BLOCK_MAX_QUALIFIED_ROWS as usize {
        return Err(format!("q1_prefill_body_batch_invalid:{batch}"));
    }
    if buffers.len() != block_plan.len() {
        return Err(format!(
            "q1_prefill_body_buffer_count:{}!={}",
            buffers.len(),
            block_plan.len()
        ));
    }
    for (index, (block, buffer)) in block_plan.iter().zip(buffers).enumerate() {
        if block.block_ordinal as usize != index {
            return Err(format!(
                "q1_prefill_body_block_ordinal:{index}!={}",
                block.block_ordinal
            ));
        }
        if index > 0 && buffer.input_device_address != buffers[index - 1].output_device_address {
            return Err(format!("q1_prefill_body_hidden_chain_broken:b{index}"));
        }
        let (projection_values, core_values) = match block.block_kind {
            Q1_TOKEN_BODY_BLOCK_KIND_LINEAR => (
                Q1_LINEAR_PROJECTION_VALUES as usize,
                Q1_LINEAR_VALUE_DIM as usize,
            ),
            Q1_TOKEN_BODY_BLOCK_KIND_FULL => (
                (Q1_FULL_BLOCK_QUERY_SIZE + 2 * Q1_FULL_BLOCK_KV_SIZE) as usize,
                Q1_FULL_BLOCK_ATTENTION_OUTPUT_SIZE as usize,
            ),
            other => {
                return Err(format!(
                    "q1_prefill_body_block_kind_invalid:b{index}:{other}"
                ))
            }
        };
        validate_prompt_block_buffers(batch, buffer, projection_values, core_values, index)?;
    }

    let driver = driver_api()?;
    let runtime = runtime_api()?;
    let (context, major, minor) = device_identity(driver)?;
    let stream_address = usize::try_from(call.stream_address)
        .map_err(|_| "q1_prefill_body_stream_overflow".to_string())?;
    let stream = stream_address as CudaStream;
    let mut guard = STATE
        .get_or_init(|| Mutex::new(None))
        .lock()
        .map_err(|_| "q1_prefill_body_backend_lock".to_string())?;
    if guard.is_none() {
        *guard = Some(initialize(runtime, driver, context, major, minor, stream)?);
    }
    let state = guard
        .as_mut()
        .expect("prefill body backend initialized above");
    if state.context != context || state.poisoned {
        return Err("q1_prefill_body_owner_or_context_changed".into());
    }
    if !state.supported {
        return Err("q1_prefill_body_sm61_required".into());
    }
    let architecture = format!("compute_{major}{minor}");
    ensure_full_attention_runtime(driver, state, &architecture)?;
    if let Some(active_policy) = state.token_body_policy_flags {
        if active_policy != 0 {
            return Err(format!(
                "q1_prefill_body_execution_policy_changed:{active_policy}!=0"
            ));
        }
    } else {
        state.token_body_policy_flags = Some(0);
    }
    for block in block_plan {
        match block.block_kind {
            Q1_TOKEN_BODY_BLOCK_KIND_LINEAR => {
                let nested = linear_calls.get(block.call_index as usize).ok_or_else(|| {
                    format!("q1_prefill_body_linear_missing:b{}", block.block_ordinal)
                })?;
                let state_rows = state
                    .linear_states
                    .get(&nested.state_handle)
                    .ok_or_else(|| {
                        format!(
                            "q1_prefill_body_linear_state_missing:b{}",
                            block.block_ordinal
                        )
                    })?
                    .cache_rows;
                if state_rows != call.cache_rows_before {
                    return Err(format!(
                        "q1_prefill_body_linear_rows:b{}:{state_rows}!={}",
                        block.block_ordinal, call.cache_rows_before
                    ));
                }
            }
            Q1_TOKEN_BODY_BLOCK_KIND_FULL => {
                let nested = full_calls.get(block.call_index as usize).ok_or_else(|| {
                    format!("q1_prefill_body_full_missing:b{}", block.block_ordinal)
                })?;
                let rows_after = nested
                    .cache_rows_before
                    .checked_add(batch as u64)
                    .ok_or_else(|| "q1_prefill_body_full_rows_overflow".to_string())?;
                if nested.cache_rows_before != call.cache_rows_before
                    || rows_after > nested.cache_capacity_rows
                    || rows_after > Q1_FULL_BLOCK_MAX_TILED_ROWS
                {
                    return Err(format!(
                        "q1_prefill_body_full_rows:b{}:{}+{batch}>{}",
                        block.block_ordinal, nested.cache_rows_before, nested.cache_capacity_rows
                    ));
                }
            }
            _ => unreachable!("block kind validated above"),
        }
    }

    unsafe {
        bind_stream(driver, state, stream, stream_address)?;
        for (block, buffer) in block_plan.iter().zip(buffers) {
            match block.block_kind {
                Q1_TOKEN_BODY_BLOCK_KIND_LINEAR => {
                    let nested = &linear_calls[block.call_index as usize];
                    launch_prompt_linear_block_stages(
                        driver, runtime, state, stream, block, nested, batch, *buffer,
                    )?;
                }
                Q1_TOKEN_BODY_BLOCK_KIND_FULL => {
                    let nested = &full_calls[block.call_index as usize];
                    launch_prompt_full_block_stages(
                        driver,
                        runtime,
                        state,
                        &architecture,
                        stream,
                        block,
                        nested,
                        batch,
                        *buffer,
                    )?;
                }
                _ => unreachable!("block kind validated above"),
            }
        }
        finish_submission(driver, state, stream)?;
    }
    record_exact_prefill_prompt_body_execution(batch as u64);
    buffers
        .last()
        .map(|buffer| buffer.output_device_address)
        .ok_or_else(|| "q1_prefill_body_output_missing".to_string())
}

/// Qualification alias retained so parity canaries remain explicit at their
/// call sites while exercising the same production implementation.
pub unsafe fn execute_prompt_body_exact_prefill_batch_for_validation(
    call: &Q1TokenBodyExecuteCallV1,
    batch: usize,
    buffers: &[Q1PromptBlockBuffers],
) -> Result<u64, String> {
    unsafe { execute_prompt_body_exact_prefill_batch(call, batch, buffers) }
}

fn validate_prompt_block_buffers(
    batch: usize,
    buffers: &Q1PromptBlockBuffers,
    projection_values_per_row: usize,
    core_values_per_row: usize,
    block_ordinal: usize,
) -> Result<(), String> {
    for (name, address) in [
        ("input", buffers.input_device_address),
        ("normalized", buffers.normalized_device_address),
        ("projection", buffers.projection_device_address),
        ("work", buffers.work_device_address),
        ("core", buffers.core_device_address),
        ("mixer_after", buffers.mixer_after_device_address),
        ("ffn_input", buffers.ffn_input_device_address),
        ("gate_up", buffers.gate_up_device_address),
        ("output", buffers.output_device_address),
    ] {
        if address == 0 {
            return Err(format!(
                "q1_prefill_body_{name}_address_missing:b{block_ordinal}"
            ));
        }
    }
    for (name, actual, per_row) in [
        (
            "normalized",
            buffers.normalized_capacity_values,
            Q1_Q8_FFN_HIDDEN_SIZE,
        ),
        (
            "projection",
            buffers.projection_capacity_values,
            projection_values_per_row,
        ),
        (
            "work",
            buffers.work_capacity_values,
            Q1_LINEAR_QKV_DIM as usize,
        ),
        ("core", buffers.core_capacity_values, core_values_per_row),
        (
            "mixer_after",
            buffers.mixer_after_capacity_values,
            Q1_Q8_FFN_HIDDEN_SIZE,
        ),
        (
            "ffn_input",
            buffers.ffn_input_capacity_values,
            Q1_Q8_FFN_HIDDEN_SIZE,
        ),
        (
            "gate_up",
            buffers.gate_up_capacity_values,
            2 * Q1_Q8_FFN_INTERMEDIATE_SIZE,
        ),
        (
            "output",
            buffers.output_capacity_values,
            Q1_Q8_FFN_HIDDEN_SIZE,
        ),
    ] {
        let required = batch
            .checked_mul(per_row)
            .ok_or_else(|| format!("q1_prefill_body_{name}_overflow:b{block_ordinal}"))?;
        if actual < required {
            return Err(format!(
                "q1_prefill_body_{name}_capacity:b{block_ordinal}:{actual}<{required}"
            ));
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
unsafe fn launch_prompt_linear_block_stages(
    driver: DriverApi,
    runtime: RuntimeApi,
    state: &mut State,
    stream: CudaStream,
    block: &Q1TokenBodyBlockPlanV1,
    nested: &Q1LinearBlockExecuteCallV1,
    batch: usize,
    buffers: Q1PromptBlockBuffers,
) -> Result<(), String> {
    unsafe {
        record_prompt_prefill_profile_marker(
            runtime,
            state,
            stream,
            block.block_ordinal,
            block.block_kind,
            0,
        )?;
        launch_first_linear_prompt_projection(
            driver,
            state,
            stream,
            block,
            nested,
            batch,
            buffers.input_device_address as usize as *const c_void,
            buffers.normalized_device_address as usize as *mut c_void,
            buffers.projection_device_address as usize as *mut c_void,
        )?;
        record_prompt_prefill_profile_marker(
            runtime,
            state,
            stream,
            block.block_ordinal,
            block.block_kind,
            1,
        )?;
        launch_linear_attention_rows(
            driver,
            state,
            stream,
            nested,
            batch,
            buffers.projection_device_address as usize as *const f32,
            buffers.work_device_address as usize as *mut f32,
            buffers.core_device_address as usize as *mut f32,
        )?;
        record_prompt_prefill_profile_marker(
            runtime,
            state,
            stream,
            block.block_ordinal,
            block.block_kind,
            2,
        )?;
        launch_prompt_attention_output_projection_batch(
            driver,
            state,
            stream,
            nested.ssm_out_payload_device_address as usize as *const u8,
            buffers.core_device_address as usize as *const c_void,
            buffers.mixer_after_device_address as usize as *mut c_void,
            batch,
        )?;
        record_prompt_prefill_profile_marker(
            runtime,
            state,
            stream,
            block.block_ordinal,
            block.block_kind,
            3,
        )?;
        launch_prompt_block_tail(
            driver,
            runtime,
            state,
            stream,
            block.block_ordinal,
            block.block_kind,
            nested.post_attention_norm_device_address,
            nested.ffn_payload_device_addresses,
            batch,
            buffers,
        )
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn launch_prompt_full_block_stages(
    driver: DriverApi,
    runtime: RuntimeApi,
    state: &mut State,
    architecture: &str,
    stream: CudaStream,
    block: &Q1TokenBodyBlockPlanV1,
    nested: &Q1FullBlockExecuteCallV1,
    batch: usize,
    buffers: Q1PromptBlockBuffers,
) -> Result<(), String> {
    let q_values = batch
        .checked_mul(Q1_FULL_BLOCK_QUERY_SIZE as usize)
        .ok_or_else(|| "q1_prefill_body_q_values_overflow".to_string())?;
    let kv_values = batch
        .checked_mul(Q1_FULL_BLOCK_KV_SIZE as usize)
        .ok_or_else(|| "q1_prefill_body_kv_values_overflow".to_string())?;
    let projection = buffers.projection_device_address as usize as *mut f32;
    let q_ptr = projection as *const f32;
    let k_ptr = unsafe { projection.add(q_values) } as *const f32;
    let v_ptr = unsafe { projection.add(q_values + kv_values) } as *const f32;
    unsafe {
        record_prompt_prefill_profile_marker(
            runtime,
            state,
            stream,
            block.block_ordinal,
            block.block_kind,
            0,
        )?;
        launch_token_input_rmsnorm_rows(
            driver,
            state,
            stream,
            buffers.input_device_address as usize as *const c_void,
            block.attention_norm_device_address as usize as *const c_void,
            buffers.normalized_device_address as usize as *mut c_void,
            batch,
            1.0e-6,
        )?;
        launch_prompt_attention_input_projection_batch(
            driver,
            state,
            stream,
            &nested
                .attention_payload_device_addresses
                .map(|address| address as usize as *const u8),
            &[0, q_values as u64, (q_values + kv_values) as u64],
            &[
                Q1_FULL_BLOCK_QUERY_SIZE,
                Q1_FULL_BLOCK_KV_SIZE,
                Q1_FULL_BLOCK_KV_SIZE,
            ],
            buffers.normalized_device_address as usize as *const c_void,
            buffers.projection_device_address as usize as *mut c_void,
            batch,
            Q1_FULL_BLOCK_QUERY_SIZE as usize,
        )?;
        record_prompt_prefill_profile_marker(
            runtime,
            state,
            stream,
            block.block_ordinal,
            block.block_kind,
            1,
        )?;
        launch_full_attention_rows(
            driver,
            state,
            architecture,
            stream,
            nested.is_primary_bf16(),
            nested.has_q8_history(),
            q_ptr,
            k_ptr,
            v_ptr,
            nested.q_norm_device_address as usize as *const f32,
            nested.k_norm_device_address as usize as *const f32,
            nested.k_cache_device_address as usize as *mut f32,
            nested.v_cache_device_address as usize as *mut f32,
            buffers.core_device_address as usize as *mut f32,
            nested.cache_rows_before,
            batch,
            nested.rope_theta,
            nested.eps,
        )?;
        record_prompt_prefill_profile_marker(
            runtime,
            state,
            stream,
            block.block_ordinal,
            block.block_kind,
            2,
        )?;
        launch_grouped_projection_f32_batch(
            driver,
            state,
            stream,
            &[nested.attention_output_payload_device_address as usize as *const u8],
            &[0],
            &[Q1_FULL_BLOCK_HIDDEN_SIZE],
            buffers.core_device_address as usize as *const c_void,
            buffers.mixer_after_device_address as usize as *mut c_void,
            batch,
            Q1_FULL_BLOCK_HIDDEN_SIZE as usize,
            Q1_FULL_BLOCK_ATTENTION_OUTPUT_SIZE as usize,
            1.0,
            0.0,
        )?;
        record_prompt_prefill_profile_marker(
            runtime,
            state,
            stream,
            block.block_ordinal,
            block.block_kind,
            3,
        )?;
        launch_prompt_block_tail(
            driver,
            runtime,
            state,
            stream,
            block.block_ordinal,
            block.block_kind,
            nested.post_attention_norm_device_address,
            nested.ffn_payload_device_addresses,
            batch,
            buffers,
        )
    }
}

unsafe fn launch_prompt_block_tail(
    driver: DriverApi,
    runtime: RuntimeApi,
    state: &mut State,
    stream: CudaStream,
    block_ordinal: u32,
    block_kind: u32,
    post_attention_norm_device_address: u64,
    ffn_payload_device_addresses: [u64; 3],
    batch: usize,
    buffers: Q1PromptBlockBuffers,
) -> Result<(), String> {
    unsafe {
        launch_residual_rmsnorm_pair_rows(
            driver,
            state,
            stream,
            buffers.input_device_address as usize as *const c_void,
            buffers.mixer_after_device_address as usize as *mut c_void,
            post_attention_norm_device_address as usize as *const c_void,
            buffers.ffn_input_device_address as usize as *mut c_void,
            batch,
        )?;
        record_prompt_prefill_profile_marker(runtime, state, stream, block_ordinal, block_kind, 4)?;
        launch_exact_prefill_ffn_body_stages_batch(
            driver,
            state,
            stream,
            ffn_payload_device_addresses[0] as usize as *const u8,
            ffn_payload_device_addresses[1] as usize as *const u8,
            ffn_payload_device_addresses[2] as usize as *const u8,
            buffers.ffn_input_device_address as usize as *const c_void,
            buffers.gate_up_device_address as usize as *mut c_void,
            buffers.mixer_after_device_address as usize as *const c_void,
            buffers.output_device_address as usize as *mut c_void,
            batch,
            1.0,
            Some((runtime, block_ordinal, block_kind)),
        )
    }
}

/// Existing PB1 state machine used as an independent sequential oracle for
/// the new block-major linear-attention path.
pub unsafe fn execute_first_block_linear_core_row_for_validation(
    call: &Q1TokenBodyExecuteCallV1,
    input_device_address: u64,
    normalized_device_address: u64,
    core_device_address: u64,
) -> Result<u64, String> {
    let (block_plan, linear_calls, _) = unsafe { validate_token_body_call(call)? };
    let block = block_plan
        .first()
        .ok_or_else(|| "q1_prefill_linear_row_block_missing".to_string())?;
    if block.block_kind != Q1_TOKEN_BODY_BLOCK_KIND_LINEAR || block.block_ordinal != 0 {
        return Err("q1_prefill_linear_row_block_kind".into());
    }
    let nested = linear_calls
        .get(block.call_index as usize)
        .ok_or_else(|| "q1_prefill_linear_row_call_missing".to_string())?;
    if input_device_address == 0 || normalized_device_address == 0 || core_device_address == 0 {
        return Err("q1_prefill_linear_row_address_missing".into());
    }

    let driver = driver_api()?;
    let runtime = runtime_api()?;
    let (context, major, minor) = device_identity(driver)?;
    let stream_address = usize::try_from(call.stream_address)
        .map_err(|_| "q1_prefill_linear_row_stream_overflow".to_string())?;
    let stream = stream_address as CudaStream;
    let mut guard = STATE
        .get_or_init(|| Mutex::new(None))
        .lock()
        .map_err(|_| "q1_prefill_linear_row_backend_lock".to_string())?;
    if guard.is_none() {
        *guard = Some(initialize(runtime, driver, context, major, minor, stream)?);
    }
    let state = guard
        .as_mut()
        .expect("prefill linear row backend initialized above");
    if state.context != context || state.poisoned {
        return Err("q1_prefill_linear_row_owner_or_context_changed".into());
    }
    if !state.supported {
        return Err("q1_prefill_linear_row_sm61_required".into());
    }
    let state_rows = state
        .linear_states
        .get(&nested.state_handle)
        .ok_or_else(|| "q1_prefill_linear_row_state_missing".to_string())?
        .cache_rows;
    if state_rows != call.cache_rows_before {
        return Err(format!(
            "q1_prefill_linear_row_rows:{state_rows}!={}",
            call.cache_rows_before
        ));
    }
    unsafe {
        bind_stream(driver, state, stream, stream_address)?;
        launch_token_input_rmsnorm(
            driver,
            state,
            stream,
            input_device_address as usize as *const c_void,
            block.attention_norm_device_address as usize as *const c_void,
            normalized_device_address as usize as *mut c_void,
            1.0e-6,
        )?;
        launch_linear_attention_stages(
            driver,
            state,
            stream,
            nested.state_handle,
            nested.block_ordinal,
            nested.role_plan_fingerprint_sha256,
            nested.attention_payload_device_addresses,
            normalized_device_address,
            core_device_address,
            false,
            None,
        )?;
        finish_submission(driver, state, stream)?;
    }
    Ok(core_device_address)
}

/// Validation-only exact-prefill counterpart of the one-block canary.
pub unsafe fn execute_first_token_body_block_exact_prefill_for_validation(
    call: &Q1TokenBodyExecuteCallV1,
) -> Result<u64, String> {
    unsafe { execute_token_body_prefix_exact_prefill_for_validation(call, 1) }
}

/// Execute a leading block prefix without advancing production accounting.
/// This exists only to localize extraction parity against the compatibility
/// oracle while the multi-row prefill module is being separated.
pub unsafe fn execute_token_body_prefix_exact_prefill_for_validation(
    call: &Q1TokenBodyExecuteCallV1,
    block_count: usize,
) -> Result<u64, String> {
    let (block_plan, linear_calls, full_calls) = unsafe { validate_token_body_call(call)? };
    if block_count == 0 || block_count > block_plan.len() {
        return Err(format!(
            "q1_exact_prefill_validation_block_count:{block_count}>{}",
            block_plan.len()
        ));
    }
    let driver = driver_api()?;
    let runtime = runtime_api()?;
    let (context, major, minor) = device_identity(driver)?;
    let stream_address = usize::try_from(call.stream_address)
        .map_err(|_| "q1_exact_prefill_validation_stream_overflow".to_string())?;
    let stream = stream_address as CudaStream;
    let mut guard = STATE
        .get_or_init(|| Mutex::new(None))
        .lock()
        .map_err(|_| "q1_exact_prefill_validation_backend_lock".to_string())?;
    if guard.is_none() {
        *guard = Some(initialize(runtime, driver, context, major, minor, stream)?);
    }
    let state = guard
        .as_mut()
        .expect("exact prefill validation backend initialized above");
    if state.context != context || state.poisoned {
        return Err("q1_exact_prefill_validation_owner_or_context_changed".into());
    }
    if !state.supported {
        return Err("q1_exact_prefill_validation_sm61_required".into());
    }
    ensure_full_attention_runtime(driver, state, &format!("compute_{major}{minor}"))?;
    unsafe { bind_stream(driver, state, stream, stream_address)? };
    let mut output_device_address = 0u64;
    for block in &block_plan[..block_count] {
        unsafe { launch_token_body_input_norm(driver, state, stream, block, false)? };
        output_device_address = match block.block_kind {
            Q1_TOKEN_BODY_BLOCK_KIND_LINEAR => {
                let nested = linear_calls
                    .get(block.call_index as usize)
                    .ok_or_else(|| "q1_exact_prefill_validation_linear_call_missing".to_string())?;
                unsafe { launch_linear_block_stages_exact_prefill(driver, state, stream, nested)? };
                nested.output_device_address
            }
            Q1_TOKEN_BODY_BLOCK_KIND_FULL => {
                let nested = full_calls
                    .get(block.call_index as usize)
                    .ok_or_else(|| "q1_exact_prefill_validation_full_call_missing".to_string())?;
                unsafe { launch_full_block_stages_exact_prefill(driver, state, stream, nested)? };
                nested.output_device_address
            }
            _ => return Err("q1_exact_prefill_validation_block_kind_invalid".into()),
        };
    }
    unsafe { finish_submission(driver, state, stream)? };
    Ok(output_device_address)
}

pub unsafe fn execute_token(
    call: &Q1TokenExecutionCallV1,
) -> Result<Q1TokenExecutionReceipt, String> {
    if !call.is_well_formed() {
        return Err("q1_token_execution_call_invalid".into());
    }
    let body_call = unsafe {
        call.token_body_call()
            .ok_or_else(|| "q1_token_execution_body_call_missing".to_string())?
    };
    if !body_call.is_well_formed() {
        return Err("q1_token_execution_body_call_invalid".into());
    }
    if body_call.stream_address != call.stream_address {
        return Err("q1_token_execution_stream_mismatch".into());
    }
    let driver = driver_api()?;
    let runtime = runtime_api()?;
    let (context, major, minor) = device_identity(driver)?;
    let stream_address = usize::try_from(call.stream_address)
        .map_err(|_| "q1_token_execution_stream_overflow".to_string())?;
    let stream = stream_address as CudaStream;
    let mut guard = STATE
        .get_or_init(|| Mutex::new(None))
        .lock()
        .map_err(|_| "q1_token_execution_backend_lock".to_string())?;
    if guard.is_none() {
        *guard = Some(initialize(runtime, driver, context, major, minor, stream)?);
    }
    let state = guard
        .as_mut()
        .expect("token execution backend initialized above");
    if state.context != context || state.poisoned {
        return Err("q1_token_execution_backend_owner_or_context_changed".into());
    }
    if !state.supported {
        HARDWARE_SKIPS.fetch_add(1, Ordering::Relaxed);
        return Err("q1_token_execution_backend_sm61_required".into());
    }
    ensure_full_attention_runtime(driver, state, &format!("compute_{major}{minor}"))?;
    if let Some(active_policy) = state.token_body_policy_flags {
        if active_policy != body_call.execution_policy_flags {
            return Err(format!(
                "q1_token_execution_policy_changed:{active_policy}!={}",
                body_call.execution_policy_flags
            ));
        }
    } else {
        state.token_body_policy_flags = Some(body_call.execution_policy_flags);
    }

    unsafe {
        execute_token_locked(
            runtime,
            driver,
            state,
            stream,
            stream_address,
            call,
            true,
            None,
        )
    }
}

/// Run only the final normalization and output-head selection for a body that
/// has already populated `final_hidden_device_address` on the same stream.
/// Prompt prefill uses this after the exact F32 body so token zero does not
/// silently cross into the approximate cached-decode body.
pub unsafe fn execute_output_head_only(
    call: &Q1TokenExecutionCallV1,
) -> Result<(u64, u64), String> {
    if !call.is_well_formed() {
        return Err("q1_output_head_only_call_invalid".into());
    }
    let body_call = unsafe {
        call.token_body_call()
            .ok_or_else(|| "q1_output_head_only_body_call_missing".to_string())?
    };
    if !body_call.is_well_formed() || body_call.stream_address != call.stream_address {
        return Err("q1_output_head_only_body_or_stream_invalid".into());
    }
    let started = Instant::now();
    let driver = driver_api()?;
    let runtime = runtime_api()?;
    let (context, major, minor) = device_identity(driver)?;
    let stream_address = usize::try_from(call.stream_address)
        .map_err(|_| "q1_output_head_only_stream_overflow".to_string())?;
    let stream = stream_address as CudaStream;
    let mut guard = STATE
        .get_or_init(|| Mutex::new(None))
        .lock()
        .map_err(|_| "q1_output_head_only_backend_lock".to_string())?;
    if guard.is_none() {
        *guard = Some(initialize(runtime, driver, context, major, minor, stream)?);
    }
    let state = guard
        .as_mut()
        .expect("output-head-only backend initialized above");
    if state.context != context || state.poisoned {
        return Err("q1_output_head_only_backend_owner_or_context_changed".into());
    }
    if !state.supported {
        HARDWARE_SKIPS.fetch_add(1, Ordering::Relaxed);
        return Err("q1_output_head_only_backend_sm61_required".into());
    }
    ensure_full_attention_runtime(driver, state, &format!("compute_{major}{minor}"))?;

    let result = (|| {
        unsafe { bind_stream(driver, state, stream, stream_address)? };
        let stage_candidate_count =
            unsafe { launch_token_output_head(driver, state, stream, call, body_call, true)? };
        unsafe { finish_submission(driver, state, stream)? };
        Ok(stage_candidate_count)
    })();
    match result {
        Ok(stage_candidate_count) => Ok((
            stage_candidate_count,
            started.elapsed().as_micros().min(u64::MAX as u128) as u64,
        )),
        Err(error) => {
            state.poisoned = true;
            FAILS.fetch_add(1, Ordering::Relaxed);
            Err(error)
        }
    }
}

/// Project a row that already passed the model's final normalization. This is
/// private canary support for post-norm logit adapters; production execution
/// continues to use `execute_output_head_only` and keeps the row resident.
pub unsafe fn execute_output_projection_from_normalized(
    call: &Q1TokenExecutionCallV1,
) -> Result<(u64, u64), String> {
    if !call.is_well_formed() {
        return Err("q1_output_projection_normalized_call_invalid".into());
    }
    let body_call = unsafe {
        call.token_body_call()
            .ok_or_else(|| "q1_output_projection_normalized_body_call_missing".to_string())?
    };
    if !body_call.is_well_formed() || body_call.stream_address != call.stream_address {
        return Err("q1_output_projection_normalized_body_or_stream_invalid".into());
    }
    let started = Instant::now();
    let driver = driver_api()?;
    let runtime = runtime_api()?;
    let (context, major, minor) = device_identity(driver)?;
    let stream_address = usize::try_from(call.stream_address)
        .map_err(|_| "q1_output_projection_normalized_stream_overflow".to_string())?;
    let stream = stream_address as CudaStream;
    let mut guard = STATE
        .get_or_init(|| Mutex::new(None))
        .lock()
        .map_err(|_| "q1_output_projection_normalized_backend_lock".to_string())?;
    if guard.is_none() {
        *guard = Some(initialize(runtime, driver, context, major, minor, stream)?);
    }
    let state = guard
        .as_mut()
        .expect("normalized output projection backend initialized above");
    if state.context != context || state.poisoned {
        return Err("q1_output_projection_normalized_backend_owner_or_context_changed".into());
    }
    if !state.supported {
        HARDWARE_SKIPS.fetch_add(1, Ordering::Relaxed);
        return Err("q1_output_projection_normalized_backend_sm61_required".into());
    }
    ensure_full_attention_runtime(driver, state, &format!("compute_{major}{minor}"))?;

    let result = (|| {
        unsafe { bind_stream(driver, state, stream, stream_address)? };
        let stage_candidate_count =
            unsafe { launch_token_output_head(driver, state, stream, call, body_call, false)? };
        unsafe { finish_submission(driver, state, stream)? };
        Ok(stage_candidate_count)
    })();
    match result {
        Ok(stage_candidate_count) => Ok((
            stage_candidate_count,
            started.elapsed().as_micros().min(u64::MAX as u128) as u64,
        )),
        Err(error) => {
            state.poisoned = true;
            FAILS.fetch_add(1, Ordering::Relaxed);
            Err(error)
        }
    }
}

pub unsafe fn publish_prompt_embedding(call: &Q1PromptEmbeddingCallV1) -> Result<(), String> {
    if !call.is_well_formed() {
        return Err("q1_prompt_embedding_call_invalid".into());
    }
    let driver = driver_api()?;
    let runtime = runtime_api()?;
    let (context, major, minor) = device_identity(driver)?;
    let stream_address = usize::try_from(call.stream_address)
        .map_err(|_| "q1_prompt_embedding_stream_overflow".to_string())?;
    let stream = stream_address as CudaStream;
    let mut guard = STATE
        .get_or_init(|| Mutex::new(None))
        .lock()
        .map_err(|_| "q1_prompt_embedding_backend_lock".to_string())?;
    if guard.is_none() {
        *guard = Some(initialize(runtime, driver, context, major, minor, stream)?);
    }
    let state = guard
        .as_mut()
        .expect("prompt embedding backend initialized above");
    if state.context != context || state.poisoned {
        return Err("q1_prompt_embedding_backend_owner_or_context_changed".into());
    }
    if !state.supported {
        HARDWARE_SKIPS.fetch_add(1, Ordering::Relaxed);
        return Err("q1_prompt_embedding_backend_sm61_required".into());
    }
    unsafe { bind_stream(driver, state, stream, stream_address)? };

    let mut payload = call.embedding_payload_device_address as usize as *const u8;
    let mut token_id = call.token_id;
    let mut output = call.output_hidden_device_address as usize as *mut f32;
    let mut vocab = call.vocab_size;
    let mut hidden = call.hidden_size;
    let grid = u32::try_from(call.hidden_size.div_ceil(256))
        .map_err(|_| "q1_prompt_embedding_grid_overflow".to_string())?;
    unsafe {
        launch_config(
            driver,
            state.functions[18],
            grid,
            256,
            0,
            stream,
            &mut [
                (&mut payload as *mut *const u8).cast(),
                (&mut token_id as *mut u64).cast(),
                (&mut output as *mut *mut f32).cast(),
                (&mut vocab as *mut u64).cast(),
                (&mut hidden as *mut u64).cast(),
            ],
        )
    }
}

/// Publish an exact prompt embedding matrix under one backend lock and one
/// stream lifecycle. The existing qualified row kernel is reused deliberately
/// so extraction does not introduce a second Q1 decode implementation.
pub unsafe fn publish_prompt_embeddings(
    call: &Q1PromptPrefillCallV1,
) -> Result<Q1PromptPrefillReceipt, String> {
    if !call.is_well_formed() {
        return Err("q1_prompt_prefill_call_invalid".into());
    }
    let token_count = usize::try_from(call.row_count)
        .map_err(|_| "q1_prompt_prefill_row_count_overflow".to_string())?;
    let token_ids = unsafe {
        slice::from_raw_parts(
            call.token_ids_host_address as usize as *const u32,
            token_count,
        )
    };
    if let Some((row, token_id)) = token_ids
        .iter()
        .copied()
        .enumerate()
        .find(|(_, token_id)| u64::from(*token_id) >= call.vocab_size)
    {
        return Err(format!(
            "q1_prompt_prefill_token_oob:row={row}:token={token_id}:vocab={}",
            call.vocab_size
        ));
    }

    let started = Instant::now();
    let driver = driver_api()?;
    let runtime = runtime_api()?;
    let (context, major, minor) = device_identity(driver)?;
    let stream_address = usize::try_from(call.stream_address)
        .map_err(|_| "q1_prompt_prefill_stream_overflow".to_string())?;
    let stream = stream_address as CudaStream;
    let mut guard = STATE
        .get_or_init(|| Mutex::new(None))
        .lock()
        .map_err(|_| "q1_prompt_prefill_backend_lock".to_string())?;
    if guard.is_none() {
        *guard = Some(initialize(runtime, driver, context, major, minor, stream)?);
    }
    let state = guard
        .as_mut()
        .expect("prompt prefill backend initialized above");
    if state.context != context || state.poisoned {
        return Err("q1_prompt_prefill_backend_owner_or_context_changed".into());
    }
    if !state.supported {
        HARDWARE_SKIPS.fetch_add(1, Ordering::Relaxed);
        return Err("q1_prompt_prefill_backend_sm61_required".into());
    }
    unsafe { bind_stream(driver, state, stream, stream_address)? };

    let hidden_bytes = usize::try_from(call.hidden_size)
        .ok()
        .and_then(|values| values.checked_mul(size_of::<f32>()))
        .ok_or_else(|| "q1_prompt_prefill_hidden_bytes_overflow".to_string())?;
    let grid = u32::try_from(call.hidden_size.div_ceil(256))
        .map_err(|_| "q1_prompt_prefill_grid_overflow".to_string())?;
    for (row, token_id) in token_ids.iter().copied().enumerate() {
        let row_offset = row
            .checked_mul(hidden_bytes)
            .ok_or_else(|| "q1_prompt_prefill_output_offset_overflow".to_string())?;
        let mut payload = call.embedding_payload_device_address as usize as *const u8;
        let mut token_id = u64::from(token_id);
        let mut output = unsafe {
            (call.output_hidden_rows_device_address as usize as *mut u8)
                .add(row_offset)
                .cast::<f32>()
        };
        let mut vocab = call.vocab_size;
        let mut hidden = call.hidden_size;
        unsafe {
            launch_config(
                driver,
                state.functions[18],
                grid,
                256,
                0,
                stream,
                &mut [
                    (&mut payload as *mut *const u8).cast(),
                    (&mut token_id as *mut u64).cast(),
                    (&mut output as *mut *mut f32).cast(),
                    (&mut vocab as *mut u64).cast(),
                    (&mut hidden as *mut u64).cast(),
                ],
            )?
        };
    }
    unsafe { finish_submission(driver, state, stream)? };
    PROMPT_PREFILL_CALLS.fetch_add(1, Ordering::Relaxed);
    PROMPT_PREFILL_ROWS.fetch_add(call.row_count, Ordering::Relaxed);
    Ok(Q1PromptPrefillReceipt {
        rows_published: call.row_count,
        kernel_launch_count: call.row_count,
        host_sync_count: 0,
        elapsed_us: started.elapsed().as_micros().min(u64::MAX as u128) as u64,
    })
}

unsafe fn execute_token_locked(
    runtime: RuntimeApi,
    driver: DriverApi,
    state: &mut State,
    stream: CudaStream,
    stream_address: usize,
    call: &Q1TokenExecutionCallV1,
    finish: bool,
    profile_step: Option<u64>,
) -> Result<Q1TokenExecutionReceipt, String> {
    let body_call = unsafe {
        call.token_body_call()
            .ok_or_else(|| "q1_token_execution_body_call_missing".to_string())?
    };
    if !call.is_well_formed() || !body_call.is_well_formed() {
        return Err("q1_token_execution_locked_call_invalid".into());
    }
    let (block_plan, linear_calls, full_calls) = unsafe { validate_token_body_call(body_call)? };
    let started = Instant::now();
    let body_started = Instant::now();

    let result = (|| {
        if let Some(step) = profile_step {
            unsafe { record_token_chain_profile_marker(runtime, state, stream, step, 0)? };
        }
        let graph_receipt = unsafe {
            launch_token_body_owned(
                runtime,
                driver,
                state,
                stream,
                stream_address,
                body_call,
                block_plan,
                linear_calls,
                full_calls,
            )?
        };
        if let Some(step) = profile_step {
            unsafe { record_token_chain_profile_marker(runtime, state, stream, step, 1)? };
        }
        let body_elapsed_us = body_started.elapsed().as_micros().min(u64::MAX as u128) as u64;
        let stage_candidate_count =
            unsafe { launch_token_output_head(driver, state, stream, call, body_call, true)? };
        if let Some(step) = profile_step {
            unsafe { record_token_chain_profile_marker(runtime, state, stream, step, 2)? };
        }
        if finish {
            unsafe { finish_submission(driver, state, stream)? };
        }
        Ok((graph_receipt, body_elapsed_us, stage_candidate_count))
    })();
    let (graph_receipt, body_elapsed_us, stage_candidate_count) = match result {
        Ok(value) => value,
        Err(error) => {
            state.poisoned = true;
            FAILS.fetch_add(1, Ordering::Relaxed);
            return Err(error);
        }
    };
    let body = Q1TokenBodyReceipt {
        blocks_executed: Q1_TOKEN_BODY_BLOCK_COUNT,
        linear_blocks_executed: Q1_TOKEN_BODY_LINEAR_BLOCK_COUNT,
        full_blocks_executed: Q1_TOKEN_BODY_FULL_BLOCK_COUNT,
        cache_rows_after: body_call.cache_rows_before.saturating_add(1),
        elapsed_us: body_elapsed_us,
        requested_policy_flags: body_call.execution_policy_flags,
        effective_policy_flags: graph_receipt.effective_policy_flags,
        host_submission_count: graph_receipt.host_submission_count,
        graph_capture_count: graph_receipt.graph_capture_count,
        graph_launch_count: graph_receipt.graph_launch_count,
        graph_node_count: graph_receipt.graph_node_count,
    };
    record_token_body_execution(&body);
    TOKEN_EXECUTIONS.fetch_add(1, Ordering::Relaxed);
    Ok(Q1TokenExecutionReceipt {
        body,
        output_kernel_launch_count:
            crate::q1_token_execution_contract::Q1_TOKEN_EXECUTION_OUTPUT_KERNEL_LAUNCH_COUNT,
        stage_candidate_count,
        selected_token_device_address: call.output_indices_device_address,
        elapsed_us: started.elapsed().as_micros().min(u64::MAX as u128) as u64,
    })
}

pub unsafe fn execute_token_chain(
    call: &Q1TokenChainCallV1,
) -> Result<Q1TokenChainReceipt, String> {
    if !call.is_well_formed() {
        return Err("q1_token_chain_call_invalid".into());
    }
    let token_template = *unsafe {
        call.token_execution_call()
            .ok_or_else(|| "q1_token_chain_token_template_missing".to_string())?
    };
    let body_template = *unsafe {
        token_template
            .token_body_call()
            .ok_or_else(|| "q1_token_chain_body_template_missing".to_string())?
    };
    let (_, _, full_template) = unsafe { validate_token_body_call(&body_template)? };
    let mut full_calls = full_template.to_vec();
    let mut token_call = token_template;

    let driver = driver_api()?;
    let runtime = runtime_api()?;
    let (context, major, minor) = device_identity(driver)?;
    let stream_address = usize::try_from(call.stream_address)
        .map_err(|_| "q1_token_chain_stream_overflow".to_string())?;
    let stream = stream_address as CudaStream;
    let mut guard = STATE
        .get_or_init(|| Mutex::new(None))
        .lock()
        .map_err(|_| "q1_token_chain_backend_lock".to_string())?;
    if guard.is_none() {
        *guard = Some(initialize(runtime, driver, context, major, minor, stream)?);
    }
    let state = guard
        .as_mut()
        .expect("token chain backend initialized above");
    if state.context != context || state.poisoned {
        return Err("q1_token_chain_backend_owner_or_context_changed".into());
    }
    if !state.supported {
        HARDWARE_SKIPS.fetch_add(1, Ordering::Relaxed);
        return Err("q1_token_chain_backend_sm61_required".into());
    }
    ensure_full_attention_runtime(driver, state, &format!("compute_{major}{minor}"))?;
    if let Some(active_policy) = state.token_body_policy_flags {
        if active_policy != body_template.execution_policy_flags {
            return Err(format!(
                "q1_token_chain_policy_changed:{active_policy}!={}",
                body_template.execution_policy_flags
            ));
        }
    } else {
        state.token_body_policy_flags = Some(body_template.execution_policy_flags);
    }
    unsafe { bind_stream(driver, state, stream, stream_address)? };
    let history_address = ensure_token_chain_history(runtime, state, call.history_capacity_steps)?;
    let profile_step_base = if let Some(profile) = state.token_chain_profile.as_ref() {
        if profile.stream_address != stream_address
            || profile.chain_plan_fingerprint_sha256 != call.chain_plan_fingerprint_sha256
            || profile
                .recorded_steps
                .checked_add(call.requested_steps)
                .is_none_or(|steps| steps > profile.expected_steps)
        {
            return Err("q1_token_chain_profile_identity_changed".into());
        }
        Some(profile.recorded_steps)
    } else {
        None
    };

    let started = Instant::now();
    let mut output_kernel_launch_count = 0u64;
    let mut host_submission_count = 0u64;
    for step in 0..call.requested_steps {
        let rows_before = call.cache_rows_before.saturating_add(step);
        for full_call in &mut full_calls {
            if rows_before >= full_call.cache_capacity_rows {
                state.poisoned = true;
                return Err(format!(
                    "q1_token_chain_full_capacity:b{}:{rows_before}>={}",
                    full_call.block_ordinal, full_call.cache_capacity_rows
                ));
            }
            full_call.cache_rows_before = rows_before;
        }
        let body_call = Q1TokenBodyExecuteCallV1 {
            cache_rows_before: rows_before,
            full_calls_address: full_calls.as_ptr() as usize as u64,
            ..body_template
        };
        token_call.token_body_call_address = &body_call as *const _ as usize as u64;
        let profile_step = profile_step_base.and_then(|base| base.checked_add(step));
        let receipt = match unsafe {
            execute_token_locked(
                runtime,
                driver,
                state,
                stream,
                stream_address,
                &token_call,
                false,
                profile_step,
            )
        } {
            Ok(receipt) => receipt,
            Err(error) => {
                state.poisoned = true;
                return Err(error);
            }
        };
        output_kernel_launch_count =
            output_kernel_launch_count.saturating_add(receipt.output_kernel_launch_count);
        host_submission_count =
            host_submission_count.saturating_add(receipt.body.host_submission_count);
        unsafe {
            launch_token_chain_commit_embedding(
                driver,
                state,
                stream,
                call,
                &token_call,
                history_address,
                step,
                true,
            )?;
            if let Some(profile_step) = profile_step {
                record_token_chain_profile_marker(runtime, state, stream, profile_step, 3)?;
            }
            finish_submission(driver, state, stream)?;
        }
    }

    Ok(Q1TokenChainReceipt {
        physical_steps: call.requested_steps,
        cache_rows_after: call.cache_rows_before.saturating_add(call.requested_steps),
        token_execution_count: call.requested_steps,
        output_kernel_launch_count,
        continuation_kernel_launch_count: call.requested_steps,
        host_submission_count,
        selected_token_history_device_address: history_address,
        selected_token_history_count: call.requested_steps,
        selected_token_history_capacity: state.token_chain_history_capacity,
        selected_token_device_address: token_call.output_indices_device_address,
        elapsed_us: started.elapsed().as_micros().min(u64::MAX as u128) as u64,
    })
}

pub unsafe fn execute_token_chain_profile(
    call: &Q1TokenChainProfileCallV1,
) -> Result<Q1TokenChainProfileReceipt, String> {
    if !call.is_well_formed() {
        return Err("q1_token_chain_profile_call_invalid".into());
    }
    let driver = driver_api()?;
    let runtime = runtime_api()?;
    let (context, _, _) = device_identity(driver)?;
    let stream_address = usize::try_from(call.stream_address)
        .map_err(|_| "q1_token_chain_profile_stream_overflow".to_string())?;
    let mut guard = STATE
        .get_or_init(|| Mutex::new(None))
        .lock()
        .map_err(|_| "q1_token_chain_profile_backend_lock".to_string())?;
    let state = guard
        .as_mut()
        .ok_or_else(|| "q1_token_chain_profile_backend_not_initialized".to_string())?;
    if state.context != context || state.poisoned || state.stream != stream_address {
        return Err("q1_token_chain_profile_owner_or_stream_changed".into());
    }
    match call.operation {
        Q1_TOKEN_CHAIN_PROFILE_OPERATION_ARM => {
            if state.token_chain_profile.is_some() {
                return Err("q1_token_chain_profile_already_armed".into());
            }
            let event_count = call
                .expected_steps
                .checked_mul(Q1_TOKEN_CHAIN_PROFILE_EVENTS_PER_STEP)
                .ok_or_else(|| "q1_token_chain_profile_event_count_overflow".to_string())?;
            let event_capacity = usize::try_from(event_count)
                .map_err(|_| "q1_token_chain_profile_event_capacity_overflow".to_string())?;
            let mut events = Vec::with_capacity(event_capacity);
            for _ in 0..event_capacity {
                let mut event = std::ptr::null_mut();
                let status = unsafe { (runtime.event_create_with_flags)(&mut event, 0) };
                if status != 0 || event.is_null() {
                    return Err(format!("q1_token_chain_profile_event_create:{status}"));
                }
                events.push(Event {
                    pointer: event,
                    destroy: runtime.event_destroy,
                });
            }
            state.token_chain_profile = Some(TokenChainProfileCapture {
                stream_address,
                expected_steps: call.expected_steps,
                recorded_steps: 0,
                event_record_count: 0,
                chain_plan_fingerprint_sha256: call.chain_plan_fingerprint_sha256,
                events,
            });
            Ok(Q1TokenChainProfileReceipt {
                expected_steps: call.expected_steps,
                recorded_steps: 0,
                event_record_count: event_count,
                body_device_ns: 0,
                output_head_device_ns: 0,
                continuation_device_ns: 0,
                inter_step_gap_device_ns: 0,
                chain_device_ns: 0,
            })
        }
        Q1_TOKEN_CHAIN_PROFILE_OPERATION_COLLECT => {
            let receipt = {
                let profile = state
                    .token_chain_profile
                    .as_ref()
                    .ok_or_else(|| "q1_token_chain_profile_not_armed".to_string())?;
                if profile.stream_address != stream_address
                    || profile.expected_steps != call.expected_steps
                    || profile.chain_plan_fingerprint_sha256 != call.chain_plan_fingerprint_sha256
                {
                    return Err("q1_token_chain_profile_collect_identity_changed".into());
                }
                if profile.recorded_steps != profile.expected_steps
                    || profile.event_record_count != profile.events.len() as u64
                {
                    return Err("q1_token_chain_profile_capture_incomplete".into());
                }
                let last = profile
                    .events
                    .last()
                    .ok_or_else(|| "q1_token_chain_profile_events_missing".to_string())?;
                let query_status = unsafe { (runtime.event_query)(last.pointer) };
                if query_status != 0 {
                    return Err("q1_token_chain_profile_not_ready".into());
                }
                collect_token_chain_profile(runtime, profile)?
            };
            state.token_chain_profile = None;
            Ok(receipt)
        }
        _ => Err("q1_token_chain_profile_operation_invalid".into()),
    }
}

unsafe fn record_token_chain_profile_marker(
    runtime: RuntimeApi,
    state: &mut State,
    stream: CudaStream,
    step: u64,
    marker: u64,
) -> Result<(), String> {
    let profile = state
        .token_chain_profile
        .as_mut()
        .ok_or_else(|| "q1_token_chain_profile_capture_missing".to_string())?;
    if marker >= Q1_TOKEN_CHAIN_PROFILE_EVENTS_PER_STEP
        || step >= profile.expected_steps
        || profile.recorded_steps != step
    {
        return Err(format!(
            "q1_token_chain_profile_marker_invalid:step={step}:marker={marker}:recorded={}",
            profile.recorded_steps
        ));
    }
    let index = step
        .checked_mul(Q1_TOKEN_CHAIN_PROFILE_EVENTS_PER_STEP)
        .and_then(|value| value.checked_add(marker))
        .and_then(|value| usize::try_from(value).ok())
        .ok_or_else(|| "q1_token_chain_profile_marker_overflow".to_string())?;
    if index as u64 != profile.event_record_count {
        return Err(format!(
            "q1_token_chain_profile_marker_order:{index}!={}",
            profile.event_record_count
        ));
    }
    let event = profile
        .events
        .get(index)
        .ok_or_else(|| "q1_token_chain_profile_event_missing".to_string())?;
    let status = unsafe { (runtime.event_record)(event.pointer, stream) };
    if status != 0 {
        return Err(format!("q1_token_chain_profile_event_record:{status}"));
    }
    profile.event_record_count = profile.event_record_count.saturating_add(1);
    if marker + 1 == Q1_TOKEN_CHAIN_PROFILE_EVENTS_PER_STEP {
        profile.recorded_steps = profile.recorded_steps.saturating_add(1);
    }
    Ok(())
}

fn collect_token_chain_profile(
    runtime: RuntimeApi,
    profile: &TokenChainProfileCapture,
) -> Result<Q1TokenChainProfileReceipt, String> {
    let mut body_device_ns = 0u64;
    let mut output_head_device_ns = 0u64;
    let mut continuation_device_ns = 0u64;
    for step in 0..profile.expected_steps {
        let base = usize::try_from(
            step.checked_mul(Q1_TOKEN_CHAIN_PROFILE_EVENTS_PER_STEP)
                .ok_or_else(|| "q1_token_chain_profile_collect_index_overflow".to_string())?,
        )
        .map_err(|_| "q1_token_chain_profile_collect_index_overflow".to_string())?;
        body_device_ns = body_device_ns.saturating_add(event_elapsed_ns(
            runtime,
            profile.events[base].pointer,
            profile.events[base + 1].pointer,
        )?);
        output_head_device_ns = output_head_device_ns.saturating_add(event_elapsed_ns(
            runtime,
            profile.events[base + 1].pointer,
            profile.events[base + 2].pointer,
        )?);
        continuation_device_ns = continuation_device_ns.saturating_add(event_elapsed_ns(
            runtime,
            profile.events[base + 2].pointer,
            profile.events[base + 3].pointer,
        )?);
    }
    let measured_chain_ns = event_elapsed_ns(
        runtime,
        profile
            .events
            .first()
            .ok_or_else(|| "q1_token_chain_profile_first_event_missing".to_string())?
            .pointer,
        profile
            .events
            .last()
            .ok_or_else(|| "q1_token_chain_profile_last_event_missing".to_string())?
            .pointer,
    )?;
    let covered_ns = body_device_ns
        .saturating_add(output_head_device_ns)
        .saturating_add(continuation_device_ns);
    let chain_device_ns = measured_chain_ns.max(covered_ns);
    Ok(Q1TokenChainProfileReceipt {
        expected_steps: profile.expected_steps,
        recorded_steps: profile.recorded_steps,
        event_record_count: profile.event_record_count,
        body_device_ns,
        output_head_device_ns,
        continuation_device_ns,
        inter_step_gap_device_ns: chain_device_ns.saturating_sub(covered_ns),
        chain_device_ns,
    })
}

fn event_elapsed_ns(runtime: RuntimeApi, start: CudaEvent, stop: CudaEvent) -> Result<u64, String> {
    let mut elapsed_ms = 0.0f32;
    let status = unsafe { (runtime.event_elapsed_time)(&mut elapsed_ms, start, stop) };
    if status != 0 || !elapsed_ms.is_finite() || elapsed_ms < 0.0 {
        return Err(format!(
            "q1_token_chain_profile_event_elapsed:{status}:{elapsed_ms}"
        ));
    }
    Ok((f64::from(elapsed_ms) * 1_000_000.0)
        .round()
        .min(u64::MAX as f64) as u64)
}

pub unsafe fn arm_prompt_prefill_profile(
    stream_address: u64,
    expected_blocks: u64,
) -> Result<(), String> {
    if expected_blocks == 0 || expected_blocks > Q1_TOKEN_BODY_BLOCK_COUNT {
        return Err(format!(
            "q1_prompt_prefill_profile_block_count_invalid:{expected_blocks}"
        ));
    }
    let driver = driver_api()?;
    let runtime = runtime_api()?;
    let (context, _, _) = device_identity(driver)?;
    let stream_address = usize::try_from(stream_address)
        .map_err(|_| "q1_prompt_prefill_profile_stream_overflow".to_string())?;
    let mut guard = STATE
        .get_or_init(|| Mutex::new(None))
        .lock()
        .map_err(|_| "q1_prompt_prefill_profile_backend_lock".to_string())?;
    let state = guard
        .as_mut()
        .ok_or_else(|| "q1_prompt_prefill_profile_backend_not_initialized".to_string())?;
    if state.context != context || state.poisoned {
        return Err("q1_prompt_prefill_profile_owner_changed".into());
    }
    if state.prompt_prefill_profile.is_some() {
        return Err("q1_prompt_prefill_profile_already_armed".into());
    }
    let event_count = expected_blocks
        .checked_mul(Q1_PROMPT_PREFILL_PROFILE_EVENTS_PER_BLOCK)
        .ok_or_else(|| "q1_prompt_prefill_profile_event_count_overflow".to_string())?;
    let event_capacity = usize::try_from(event_count)
        .map_err(|_| "q1_prompt_prefill_profile_event_capacity_overflow".to_string())?;
    let mut events = Vec::with_capacity(event_capacity);
    for _ in 0..event_capacity {
        let mut event = std::ptr::null_mut();
        let status = unsafe { (runtime.event_create_with_flags)(&mut event, 0) };
        if status != 0 || event.is_null() {
            return Err(format!("q1_prompt_prefill_profile_event_create:{status}"));
        }
        events.push(Event {
            pointer: event,
            destroy: runtime.event_destroy,
        });
    }
    state.prompt_prefill_profile = Some(PromptPrefillProfileCapture {
        stream_address,
        expected_blocks,
        recorded_blocks: 0,
        event_record_count: 0,
        activated_down_static_tile8_requested: exact_prefill_activated_down_static_tile8_enabled(),
        activated_down_static_tile8_uses_before: EXACT_PREFILL_ACTIVATED_DOWN_TILE8_USES
            .load(Ordering::Relaxed),
        activated_down_static_tile8_rows_before: EXACT_PREFILL_ACTIVATED_DOWN_TILE8_ROWS
            .load(Ordering::Relaxed),
        prompt_q8_down_tile4_requested: prompt_q8_down_tile4_enabled(),
        prompt_q8_down_tile4_requests_before: PROMPT_Q8_DOWN_REQUESTS.load(Ordering::Relaxed),
        prompt_q8_down_tile4_uses_before: PROMPT_Q8_DOWN_USES.load(Ordering::Relaxed),
        prompt_q8_down_tile4_rows_before: PROMPT_Q8_DOWN_ROWS.load(Ordering::Relaxed),
        prompt_q8_down_tile4_quantize_launches_before: PROMPT_Q8_DOWN_QUANTIZE_LAUNCHES
            .load(Ordering::Relaxed),
        prompt_q8_down_tile4_f32_projection_launches_avoided_before:
            PROMPT_Q8_DOWN_F32_LAUNCHES_AVOIDED.load(Ordering::Relaxed),
        prompt_q8_down_tile4_standalone_silu_launches_avoided_before:
            PROMPT_Q8_DOWN_SILU_LAUNCHES_AVOIDED.load(Ordering::Relaxed),
        block_kinds: Vec::with_capacity(expected_blocks as usize),
        events,
    });
    Ok(())
}

pub unsafe fn collect_prompt_prefill_profile(
    stream_address: u64,
) -> Result<Q1PromptPrefillProfileReceipt, String> {
    let driver = driver_api()?;
    let runtime = runtime_api()?;
    let (context, _, _) = device_identity(driver)?;
    let stream_address = usize::try_from(stream_address)
        .map_err(|_| "q1_prompt_prefill_profile_stream_overflow".to_string())?;
    let mut guard = STATE
        .get_or_init(|| Mutex::new(None))
        .lock()
        .map_err(|_| "q1_prompt_prefill_profile_backend_lock".to_string())?;
    let state = guard
        .as_mut()
        .ok_or_else(|| "q1_prompt_prefill_profile_backend_not_initialized".to_string())?;
    if state.context != context || state.poisoned || state.stream != stream_address {
        return Err("q1_prompt_prefill_profile_owner_or_stream_changed".into());
    }
    let receipt = {
        let profile = state
            .prompt_prefill_profile
            .as_ref()
            .ok_or_else(|| "q1_prompt_prefill_profile_not_armed".to_string())?;
        if profile.stream_address != stream_address {
            return Err("q1_prompt_prefill_profile_stream_changed".into());
        }
        if profile.recorded_blocks != profile.expected_blocks
            || profile.block_kinds.len() as u64 != profile.expected_blocks
            || profile.event_record_count != profile.events.len() as u64
        {
            return Err("q1_prompt_prefill_profile_capture_incomplete".into());
        }
        let last = profile
            .events
            .last()
            .ok_or_else(|| "q1_prompt_prefill_profile_events_missing".to_string())?;
        if unsafe { (runtime.event_query)(last.pointer) } != 0 {
            return Err("q1_prompt_prefill_profile_not_ready".into());
        }
        collect_prompt_prefill_profile_receipt(runtime, profile)?
    };
    state.prompt_prefill_profile = None;
    Ok(receipt)
}

unsafe fn record_prompt_prefill_profile_marker(
    runtime: RuntimeApi,
    state: &mut State,
    stream: CudaStream,
    block_ordinal: u32,
    block_kind: u32,
    marker: u64,
) -> Result<(), String> {
    let Some(profile) = state.prompt_prefill_profile.as_mut() else {
        return Ok(());
    };
    if profile.stream_address != stream as usize {
        return Err("q1_prompt_prefill_profile_execution_stream_changed".into());
    }
    let block_index = u64::from(block_ordinal);
    if marker >= Q1_PROMPT_PREFILL_PROFILE_EVENTS_PER_BLOCK
        || block_index >= profile.expected_blocks
        || profile.recorded_blocks != block_index
    {
        return Err(format!(
            "q1_prompt_prefill_profile_marker_invalid:block={block_ordinal}:marker={marker}:recorded={}",
            profile.recorded_blocks
        ));
    }
    if marker == 0 {
        if !matches!(
            block_kind,
            Q1_TOKEN_BODY_BLOCK_KIND_LINEAR | Q1_TOKEN_BODY_BLOCK_KIND_FULL
        ) {
            return Err(format!(
                "q1_prompt_prefill_profile_block_kind_invalid:{block_ordinal}:{block_kind}"
            ));
        }
        profile.block_kinds.push(block_kind);
    } else if profile.block_kinds.get(block_ordinal as usize).copied() != Some(block_kind) {
        return Err(format!(
            "q1_prompt_prefill_profile_block_kind_changed:{block_ordinal}:{block_kind}"
        ));
    }
    let index = block_index
        .checked_mul(Q1_PROMPT_PREFILL_PROFILE_EVENTS_PER_BLOCK)
        .and_then(|value| value.checked_add(marker))
        .and_then(|value| usize::try_from(value).ok())
        .ok_or_else(|| "q1_prompt_prefill_profile_marker_overflow".to_string())?;
    if index as u64 != profile.event_record_count {
        return Err(format!(
            "q1_prompt_prefill_profile_marker_order:{index}!={}",
            profile.event_record_count
        ));
    }
    let event = profile
        .events
        .get(index)
        .ok_or_else(|| "q1_prompt_prefill_profile_event_missing".to_string())?;
    let status = unsafe { (runtime.event_record)(event.pointer, stream) };
    if status != 0 {
        return Err(format!("q1_prompt_prefill_profile_event_record:{status}"));
    }
    profile.event_record_count = profile.event_record_count.saturating_add(1);
    if marker + 1 == Q1_PROMPT_PREFILL_PROFILE_EVENTS_PER_BLOCK {
        profile.recorded_blocks = profile.recorded_blocks.saturating_add(1);
    }
    Ok(())
}

fn collect_prompt_prefill_profile_receipt(
    runtime: RuntimeApi,
    profile: &PromptPrefillProfileCapture,
) -> Result<Q1PromptPrefillProfileReceipt, String> {
    let mut attention_input_device_ns = 0u64;
    let mut attention_core_device_ns = 0u64;
    let mut attention_output_device_ns = 0u64;
    let mut residual_norm_device_ns = 0u64;
    let mut ffn_gate_up_device_ns = 0u64;
    let mut ffn_down_residual_device_ns = 0u64;
    let mut linear_block_device_ns = 0u64;
    let mut full_block_device_ns = 0u64;
    let mut linear_attention_input_device_ns = 0u64;
    let mut full_attention_input_device_ns = 0u64;
    let mut linear_attention_core_device_ns = 0u64;
    let mut full_attention_core_device_ns = 0u64;
    let mut linear_attention_output_device_ns = 0u64;
    let mut full_attention_output_device_ns = 0u64;
    let mut linear_residual_norm_device_ns = 0u64;
    let mut full_residual_norm_device_ns = 0u64;
    let mut linear_ffn_gate_up_device_ns = 0u64;
    let mut full_ffn_gate_up_device_ns = 0u64;
    let mut linear_ffn_down_residual_device_ns = 0u64;
    let mut full_ffn_down_residual_device_ns = 0u64;
    for block in 0..profile.expected_blocks {
        let base = usize::try_from(
            block
                .checked_mul(Q1_PROMPT_PREFILL_PROFILE_EVENTS_PER_BLOCK)
                .ok_or_else(|| "q1_prompt_prefill_profile_collect_index_overflow".to_string())?,
        )
        .map_err(|_| "q1_prompt_prefill_profile_collect_index_overflow".to_string())?;
        let segments = [
            event_elapsed_ns(
                runtime,
                profile.events[base].pointer,
                profile.events[base + 1].pointer,
            )?,
            event_elapsed_ns(
                runtime,
                profile.events[base + 1].pointer,
                profile.events[base + 2].pointer,
            )?,
            event_elapsed_ns(
                runtime,
                profile.events[base + 2].pointer,
                profile.events[base + 3].pointer,
            )?,
            event_elapsed_ns(
                runtime,
                profile.events[base + 3].pointer,
                profile.events[base + 4].pointer,
            )?,
            event_elapsed_ns(
                runtime,
                profile.events[base + 4].pointer,
                profile.events[base + 5].pointer,
            )?,
            event_elapsed_ns(
                runtime,
                profile.events[base + 5].pointer,
                profile.events[base + 6].pointer,
            )?,
        ];
        attention_input_device_ns = attention_input_device_ns.saturating_add(segments[0]);
        attention_core_device_ns = attention_core_device_ns.saturating_add(segments[1]);
        attention_output_device_ns = attention_output_device_ns.saturating_add(segments[2]);
        residual_norm_device_ns = residual_norm_device_ns.saturating_add(segments[3]);
        ffn_gate_up_device_ns = ffn_gate_up_device_ns.saturating_add(segments[4]);
        ffn_down_residual_device_ns = ffn_down_residual_device_ns.saturating_add(segments[5]);
        let block_device_ns = segments.into_iter().fold(0u64, u64::saturating_add);
        match profile.block_kinds[block as usize] {
            Q1_TOKEN_BODY_BLOCK_KIND_LINEAR => {
                linear_block_device_ns = linear_block_device_ns.saturating_add(block_device_ns);
                linear_attention_input_device_ns =
                    linear_attention_input_device_ns.saturating_add(segments[0]);
                linear_attention_core_device_ns =
                    linear_attention_core_device_ns.saturating_add(segments[1]);
                linear_attention_output_device_ns =
                    linear_attention_output_device_ns.saturating_add(segments[2]);
                linear_residual_norm_device_ns =
                    linear_residual_norm_device_ns.saturating_add(segments[3]);
                linear_ffn_gate_up_device_ns =
                    linear_ffn_gate_up_device_ns.saturating_add(segments[4]);
                linear_ffn_down_residual_device_ns =
                    linear_ffn_down_residual_device_ns.saturating_add(segments[5]);
            }
            Q1_TOKEN_BODY_BLOCK_KIND_FULL => {
                full_block_device_ns = full_block_device_ns.saturating_add(block_device_ns);
                full_attention_input_device_ns =
                    full_attention_input_device_ns.saturating_add(segments[0]);
                full_attention_core_device_ns =
                    full_attention_core_device_ns.saturating_add(segments[1]);
                full_attention_output_device_ns =
                    full_attention_output_device_ns.saturating_add(segments[2]);
                full_residual_norm_device_ns =
                    full_residual_norm_device_ns.saturating_add(segments[3]);
                full_ffn_gate_up_device_ns = full_ffn_gate_up_device_ns.saturating_add(segments[4]);
                full_ffn_down_residual_device_ns =
                    full_ffn_down_residual_device_ns.saturating_add(segments[5]);
            }
            _ => return Err("q1_prompt_prefill_profile_collect_block_kind_invalid".into()),
        }
    }
    let stage_partitions = [
        (
            attention_input_device_ns,
            linear_attention_input_device_ns,
            full_attention_input_device_ns,
            "attention_input",
        ),
        (
            attention_core_device_ns,
            linear_attention_core_device_ns,
            full_attention_core_device_ns,
            "attention_core",
        ),
        (
            attention_output_device_ns,
            linear_attention_output_device_ns,
            full_attention_output_device_ns,
            "attention_output",
        ),
        (
            residual_norm_device_ns,
            linear_residual_norm_device_ns,
            full_residual_norm_device_ns,
            "residual_norm",
        ),
        (
            ffn_gate_up_device_ns,
            linear_ffn_gate_up_device_ns,
            full_ffn_gate_up_device_ns,
            "ffn_gate_up",
        ),
        (
            ffn_down_residual_device_ns,
            linear_ffn_down_residual_device_ns,
            full_ffn_down_residual_device_ns,
            "ffn_down_residual",
        ),
    ];
    for (total, linear, full, stage) in stage_partitions {
        if total != linear.saturating_add(full) {
            return Err(format!(
                "q1_prompt_prefill_profile_collect_{stage}_partition"
            ));
        }
    }
    let covered_ns = attention_input_device_ns
        .saturating_add(attention_core_device_ns)
        .saturating_add(attention_output_device_ns)
        .saturating_add(residual_norm_device_ns)
        .saturating_add(ffn_gate_up_device_ns)
        .saturating_add(ffn_down_residual_device_ns);
    let measured_ns = event_elapsed_ns(
        runtime,
        profile.events.first().expect("validated non-empty").pointer,
        profile.events.last().expect("validated non-empty").pointer,
    )?;
    let body_device_ns = measured_ns.max(covered_ns);
    Ok(Q1PromptPrefillProfileReceipt {
        expected_blocks: profile.expected_blocks,
        recorded_blocks: profile.recorded_blocks,
        event_record_count: profile.event_record_count,
        attention_input_device_ns,
        linear_attention_input_device_ns,
        full_attention_input_device_ns,
        attention_core_device_ns,
        linear_attention_core_device_ns,
        full_attention_core_device_ns,
        attention_output_device_ns,
        linear_attention_output_device_ns,
        full_attention_output_device_ns,
        residual_norm_device_ns,
        linear_residual_norm_device_ns,
        full_residual_norm_device_ns,
        ffn_gate_up_device_ns,
        linear_ffn_gate_up_device_ns,
        full_ffn_gate_up_device_ns,
        ffn_down_residual_device_ns,
        linear_ffn_down_residual_device_ns,
        full_ffn_down_residual_device_ns,
        linear_block_device_ns,
        full_block_device_ns,
        inter_block_gap_device_ns: body_device_ns.saturating_sub(covered_ns),
        body_device_ns,
        activated_down_static_tile8_requested: profile.activated_down_static_tile8_requested,
        activated_down_static_tile8_uses: EXACT_PREFILL_ACTIVATED_DOWN_TILE8_USES
            .load(Ordering::Relaxed)
            .saturating_sub(profile.activated_down_static_tile8_uses_before),
        activated_down_static_tile8_rows: EXACT_PREFILL_ACTIVATED_DOWN_TILE8_ROWS
            .load(Ordering::Relaxed)
            .saturating_sub(profile.activated_down_static_tile8_rows_before),
        prompt_q8_down_tile4_requested: profile.prompt_q8_down_tile4_requested,
        prompt_q8_down_tile4_requests: PROMPT_Q8_DOWN_REQUESTS
            .load(Ordering::Relaxed)
            .saturating_sub(profile.prompt_q8_down_tile4_requests_before),
        prompt_q8_down_tile4_uses: PROMPT_Q8_DOWN_USES
            .load(Ordering::Relaxed)
            .saturating_sub(profile.prompt_q8_down_tile4_uses_before),
        prompt_q8_down_tile4_rows: PROMPT_Q8_DOWN_ROWS
            .load(Ordering::Relaxed)
            .saturating_sub(profile.prompt_q8_down_tile4_rows_before),
        prompt_q8_down_tile4_quantize_launches: PROMPT_Q8_DOWN_QUANTIZE_LAUNCHES
            .load(Ordering::Relaxed)
            .saturating_sub(profile.prompt_q8_down_tile4_quantize_launches_before),
        prompt_q8_down_tile4_f32_projection_launches_avoided: PROMPT_Q8_DOWN_F32_LAUNCHES_AVOIDED
            .load(Ordering::Relaxed)
            .saturating_sub(profile.prompt_q8_down_tile4_f32_projection_launches_avoided_before),
        prompt_q8_down_tile4_standalone_silu_launches_avoided: PROMPT_Q8_DOWN_SILU_LAUNCHES_AVOIDED
            .load(Ordering::Relaxed)
            .saturating_sub(profile.prompt_q8_down_tile4_standalone_silu_launches_avoided_before),
    })
}

fn ensure_token_chain_history(
    runtime: RuntimeApi,
    state: &mut State,
    capacity: u64,
) -> Result<u64, String> {
    if state.token_chain_history_capacity < capacity {
        let bytes = usize::try_from(capacity)
            .ok()
            .and_then(|steps| steps.checked_mul(size_of::<i64>()))
            .ok_or_else(|| "q1_token_chain_history_bytes_overflow".to_string())?;
        let mut pointer = std::ptr::null_mut();
        let status = unsafe { (runtime.malloc)(&mut pointer, bytes) };
        if status != 0 || pointer.is_null() {
            return Err(format!("q1_token_chain_history_alloc:{status}"));
        }
        state.token_chain_history = Some(DeviceAllocation {
            pointer,
            bytes,
            free: runtime.free,
        });
        state.token_chain_history_capacity = capacity;
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
    }
    Ok(state
        .token_chain_history
        .as_ref()
        .ok_or_else(|| "q1_token_chain_history_missing".to_string())?
        .pointer as usize as u64)
}

#[allow(clippy::too_many_arguments)]
unsafe fn launch_token_chain_commit_embedding(
    driver: DriverApi,
    state: &State,
    stream: CudaStream,
    chain: &Q1TokenChainCallV1,
    token: &Q1TokenExecutionCallV1,
    history_address: u64,
    history_slot: u64,
    write_embedding: bool,
) -> Result<(), String> {
    let mut payload = chain.embedding_payload_device_address as usize as *const u8;
    let mut token_id = token.output_indices_device_address as usize as *const i64;
    let mut history = history_address as usize as *mut i64;
    let mut slot = history_slot;
    let mut output = unsafe {
        token
            .token_body_call()
            .ok_or_else(|| "q1_token_chain_body_missing_at_commit".to_string())?
            .initial_hidden_device_address as usize as *mut f32
    };
    let mut vocab = chain.vocab_size;
    let mut hidden = chain.hidden_size;
    let mut publish = u32::from(write_embedding);
    let grid = u32::try_from(chain.hidden_size.div_ceil(256))
        .map_err(|_| "q1_token_chain_embedding_grid_overflow".to_string())?;
    unsafe {
        launch_config(
            driver,
            state.functions[17],
            grid,
            256,
            0,
            stream,
            &mut [
                (&mut payload as *mut *const u8).cast(),
                (&mut token_id as *mut *const i64).cast(),
                (&mut history as *mut *mut i64).cast(),
                (&mut slot as *mut u64).cast(),
                (&mut output as *mut *mut f32).cast(),
                (&mut vocab as *mut u64).cast(),
                (&mut hidden as *mut u64).cast(),
                (&mut publish as *mut u32).cast(),
            ],
        )
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn launch_token_body_owned(
    runtime: RuntimeApi,
    driver: DriverApi,
    state: &mut State,
    stream: CudaStream,
    stream_address: usize,
    call: &Q1TokenBodyExecuteCallV1,
    block_plan: &[Q1TokenBodyBlockPlanV1],
    linear_calls: &[Q1LinearBlockExecuteCallV1],
    full_calls: &[Q1FullBlockExecuteCallV1],
) -> Result<TokenBodyGraphExecution, String> {
    let mut linear_graph = state.token_body_linear_graph.take();
    let mut whole_graph = state.token_body_whole_graph.take();
    let result = (|| {
        unsafe { bind_stream(driver, state, stream, stream_address)? };
        if call.execution_policy_flags & Q1_TOKEN_BODY_EXECUTION_POLICY_WHOLE_GRAPH != 0 {
            unsafe {
                launch_token_body_whole_graph(
                    runtime,
                    driver,
                    state,
                    stream,
                    stream_address,
                    call,
                    block_plan,
                    linear_calls,
                    full_calls,
                    &mut whole_graph,
                )
            }
        } else if call.execution_policy_flags & Q1_TOKEN_BODY_EXECUTION_POLICY_LINEAR_GRAPH != 0 {
            unsafe {
                launch_token_body_linear_graph(
                    driver,
                    state,
                    stream,
                    stream_address,
                    call,
                    block_plan,
                    linear_calls,
                    full_calls,
                    &mut linear_graph,
                )
            }
        } else {
            unsafe {
                launch_token_body_blocks(
                    runtime,
                    driver,
                    state,
                    stream,
                    block_plan,
                    linear_calls,
                    full_calls,
                )?
            };
            Ok(TokenBodyGraphExecution {
                effective_policy_flags: 0,
                host_submission_count: Q1_TOKEN_BODY_KERNEL_LAUNCH_COUNT,
                graph_capture_count: 0,
                graph_launch_count: 0,
                graph_node_count: 0,
            })
        }
    })();
    state.token_body_linear_graph = linear_graph;
    state.token_body_whole_graph = whole_graph;
    result
}

fn record_token_body_execution(receipt: &Q1TokenBodyReceipt) {
    LINEAR_EXECUTIONS.fetch_add(Q1_TOKEN_BODY_LINEAR_BLOCK_COUNT, Ordering::Relaxed);
    LINEAR_BLOCK_EXECUTIONS.fetch_add(Q1_TOKEN_BODY_LINEAR_BLOCK_COUNT, Ordering::Relaxed);
    FULL_BLOCK_EXECUTIONS.fetch_add(Q1_TOKEN_BODY_FULL_BLOCK_COUNT, Ordering::Relaxed);
    PAIRS.fetch_add(Q1_TOKEN_BODY_BLOCK_COUNT, Ordering::Relaxed);
    DOWNS.fetch_add(Q1_TOKEN_BODY_BLOCK_COUNT, Ordering::Relaxed);
    BODIES.fetch_add(Q1_TOKEN_BODY_BLOCK_COUNT, Ordering::Relaxed);
    TOKEN_BODY_EXECUTIONS.fetch_add(1, Ordering::Relaxed);
    if receipt.effective_policy_flags == Q1_TOKEN_BODY_EXECUTION_POLICY_LINEAR_GRAPH {
        TOKEN_BODY_LINEAR_GRAPH_CAPTURES.fetch_add(receipt.graph_capture_count, Ordering::Relaxed);
        TOKEN_BODY_LINEAR_GRAPH_LAUNCHES.fetch_add(receipt.graph_launch_count, Ordering::Relaxed);
        TOKEN_BODY_LINEAR_GRAPH_NODES.fetch_add(receipt.graph_node_count, Ordering::Relaxed);
    } else if receipt.effective_policy_flags == Q1_TOKEN_BODY_EXECUTION_POLICY_WHOLE_GRAPH {
        TOKEN_BODY_WHOLE_GRAPH_CAPTURES.fetch_add(receipt.graph_capture_count, Ordering::Relaxed);
        TOKEN_BODY_WHOLE_GRAPH_LAUNCHES.fetch_add(receipt.graph_launch_count, Ordering::Relaxed);
        TOKEN_BODY_WHOLE_GRAPH_NODES.fetch_add(receipt.graph_node_count, Ordering::Relaxed);
    }
}

fn record_exact_prefill_token_body_execution() {
    LINEAR_EXECUTIONS.fetch_add(Q1_TOKEN_BODY_LINEAR_BLOCK_COUNT, Ordering::Relaxed);
    LINEAR_BLOCK_EXECUTIONS.fetch_add(Q1_TOKEN_BODY_LINEAR_BLOCK_COUNT, Ordering::Relaxed);
    FULL_BLOCK_EXECUTIONS.fetch_add(Q1_TOKEN_BODY_FULL_BLOCK_COUNT, Ordering::Relaxed);
    TOKEN_BODY_EXECUTIONS.fetch_add(1, Ordering::Relaxed);
    EXACT_PREFILL_TOKEN_BODY_EXECUTIONS.fetch_add(1, Ordering::Relaxed);
    EXACT_PREFILL_FFN_BODIES.fetch_add(Q1_TOKEN_BODY_BLOCK_COUNT, Ordering::Relaxed);
}

fn record_exact_prefill_prompt_body_execution(rows: u64) {
    LINEAR_EXECUTIONS.fetch_add(
        Q1_TOKEN_BODY_LINEAR_BLOCK_COUNT.saturating_mul(rows),
        Ordering::Relaxed,
    );
    LINEAR_BLOCK_EXECUTIONS.fetch_add(
        Q1_TOKEN_BODY_LINEAR_BLOCK_COUNT.saturating_mul(rows),
        Ordering::Relaxed,
    );
    FULL_BLOCK_EXECUTIONS.fetch_add(
        Q1_TOKEN_BODY_FULL_BLOCK_COUNT.saturating_mul(rows),
        Ordering::Relaxed,
    );
    TOKEN_BODY_EXECUTIONS.fetch_add(rows, Ordering::Relaxed);
    EXACT_PREFILL_TOKEN_BODY_EXECUTIONS.fetch_add(rows, Ordering::Relaxed);
    EXACT_PREFILL_FFN_BODIES.fetch_add(
        Q1_TOKEN_BODY_BLOCK_COUNT.saturating_mul(rows),
        Ordering::Relaxed,
    );
}

const QUAD_HEAD_KERNEL: &str = "q1_output_head_top2_stage_q8_quad";

fn quad_head_shape(vocab: u64, hidden: u64, threads: u32) -> bool {
    hidden == 5_120 && threads == 1_024 && vocab != 0 && vocab % 32 == 0
}

unsafe fn launch_token_output_head(
    driver: DriverApi,
    state: &State,
    stream: CudaStream,
    call: &Q1TokenExecutionCallV1,
    body_call: &Q1TokenBodyExecuteCallV1,
    apply_output_norm: bool,
) -> Result<u64, String> {
    let stage_candidate_count = call
        .required_stage_candidates()
        .ok_or_else(|| "q1_token_execution_stage_geometry_invalid".to_string())?;
    let grid_x = stage_candidate_count
        .checked_div(u64::from(call.top_k))
        .and_then(|value| u32::try_from(value).ok())
        .ok_or_else(|| "q1_token_execution_stage_grid_overflow".to_string())?;

    let mut output_values = call.output_values_device_address as usize as *mut f32;
    let mut output_indices = call.output_indices_device_address as usize as *mut i64;
    let mut nonfinite = call.nonfinite_count_device_address as usize as *mut u64;
    let mut top_k = u64::from(call.top_k);
    unsafe {
        launch_config(
            driver,
            state.functions[14],
            1,
            32,
            0,
            stream,
            &mut [
                (&mut output_values as *mut *mut f32).cast(),
                (&mut output_indices as *mut *mut i64).cast(),
                (&mut nonfinite as *mut *mut u64).cast(),
                (&mut top_k as *mut u64).cast(),
            ],
        )?;
    }

    // The Q8 route fuses final normalization with activation quantization. An
    // already-normalized adapter row must retain its exact F32 values instead.
    let use_q8_candidate_repair = apply_output_norm && output_head_q8_candidate_repair_enabled();
    let mut q8_input = std::ptr::null_mut::<i8>();
    let mut q8_scales = std::ptr::null_mut::<f32>();
    if use_q8_candidate_repair {
        OUTPUT_HEAD_Q8_CANDIDATE_REPAIR_REQUESTS.fetch_add(1, Ordering::Relaxed);
        let scratch = state
            .projection_q8_scratch
            .as_ref()
            .ok_or_else(|| "q1_output_head_q8_candidate_scratch_missing".to_string())?
            .pointer;
        q8_input = scratch as *mut i8;
        q8_scales = unsafe { (scratch as *mut u8).add(Q1_SCRATCH_BYTES).cast::<f32>() };
        let mut current = body_call.final_hidden_device_address as usize as *const f32;
        let mut scale = call.output_norm_device_address as usize as *const f32;
        let mut output = call.normed_hidden_device_address as usize as *mut f32;
        let mut cols = Q1_Q8_FFN_HIDDEN_SIZE as u64;
        let mut eps = call.rms_epsilon;
        unsafe {
            launch_config(
                driver,
                state.functions[48],
                1,
                state.q8_norm_threads,
                0,
                stream,
                &mut [
                    (&mut current as *mut *const f32).cast(),
                    (&mut scale as *mut *const f32).cast(),
                    (&mut output as *mut *mut f32).cast(),
                    (&mut q8_input as *mut *mut i8).cast(),
                    (&mut q8_scales as *mut *mut f32).cast(),
                    (&mut cols as *mut u64).cast(),
                    (&mut eps as *mut f32).cast(),
                ],
            )?;
        }
    } else if apply_output_norm {
        unsafe {
            launch_token_input_rmsnorm(
                driver,
                state,
                stream,
                body_call.final_hidden_device_address as usize as *const c_void,
                call.output_norm_device_address as usize as *const c_void,
                call.normed_hidden_device_address as usize as *mut c_void,
                call.rms_epsilon,
            )?;
        }
    }

    let mut normed = call.normed_hidden_device_address as usize as *const f32;
    let mut payload = call.output_weight_payload_device_address as usize as *const u8;
    let mut stage_values = call.stage_values_device_address as usize as *mut f32;
    let mut stage_indices = call.stage_indices_device_address as usize as *mut i64;
    let mut vocab = call.vocab_size;
    let mut hidden = call.hidden_size;
    let quad = state.quad_head.filter(|_| quad_head_shape(vocab, hidden, call.threads));
    if use_q8_candidate_repair {
        unsafe {
            launch_config(
                driver,
                quad.unwrap_or(state.functions[55]),
                grid_x,
                if quad.is_some() { 256 } else { call.threads },
                0,
                stream,
                &mut [
                    (&mut q8_input as *mut *mut i8).cast(),
                    (&mut q8_scales as *mut *mut f32).cast(),
                    (&mut payload as *mut *const u8).cast(),
                    (&mut stage_values as *mut *mut f32).cast(),
                    (&mut stage_indices as *mut *mut i64).cast(),
                    (&mut nonfinite as *mut *mut u64).cast(),
                    (&mut vocab as *mut u64).cast(),
                    (&mut hidden as *mut u64).cast(),
                    (&mut top_k as *mut u64).cast(),
                ],
            )?;
        }
    } else {
        unsafe {
            launch_config(
                driver,
                state.functions[15],
                grid_x,
                call.threads,
                0,
                stream,
                &mut [
                    (&mut normed as *mut *const f32).cast(),
                    (&mut payload as *mut *const u8).cast(),
                    (&mut stage_values as *mut *mut f32).cast(),
                    (&mut stage_indices as *mut *mut i64).cast(),
                    (&mut nonfinite as *mut *mut u64).cast(),
                    (&mut vocab as *mut u64).cast(),
                    (&mut hidden as *mut u64).cast(),
                    (&mut top_k as *mut u64).cast(),
                ],
            )?;
        }
    }

    let mut stage_values_input = call.stage_values_device_address as usize as *const f32;
    let mut stage_indices_input = call.stage_indices_device_address as usize as *const i64;
    let mut candidate_count = stage_candidate_count;
    if use_q8_candidate_repair {
        unsafe {
            launch_config(
                driver,
                state.functions[56],
                1,
                256,
                0,
                stream,
                &mut [
                    (&mut stage_values_input as *mut *const f32).cast(),
                    (&mut stage_indices_input as *mut *const i64).cast(),
                    (&mut normed as *mut *const f32).cast(),
                    (&mut payload as *mut *const u8).cast(),
                    (&mut output_values as *mut *mut f32).cast(),
                    (&mut output_indices as *mut *mut i64).cast(),
                    (&mut candidate_count as *mut u64).cast(),
                    (&mut hidden as *mut u64).cast(),
                    (&mut top_k as *mut u64).cast(),
                ],
            )?;
        }
        SubmissionCounts::record(|counts| {
            counts.q8_head_steps += 1;
            counts.quad_head_steps += u64::from(quad.is_some());
        });
        OUTPUT_HEAD_Q8_CANDIDATE_REPAIR_USES.fetch_add(1, Ordering::Relaxed);
        OUTPUT_HEAD_Q8_CANDIDATE_ROWS_REPAIRED.fetch_add(top_k, Ordering::Relaxed);
    } else {
        unsafe {
            launch_config(
                driver,
                state.functions[16],
                1,
                256,
                0,
                stream,
                &mut [
                    (&mut stage_values_input as *mut *const f32).cast(),
                    (&mut stage_indices_input as *mut *const i64).cast(),
                    (&mut output_values as *mut *mut f32).cast(),
                    (&mut output_indices as *mut *mut i64).cast(),
                    (&mut candidate_count as *mut u64).cast(),
                    (&mut top_k as *mut u64).cast(),
                ],
            )?;
        }
    }
    Ok(stage_candidate_count)
}

#[derive(Clone, Copy)]
struct TokenBodyGraphExecution {
    effective_policy_flags: u64,
    host_submission_count: u64,
    graph_capture_count: u64,
    graph_launch_count: u64,
    graph_node_count: u64,
}

unsafe fn launch_token_body_blocks(
    runtime: RuntimeApi,
    driver: DriverApi,
    state: &mut State,
    stream: CudaStream,
    block_plan: &[Q1TokenBodyBlockPlanV1],
    linear_calls: &[Q1LinearBlockExecuteCallV1],
    full_calls: &[Q1FullBlockExecuteCallV1],
) -> Result<(), String> {
    for block in block_plan {
        let profile_active = state.prompt_prefill_profile.is_some();
        if profile_active {
            unsafe {
                record_prompt_prefill_profile_marker(
                    runtime,
                    state,
                    stream,
                    block.block_ordinal,
                    block.block_kind,
                    0,
                )?
            };
        }
        unsafe { launch_token_body_input_norm(driver, state, stream, block, true)? };
        let profile = profile_active.then_some((runtime, block.block_ordinal, block.block_kind));
        match block.block_kind {
            Q1_TOKEN_BODY_BLOCK_KIND_LINEAR => {
                let nested = &linear_calls[block.call_index as usize];
                unsafe {
                    launch_linear_block_stages_with_ffn_mode(
                        driver, state, stream, nested, false, profile,
                    )?
                };
            }
            Q1_TOKEN_BODY_BLOCK_KIND_FULL => {
                let nested = &full_calls[block.call_index as usize];
                unsafe {
                    launch_full_block_stages_with_ffn_mode(
                        driver, state, stream, nested, false, profile,
                    )?
                };
            }
            _ => return Err("q1_token_body_block_kind_invalid_after_validation".into()),
        }
    }
    Ok(())
}

unsafe fn launch_token_body_exact_prefill_blocks(
    driver: DriverApi,
    state: &mut State,
    stream: CudaStream,
    block_plan: &[Q1TokenBodyBlockPlanV1],
    linear_calls: &[Q1LinearBlockExecuteCallV1],
    full_calls: &[Q1FullBlockExecuteCallV1],
) -> Result<(), String> {
    for block in block_plan {
        unsafe { launch_token_body_input_norm(driver, state, stream, block, false)? };
        match block.block_kind {
            Q1_TOKEN_BODY_BLOCK_KIND_LINEAR => {
                let nested = &linear_calls[block.call_index as usize];
                unsafe { launch_linear_block_stages_exact_prefill(driver, state, stream, nested)? };
            }
            Q1_TOKEN_BODY_BLOCK_KIND_FULL => {
                let nested = &full_calls[block.call_index as usize];
                unsafe { launch_full_block_stages_exact_prefill(driver, state, stream, nested)? };
            }
            _ => return Err("q1_exact_prefill_block_kind_invalid_after_validation".into()),
        }
    }
    Ok(())
}

unsafe fn launch_token_body_linear_graph(
    driver: DriverApi,
    state: &mut State,
    stream: CudaStream,
    stream_address: usize,
    call: &Q1TokenBodyExecuteCallV1,
    block_plan: &[Q1TokenBodyBlockPlanV1],
    linear_calls: &[Q1LinearBlockExecuteCallV1],
    full_calls: &[Q1FullBlockExecuteCallV1],
    graph_plan: &mut Option<TokenBodyLinearGraphPlan>,
) -> Result<TokenBodyGraphExecution, String> {
    const SEGMENTS: usize = 16;
    const LINEAR_BLOCKS_PER_SEGMENT: usize = 3;
    const EXPECTED_NODES_PER_SEGMENT: usize = 30;
    const FULL_BLOCK_KERNEL_SUBMISSIONS: u64 = 10;

    if let Some(graph) = graph_plan.as_ref() {
        if graph.token_plan_fingerprint_sha256 != call.token_plan_fingerprint_sha256
            || graph.stream_address != stream_address
            || graph.segments.len() != SEGMENTS
            || graph.node_count != (SEGMENTS * EXPECTED_NODES_PER_SEGMENT) as u64
        {
            return Err("q1_token_body_linear_graph_identity_changed".into());
        }
    }

    let capture = graph_plan.is_none();
    let mut captured_segments = Vec::with_capacity(SEGMENTS);
    let mut captured_nodes = 0u64;
    for segment in 0..SEGMENTS {
        let first_block = segment * 4;
        let full_block = first_block + LINEAR_BLOCKS_PER_SEGMENT;
        for offset in 0..LINEAR_BLOCKS_PER_SEGMENT {
            let block = &block_plan[first_block + offset];
            if block.block_kind != Q1_TOKEN_BODY_BLOCK_KIND_LINEAR {
                return Err(format!(
                    "q1_token_body_linear_graph_layout:b{}:kind={}",
                    first_block + offset,
                    block.block_kind
                ));
            }
        }
        if block_plan[full_block].block_kind != Q1_TOKEN_BODY_BLOCK_KIND_FULL {
            return Err(format!(
                "q1_token_body_linear_graph_layout:b{full_block}:kind={}",
                block_plan[full_block].block_kind
            ));
        }

        if capture {
            let capture = crate::graph_runtime::NativeCudaGraphCapture::begin(
                stream_address,
                &format!("q1_token_body.linear_segment_{segment}.capture"),
            )?;
            for offset in 0..LINEAR_BLOCKS_PER_SEGMENT {
                let block = &block_plan[first_block + offset];
                unsafe { launch_token_body_input_norm(driver, state, stream, block, true)? };
                let nested = &linear_calls[block.call_index as usize];
                unsafe { launch_linear_block_stages(driver, state, stream, nested)? };
            }
            let (executable, receipt) =
                capture.finish(&format!("q1_token_body.linear_segment_{segment}.finish"))?;
            if receipt.node_count != EXPECTED_NODES_PER_SEGMENT {
                return Err(format!(
                    "q1_token_body_linear_graph_node_count:s{segment}:{}!={EXPECTED_NODES_PER_SEGMENT}",
                    receipt.node_count
                ));
            }
            executable.launch(
                stream_address,
                &format!("q1_token_body.linear_segment_{segment}.first_launch"),
            )?;
            captured_nodes = captured_nodes.saturating_add(receipt.node_count as u64);
            captured_segments.push(executable);
        } else {
            let graph = graph_plan
                .as_ref()
                .ok_or_else(|| "q1_token_body_linear_graph_lost".to_string())?;
            graph.segments[segment].launch(
                stream_address,
                &format!("q1_token_body.linear_segment_{segment}.replay"),
            )?;
            advance_linear_graph_rows(
                state,
                block_plan,
                linear_calls,
                first_block,
                call.cache_rows_before,
            )?;
        }

        let block = &block_plan[full_block];
        unsafe { launch_token_body_input_norm(driver, state, stream, block, true)? };
        let nested = &full_calls[block.call_index as usize];
        unsafe { launch_full_block_stages(driver, state, stream, nested)? };
    }

    if capture {
        *graph_plan = Some(TokenBodyLinearGraphPlan {
            token_plan_fingerprint_sha256: call.token_plan_fingerprint_sha256,
            stream_address,
            segments: captured_segments,
            node_count: captured_nodes,
        });
    }
    let graph_node_count = graph_plan
        .as_ref()
        .ok_or_else(|| "q1_token_body_linear_graph_missing_after_execution".to_string())?
        .node_count;
    Ok(TokenBodyGraphExecution {
        effective_policy_flags: Q1_TOKEN_BODY_EXECUTION_POLICY_LINEAR_GRAPH,
        host_submission_count: SEGMENTS as u64 + SEGMENTS as u64 * FULL_BLOCK_KERNEL_SUBMISSIONS,
        graph_capture_count: if capture { SEGMENTS as u64 } else { 0 },
        graph_launch_count: SEGMENTS as u64,
        graph_node_count,
    })
}

#[allow(clippy::too_many_arguments)]
unsafe fn launch_token_body_whole_graph(
    runtime: RuntimeApi,
    driver: DriverApi,
    state: &mut State,
    stream: CudaStream,
    stream_address: usize,
    call: &Q1TokenBodyExecuteCallV1,
    block_plan: &[Q1TokenBodyBlockPlanV1],
    linear_calls: &[Q1LinearBlockExecuteCallV1],
    full_calls: &[Q1FullBlockExecuteCallV1],
    graph_plan: &mut Option<TokenBodyWholeGraphPlan>,
) -> Result<TokenBodyGraphExecution, String> {
    const EXPECTED_GRAPH_NODES: u64 = Q1_TOKEN_BODY_KERNEL_LAUNCH_COUNT + 1;
    // Captured attention has one fixed shared-memory allocation.
    if call.cache_rows_before >= Q1_FULL_BLOCK_MAX_QUALIFIED_ROWS || full_calls.iter().any(|v| v.is_primary_bf16()) {
        return Err("q1_whole_graph_context_unsupported".into());
    }

    if let Some(graph) = graph_plan.as_mut() {
        if graph.token_plan_fingerprint_sha256 != call.token_plan_fingerprint_sha256
            || graph.stream_address != stream_address
            || graph.rows_before != call.cache_rows_before
            || graph.node_count != EXPECTED_GRAPH_NODES
            || graph.row_device.bytes != size_of::<u64>()
        {
            return Err(format!(
                "q1_token_body_whole_graph_identity_changed:rows={}!={}",
                graph.rows_before, call.cache_rows_before
            ));
        }
        advance_whole_graph_linear_rows(state, linear_calls, call.cache_rows_before)?;
        graph
            .executable
            .launch(stream_address, "q1_token_body.whole_graph.replay")?;
        graph.rows_before = graph.rows_before.saturating_add(1);
        return Ok(TokenBodyGraphExecution {
            effective_policy_flags: Q1_TOKEN_BODY_EXECUTION_POLICY_WHOLE_GRAPH,
            host_submission_count: 1,
            graph_capture_count: 0,
            graph_launch_count: 1,
            graph_node_count: graph.node_count,
        });
    }

    let row_device = unsafe {
        upload_device_u64(
            runtime,
            call.cache_rows_before,
            "q1_token_body_whole_graph_row",
        )?
    };
    let capture = crate::graph_runtime::NativeCudaGraphCapture::begin(
        stream_address,
        "q1_token_body.whole_graph.capture",
    )?;
    for block in block_plan {
        unsafe { launch_token_body_input_norm(driver, state, stream, block, true)? };
        match block.block_kind {
            Q1_TOKEN_BODY_BLOCK_KIND_LINEAR => {
                let nested = &linear_calls[block.call_index as usize];
                unsafe { launch_linear_block_stages(driver, state, stream, nested)? };
            }
            Q1_TOKEN_BODY_BLOCK_KIND_FULL => {
                let nested = &full_calls[block.call_index as usize];
                unsafe {
                    launch_full_block_device_row_stages(
                        driver,
                        state,
                        stream,
                        nested,
                        row_device.pointer as *const u64,
                    )?
                };
            }
            _ => return Err("q1_token_body_whole_graph_block_kind_after_validation".into()),
        }
    }
    unsafe {
        launch_full_attention_device_row_advance(
            driver,
            state,
            stream,
            row_device.pointer as *mut u64,
        )?
    };
    let (executable, receipt) = capture.finish("q1_token_body.whole_graph.finish")?;
    if receipt.node_count as u64 != EXPECTED_GRAPH_NODES {
        return Err(format!(
            "q1_token_body_whole_graph_node_count:{}!={EXPECTED_GRAPH_NODES}",
            receipt.node_count
        ));
    }
    executable.launch(stream_address, "q1_token_body.whole_graph.first_launch")?;
    *graph_plan = Some(TokenBodyWholeGraphPlan {
        token_plan_fingerprint_sha256: call.token_plan_fingerprint_sha256,
        stream_address,
        executable,
        row_device,
        rows_before: call.cache_rows_before.saturating_add(1),
        node_count: receipt.node_count as u64,
    });
    Ok(TokenBodyGraphExecution {
        effective_policy_flags: Q1_TOKEN_BODY_EXECUTION_POLICY_WHOLE_GRAPH,
        host_submission_count: 1,
        graph_capture_count: 1,
        graph_launch_count: 1,
        graph_node_count: receipt.node_count as u64,
    })
}

fn advance_whole_graph_linear_rows(
    state: &mut State,
    linear_calls: &[Q1LinearBlockExecuteCallV1],
    expected_rows_before: u64,
) -> Result<(), String> {
    for call in linear_calls {
        let linear = state.linear_states.get(&call.state_handle).ok_or_else(|| {
            format!(
                "q1_token_body_whole_graph_state_missing:b{}",
                call.block_ordinal
            )
        })?;
        if linear.cache_rows != expected_rows_before {
            return Err(format!(
                "q1_token_body_whole_graph_rows:b{}:{}!={expected_rows_before}",
                call.block_ordinal, linear.cache_rows
            ));
        }
    }
    for call in linear_calls {
        state
            .linear_states
            .get_mut(&call.state_handle)
            .expect("whole graph state was validated above")
            .cache_rows = expected_rows_before.saturating_add(1);
    }
    Ok(())
}

unsafe fn launch_token_body_input_norm(
    driver: DriverApi,
    state: &State,
    stream: CudaStream,
    block: &Q1TokenBodyBlockPlanV1,
    q8_output_allowed: bool,
) -> Result<(), String> {
    let use_fused_q8 = q8_output_allowed && fused_attention_norm_q8_enabled();
    if use_fused_q8 && !chunked_q8_attention_input_enabled() {
        return Err("q1_fused_attention_norm_q8_requires_chunked_attention_input".into());
    }
    if use_fused_q8 && state.token_body_policy_flags.unwrap_or(0) != 0 {
        return Err("q1_fused_attention_norm_q8_graph_policy_unsupported".into());
    }
    if use_fused_q8 {
        FUSED_ATTENTION_NORM_Q8_REQUESTS.fetch_add(1, Ordering::Relaxed);
        let scratch = state
            .projection_q8_scratch
            .as_ref()
            .ok_or_else(|| "q1_fused_attention_norm_q8_scratch_missing".to_string())?
            .pointer;
        let mut current_arg = block.current_device_address as usize as *const f32;
        let mut scale_arg = block.attention_norm_device_address as usize as *const f32;
        let mut output_arg = block.attention_input_device_address as usize as *mut f32;
        let mut quantized = scratch as *mut i8;
        let mut scales = unsafe { (scratch as *mut u8).add(Q1_SCRATCH_BYTES).cast::<f32>() };
        let mut cols = Q1_Q8_FFN_HIDDEN_SIZE as u64;
        let mut eps = 1.0e-6f32;
        unsafe {
            launch_config(
                driver,
                state.functions[48],
                1,
                state.q8_norm_threads,
                0,
                stream,
                &mut [
                    (&mut current_arg as *mut *const f32).cast(),
                    (&mut scale_arg as *mut *const f32).cast(),
                    (&mut output_arg as *mut *mut f32).cast(),
                    (&mut quantized as *mut *mut i8).cast(),
                    (&mut scales as *mut *mut f32).cast(),
                    (&mut cols as *mut u64).cast(),
                    (&mut eps as *mut f32).cast(),
                ],
            )?;
        }
        FUSED_ATTENTION_NORM_Q8_USES.fetch_add(1, Ordering::Relaxed);
        return Ok(());
    }
    unsafe {
        launch_token_input_rmsnorm(
            driver,
            state,
            stream,
            block.current_device_address as usize as *const c_void,
            block.attention_norm_device_address as usize as *const c_void,
            block.attention_input_device_address as usize as *mut c_void,
            1.0e-6,
        )
    }
}

fn advance_linear_graph_rows(
    state: &mut State,
    block_plan: &[Q1TokenBodyBlockPlanV1],
    linear_calls: &[Q1LinearBlockExecuteCallV1],
    first_block: usize,
    expected_rows_before: u64,
) -> Result<(), String> {
    let mut handles = [0u64; 3];
    for (offset, handle) in handles.iter_mut().enumerate() {
        let block = &block_plan[first_block + offset];
        let nested = &linear_calls[block.call_index as usize];
        let linear = state
            .linear_states
            .get(&nested.state_handle)
            .ok_or_else(|| {
                format!(
                    "q1_token_body_linear_graph_state_missing:b{}",
                    first_block + offset
                )
            })?;
        if linear.cache_rows != expected_rows_before {
            return Err(format!(
                "q1_token_body_linear_graph_rows:b{}:{}!={expected_rows_before}",
                first_block + offset,
                linear.cache_rows
            ));
        }
        *handle = nested.state_handle;
    }
    for handle in handles {
        state
            .linear_states
            .get_mut(&handle)
            .expect("linear graph state was validated above")
            .cache_rows = expected_rows_before.saturating_add(1);
    }
    Ok(())
}

fn validate_linear_block_call(call: &Q1LinearBlockExecuteCallV1) -> Result<(), String> {
    if !call.is_well_formed() {
        return Err("q1_linear_block_execute_contract".into());
    }
    let expected_up = unsafe {
        (call.gate_output_device_address as usize as *mut u8)
            .add(Q1_Q8_FFN_INTERMEDIATE_SIZE * size_of::<f32>()) as usize as u64
    };
    if call.up_output_device_address != expected_up {
        return Err("q1_linear_block_gate_up_outputs_not_contiguous".into());
    }
    Ok(())
}

fn validate_full_block_call(call: &Q1FullBlockExecuteCallV1) -> Result<(), String> {
    if !call.is_well_formed() {
        return Err("q1_full_block_execute_contract".into());
    }
    let expected_up = unsafe {
        (call.gate_output_device_address as usize as *mut u8)
            .add(Q1_FULL_BLOCK_INTERMEDIATE_SIZE as usize * size_of::<f32>()) as usize
            as u64
    };
    if call.up_output_device_address != expected_up {
        return Err("q1_full_block_gate_up_outputs_not_contiguous".into());
    }
    Ok(())
}

unsafe fn validate_token_body_call<'a>(
    call: &'a Q1TokenBodyExecuteCallV1,
) -> Result<
    (
        &'a [Q1TokenBodyBlockPlanV1],
        &'a [Q1LinearBlockExecuteCallV1],
        &'a [Q1FullBlockExecuteCallV1],
    ),
    String,
> {
    if !call.is_well_formed() {
        return Err("q1_token_body_execute_contract".into());
    }
    if call.execution_policy_flags & !Q1_TOKEN_BODY_EXECUTION_POLICY_MASK != 0 {
        return Err("q1_token_body_execution_policy_unsupported".into());
    }
    let block_plan = unsafe {
        slice::from_raw_parts(
            call.block_plan_address as usize as *const Q1TokenBodyBlockPlanV1,
            call.block_count as usize,
        )
    };
    let linear_calls = unsafe {
        slice::from_raw_parts(
            call.linear_calls_address as usize as *const Q1LinearBlockExecuteCallV1,
            call.linear_call_count as usize,
        )
    };
    let full_calls = unsafe {
        slice::from_raw_parts(
            call.full_calls_address as usize as *const Q1FullBlockExecuteCallV1,
            call.full_call_count as usize,
        )
    };
    let mut linear_seen = [false; Q1_TOKEN_BODY_LINEAR_BLOCK_COUNT as usize];
    let mut full_seen = [false; Q1_TOKEN_BODY_FULL_BLOCK_COUNT as usize];
    let mut expected_current = call.initial_hidden_device_address;
    for (ordinal, block) in block_plan.iter().enumerate() {
        if !block.is_well_formed(ordinal) || block.current_device_address != expected_current {
            return Err(format!("q1_token_body_block_plan_invalid:{ordinal}"));
        }
        expected_current = match block.block_kind {
            Q1_TOKEN_BODY_BLOCK_KIND_LINEAR => {
                let index = block.call_index as usize;
                let nested = linear_calls
                    .get(index)
                    .ok_or_else(|| format!("q1_token_body_linear_index_oob:{ordinal}:{index}"))?;
                validate_linear_block_call(nested)?;
                if linear_seen[index]
                    || nested.block_ordinal as usize != ordinal
                    || nested.stream_address != call.stream_address
                    || nested.role_plan_fingerprint_sha256 != call.role_plan_fingerprint_sha256
                    || nested.residual_device_address != block.current_device_address
                    || nested.attention_input_device_address != block.attention_input_device_address
                {
                    return Err(format!(
                        "q1_token_body_linear_binding_invalid:{ordinal}:{index}"
                    ));
                }
                linear_seen[index] = true;
                nested.output_device_address
            }
            Q1_TOKEN_BODY_BLOCK_KIND_FULL => {
                let index = block.call_index as usize;
                let nested = full_calls
                    .get(index)
                    .ok_or_else(|| format!("q1_token_body_full_index_oob:{ordinal}:{index}"))?;
                validate_full_block_call(nested)?;
                if full_seen[index]
                    || nested.block_ordinal as usize != ordinal
                    || nested.stream_address != call.stream_address
                    || nested.role_plan_fingerprint_sha256 != call.role_plan_fingerprint_sha256
                    || nested.residual_device_address != block.current_device_address
                    || nested.attention_input_device_address != block.attention_input_device_address
                    || nested.cache_rows_before != call.cache_rows_before
                {
                    return Err(format!(
                        "q1_token_body_full_binding_invalid:{ordinal}:{index}"
                    ));
                }
                full_seen[index] = true;
                nested.output_device_address
            }
            _ => return Err(format!("q1_token_body_block_kind_invalid:{ordinal}")),
        };
    }
    if linear_seen.iter().any(|seen| !seen)
        || full_seen.iter().any(|seen| !seen)
        || expected_current != call.final_hidden_device_address
    {
        return Err("q1_token_body_plan_coverage_or_final_hidden_mismatch".into());
    }
    Ok((block_plan, linear_calls, full_calls))
}

type Q1TokenBodyView<'a> = (
    &'a [Q1TokenBodyBlockPlanV1],
    &'a [Q1LinearBlockExecuteCallV1],
    &'a [Q1FullBlockExecuteCallV1],
);

fn validate_q1_row_set_ownership(
    row_calls: &[Q1TokenBodyExecuteCallV1],
    views: &[Q1TokenBodyView<'_>],
) -> Result<(), String> {
    let Some((reference_blocks, reference_linear, reference_full)) = views.first() else {
        return Err("q1_row_set_body_empty".into());
    };
    let mut mutable_owners = BTreeMap::<u64, usize>::new();
    let mut state_owners = BTreeMap::<u64, usize>::new();
    let mut track_mutable = |address: u64, row: usize, role: &str| -> Result<(), String> {
        if address == 0 {
            return Err(format!("q1_row_set_body_mutable_missing:r{row}:{role}"));
        }
        if let Some(owner) = mutable_owners.insert(address, row) {
            if owner != row {
                return Err(format!(
                    "q1_row_set_body_mutable_alias:r{row}:owner={owner}:{role}"
                ));
            }
        }
        Ok(())
    };
    for (row, ((blocks, linear_calls, full_calls), row_call)) in
        views.iter().zip(row_calls).enumerate()
    {
        if blocks.len() != reference_blocks.len()
            || linear_calls.len() != reference_linear.len()
            || full_calls.len() != reference_full.len()
        {
            return Err(format!("q1_row_set_body_plan_shape:r{row}"));
        }
        for (block_ordinal, block) in blocks.iter().enumerate() {
            let reference = &reference_blocks[block_ordinal];
            if block.block_kind != reference.block_kind
                || block.call_index != reference.call_index
                || block.attention_norm_device_address != reference.attention_norm_device_address
            {
                return Err(format!(
                    "q1_row_set_body_block_source_changed:r{row}:b{block_ordinal}"
                ));
            }
            track_mutable(block.current_device_address, row, "current")?;
            track_mutable(block.attention_input_device_address, row, "attention_input")?;
        }
        track_mutable(
            row_call.initial_hidden_device_address,
            row,
            "initial_hidden",
        )?;
        track_mutable(row_call.final_hidden_device_address, row, "final_hidden")?;

        for (index, nested) in linear_calls.iter().enumerate() {
            let reference = &reference_linear[index];
            if nested.block_ordinal != reference.block_ordinal
                || nested.attention_payload_device_addresses
                    != reference.attention_payload_device_addresses
                || nested.ssm_out_payload_device_address != reference.ssm_out_payload_device_address
                || nested.ffn_payload_device_addresses != reference.ffn_payload_device_addresses
                || nested.post_attention_norm_device_address
                    != reference.post_attention_norm_device_address
            {
                return Err(format!(
                    "q1_row_set_body_linear_source_changed:r{row}:i{index}"
                ));
            }
            if let Some(owner) = state_owners.insert(nested.state_handle, row) {
                if owner != row {
                    return Err(format!(
                        "q1_row_set_body_linear_state_alias:r{row}:owner={owner}:i{index}"
                    ));
                }
            }
            for (role, address) in [
                (
                    "linear_attention_input",
                    nested.attention_input_device_address,
                ),
                (
                    "linear_attention_core",
                    nested.attention_core_output_device_address,
                ),
                ("linear_residual", nested.residual_device_address),
                ("linear_mixer_after", nested.mixer_after_device_address),
                ("linear_ffn_input", nested.ffn_input_device_address),
                ("linear_gate", nested.gate_output_device_address),
                ("linear_up", nested.up_output_device_address),
                ("linear_output", nested.output_device_address),
            ] {
                track_mutable(address, row, role)?;
            }
        }

        for (index, nested) in full_calls.iter().enumerate() {
            let reference = &reference_full[index];
            if nested.block_ordinal != reference.block_ordinal
                || nested.attention_payload_device_addresses
                    != reference.attention_payload_device_addresses
                || nested.attention_output_payload_device_address
                    != reference.attention_output_payload_device_address
                || nested.ffn_payload_device_addresses != reference.ffn_payload_device_addresses
                || nested.post_attention_norm_device_address
                    != reference.post_attention_norm_device_address
                || nested.q_norm_device_address != reference.q_norm_device_address
                || nested.k_norm_device_address != reference.k_norm_device_address
            {
                return Err(format!(
                    "q1_row_set_body_full_source_changed:r{row}:i{index}"
                ));
            }
            for (role, address) in [
                (
                    "full_attention_input",
                    nested.attention_input_device_address,
                ),
                (
                    "full_attention_core",
                    nested.attention_core_output_device_address,
                ),
                ("full_residual", nested.residual_device_address),
                ("full_mixer_after", nested.mixer_after_device_address),
                ("full_ffn_input", nested.ffn_input_device_address),
                ("full_gate", nested.gate_output_device_address),
                ("full_up", nested.up_output_device_address),
                ("full_output", nested.output_device_address),
                ("full_k_cache", nested.k_cache_device_address),
                ("full_v_cache", nested.v_cache_device_address),
            ] {
                track_mutable(address, row, role)?;
            }
        }
    }
    Ok(())
}

unsafe fn launch_linear_block_stages(
    driver: DriverApi,
    state: &mut State,
    stream: CudaStream,
    call: &Q1LinearBlockExecuteCallV1,
) -> Result<(u64, u64), String> {
    unsafe { launch_linear_block_stages_with_ffn_mode(driver, state, stream, call, false, None) }
}

unsafe fn launch_linear_block_stages_exact_prefill(
    driver: DriverApi,
    state: &mut State,
    stream: CudaStream,
    call: &Q1LinearBlockExecuteCallV1,
) -> Result<(u64, u64), String> {
    unsafe { launch_linear_block_stages_with_ffn_mode(driver, state, stream, call, true, None) }
}

unsafe fn launch_linear_block_stages_with_ffn_mode(
    driver: DriverApi,
    state: &mut State,
    stream: CudaStream,
    call: &Q1LinearBlockExecuteCallV1,
    exact_prefill: bool,
    profile: Option<(RuntimeApi, u32, u32)>,
) -> Result<(u64, u64), String> {
    let (state_bytes, cache_rows) = unsafe {
        launch_linear_attention_stages(
            driver,
            state,
            stream,
            call.state_handle,
            call.block_ordinal,
            call.role_plan_fingerprint_sha256,
            call.attention_payload_device_addresses,
            call.attention_input_device_address,
            call.attention_core_output_device_address,
            !exact_prefill,
            profile,
        )?
    };
    unsafe {
        launch_attention_output_projection(
            driver,
            state,
            stream,
            call.ssm_out_payload_device_address as usize as *const u8,
            call.attention_core_output_device_address as usize as *const c_void,
            call.mixer_after_device_address as usize as *mut c_void,
            Q1_Q8_FFN_HIDDEN_SIZE,
            6_144,
            !exact_prefill,
        )?;
        if let Some((runtime, block_ordinal, block_kind)) = profile {
            record_prompt_prefill_profile_marker(
                runtime,
                state,
                stream,
                block_ordinal,
                block_kind,
                3,
            )?;
        }
        let ffn_q8_ready = launch_residual_rmsnorm_pair(
            driver,
            state,
            stream,
            call.residual_device_address as usize as *const c_void,
            call.mixer_after_device_address as usize as *mut c_void,
            call.post_attention_norm_device_address as usize as *const c_void,
            call.ffn_input_device_address as usize as *mut c_void,
            !exact_prefill,
        )?;
        if let Some((runtime, block_ordinal, block_kind)) = profile {
            record_prompt_prefill_profile_marker(
                runtime,
                state,
                stream,
                block_ordinal,
                block_kind,
                4,
            )?;
        }
        if exact_prefill {
            launch_exact_prefill_ffn_body_stages(
                driver,
                state,
                stream,
                call.ffn_payload_device_addresses[0] as usize as *const u8,
                call.ffn_payload_device_addresses[1] as usize as *const u8,
                call.ffn_payload_device_addresses[2] as usize as *const u8,
                call.ffn_input_device_address as usize as *const c_void,
                call.gate_output_device_address as usize as *mut c_void,
                call.up_output_device_address as usize as *mut c_void,
                call.mixer_after_device_address as usize as *const c_void,
                call.output_device_address as usize as *mut c_void,
                1.0,
            )?;
        } else if let Some(profile) = profile {
            launch_ffn_body_stages_profiled(
                driver,
                state,
                stream,
                call.ffn_payload_device_addresses[0] as usize as *const u8,
                call.ffn_payload_device_addresses[1] as usize as *const u8,
                call.ffn_payload_device_addresses[2] as usize as *const u8,
                call.ffn_input_device_address as usize as *const c_void,
                call.gate_output_device_address as usize as *mut c_void,
                call.up_output_device_address as usize as *mut c_void,
                call.mixer_after_device_address as usize as *const c_void,
                call.output_device_address as usize as *mut c_void,
                1.0,
                ffn_q8_ready,
                profile,
            )?;
        } else {
            launch_ffn_body_stages(
                driver,
                state,
                stream,
                call.ffn_payload_device_addresses[0] as usize as *const u8,
                call.ffn_payload_device_addresses[1] as usize as *const u8,
                call.ffn_payload_device_addresses[2] as usize as *const u8,
                call.ffn_input_device_address as usize as *const c_void,
                call.gate_output_device_address as usize as *mut c_void,
                call.up_output_device_address as usize as *mut c_void,
                call.mixer_after_device_address as usize as *const c_void,
                call.output_device_address as usize as *mut c_void,
                1.0,
                ffn_q8_ready,
            )?;
        }
    }
    Ok((state_bytes, cache_rows))
}

unsafe fn launch_full_block_stages(
    driver: DriverApi,
    state: &mut State,
    stream: CudaStream,
    call: &Q1FullBlockExecuteCallV1,
) -> Result<u64, String> {
    unsafe { launch_full_block_stages_with_ffn_mode(driver, state, stream, call, false, None) }
}

unsafe fn launch_full_block_stages_exact_prefill(
    driver: DriverApi,
    state: &mut State,
    stream: CudaStream,
    call: &Q1FullBlockExecuteCallV1,
) -> Result<u64, String> {
    unsafe { launch_full_block_stages_with_ffn_mode(driver, state, stream, call, true, None) }
}

unsafe fn launch_full_block_stages_with_ffn_mode(
    driver: DriverApi,
    state: &mut State,
    stream: CudaStream,
    call: &Q1FullBlockExecuteCallV1,
    exact_prefill: bool,
    profile: Option<(RuntimeApi, u32, u32)>,
) -> Result<u64, String> {
    let projection_output = state
        .scratch
        .as_ref()
        .ok_or_else(|| "q1_full_block_projection_scratch_missing".to_string())?
        .pointer;
    let q_ptr = projection_output as *const f32;
    let k_ptr = unsafe { (projection_output as *mut f32).add(Q1_FULL_BLOCK_QUERY_SIZE as usize) }
        as *const f32;
    let v_ptr = unsafe {
        (projection_output as *mut f32)
            .add((Q1_FULL_BLOCK_QUERY_SIZE + Q1_FULL_BLOCK_KV_SIZE) as usize)
    } as *const f32;
    let attention_weights = call
        .attention_payload_device_addresses
        .map(|address| address as usize as *const u8);
    unsafe {
        launch_attention_input_projection(
            driver,
            state,
            stream,
            &attention_weights,
            &[
                0,
                Q1_FULL_BLOCK_QUERY_SIZE,
                Q1_FULL_BLOCK_QUERY_SIZE + Q1_FULL_BLOCK_KV_SIZE,
            ],
            &[
                Q1_FULL_BLOCK_QUERY_SIZE,
                Q1_FULL_BLOCK_KV_SIZE,
                Q1_FULL_BLOCK_KV_SIZE,
            ],
            call.attention_input_device_address as usize as *const c_void,
            projection_output,
            Q1_FULL_BLOCK_QUERY_SIZE as usize,
            Q1_FULL_BLOCK_HIDDEN_SIZE as usize,
            !exact_prefill,
        )?;
        if let Some((runtime, block_ordinal, block_kind)) = profile {
            record_prompt_prefill_profile_marker(
                runtime,
                state,
                stream,
                block_ordinal,
                block_kind,
                1,
            )?;
        }
        launch_full_attention(
            driver,
            state,
            stream,
            call.is_primary_bf16(),
            call.has_q8_history(),
            q_ptr,
            k_ptr,
            v_ptr,
            call.q_norm_device_address as usize as *const f32,
            call.k_norm_device_address as usize as *const f32,
            call.k_cache_device_address as usize as *mut f32,
            call.v_cache_device_address as usize as *mut f32,
            call.attention_core_output_device_address as usize as *mut f32,
            call.cache_rows_before,
            call.rope_theta,
            call.eps,
        )?;
        if let Some((runtime, block_ordinal, block_kind)) = profile {
            record_prompt_prefill_profile_marker(
                runtime,
                state,
                stream,
                block_ordinal,
                block_kind,
                2,
            )?;
        }
        launch_attention_output_projection(
            driver,
            state,
            stream,
            call.attention_output_payload_device_address as usize as *const u8,
            call.attention_core_output_device_address as usize as *const c_void,
            call.mixer_after_device_address as usize as *mut c_void,
            Q1_FULL_BLOCK_HIDDEN_SIZE as usize,
            Q1_FULL_BLOCK_ATTENTION_OUTPUT_SIZE as usize,
            !exact_prefill,
        )?;
        if let Some((runtime, block_ordinal, block_kind)) = profile {
            record_prompt_prefill_profile_marker(
                runtime,
                state,
                stream,
                block_ordinal,
                block_kind,
                3,
            )?;
        }
        let ffn_q8_ready = launch_residual_rmsnorm_pair(
            driver,
            state,
            stream,
            call.residual_device_address as usize as *const c_void,
            call.mixer_after_device_address as usize as *mut c_void,
            call.post_attention_norm_device_address as usize as *const c_void,
            call.ffn_input_device_address as usize as *mut c_void,
            !exact_prefill,
        )?;
        if let Some((runtime, block_ordinal, block_kind)) = profile {
            record_prompt_prefill_profile_marker(
                runtime,
                state,
                stream,
                block_ordinal,
                block_kind,
                4,
            )?;
        }
        if exact_prefill {
            launch_exact_prefill_ffn_body_stages(
                driver,
                state,
                stream,
                call.ffn_payload_device_addresses[0] as usize as *const u8,
                call.ffn_payload_device_addresses[1] as usize as *const u8,
                call.ffn_payload_device_addresses[2] as usize as *const u8,
                call.ffn_input_device_address as usize as *const c_void,
                call.gate_output_device_address as usize as *mut c_void,
                call.up_output_device_address as usize as *mut c_void,
                call.mixer_after_device_address as usize as *const c_void,
                call.output_device_address as usize as *mut c_void,
                1.0,
            )?;
        } else if let Some(profile) = profile {
            launch_ffn_body_stages_profiled(
                driver,
                state,
                stream,
                call.ffn_payload_device_addresses[0] as usize as *const u8,
                call.ffn_payload_device_addresses[1] as usize as *const u8,
                call.ffn_payload_device_addresses[2] as usize as *const u8,
                call.ffn_input_device_address as usize as *const c_void,
                call.gate_output_device_address as usize as *mut c_void,
                call.up_output_device_address as usize as *mut c_void,
                call.mixer_after_device_address as usize as *const c_void,
                call.output_device_address as usize as *mut c_void,
                1.0,
                ffn_q8_ready,
                profile,
            )?;
        } else {
            launch_ffn_body_stages(
                driver,
                state,
                stream,
                call.ffn_payload_device_addresses[0] as usize as *const u8,
                call.ffn_payload_device_addresses[1] as usize as *const u8,
                call.ffn_payload_device_addresses[2] as usize as *const u8,
                call.ffn_input_device_address as usize as *const c_void,
                call.gate_output_device_address as usize as *mut c_void,
                call.up_output_device_address as usize as *mut c_void,
                call.mixer_after_device_address as usize as *const c_void,
                call.output_device_address as usize as *mut c_void,
                1.0,
                ffn_q8_ready,
            )?;
        }
    }
    Ok(call.cache_rows_before.saturating_add(1))
}

unsafe fn launch_full_block_device_row_stages(
    driver: DriverApi,
    state: &mut State,
    stream: CudaStream,
    call: &Q1FullBlockExecuteCallV1,
    row_device: *const u64,
) -> Result<(), String> {
    if call.is_primary_bf16() {
        return Err("q1_device_row_requires_f32_kv".into());
    }
    if row_device.is_null() {
        return Err("q1_full_block_device_row_null".into());
    }
    let projection_output = state
        .scratch
        .as_ref()
        .ok_or_else(|| "q1_full_block_projection_scratch_missing".to_string())?
        .pointer;
    let q_ptr = projection_output as *const f32;
    let k_ptr = unsafe { (projection_output as *mut f32).add(Q1_FULL_BLOCK_QUERY_SIZE as usize) }
        as *const f32;
    let v_ptr = unsafe {
        (projection_output as *mut f32)
            .add((Q1_FULL_BLOCK_QUERY_SIZE + Q1_FULL_BLOCK_KV_SIZE) as usize)
    } as *const f32;
    let attention_weights = call
        .attention_payload_device_addresses
        .map(|address| address as usize as *const u8);
    unsafe {
        launch_attention_input_projection(
            driver,
            state,
            stream,
            &attention_weights,
            &[
                0,
                Q1_FULL_BLOCK_QUERY_SIZE,
                Q1_FULL_BLOCK_QUERY_SIZE + Q1_FULL_BLOCK_KV_SIZE,
            ],
            &[
                Q1_FULL_BLOCK_QUERY_SIZE,
                Q1_FULL_BLOCK_KV_SIZE,
                Q1_FULL_BLOCK_KV_SIZE,
            ],
            call.attention_input_device_address as usize as *const c_void,
            projection_output,
            Q1_FULL_BLOCK_QUERY_SIZE as usize,
            Q1_FULL_BLOCK_HIDDEN_SIZE as usize,
            true,
        )?;
        launch_full_attention_device_rows(
            driver,
            state,
            stream,
            q_ptr,
            k_ptr,
            v_ptr,
            call.q_norm_device_address as usize as *const f32,
            call.k_norm_device_address as usize as *const f32,
            call.k_cache_device_address as usize as *mut f32,
            call.v_cache_device_address as usize as *mut f32,
            call.attention_core_output_device_address as usize as *mut f32,
            row_device,
            call.rope_theta,
            call.eps,
        )?;
        launch_attention_output_projection(
            driver,
            state,
            stream,
            call.attention_output_payload_device_address as usize as *const u8,
            call.attention_core_output_device_address as usize as *const c_void,
            call.mixer_after_device_address as usize as *mut c_void,
            Q1_FULL_BLOCK_HIDDEN_SIZE as usize,
            Q1_FULL_BLOCK_ATTENTION_OUTPUT_SIZE as usize,
            true,
        )?;
        let ffn_q8_ready = launch_residual_rmsnorm_pair(
            driver,
            state,
            stream,
            call.residual_device_address as usize as *const c_void,
            call.mixer_after_device_address as usize as *mut c_void,
            call.post_attention_norm_device_address as usize as *const c_void,
            call.ffn_input_device_address as usize as *mut c_void,
            true,
        )?;
        launch_ffn_body_stages(
            driver,
            state,
            stream,
            call.ffn_payload_device_addresses[0] as usize as *const u8,
            call.ffn_payload_device_addresses[1] as usize as *const u8,
            call.ffn_payload_device_addresses[2] as usize as *const u8,
            call.ffn_input_device_address as usize as *const c_void,
            call.gate_output_device_address as usize as *mut c_void,
            call.up_output_device_address as usize as *mut c_void,
            call.mixer_after_device_address as usize as *const c_void,
            call.output_device_address as usize as *mut c_void,
            1.0,
            ffn_q8_ready,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
unsafe fn append_bf16_kv(
    driver: DriverApi, function: usize, stream: CudaStream,
    mut k: *const f32, mut v: *const f32, mut k_norm: *const f32,
    k_cache: *mut f32, v_cache: *mut f32,
    mut rows_before: u64, mut batch: u64, mut rope_theta: f32, mut eps: f32,
    paged: bool,
) -> Result<(), String> {
    let mut ring = u32::from(paged);
    let mut keys = k_cache.cast::<u16>();
    let mut values = v_cache.cast::<u16>();
    let mut kv_heads = Q1_FULL_BLOCK_KV_HEADS;
    let mut head_dim = Q1_FULL_BLOCK_HEAD_DIM;
    let mut rope_dim = Q1_FULL_BLOCK_ROPE_DIM;
    if (kv_heads, head_dim, rope_dim) != (4, 256, 64) || batch == 0
        || batch > Q1_FULL_BLOCK_MAX_QUALIFIED_ROWS || rows_before.saturating_add(batch) > Q1_FULL_BLOCK_MAX_TILED_ROWS {
        return Err("q1_bf16_append_geometry".into());
    }
    unsafe {
        launch_config_grid(driver, function, kv_heads as u32, batch as u32, 1,
            head_dim as u32, 0, stream, &mut [
                (&mut k as *mut *const f32).cast(),
                (&mut v as *mut *const f32).cast(),
                (&mut k_norm as *mut *const f32).cast(),
                (&mut keys as *mut *mut u16).cast(),
                (&mut values as *mut *mut u16).cast(),
                (&mut rows_before as *mut u64).cast(),
                (&mut batch as *mut u64).cast(),
                (&mut kv_heads as *mut u64).cast(),
                (&mut head_dim as *mut u64).cast(),
                (&mut rope_dim as *mut u64).cast(),
                (&mut rope_theta as *mut f32).cast(),
                (&mut eps as *mut f32).cast(),
                (&mut ring as *mut u32).cast(),
            ])
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn launch_full_attention(
    driver: DriverApi,
    state: &mut State,
    stream: CudaStream,
    bf16: bool,
    paged: bool,
    q: *const f32,
    k: *const f32,
    v: *const f32,
    q_norm: *const f32,
    k_norm: *const f32,
    k_cache: *mut f32,
    v_cache: *mut f32,
    output: *mut f32,
    rows_before: u64,
    rope_theta: f32,
    eps: f32,
) -> Result<(), String> {
    let rows_after = rows_before
        .checked_add(1)
        .ok_or_else(|| "q1_decode_full_attention_rows_overflow".to_string())?;
    let split_source_admitted = decode_split_source_attention_requested()
        && decode_split_source_attention_architecture_admitted(&state.architecture)
        && (decode_split_source_attention_context_admitted(rows_after) || (bf16 && rows_after <= Q1_FULL_BLOCK_MAX_TILED_ROWS))
        && decode_dynamic_attention_policy_admitted(state.token_body_policy_flags.unwrap_or(0));
    if (bf16 || rows_after > Q1_FULL_BLOCK_MAX_QUALIFIED_ROWS) && !split_source_admitted {
        return Err("q1_context_requires_split_decode".into());
    }
    let source_chunk_rows = if split_source_admitted {
        let rows = decode_split_source_attention_chunk_rows();
        state.split_schedule.validate_chunk(rows)?;
        rows
    } else {
        0
    };
    let segmented_decode_admitted = !split_source_admitted
        && decode_segmented_full_attention_gqa2_requested()
        && decode_segmented_full_attention_gqa2_architecture_admitted(&state.architecture)
        && decode_segmented_full_attention_gqa2_context_admitted(rows_after)
        && decode_dynamic_attention_policy_admitted(state.token_body_policy_flags.unwrap_or(0));
    if segmented_decode_admitted {
        DECODE_SEGMENTED_FULL_ATTENTION_REQUESTS.fetch_add(1, Ordering::Relaxed);
        if state.prompt_attention_kernels.is_none() {
            state.prompt_attention_kernels = Some(
                bind_qwen35_prompt_attention_kernel_modules(&state.architecture)
                    .map_err(|error| format!("q1_decode_attention_provider_bind:{error}"))?,
            );
        }
        let kernels = state
            .prompt_attention_kernels
            .as_ref()
            .ok_or_else(|| "q1_decode_attention_provider_not_bound".to_string())?;
        let handles = kernels.handles();
        let receipt =
            launch_full_attention_rows4_device_segmented(Qwen35FullAttentionRows4Request {
                append_kv_rows_function_handle: usize::try_from(handles.append_kv_rows_device)
                    .map_err(|_| "q1_decode_attention_append_handle_overflow".to_string())?,
                attention_function_handle: usize::try_from(handles.segmented_gqa2)
                    .map_err(|_| "q1_decode_attention_gqa2_handle_overflow".to_string())?,
                q_device_address: q as usize as u64,
                k_device_address: k as usize as u64,
                v_device_address: v as usize as u64,
                q_norm_device_address: q_norm as usize as u64,
                k_norm_device_address: k_norm as usize as u64,
                k_cache_device_address: k_cache as usize as u64,
                v_cache_device_address: v_cache as usize as u64,
                output_device_address: output as usize as u64,
                cache_rows_before: usize::try_from(rows_before)
                    .map_err(|_| "q1_decode_attention_rows_before_overflow".to_string())?,
                rows: 1,
                heads: Q1_FULL_BLOCK_HEADS as usize,
                kv_heads: Q1_FULL_BLOCK_KV_HEADS as usize,
                attention_group_heads: 2,
                attention_query_rows_per_block: 1,
                head_dim: Q1_FULL_BLOCK_HEAD_DIM as usize,
                rope_dim: Q1_FULL_BLOCK_ROPE_DIM as usize,
                rope_theta,
                epsilon: eps,
                threads: Q1_FULL_BLOCK_HEAD_DIM as u32,
                numeric_policy: QWEN35_FULL_ATTENTION_NUMERIC_POLICY_CUDA_EXPF,
                stream_address: stream as usize as u64,
                label: "q1_decode.segmented_full_attention_gqa2",
            })
            .map_err(|error| format!("q1_decode_segmented_full_attention_gqa2:{error:?}"))?;
        DECODE_SEGMENTED_FULL_ATTENTION_USES.fetch_add(1, Ordering::Relaxed);
        DECODE_SEGMENTED_FULL_ATTENTION_ROWS.fetch_add(rows_after, Ordering::Relaxed);
        DECODE_SEGMENTED_FULL_ATTENTION_LAUNCHES
            .fetch_add(u64::from(receipt.launch_count), Ordering::Relaxed);
        return Ok(());
    }

    let mut k_arg = k;
    let mut v_arg = v;
    let mut k_norm_arg = k_norm;
    let mut k_cache_arg = k_cache;
    let mut v_cache_arg = v_cache;
    let mut row_arg = rows_before;
    let mut kv_heads = Q1_FULL_BLOCK_KV_HEADS;
    let mut head_dim = Q1_FULL_BLOCK_HEAD_DIM;
    let mut rope_dim = Q1_FULL_BLOCK_ROPE_DIM;
    let mut rope_theta_arg = rope_theta;
    let mut eps_arg = eps;
    let use_parallel_append = !bf16 && full_append_kv_parallel_enabled();
    if use_parallel_append {
        FULL_APPEND_KV_PARALLEL_REQUESTS.fetch_add(1, Ordering::Relaxed);
    }
    let fuse_qkv = split_source_admitted && bf16 && state.split_schedule.fused_qkv;
    if paged && (!fuse_qkv || !state.split_schedule.admits_q8_history(source_chunk_rows)
        || state.history.is_none() || rows_after > Q1_FULL_BLOCK_MAX_TILED_ROWS
        || (k_cache as usize | v_cache as usize) % 16 != 0)
    {
        return Err("q1_history_split_unavailable".into());
    }
    let append_result = if fuse_qkv {
        // This append is performed by the query preparation launch below.
        Ok(())
    } else if bf16 {
        unsafe { append_bf16_kv(driver, state.functions[62], stream, k, v, k_norm,
                                k_cache, v_cache, rows_before, 1, rope_theta, eps, paged) }
    } else { unsafe {
        launch_config(
            driver,
            state.functions[if use_parallel_append { 32 } else { 8 }],
            Q1_FULL_BLOCK_KV_HEADS as u32,
            if use_parallel_append {
                Q1_FULL_BLOCK_HEAD_DIM as u32
            } else {
                1
            },
            0,
            stream,
            &mut [
                (&mut k_arg as *mut *const f32).cast(),
                (&mut v_arg as *mut *const f32).cast(),
                (&mut k_norm_arg as *mut *const f32).cast(),
                (&mut k_cache_arg as *mut *mut f32).cast(),
                (&mut v_cache_arg as *mut *mut f32).cast(),
                (&mut row_arg as *mut u64).cast(),
                (&mut kv_heads as *mut u64).cast(),
                (&mut head_dim as *mut u64).cast(),
                (&mut rope_dim as *mut u64).cast(),
                (&mut rope_theta_arg as *mut f32).cast(),
                (&mut eps_arg as *mut f32).cast(),
            ],
        )
    }};
    if append_result.is_ok() && use_parallel_append {
        FULL_APPEND_KV_PARALLEL_USES.fetch_add(1, Ordering::Relaxed);
    }
    append_result?;

    if split_source_admitted {
        DECODE_SPLIT_SOURCE_ATTENTION_REQUESTS.fetch_add(1, Ordering::Relaxed);
        let chunks = rows_after
            .checked_add(source_chunk_rows as u64 - 1)
            .ok_or_else(|| "q1_decode_split_source_chunks_overflow".to_string())?
            / source_chunk_rows as u64;
        let workspace = unsafe { ensure_decode_split_source_workspace(state, chunks as usize)? };

        let mut q_arg = q;
        let mut q_norm_arg = q_norm;
        let mut prepared_query_arg = workspace.prepared_query;
        let mut rows_arg = rows_after;
        let mut heads_arg = Q1_FULL_BLOCK_HEADS;
        let mut head_dim_arg = Q1_FULL_BLOCK_HEAD_DIM;
        let mut rope_dim_arg = Q1_FULL_BLOCK_ROPE_DIM;
        let mut rope_theta_arg = rope_theta;
        let mut eps_arg = eps;
        let mut ring = u32::from(paged);
        // Both kernels use the same query arguments; the fused kernel
        // additionally prepares one KV head in each of the trailing blocks.
        let mut args = [
            (&mut q_arg as *mut *const f32).cast(),
            (&mut q_norm_arg as *mut *const f32).cast(),
            (&mut prepared_query_arg as *mut *mut f32).cast(),
            (&mut rows_arg as *mut u64).cast(),
            (&mut heads_arg as *mut u64).cast(),
            (&mut head_dim_arg as *mut u64).cast(),
            (&mut rope_dim_arg as *mut u64).cast(),
            (&mut rope_theta_arg as *mut f32).cast(),
            (&mut eps_arg as *mut f32).cast(),
            (&mut k_arg as *mut *const f32).cast(),
            (&mut v_arg as *mut *const f32).cast(),
            (&mut k_norm_arg as *mut *const f32).cast(),
            (&mut k_cache_arg as *mut *mut f32).cast(),
            (&mut v_cache_arg as *mut *mut f32).cast(),
            (&mut kv_heads as *mut u64).cast(),
            (&mut ring as *mut u32).cast(),
        ];
        let (function, blocks, arity) = if fuse_qkv {
            (state.functions[64], Q1_FULL_BLOCK_HEADS + Q1_FULL_BLOCK_KV_HEADS, args.len())
        } else {
            (state.functions[59], Q1_FULL_BLOCK_HEADS, 9)
        };
        unsafe {
            launch_config(
                driver, function, blocks as u32, Q1_FULL_BLOCK_HEAD_DIM as u32,
                0, stream, &mut args[..arity],
            )?;
        }

        let mut prepared_query_input_arg = workspace.prepared_query as *const f32;
        let mut attention_k_arg = k_cache as *const f32;
        let mut attention_v_arg = v_cache as *const f32;
        let mut partial_values_arg = workspace.partial_values;
        let mut partial_max_arg = workspace.partial_max;
        let mut partial_sum_arg = workspace.partial_sum;
        let mut kv_heads_arg = Q1_FULL_BLOCK_KV_HEADS;
        let mut chunks_arg = chunks;
        let mut source_chunk_rows_arg = source_chunk_rows as u64;
        let split_grid = (Q1_FULL_BLOCK_HEADS / state.split_schedule.heads_per_cta())
            .checked_mul(chunks)
            .ok_or_else(|| "q1_decode_split_source_grid_overflow".to_string())?;
        let pair = state.paired_decode.filter(|plan| {
            !paged && plan.eligible(bf16, source_chunk_rows, split_grid, v_cache as usize, workspace.partial_values as usize)
        });
        // Before the first page seals, every row is in contiguous BF16.
        // The append that first seals a page must use the mixed kernel itself.
        let mut sealed = if paged { sealed_q8_rows(rows_after) } else { 0 };
        let mixed = sealed != 0;
        let (function, threads) = if mixed {
            let kernels = state.history.ok_or("q1_history_not_bound")?;
            unsafe { seal_range(driver, kernels, stream, k_cache, v_cache, rows_before, rows_after)?; }
            (kernels.split, Q1_FULL_BLOCK_HEAD_DIM as u32 / 2)
        } else if let Some(plan) = pair {
            (plan.function, Q1_FULL_BLOCK_HEAD_DIM as u32 / 2)
        } else {
            (state.functions[if bf16 { 63 } else { 60 }], Q1_FULL_BLOCK_HEAD_DIM as u32)
        };
        unsafe {
            launch_config(
                driver,
                function,
                u32::try_from(split_grid)
                    .map_err(|_| "q1_decode_split_source_grid_u32".to_string())?,
                threads,
                (64 * 3 * size_of::<f32>()) as u32,
                stream,
                &mut [
                    (&mut prepared_query_input_arg as *mut *const f32).cast(),
                    (&mut attention_k_arg as *mut *const f32).cast(),
                    (&mut attention_v_arg as *mut *const f32).cast(),
                    (&mut partial_values_arg as *mut *mut f32).cast(),
                    (&mut partial_max_arg as *mut *mut f32).cast(),
                    (&mut partial_sum_arg as *mut *mut f32).cast(),
                    (&mut rows_arg as *mut u64).cast(),
                    (&mut heads_arg as *mut u64).cast(),
                    (&mut kv_heads_arg as *mut u64).cast(),
                    (&mut head_dim_arg as *mut u64).cast(),
                    (&mut chunks_arg as *mut u64).cast(),
                    (&mut source_chunk_rows_arg as *mut u64).cast(),
                    (&mut sealed as *mut u32).cast(),
                ][..if mixed { 13 } else { 12 }],
            )?;
        }

        let mut projected_q_arg = q;
        let mut partial_values_input_arg = workspace.partial_values as *const f32;
        let mut partial_max_input_arg = workspace.partial_max as *const f32;
        let mut partial_sum_input_arg = workspace.partial_sum as *const f32;
        let mut output_arg = output;
        unsafe {
            launch_config(
                driver,
                state.functions[61],
                Q1_FULL_BLOCK_HEADS as u32 * if state.split_schedule.warp_merge { 8 } else { 1 },
                if state.split_schedule.warp_merge { 32 } else { Q1_FULL_BLOCK_HEAD_DIM as u32 },
                (3 * size_of::<f32>()) as u32,
                stream,
                &mut [
                    (&mut projected_q_arg as *mut *const f32).cast(),
                    (&mut partial_values_input_arg as *mut *const f32).cast(),
                    (&mut partial_max_input_arg as *mut *const f32).cast(),
                    (&mut partial_sum_input_arg as *mut *const f32).cast(),
                    (&mut output_arg as *mut *mut f32).cast(),
                    (&mut heads_arg as *mut u64).cast(),
                    (&mut head_dim_arg as *mut u64).cast(),
                    (&mut chunks_arg as *mut u64).cast(),
                ],
            )?;
        }
        SubmissionCounts::record(|counts| {
            counts.split_blocks += 1;
            counts.fused_qkv_blocks += u64::from(fuse_qkv);
            if sealed != 0 {
                counts.mixed_blocks += 1;
                counts.cold_pages += u64::from(sealed / Q1_HISTORY_PAGE);
            } else if paged {
                counts.q8_direct_blocks += 1;
            }
            counts.striped_kv_blocks += u64::from(state.split_schedule.striped_kv);
            counts.paired_value_blocks += u64::from(mixed || pair.is_some());
            counts.bf16_split_blocks += u64::from(bf16);
            counts.group = state.split_schedule.heads_per_cta() as u32;
            counts.chunk_rows = source_chunk_rows;
            counts.register_merge = state.split_schedule.register_merge;
            counts.warp_merge = state.split_schedule.warp_merge;
            counts.cache_query = state.split_schedule.cache_query;
            counts.chunk_softmax = state.split_schedule.chunk_softmax;
        });
        DECODE_SPLIT_SOURCE_ATTENTION_USES.fetch_add(1, Ordering::Relaxed);
        DECODE_SPLIT_SOURCE_ATTENTION_ROWS.fetch_add(rows_after, Ordering::Relaxed);
        DECODE_SPLIT_SOURCE_ATTENTION_LAUNCHES.fetch_add(if fuse_qkv { 3 } else { 4 }, Ordering::Relaxed);
        return Ok(());
    }

    let mut q_arg = q;
    let mut q_norm_arg = q_norm;
    let mut attention_k_arg = k_cache as *const f32;
    let mut attention_v_arg = v_cache as *const f32;
    let mut output_arg = output;
    let mut rows = rows_before.saturating_add(1);
    let mut heads = Q1_FULL_BLOCK_HEADS;
    let shared_bytes = (Q1_FULL_BLOCK_HEAD_DIM * 2 + rows)
        .checked_mul(size_of::<f32>() as u64)
        .ok_or_else(|| "q1_full_block_shared_bytes_overflow".to_string())?;
    let use_parallel_query = full_query_parallel_enabled();
    if use_parallel_query {
        FULL_QUERY_PARALLEL_REQUESTS.fetch_add(1, Ordering::Relaxed);
    }
    let attention_result = unsafe {
        launch_config(
            driver,
            state.functions[if use_parallel_query { 33 } else { 9 }],
            Q1_FULL_BLOCK_HEADS as u32,
            Q1_FULL_BLOCK_HEAD_DIM as u32,
            u32::try_from(shared_bytes)
                .map_err(|_| "q1_full_block_shared_bytes_u32".to_string())?,
            stream,
            &mut [
                (&mut q_arg as *mut *const f32).cast(),
                (&mut q_norm_arg as *mut *const f32).cast(),
                (&mut attention_k_arg as *mut *const f32).cast(),
                (&mut attention_v_arg as *mut *const f32).cast(),
                (&mut output_arg as *mut *mut f32).cast(),
                (&mut rows as *mut u64).cast(),
                (&mut heads as *mut u64).cast(),
                (&mut kv_heads as *mut u64).cast(),
                (&mut head_dim as *mut u64).cast(),
                (&mut rope_dim as *mut u64).cast(),
                (&mut rope_theta_arg as *mut f32).cast(),
                (&mut eps_arg as *mut f32).cast(),
            ],
        )
    };
    if attention_result.is_ok() && use_parallel_query {
        FULL_QUERY_PARALLEL_USES.fetch_add(1, Ordering::Relaxed);
    }
    attention_result
}

// Bound scores and probabilities to the 128K x 256 footprint without
// shrinking the batch used by the projection GEMMs. Only the direct BF16
// path supports larger prefixes. The workspace rounds the prefix up.
fn q1_causal_tile_rows(rows_after: u64) -> usize {
    if rows_after > 131_072 { 128 } else { 256 }
}

#[allow(clippy::too_many_arguments)]
unsafe fn launch_full_attention_rows(
    driver: DriverApi,
    state: &mut State,
    architecture: &str,
    stream: CudaStream,
    bf16: bool,
    paged: bool,
    q: *const f32,
    k: *const f32,
    v: *const f32,
    q_norm: *const f32,
    k_norm: *const f32,
    k_cache: *mut f32,
    v_cache: *mut f32,
    output: *mut f32,
    rows_before: u64,
    batch: usize,
    rope_theta: f32,
    eps: f32,
) -> Result<(), String> {
    if paged && !bf16 {
        return Err("q1_history_requires_bf16_input".into());
    }
    if batch == 0 || batch > Q1_FULL_BLOCK_MAX_QUALIFIED_ROWS as usize {
        return Err(format!("q1_full_attention_rows_batch_invalid:{batch}"));
    }
    let rows_after = rows_before
        .checked_add(batch as u64)
        .ok_or_else(|| "q1_full_attention_rows_overflow".to_string())?;
    let extended = rows_after > Q1_FULL_BLOCK_MAX_QUALIFIED_ROWS;
    let mode = tiled_prompt_mode().filter(|_| (batch > 2 || extended || bf16) && architecture == "compute_86");
    if bf16 && mode != Some(TiledMode::Bf16) {
        return Err("q1_bf16_kv_requires_direct_tiled_attention".into());
    }
    if rows_after > Q1_FULL_BLOCK_MAX_TILED_ROWS || (extended && mode.is_none()) {
        return Err(format!("q1_tiled_attention_required_or_capacity_exceeded:{rows_after}"));
    }
    if let Some(mode) = mode {
        let stream_address = stream as u64;
        let primary = if bf16 { KvCacheDtype::Bf16 } else { KvCacheDtype::F32 };
        let online = bf16 && std::env::var("LOKAI_Q1_PROMPT_ONLINE_ATTENTION").as_deref() == Ok("1");
        let history = if paged {
            if !online || !state.split_schedule.admits_q8_history(decode_split_source_attention_chunk_rows())
                || (k_cache as usize | v_cache as usize) % 16 != 0
            {
                return Err("q1_history_requires_fused_online_attention".into());
            }
            // Keep the original projected batch. Only split the attention
            // append if it would overwrite a partial, not-yet-sealed page.
            let window = q8_append_window(rows_before, batch);
            if window < batch {
                for (offset, count) in [(0, window), (window, batch - window)] {
                    unsafe {
                        launch_full_attention_rows(
                            driver, state, architecture, stream, bf16, paged,
                            q.wrapping_add(offset * Q1_FULL_BLOCK_QUERY_SIZE as usize),
                            k.wrapping_add(offset * Q1_FULL_BLOCK_KV_SIZE as usize),
                            v.wrapping_add(offset * Q1_FULL_BLOCK_KV_SIZE as usize),
                            q_norm, k_norm, k_cache, v_cache,
                            output.wrapping_add(offset * Q1_FULL_BLOCK_ATTENTION_OUTPUT_SIZE as usize),
                            rows_before + offset as u64, count, rope_theta, eps,
                        )?;
                    }
                }
                return Ok(());
            }
            Some(state.history.ok_or("q1_history_not_bound")?)
        } else {
            None
        };
        let key = (stream_address, mode, primary, online);
        if state.tiled_attention.as_ref().map(|v| (v.stream, v.mode, v.primary, v.online)) != Some(key) {
            state.tiled_attention = Some(PromptAttention {
                primary,
                online,
                session: TiledSession::bind_schedule(architecture, stream_address, primary, online)?,
                stream: stream_address,
                mode,
                tiles: 0,
                rows: 0,
                peak_workspace: 0,
                gemms: 0,
            });
        }
        let session = state
            .tiled_attention
            .as_mut()
            .ok_or("q1_prompt_tiled_unbound")?;
        // BF16 stores the entire batch once. Each causal tile still sees
        // only its prefix. The FP32 compatibility path appends per tile.
        if bf16 {
            unsafe {
                append_bf16_kv(
                    driver, state.functions[62], stream, k, v, k_norm, k_cache, v_cache,
                    rows_before, batch as u64, rope_theta, eps, paged,
                )?;
            }
        }
        let sealed = if paged { sealed_q8_rows(rows_before) } else { 0 };
        let pages = history.filter(|_| sealed != 0).map(|kernels| Q1HistoryPages {
            expand: kernels.pages,
            sealed,
        });
        // Expand each history segment once per projected window. The
        // segmented kernel masks each query row independently.
        let tile = if pages.is_some() {
            batch
        } else if online {
            1_024
        } else {
            q1_causal_tile_rows(rows_after)
        };
        for start in (0..batch).step_by(tile) {
            let rows = (batch - start).min(tile);
            let projected =
                |ptr: *const f32, width: u64| ptr.wrapping_add(start * width as usize) as u64;
            let request = TiledRequest {
                append_kv_rows_function_handle: if bf16 { 0 } else { state.functions[24] },
                kv_cache_ready: bf16,
                operand_mode: mode,
                direct_primary_kv: bf16,
                q_device_address: projected(q, Q1_FULL_BLOCK_QUERY_SIZE),
                k_device_address: projected(k, Q1_FULL_BLOCK_KV_SIZE),
                v_device_address: projected(v, Q1_FULL_BLOCK_KV_SIZE),
                q_norm_device_address: q_norm as u64,
                k_norm_device_address: k_norm as u64,
                k_cache_device_address: k_cache as u64,
                v_cache_device_address: v_cache as u64,
                output_device_address: projected(output, Q1_FULL_BLOCK_ATTENTION_OUTPUT_SIZE),
                cache_rows_before: rows_before as usize + start,
                rows,
                heads: Q1_FULL_BLOCK_HEADS as usize,
                kv_heads: Q1_FULL_BLOCK_KV_HEADS as usize,
                head_dim: Q1_FULL_BLOCK_HEAD_DIM as usize,
                rope_dim: Q1_FULL_BLOCK_ROPE_DIM as usize,
                rope_theta,
                epsilon: eps,
                stream_address,
                label: "q1_prompt_tiled",
            };
            let measured = if pages.is_some() {
                session.session.execute_q1_paged(request, pages)?
            } else {
                session.session.execute_q1(request)?
            };
            SubmissionCounts::record(|counts| {
                counts.attention_tiles += 1;
                counts.direct_tiles += u64::from(measured.direct_primary_kv);
                counts.online_tiles += u64::from(measured.direct_primary_kv && measured.gemm_launch_count == 0);
                // The shared tile receipt reports scratch per KV head; each head
                // is packed once per tile unless it uses the primary cache.
                counts.repacked_bytes += measured.packed_kv_bytes * Q1_FULL_BLOCK_KV_HEADS;
                counts.restored_rows += u64::from(sealed);
            });
            session.tiles += 1;
            session.gemms += measured.gemm_launch_count;
            session.rows += rows as u64;
            session.peak_workspace = session.peak_workspace.max(measured.workspace_bytes);
        }
        if let Some(kernels) = history {
            unsafe { seal_range(driver, kernels, stream, k_cache, v_cache, rows_before, rows_after)?; }
        }
        return Ok(());
    }
    let segmented_provider_admitted = prompt_segmented_full_attention_gqa2_requested()
        && prompt_segmented_full_attention_gqa2_architecture_admitted(architecture)
        && prompt_segmented_full_attention_gqa2_context_admitted(rows_after);
    if segmented_provider_admitted && state.prompt_attention_kernels.is_none() {
        state.prompt_attention_kernels = Some(
            bind_qwen35_prompt_attention_kernel_modules(architecture)
                .map_err(|error| format!("q1_prompt_attention_provider_bind:{error}"))?,
        );
    }
    if segmented_provider_admitted {
        PROMPT_SEGMENTED_FULL_ATTENTION_REQUESTS.fetch_add(1, Ordering::Relaxed);
        let kernels = state
            .prompt_attention_kernels
            .as_ref()
            .ok_or_else(|| "q1_prompt_attention_provider_not_bound".to_string())?;
        let handles = kernels.handles();
        let receipt =
            launch_full_attention_rows4_device_segmented(Qwen35FullAttentionRows4Request {
                append_kv_rows_function_handle: usize::try_from(handles.append_kv_rows_device)
                    .map_err(|_| "q1_prompt_attention_append_handle_overflow".to_string())?,
                attention_function_handle: usize::try_from(handles.segmented_gqa2)
                    .map_err(|_| "q1_prompt_attention_gqa2_handle_overflow".to_string())?,
                q_device_address: q as usize as u64,
                k_device_address: k as usize as u64,
                v_device_address: v as usize as u64,
                q_norm_device_address: q_norm as usize as u64,
                k_norm_device_address: k_norm as usize as u64,
                k_cache_device_address: k_cache as usize as u64,
                v_cache_device_address: v_cache as usize as u64,
                output_device_address: output as usize as u64,
                cache_rows_before: usize::try_from(rows_before)
                    .map_err(|_| "q1_prompt_attention_rows_before_overflow".to_string())?,
                rows: batch,
                heads: Q1_FULL_BLOCK_HEADS as usize,
                kv_heads: Q1_FULL_BLOCK_KV_HEADS as usize,
                attention_group_heads: 2,
                attention_query_rows_per_block: 1,
                head_dim: Q1_FULL_BLOCK_HEAD_DIM as usize,
                rope_dim: Q1_FULL_BLOCK_ROPE_DIM as usize,
                rope_theta,
                epsilon: eps,
                threads: Q1_FULL_BLOCK_HEAD_DIM as u32,
                numeric_policy: QWEN35_FULL_ATTENTION_NUMERIC_POLICY_CUDA_EXPF,
                stream_address: stream as usize as u64,
                label: "q1_prompt.segmented_full_attention_gqa2",
            })
            .map_err(|error| format!("q1_prompt_segmented_full_attention_gqa2:{error:?}"))?;
        PROMPT_SEGMENTED_FULL_ATTENTION_USES.fetch_add(1, Ordering::Relaxed);
        PROMPT_SEGMENTED_FULL_ATTENTION_ROWS.fetch_add(batch as u64, Ordering::Relaxed);
        PROMPT_SEGMENTED_FULL_ATTENTION_LAUNCHES
            .fetch_add(u64::from(receipt.launch_count), Ordering::Relaxed);
        return Ok(());
    }
    let mut k_arg = k;
    let mut v_arg = v;
    let mut k_norm_arg = k_norm;
    let mut k_cache_arg = k_cache;
    let mut v_cache_arg = v_cache;
    let mut rows_before_arg = rows_before;
    let mut batch_arg = batch as u64;
    let mut kv_heads = Q1_FULL_BLOCK_KV_HEADS;
    let mut head_dim = Q1_FULL_BLOCK_HEAD_DIM;
    let mut rope_dim = Q1_FULL_BLOCK_ROPE_DIM;
    let mut rope_theta_arg = rope_theta;
    let mut eps_arg = eps;
    unsafe {
        launch_config_grid(
            driver,
            state.functions[24],
            Q1_FULL_BLOCK_KV_HEADS as u32,
            batch as u32,
            1,
            1,
            0,
            stream,
            &mut [
                (&mut k_arg as *mut *const f32).cast(),
                (&mut v_arg as *mut *const f32).cast(),
                (&mut k_norm_arg as *mut *const f32).cast(),
                (&mut k_cache_arg as *mut *mut f32).cast(),
                (&mut v_cache_arg as *mut *mut f32).cast(),
                (&mut rows_before_arg as *mut u64).cast(),
                (&mut batch_arg as *mut u64).cast(),
                (&mut kv_heads as *mut u64).cast(),
                (&mut head_dim as *mut u64).cast(),
                (&mut rope_dim as *mut u64).cast(),
                (&mut rope_theta_arg as *mut f32).cast(),
                (&mut eps_arg as *mut f32).cast(),
            ],
        )?;
    }

    let mut q_arg = q;
    let mut q_norm_arg = q_norm;
    let mut attention_k_arg = k_cache as *const f32;
    let mut attention_v_arg = v_cache as *const f32;
    let mut output_arg = output;
    let mut heads = Q1_FULL_BLOCK_HEADS;
    let shared_bytes = (Q1_FULL_BLOCK_HEAD_DIM * 2 + rows_after)
        .checked_mul(size_of::<f32>() as u64)
        .ok_or_else(|| "q1_full_attention_rows_shared_bytes_overflow".to_string())?;
    unsafe {
        launch_config_grid(
            driver,
            state.functions[25],
            Q1_FULL_BLOCK_HEADS as u32,
            batch as u32,
            1,
            Q1_FULL_BLOCK_HEAD_DIM as u32,
            u32::try_from(shared_bytes)
                .map_err(|_| "q1_full_attention_rows_shared_bytes_u32".to_string())?,
            stream,
            &mut [
                (&mut q_arg as *mut *const f32).cast(),
                (&mut q_norm_arg as *mut *const f32).cast(),
                (&mut attention_k_arg as *mut *const f32).cast(),
                (&mut attention_v_arg as *mut *const f32).cast(),
                (&mut output_arg as *mut *mut f32).cast(),
                (&mut rows_before_arg as *mut u64).cast(),
                (&mut batch_arg as *mut u64).cast(),
                (&mut heads as *mut u64).cast(),
                (&mut kv_heads as *mut u64).cast(),
                (&mut head_dim as *mut u64).cast(),
                (&mut rope_dim as *mut u64).cast(),
                (&mut rope_theta_arg as *mut f32).cast(),
                (&mut eps_arg as *mut f32).cast(),
            ],
        )
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn launch_full_attention_device_rows(
    driver: DriverApi,
    state: &State,
    stream: CudaStream,
    q: *const f32,
    k: *const f32,
    v: *const f32,
    q_norm: *const f32,
    k_norm: *const f32,
    k_cache: *mut f32,
    v_cache: *mut f32,
    output: *mut f32,
    row_device: *const u64,
    rope_theta: f32,
    eps: f32,
) -> Result<(), String> {
    let mut k_arg = k;
    let mut v_arg = v;
    let mut k_norm_arg = k_norm;
    let mut k_cache_arg = k_cache;
    let mut v_cache_arg = v_cache;
    let mut row_device_arg = row_device;
    let mut kv_heads = Q1_FULL_BLOCK_KV_HEADS;
    let mut head_dim = Q1_FULL_BLOCK_HEAD_DIM;
    let mut rope_dim = Q1_FULL_BLOCK_ROPE_DIM;
    let mut rope_theta_arg = rope_theta;
    let mut eps_arg = eps;
    unsafe {
        launch_config(
            driver,
            state.functions[11],
            Q1_FULL_BLOCK_KV_HEADS as u32,
            1,
            0,
            stream,
            &mut [
                (&mut k_arg as *mut *const f32).cast(),
                (&mut v_arg as *mut *const f32).cast(),
                (&mut k_norm_arg as *mut *const f32).cast(),
                (&mut k_cache_arg as *mut *mut f32).cast(),
                (&mut v_cache_arg as *mut *mut f32).cast(),
                (&mut row_device_arg as *mut *const u64).cast(),
                (&mut kv_heads as *mut u64).cast(),
                (&mut head_dim as *mut u64).cast(),
                (&mut rope_dim as *mut u64).cast(),
                (&mut rope_theta_arg as *mut f32).cast(),
                (&mut eps_arg as *mut f32).cast(),
            ],
        )?;
    }

    let mut q_arg = q;
    let mut q_norm_arg = q_norm;
    let mut attention_k_arg = k_cache as *const f32;
    let mut attention_v_arg = v_cache as *const f32;
    let mut output_arg = output;
    let mut heads = Q1_FULL_BLOCK_HEADS;
    let shared_bytes = (Q1_FULL_BLOCK_HEAD_DIM * 2 + Q1_FULL_BLOCK_MAX_QUALIFIED_ROWS)
        .checked_mul(size_of::<f32>() as u64)
        .ok_or_else(|| "q1_full_block_device_rows_shared_bytes_overflow".to_string())?;
    unsafe {
        launch_config(
            driver,
            state.functions[12],
            Q1_FULL_BLOCK_HEADS as u32,
            Q1_FULL_BLOCK_HEAD_DIM as u32,
            u32::try_from(shared_bytes)
                .map_err(|_| "q1_full_block_device_rows_shared_bytes_u32".to_string())?,
            stream,
            &mut [
                (&mut q_arg as *mut *const f32).cast(),
                (&mut q_norm_arg as *mut *const f32).cast(),
                (&mut attention_k_arg as *mut *const f32).cast(),
                (&mut attention_v_arg as *mut *const f32).cast(),
                (&mut output_arg as *mut *mut f32).cast(),
                (&mut row_device_arg as *mut *const u64).cast(),
                (&mut heads as *mut u64).cast(),
                (&mut kv_heads as *mut u64).cast(),
                (&mut head_dim as *mut u64).cast(),
                (&mut rope_dim as *mut u64).cast(),
                (&mut rope_theta_arg as *mut f32).cast(),
                (&mut eps_arg as *mut f32).cast(),
            ],
        )
    }
}

unsafe fn launch_full_attention_device_row_advance(
    driver: DriverApi,
    state: &State,
    stream: CudaStream,
    row_device: *mut u64,
) -> Result<(), String> {
    let mut row_device_arg = row_device;
    unsafe {
        launch_config(
            driver,
            state.functions[13],
            1,
            1,
            0,
            stream,
            &mut [(&mut row_device_arg as *mut *mut u64).cast()],
        )
    }
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
unsafe fn launch_first_linear_prompt_projection(
    driver: DriverApi,
    state: &State,
    stream: CudaStream,
    block: &Q1TokenBodyBlockPlanV1,
    call: &Q1LinearBlockExecuteCallV1,
    rows: usize,
    input: *const c_void,
    normalized: *mut c_void,
    projection: *mut c_void,
) -> Result<(), String> {
    unsafe {
        launch_token_input_rmsnorm_rows(
            driver,
            state,
            stream,
            input,
            block.attention_norm_device_address as usize as *const c_void,
            normalized,
            rows,
            1.0e-6,
        )?;
    }
    let qkv_values = rows
        .checked_mul(Q1_LINEAR_QKV_DIM as usize)
        .ok_or_else(|| "q1_prefill_projection_qkv_overflow".to_string())?;
    let value_values = rows
        .checked_mul(Q1_LINEAR_VALUE_DIM as usize)
        .ok_or_else(|| "q1_prefill_projection_value_overflow".to_string())?;
    let gate_values = rows
        .checked_mul(Q1_LINEAR_NUM_V_HEADS as usize)
        .ok_or_else(|| "q1_prefill_projection_gate_overflow".to_string())?;
    unsafe {
        launch_prompt_attention_input_projection_batch(
            driver,
            state,
            stream,
            &call
                .attention_payload_device_addresses
                .map(|address| address as usize as *const u8),
            &[
                0,
                qkv_values as u64,
                qkv_values.saturating_add(value_values) as u64,
                qkv_values
                    .saturating_add(value_values)
                    .saturating_add(gate_values) as u64,
            ],
            &[
                Q1_LINEAR_QKV_DIM,
                Q1_LINEAR_VALUE_DIM,
                Q1_LINEAR_NUM_V_HEADS,
                Q1_LINEAR_NUM_V_HEADS,
            ],
            normalized as *const c_void,
            projection,
            rows,
            Q1_LINEAR_QKV_DIM as usize,
        )
    }
}

unsafe fn launch_linear_attention_rows(
    driver: DriverApi,
    state: &mut State,
    stream: CudaStream,
    call: &Q1LinearBlockExecuteCallV1,
    rows: usize,
    projection: *const f32,
    work: *mut f32,
    output: *mut f32,
) -> Result<(u64, u64), String> {
    let functions = state.functions;
    let linear = state
        .linear_states
        .get_mut(&call.state_handle)
        .ok_or_else(|| "q1_linear_rows_state_missing".to_string())?;
    if linear.block_ordinal != call.block_ordinal
        || linear.role_plan_fingerprint_sha256 != call.role_plan_fingerprint_sha256
    {
        return Err("q1_linear_rows_state_identity_mismatch".into());
    }
    let mut qkv_in = projection;
    let mut qkv_out = work;
    let mut conv_tail = linear.conv_tail.pointer as *mut f32;
    let mut conv = linear.conv.pointer as *const f32;
    let mut rows_arg = rows as u64;
    let mut qkv_dim = Q1_LINEAR_QKV_DIM;
    let mut conv_kernel = Q1_LINEAR_CONV_KERNEL;
    let mut tail_rows = Q1_LINEAR_CONV_KERNEL - 1;
    let mut key_dim = Q1_LINEAR_NUM_K_HEADS * Q1_LINEAR_HEAD_K_DIM;
    let mut num_k_heads = Q1_LINEAR_NUM_K_HEADS;
    let mut num_v_heads = Q1_LINEAR_NUM_V_HEADS;
    let mut head_k_dim = Q1_LINEAR_HEAD_K_DIM;
    let mut head_v_dim = Q1_LINEAR_HEAD_V_DIM;
    let mut silu_numeric_policy = 0u64;
    let tiled = state.prompt_linear.filter(|_| rows >= 3);
    if let Some(kernels) = tiled {
        let mut count = rows as u32;
        unsafe {
            launch_config(
                driver,
                kernels.conv,
                (rows * 80) as u32,
                128,
                0,
                stream,
                &mut [
                    (&mut qkv_in as *mut *const f32).cast(),
                    (&mut qkv_out as *mut *mut f32).cast(),
                    (&mut conv_tail as *mut *mut f32).cast(),
                    (&mut conv as *mut *const f32).cast(),
                ],
            )?;
            launch_config(
                driver,
                kernels.tail,
                120,
                256,
                0,
                stream,
                &mut [
                    (&mut qkv_in as *mut *const f32).cast(),
                    (&mut conv_tail as *mut *mut f32).cast(),
                    (&mut count as *mut u32).cast(),
                ],
            )?;
        }
    } else {
        unsafe {
            launch_config(
                driver,
                functions[21],
                (2 * Q1_LINEAR_NUM_K_HEADS + Q1_LINEAR_NUM_V_HEADS) as u32,
                Q1_LINEAR_HEAD_K_DIM.max(Q1_LINEAR_HEAD_V_DIM) as u32,
                Q1_LINEAR_HEAD_K_DIM.max(Q1_LINEAR_HEAD_V_DIM) as u32 * 4,
                stream,
                &mut [
                    (&mut qkv_in as *mut *const f32).cast(),
                    (&mut qkv_out as *mut *mut f32).cast(),
                    (&mut conv_tail as *mut *mut f32).cast(),
                    (&mut conv as *mut *const f32).cast(),
                    (&mut rows_arg as *mut u64).cast(),
                    (&mut qkv_dim as *mut u64).cast(),
                    (&mut conv_kernel as *mut u64).cast(),
                    (&mut tail_rows as *mut u64).cast(),
                    (&mut key_dim as *mut u64).cast(),
                    (&mut num_k_heads as *mut u64).cast(),
                    (&mut num_v_heads as *mut u64).cast(),
                    (&mut head_k_dim as *mut u64).cast(),
                    (&mut head_v_dim as *mut u64).cast(),
                    (&mut silu_numeric_policy as *mut u64).cast(),
                ],
            )?;
        }
    }

    let z_offset = rows
        .checked_mul(Q1_LINEAR_QKV_DIM as usize)
        .ok_or_else(|| "q1_linear_rows_z_offset_overflow".to_string())?;
    let alpha_offset = rows
        .checked_mul((Q1_LINEAR_QKV_DIM + Q1_LINEAR_VALUE_DIM) as usize)
        .ok_or_else(|| "q1_linear_rows_alpha_offset_overflow".to_string())?;
    let beta_offset = rows
        .checked_mul((Q1_LINEAR_QKV_DIM + Q1_LINEAR_VALUE_DIM + Q1_LINEAR_NUM_V_HEADS) as usize)
        .ok_or_else(|| "q1_linear_rows_beta_offset_overflow".to_string())?;
    let mut recurrent_qkv = qkv_out as *const f32;
    let mut z = unsafe { projection.add(z_offset) };
    let mut alpha = unsafe { projection.add(alpha_offset) };
    let mut beta = unsafe { projection.add(beta_offset) };
    let mut recurrent = linear.recurrent.pointer as *mut f32;
    let mut a_state = linear.a_state.pointer as *const f32;
    let mut dt_bias = linear.dt_bias.pointer as *const f32;
    let mut linear_norm = linear.linear_norm.pointer as *const f32;
    let mut output_arg = output;
    let mut direct_ssm_a = 0u64;
    let mut kv_head_modulo_mapping = 1u64;
    let mut eps = 1.0e-6f32;
    let mut numeric_policy = 0u64;
    if let Some(kernels) = tiled {
        let mut count = rows as u32;
        unsafe {
            launch_config(
                driver,
                kernels.columns,
                192,
                32,
                0,
                stream,
                &mut [
                    (&mut recurrent_qkv as *mut *const f32).cast(),
                    (&mut alpha as *mut *const f32).cast(),
                    (&mut beta as *mut *const f32).cast(),
                    (&mut recurrent as *mut *mut f32).cast(),
                    (&mut a_state as *mut *const f32).cast(),
                    (&mut dt_bias as *mut *const f32).cast(),
                    (&mut output_arg as *mut *mut f32).cast(),
                    (&mut count as *mut u32).cast(),
                ],
            )?;
            launch_config(
                driver,
                kernels.norm,
                (rows * 48) as u32,
                128,
                0,
                stream,
                &mut [
                    (&mut output_arg as *mut *mut f32).cast(),
                    (&mut z as *mut *const f32).cast(),
                    (&mut linear_norm as *mut *const f32).cast(),
                ],
            )?;
        }
        SubmissionCounts::record(|counts| counts.column_blocks += 1);
        PROMPT_LINEAR_COLUMNS.fetch_add(1, Ordering::Relaxed);
    } else {
        unsafe {
            launch_config(
                driver,
                functions[22],
                Q1_LINEAR_NUM_V_HEADS as u32,
                Q1_LINEAR_HEAD_V_DIM as u32,
                (Q1_LINEAR_HEAD_V_DIM + 3) as u32 * 4,
                stream,
                &mut [
                    (&mut recurrent_qkv as *mut *const f32).cast(),
                    (&mut z as *mut *const f32).cast(),
                    (&mut alpha as *mut *const f32).cast(),
                    (&mut beta as *mut *const f32).cast(),
                    (&mut recurrent as *mut *mut f32).cast(),
                    (&mut a_state as *mut *const f32).cast(),
                    (&mut dt_bias as *mut *const f32).cast(),
                    (&mut linear_norm as *mut *const f32).cast(),
                    (&mut output_arg as *mut *mut f32).cast(),
                    (&mut rows_arg as *mut u64).cast(),
                    (&mut num_k_heads as *mut u64).cast(),
                    (&mut num_v_heads as *mut u64).cast(),
                    (&mut head_k_dim as *mut u64).cast(),
                    (&mut head_v_dim as *mut u64).cast(),
                    (&mut direct_ssm_a as *mut u64).cast(),
                    (&mut kv_head_modulo_mapping as *mut u64).cast(),
                    (&mut eps as *mut f32).cast(),
                    (&mut numeric_policy as *mut u64).cast(),
                ],
            )?;
        }
    }
    linear.cache_rows = linear.cache_rows.saturating_add(rows as u64);
    Ok((linear.bytes(), linear.cache_rows))
}

unsafe fn launch_linear_attention_stages(
    driver: DriverApi,
    state: &mut State,
    stream: CudaStream,
    state_handle: u64,
    block_ordinal: u32,
    role_plan_fingerprint_sha256: [u8; 32],
    payload_device_addresses: [u64; 4],
    input_device_address: u64,
    output_device_address: u64,
    q8_attention_input_allowed: bool,
    profile: Option<(RuntimeApi, u32, u32)>,
) -> Result<(u64, u64), String> {
    let projection_output = state
        .scratch
        .as_ref()
        .ok_or_else(|| "q1_linear_block_shared_projection_scratch_missing".to_string())?
        .pointer;
    let linear = state
        .linear_states
        .get(&state_handle)
        .ok_or_else(|| "q1_linear_block_state_missing".to_string())?;
    if linear.block_ordinal != block_ordinal
        || linear.role_plan_fingerprint_sha256 != role_plan_fingerprint_sha256
    {
        return Err("q1_linear_block_state_identity_mismatch".into());
    }
    let weights = payload_device_addresses
        .iter()
        .map(|address| *address as usize as *const u8)
        .collect::<Vec<_>>();
    unsafe {
        launch_attention_input_projection(
            driver,
            state,
            stream,
            &weights,
            &[0, 10_240, 16_384, 16_432],
            &[10_240, 6_144, 48, 48],
            input_device_address as usize as *const c_void,
            projection_output,
            Q1_LINEAR_QKV_DIM as usize,
            Q1_LINEAR_HIDDEN_SIZE as usize,
            q8_attention_input_allowed,
        )?;
    }
    if let Some((runtime, block_ordinal, block_kind)) = profile {
        unsafe {
            record_prompt_prefill_profile_marker(
                runtime,
                state,
                stream,
                block_ordinal,
                block_kind,
                1,
            )?
        };
    }

    let use_fused_recurrent = fused_linear_recurrent_update_output_enabled();
    let use_shared_qk_recurrent = shared_qk_linear_recurrent_enabled();
    let use_shared_qk_update_output = shared_qk_update_output_enabled();
    let use_parallel_state = parallel_state_linear_recurrent_enabled();
    let use_cooperative_split64 = cooperative_split64_linear_recurrent_enabled();
    let use_rendezvous_split64 = rendezvous_split64_linear_recurrent_enabled();
    let use_shared_q_recurrent = shared_q_linear_recurrent_enabled();
    let use_shared_k_recurrent = shared_k_linear_recurrent_enabled();
    let recurrent_candidate_count = usize::from(use_fused_recurrent)
        + usize::from(use_shared_qk_recurrent)
        + usize::from(use_shared_qk_update_output)
        + usize::from(use_shared_q_recurrent)
        + usize::from(use_shared_k_recurrent);
    if recurrent_candidate_count > 1 {
        return Err("q1_linear_recurrent_candidate_conflict".into());
    }
    if use_cooperative_split64 && !use_shared_qk_update_output {
        return Err("q1_linear_cooperative_split64_requires_shared_qk_update_output".into());
    }
    if use_rendezvous_split64 && !use_shared_qk_update_output {
        return Err("q1_linear_rendezvous_split64_requires_shared_qk_update_output".into());
    }
    if use_parallel_state && !use_shared_qk_update_output {
        return Err("q1_linear_parallel_state_requires_shared_qk_update_output".into());
    }
    if use_cooperative_split64 && use_rendezvous_split64 {
        return Err("q1_linear_split64_candidate_conflict".into());
    }
    if use_parallel_state && (use_cooperative_split64 || use_rendezvous_split64) {
        return Err("q1_linear_parallel_state_split64_conflict".into());
    }
    if recurrent_candidate_count != 0 && state.token_body_policy_flags.unwrap_or(0) != 0 {
        return Err("q1_linear_recurrent_candidate_graph_policy_unsupported".into());
    }
    if use_fused_recurrent {
        FUSED_LINEAR_RECURRENT_REQUESTS.fetch_add(1, Ordering::Relaxed);
    }
    if use_shared_qk_recurrent {
        SHARED_QK_LINEAR_RECURRENT_REQUESTS.fetch_add(1, Ordering::Relaxed);
    }
    if use_shared_qk_update_output {
        SHARED_QK_UPDATE_OUTPUT_REQUESTS.fetch_add(1, Ordering::Relaxed);
    }
    if use_parallel_state {
        PARALLEL_STATE_RECURRENT_REQUESTS.fetch_add(1, Ordering::Relaxed);
    }
    if use_cooperative_split64 {
        COOPERATIVE_SPLIT64_RECURRENT_REQUESTS.fetch_add(1, Ordering::Relaxed);
    }
    if use_rendezvous_split64 {
        RENDEZVOUS_SPLIT64_RECURRENT_REQUESTS.fetch_add(1, Ordering::Relaxed);
    }
    if use_shared_q_recurrent {
        SHARED_Q_LINEAR_RECURRENT_REQUESTS.fetch_add(1, Ordering::Relaxed);
    }
    if use_shared_k_recurrent {
        SHARED_K_LINEAR_RECURRENT_REQUESTS.fetch_add(1, Ordering::Relaxed);
    }
    let functions = state.functions;
    let cooperative_linear_split64 = state.cooperative_linear_split64;
    let rendezvous_linear_split64 = state.rendezvous_linear_split64;
    let (mut rendezvous_ready_epochs, mut rendezvous_launch_epoch) = if use_rendezvous_split64 {
        let pointer = state
            .rendezvous_ready_epochs
            .as_ref()
            .ok_or_else(|| "q1_linear_rendezvous_ready_epochs_missing".to_string())?
            .pointer as *mut u64;
        let epoch = state
            .rendezvous_launch_epoch
            .checked_add(1)
            .ok_or_else(|| "q1_linear_rendezvous_epoch_exhausted".to_string())?;
        state.rendezvous_launch_epoch = epoch;
        (pointer, epoch)
    } else {
        (std::ptr::null_mut(), 0)
    };
    let linear = state
        .linear_states
        .get_mut(&state_handle)
        .expect("linear state identity checked above");
    let mut qkv = projection_output as *mut f32;
    let mut conv_tail = linear.conv_tail.pointer as *mut f32;
    let mut conv = linear.conv.pointer as *const f32;
    let mut qkv_dim = Q1_LINEAR_QKV_DIM;
    let mut conv_kernel = Q1_LINEAR_CONV_KERNEL;
    let mut tail_rows = Q1_LINEAR_CONV_KERNEL - 1;
    let mut key_dim = Q1_LINEAR_NUM_K_HEADS * Q1_LINEAR_HEAD_K_DIM;
    let mut num_k_heads = Q1_LINEAR_NUM_K_HEADS;
    let mut num_v_heads = Q1_LINEAR_NUM_V_HEADS;
    let mut head_k_dim = Q1_LINEAR_HEAD_K_DIM;
    let mut head_v_dim = Q1_LINEAR_HEAD_V_DIM;
    unsafe {
        launch_config(
            driver,
            functions[5],
            (2 * Q1_LINEAR_NUM_K_HEADS + Q1_LINEAR_NUM_V_HEADS) as u32,
            Q1_LINEAR_HEAD_K_DIM.max(Q1_LINEAR_HEAD_V_DIM) as u32,
            Q1_LINEAR_HEAD_K_DIM.max(Q1_LINEAR_HEAD_V_DIM) as u32 * 4,
            stream,
            &mut [
                (&mut qkv as *mut *mut f32).cast(),
                (&mut conv_tail as *mut *mut f32).cast(),
                (&mut conv as *mut *const f32).cast(),
                (&mut qkv_dim as *mut u64).cast(),
                (&mut conv_kernel as *mut u64).cast(),
                (&mut tail_rows as *mut u64).cast(),
                (&mut key_dim as *mut u64).cast(),
                (&mut num_k_heads as *mut u64).cast(),
                (&mut num_v_heads as *mut u64).cast(),
                (&mut head_k_dim as *mut u64).cast(),
                (&mut head_v_dim as *mut u64).cast(),
            ],
        )?;
    }

    let mut qkv_input = qkv as *const f32;
    let mut z = unsafe { qkv.add(Q1_LINEAR_QKV_DIM as usize) } as *const f32;
    let mut alpha = unsafe { qkv.add(16_384) } as *const f32;
    let mut beta = unsafe { qkv.add(16_432) } as *const f32;
    let mut recurrent = linear.recurrent.pointer as *mut f32;
    let mut a_state = linear.a_state.pointer as *const f32;
    let mut dt_bias = linear.dt_bias.pointer as *const f32;
    let mut linear_norm = linear.linear_norm.pointer as *const f32;
    let mut output = output_device_address as usize as *mut f32;
    let mut eps = 1.0e-6f32;
    let mut recurrent_args = [
        (&mut qkv_input as *mut *const f32).cast(),
        (&mut z as *mut *const f32).cast(),
        (&mut alpha as *mut *const f32).cast(),
        (&mut beta as *mut *const f32).cast(),
        (&mut recurrent as *mut *mut f32).cast(),
        (&mut a_state as *mut *const f32).cast(),
        (&mut dt_bias as *mut *const f32).cast(),
        (&mut linear_norm as *mut *const f32).cast(),
        (&mut output as *mut *mut f32).cast(),
        (&mut num_k_heads as *mut u64).cast(),
        (&mut num_v_heads as *mut u64).cast(),
        (&mut head_k_dim as *mut u64).cast(),
        (&mut head_v_dim as *mut u64).cast(),
        (&mut eps as *mut f32).cast(),
        (&mut rendezvous_ready_epochs as *mut *mut u64).cast(),
        (&mut rendezvous_launch_epoch as *mut u64).cast(),
    ];
    let column = state.decode_column.filter(|_| use_parallel_state && q8_attention_input_allowed);
    let recurrent_result = if let Some(function) = column {
        unsafe {
            launch_config(
                driver, function, Q1_LINEAR_NUM_V_HEADS as u32,
                Q1_LINEAR_HEAD_V_DIM as u32, 0, stream, &mut recurrent_args[..14],
            )
        }
    } else if use_cooperative_split64 {
        let plan = cooperative_linear_split64
            .ok_or_else(|| "q1_linear_cooperative_split64_plan_missing".to_string())?;
        unsafe {
            launch_cooperative_config(
                driver,
                functions[51],
                plan.grid_blocks,
                64,
                ((2 * Q1_LINEAR_HEAD_K_DIM + 3) * 4) as u32,
                stream,
                &mut recurrent_args,
            )
        }
    } else if use_rendezvous_split64 {
        let plan = rendezvous_linear_split64
            .ok_or_else(|| "q1_linear_rendezvous_split64_plan_missing".to_string())?;
        unsafe {
            launch_config(
                driver,
                functions[52],
                plan.grid_blocks,
                64,
                ((2 * Q1_LINEAR_HEAD_K_DIM + 3) * 4) as u32,
                stream,
                &mut recurrent_args,
            )
        }
    } else {
        unsafe {
            launch_config(
                driver,
                functions[if use_parallel_state {
                    54
                } else if use_shared_qk_update_output {
                    49
                } else if use_shared_qk_recurrent {
                    45
                } else if use_shared_q_recurrent {
                    46
                } else if use_shared_k_recurrent {
                    47
                } else if use_fused_recurrent {
                    38
                } else {
                    6
                }],
                Q1_LINEAR_NUM_V_HEADS as u32,
                if use_parallel_state {
                    1024
                } else {
                    Q1_LINEAR_HEAD_V_DIM as u32
                },
                (Q1_LINEAR_HEAD_V_DIM
                    + if use_shared_qk_recurrent || use_shared_qk_update_output {
                        2 * Q1_LINEAR_HEAD_K_DIM
                    } else if use_shared_q_recurrent || use_shared_k_recurrent {
                        Q1_LINEAR_HEAD_K_DIM
                    } else {
                        0
                    }
                    + if use_parallel_state {
                        Q1_LINEAR_HEAD_V_DIM
                    } else {
                        0
                    }
                    + 3) as u32
                    * 4,
                stream,
                &mut recurrent_args,
            )
        }
    };
    if recurrent_result.is_ok() && use_fused_recurrent {
        FUSED_LINEAR_RECURRENT_USES.fetch_add(1, Ordering::Relaxed);
        FUSED_LINEAR_RECURRENT_STATE_PASSES_AVOIDED.fetch_add(1, Ordering::Relaxed);
    }
    if recurrent_result.is_ok() && use_shared_qk_recurrent {
        SHARED_QK_LINEAR_RECURRENT_USES.fetch_add(1, Ordering::Relaxed);
        SHARED_QK_LINEAR_RECURRENT_LANE_LOADS_AVOIDED.fetch_add(
            Q1_LINEAR_NUM_V_HEADS * Q1_LINEAR_HEAD_K_DIM * (3 * Q1_LINEAR_HEAD_V_DIM - 2),
            Ordering::Relaxed,
        );
    }
    if recurrent_result.is_ok() && use_shared_qk_update_output {
        SHARED_QK_UPDATE_OUTPUT_USES.fetch_add(1, Ordering::Relaxed);
        SHARED_QK_UPDATE_OUTPUT_STATE_PASSES_AVOIDED.fetch_add(1, Ordering::Relaxed);
        SHARED_QK_UPDATE_OUTPUT_LANE_LOADS_AVOIDED.fetch_add(
            Q1_LINEAR_NUM_V_HEADS * Q1_LINEAR_HEAD_K_DIM * (3 * Q1_LINEAR_HEAD_V_DIM - 2),
            Ordering::Relaxed,
        );
    }
    if recurrent_result.is_ok() && column.is_some() {
        SubmissionCounts::record(|counts| counts.recurrent_column_steps += 1);
    } else if recurrent_result.is_ok() && use_parallel_state {
        PARALLEL_STATE_RECURRENT_USES.fetch_add(1, Ordering::Relaxed);
        PARALLEL_STATE_RECURRENT_CELL_UPDATES.fetch_add(
            2 * Q1_LINEAR_NUM_V_HEADS * Q1_LINEAR_HEAD_K_DIM * Q1_LINEAR_HEAD_V_DIM,
            Ordering::Relaxed,
        );
    }
    if recurrent_result.is_ok() && use_cooperative_split64 {
        COOPERATIVE_SPLIT64_RECURRENT_USES.fetch_add(1, Ordering::Relaxed);
    }
    if recurrent_result.is_ok() && use_rendezvous_split64 {
        RENDEZVOUS_SPLIT64_RECURRENT_USES.fetch_add(1, Ordering::Relaxed);
    }
    if recurrent_result.is_ok() && use_shared_q_recurrent {
        SHARED_Q_LINEAR_RECURRENT_USES.fetch_add(1, Ordering::Relaxed);
        SHARED_Q_LINEAR_RECURRENT_LANE_LOADS_AVOIDED.fetch_add(
            Q1_LINEAR_NUM_V_HEADS * Q1_LINEAR_HEAD_K_DIM * (Q1_LINEAR_HEAD_V_DIM - 1),
            Ordering::Relaxed,
        );
    }
    if recurrent_result.is_ok() && use_shared_k_recurrent {
        SHARED_K_LINEAR_RECURRENT_USES.fetch_add(1, Ordering::Relaxed);
        SHARED_K_LINEAR_RECURRENT_LANE_LOADS_AVOIDED.fetch_add(
            Q1_LINEAR_NUM_V_HEADS * Q1_LINEAR_HEAD_K_DIM * (2 * Q1_LINEAR_HEAD_V_DIM - 1),
            Ordering::Relaxed,
        );
    }
    recurrent_result?;
    linear.cache_rows = linear.cache_rows.saturating_add(1);
    let receipt = (linear.bytes(), linear.cache_rows);
    if let Some((runtime, block_ordinal, block_kind)) = profile {
        unsafe {
            record_prompt_prefill_profile_marker(
                runtime,
                state,
                stream,
                block_ordinal,
                block_kind,
                2,
            )?
        };
    }
    Ok(receipt)
}

unsafe fn launch_residual_rmsnorm_pair(
    driver: DriverApi,
    state: &State,
    stream: CudaStream,
    residual: *const c_void,
    mixer_after: *mut c_void,
    scale: *const c_void,
    output: *mut c_void,
    q8_output_allowed: bool,
) -> Result<bool, String> {
    unsafe {
        launch_residual_rmsnorm_pair_with_q8_scratch(
            driver,
            state,
            stream,
            residual,
            mixer_after,
            scale,
            output,
            q8_output_allowed,
            None,
        )
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn launch_residual_rmsnorm_pair_with_q8_scratch(
    driver: DriverApi,
    state: &State,
    stream: CudaStream,
    residual: *const c_void,
    mixer_after: *mut c_void,
    scale: *const c_void,
    output: *mut c_void,
    q8_output_allowed: bool,
    q8_scratch_override: Option<*mut c_void>,
) -> Result<bool, String> {
    let mut residual_arg = residual as *const f32;
    let mut mixer_after_arg = mixer_after as *mut f32;
    let mut scale_arg = scale as *const f32;
    let mut output_arg = output as *mut f32;
    let mut cols = Q1_Q8_FFN_HIDDEN_SIZE as u64;
    let mut eps = 1.0e-6f32;
    let use_fused_q8 = q8_output_allowed && fused_ffn_norm_q8_enabled();
    if use_fused_q8 && state.token_body_policy_flags.unwrap_or(0) != 0 {
        return Err("q1_fused_ffn_norm_q8_graph_policy_unsupported".into());
    }
    if use_fused_q8 {
        FUSED_FFN_NORM_Q8_REQUESTS.fetch_add(1, Ordering::Relaxed);
        let scratch = if let Some(scratch) = q8_scratch_override {
            scratch
        } else {
            state
                .scratch
                .as_ref()
                .ok_or_else(|| "q1_fused_ffn_norm_q8_scratch_missing".to_string())?
                .pointer
        };
        let mut quantized = scratch as *mut i8;
        let mut scales = unsafe { (scratch as *mut u8).add(Q1_SCRATCH_BYTES).cast::<f32>() };
        unsafe {
            launch_config(
                driver,
                state.functions[37],
                1,
                state.q8_norm_threads,
                0,
                stream,
                &mut [
                    (&mut residual_arg as *mut *const f32).cast(),
                    (&mut mixer_after_arg as *mut *mut f32).cast(),
                    (&mut scale_arg as *mut *const f32).cast(),
                    (&mut output_arg as *mut *mut f32).cast(),
                    (&mut quantized as *mut *mut i8).cast(),
                    (&mut scales as *mut *mut f32).cast(),
                    (&mut cols as *mut u64).cast(),
                    (&mut eps as *mut f32).cast(),
                ],
            )?;
        }
        FUSED_FFN_NORM_Q8_USES.fetch_add(1, Ordering::Relaxed);
        FUSED_FFN_NORM_Q8_QUANTIZER_LAUNCHES_AVOIDED.fetch_add(1, Ordering::Relaxed);
        return Ok(true);
    }
    unsafe {
        launch_config(
            driver,
            state.functions[7],
            1,
            256,
            0,
            stream,
            &mut [
                (&mut residual_arg as *mut *const f32).cast(),
                (&mut mixer_after_arg as *mut *mut f32).cast(),
                (&mut scale_arg as *mut *const f32).cast(),
                (&mut output_arg as *mut *mut f32).cast(),
                (&mut cols as *mut u64).cast(),
                (&mut eps as *mut f32).cast(),
            ],
        )?;
    }
    Ok(false)
}

unsafe fn launch_residual_rmsnorm_pair_rows(
    driver: DriverApi,
    state: &State,
    stream: CudaStream,
    residual: *const c_void,
    mixer_after: *mut c_void,
    scale: *const c_void,
    output: *mut c_void,
    rows: usize,
) -> Result<(), String> {
    if rows == 0 || rows > Q1_PROMPT_PREFILL_MAX_ROWS {
        return Err(format!("q1_residual_rmsnorm_rows_invalid:{rows}"));
    }
    let mut residual_arg = residual as *const f32;
    let mut mixer_after_arg = mixer_after as *mut f32;
    let mut scale_arg = scale as *const f32;
    let mut output_arg = output as *mut f32;
    let mut rows_arg = rows as u64;
    let mut cols = Q1_Q8_FFN_HIDDEN_SIZE as u64;
    let mut eps = 1.0e-6f32;
    unsafe {
        launch_config(
            driver,
            state.functions[23],
            rows as u32,
            256,
            0,
            stream,
            &mut [
                (&mut residual_arg as *mut *const f32).cast(),
                (&mut mixer_after_arg as *mut *mut f32).cast(),
                (&mut scale_arg as *mut *const f32).cast(),
                (&mut output_arg as *mut *mut f32).cast(),
                (&mut rows_arg as *mut u64).cast(),
                (&mut cols as *mut u64).cast(),
                (&mut eps as *mut f32).cast(),
            ],
        )
    }
}

unsafe fn launch_token_input_rmsnorm(
    driver: DriverApi,
    state: &State,
    stream: CudaStream,
    current: *const c_void,
    scale: *const c_void,
    output: *mut c_void,
    epsilon: f32,
) -> Result<(), String> {
    let mut current_arg = current as *const f32;
    let mut scale_arg = scale as *const f32;
    let mut output_arg = output as *mut f32;
    let mut cols = Q1_Q8_FFN_HIDDEN_SIZE as u64;
    let mut eps = epsilon;
    unsafe {
        launch_config(
            driver,
            state.functions[10],
            1,
            256,
            0,
            stream,
            &mut [
                (&mut current_arg as *mut *const f32).cast(),
                (&mut scale_arg as *mut *const f32).cast(),
                (&mut output_arg as *mut *mut f32).cast(),
                (&mut cols as *mut u64).cast(),
                (&mut eps as *mut f32).cast(),
            ],
        )
    }
}

unsafe fn launch_token_input_rmsnorm_rows(
    driver: DriverApi,
    state: &State,
    stream: CudaStream,
    current: *const c_void,
    scale: *const c_void,
    output: *mut c_void,
    rows: usize,
    epsilon: f32,
) -> Result<(), String> {
    if rows == 0 || rows > Q1_PROMPT_PREFILL_MAX_ROWS {
        return Err(format!("q1_token_input_rmsnorm_rows_invalid:{rows}"));
    }
    let mut current_arg = current as *const f32;
    let mut scale_arg = scale as *const f32;
    let mut output_arg = output as *mut f32;
    let mut rows_arg = rows as u64;
    let mut cols = Q1_Q8_FFN_HIDDEN_SIZE as u64;
    let mut eps = epsilon;
    unsafe {
        launch_config(
            driver,
            state.functions[20],
            rows as u32,
            256,
            0,
            stream,
            &mut [
                (&mut current_arg as *mut *const f32).cast(),
                (&mut scale_arg as *mut *const f32).cast(),
                (&mut output_arg as *mut *mut f32).cast(),
                (&mut rows_arg as *mut u64).cast(),
                (&mut cols as *mut u64).cast(),
                (&mut eps as *mut f32).cast(),
            ],
        )
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn launch_exact_prefill_ffn_body_stages(
    driver: DriverApi,
    state: &State,
    stream: CudaStream,
    gate_weight: *const u8,
    up_weight: *const u8,
    down_weight: *const u8,
    input: *const c_void,
    gate_output: *mut c_void,
    up_output: *mut c_void,
    residual: *const c_void,
    output: *mut c_void,
    scale: f32,
) -> Result<(), String> {
    unsafe {
        launch_grouped_projection_f32(
            driver,
            state,
            stream,
            &[gate_weight, up_weight],
            &[0, Q1_Q8_FFN_INTERMEDIATE_SIZE as u64],
            &[
                Q1_Q8_FFN_INTERMEDIATE_SIZE as u64,
                Q1_Q8_FFN_INTERMEDIATE_SIZE as u64,
            ],
            input,
            gate_output,
            Q1_Q8_FFN_INTERMEDIATE_SIZE,
            Q1_Q8_FFN_HIDDEN_SIZE,
            1.0,
            0.0,
        )?;

        let mut gate_arg = gate_output as *const f32;
        let mut up_arg = up_output as *const f32;
        let mut payload_arg = down_weight;
        let mut residual_arg = residual as *const f32;
        let mut output_arg = output as *mut f32;
        let mut batch = 1u64;
        let mut rows = Q1_Q8_FFN_HIDDEN_SIZE as u64;
        let mut cols = Q1_Q8_FFN_INTERMEDIATE_SIZE as u64;
        let mut scale_arg = scale;
        let mut qtype_id = 11u32;
        launch_grid(
            driver,
            state.functions[19],
            Q1_Q8_FFN_HIDDEN_SIZE.div_ceil(8),
            1,
            1,
            stream,
            &mut [
                (&mut gate_arg as *mut *const f32).cast(),
                (&mut up_arg as *mut *const f32).cast(),
                (&mut payload_arg as *mut *const u8).cast(),
                (&mut residual_arg as *mut *const f32).cast(),
                (&mut output_arg as *mut *mut f32).cast(),
                (&mut batch as *mut u64).cast(),
                (&mut rows as *mut u64).cast(),
                (&mut cols as *mut u64).cast(),
                (&mut scale_arg as *mut f32).cast(),
                (&mut qtype_id as *mut u32).cast(),
            ],
        )
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn launch_exact_prefill_ffn_body_stages_batch(
    driver: DriverApi,
    state: &mut State,
    stream: CudaStream,
    gate_weight: *const u8,
    up_weight: *const u8,
    down_weight: *const u8,
    input: *const c_void,
    gate_up_output: *mut c_void,
    residual: *const c_void,
    output: *mut c_void,
    batch: usize,
    scale: f32,
    profile: Option<(RuntimeApi, u32, u32)>,
) -> Result<(), String> {
    if batch == 0 || batch > Q1_PROMPT_PREFILL_MAX_ROWS {
        return Err(format!("q1_exact_prefill_ffn_batch_invalid:{batch}"));
    }
    let up_offset_values = batch
        .checked_mul(Q1_Q8_FFN_INTERMEDIATE_SIZE)
        .ok_or_else(|| "q1_exact_prefill_ffn_up_offset_overflow".to_string())?;
    unsafe {
        let bf16 = prompt_bf16::eligible(state, batch);
        if bf16.is_none() && batch > Q1_PROMPT_PREFILL_BASE_ROWS {
            return Err("q1_wide_ffn_requires_bf16".into());
        }
        let prompt_q8_requested = bf16.is_none() && prompt_q8_gate_up_tile4_enabled();
        let use_prompt_q8 = prompt_q8_requested && batch > 1;
        if prompt_q8_requested {
            PROMPT_Q8_GATE_UP_REQUESTS.fetch_add(1, Ordering::Relaxed);
        }
        if let Some(plan) = bf16 {
            plan.project(
                driver,
                stream,
                &[gate_weight, up_weight],
                &[0, up_offset_values as u64],
                &[Q1_Q8_FFN_INTERMEDIATE_SIZE as u64; 2],
                input,
                std::ptr::null(),
                gate_up_output,
                batch,
                Q1_Q8_FFN_HIDDEN_SIZE,
            )?;
        } else if use_prompt_q8 {
            let scratch = state
                .prompt_q8_scratch
                .as_ref()
                .ok_or_else(|| "q1_prompt_q8_gate_up_scratch_missing".to_string())?
                .pointer;
            if state.prompt_q8_gate_up_function == 0 {
                return Err("q1_prompt_q8_gate_up_function_missing".into());
            }
            let mut input_arg = input as *const f32;
            let mut up_arg = std::ptr::null::<f32>();
            let mut quantized_arg = scratch as *mut i8;
            let mut scales_arg = (scratch as *mut u8).add(PROMPT_Q8_VALUES).cast::<f32>();
            let mut count = batch
                .checked_mul(Q1_Q8_FFN_HIDDEN_SIZE)
                .ok_or_else(|| "q1_prompt_q8_gate_up_count_overflow".to_string())?
                as u64;
            let mut silu = 0u32;
            launch_config(
                driver,
                state.functions[0],
                (count as usize).div_ceil(256) as u32,
                256,
                0,
                stream,
                &mut [
                    (&mut input_arg as *mut *const f32).cast(),
                    (&mut up_arg as *mut *const f32).cast(),
                    (&mut quantized_arg as *mut *mut i8).cast(),
                    (&mut scales_arg as *mut *mut f32).cast(),
                    (&mut count as *mut u64).cast(),
                    (&mut silu as *mut u32).cast(),
                ],
            )?;
            let mut gate_arg = gate_weight;
            let mut up_weight_arg = up_weight;
            let mut output_arg = gate_up_output as *mut f32;
            let mut batch_arg = batch as u64;
            launch_grid(
                driver,
                state.prompt_q8_gate_up_function,
                Q1_Q8_FFN_INTERMEDIATE_SIZE.div_ceil(8),
                batch.div_ceil(4),
                1,
                stream,
                &mut [
                    (&mut quantized_arg as *mut *mut i8).cast(),
                    (&mut scales_arg as *mut *mut f32).cast(),
                    (&mut gate_arg as *mut *const u8).cast(),
                    (&mut up_weight_arg as *mut *const u8).cast(),
                    (&mut output_arg as *mut *mut f32).cast(),
                    (&mut batch_arg as *mut u64).cast(),
                ],
            )?;
            PROMPT_Q8_GATE_UP_USES.fetch_add(1, Ordering::Relaxed);
            PROMPT_Q8_GATE_UP_ROWS.fetch_add(batch as u64, Ordering::Relaxed);
            PROMPT_Q8_GATE_UP_QUANTIZE_LAUNCHES.fetch_add(1, Ordering::Relaxed);
            PROMPT_Q8_GATE_UP_F32_LAUNCHES_AVOIDED.fetch_add(1, Ordering::Relaxed);
        } else {
            launch_grouped_projection_f32_batch(
                driver,
                state,
                stream,
                &[gate_weight, up_weight],
                &[0, up_offset_values as u64],
                &[
                    Q1_Q8_FFN_INTERMEDIATE_SIZE as u64,
                    Q1_Q8_FFN_INTERMEDIATE_SIZE as u64,
                ],
                input,
                gate_up_output,
                batch,
                Q1_Q8_FFN_INTERMEDIATE_SIZE,
                Q1_Q8_FFN_HIDDEN_SIZE,
                1.0,
                0.0,
            )?;
        }
        if let Some((runtime, block_ordinal, block_kind)) = profile {
            record_prompt_prefill_profile_marker(
                runtime,
                state,
                stream,
                block_ordinal,
                block_kind,
                5,
            )?;
        }

        let mut gate_arg = gate_up_output as *const f32;
        let mut up_arg = (gate_up_output as *const f32).add(up_offset_values);
        let mut payload_arg = down_weight;
        let mut residual_arg = residual as *const f32;
        let mut output_arg = output as *mut f32;
        let mut batch_arg = batch as u64;
        let mut rows = Q1_Q8_FFN_HIDDEN_SIZE as u64;
        let mut cols = Q1_Q8_FFN_INTERMEDIATE_SIZE as u64;
        let mut scale_arg = scale;
        let mut qtype_id = 11u32;
        let bf16 = prompt_bf16::eligible(state, batch);
        let prompt_q8_down_requested = bf16.is_none() && prompt_q8_down_tile4_enabled();
        let use_prompt_q8_down = prompt_q8_down_requested && batch > 1;
        if prompt_q8_down_requested {
            PROMPT_Q8_DOWN_REQUESTS.fetch_add(1, Ordering::Relaxed);
        }
        let static_tile8_requested =
            bf16.is_none() && exact_prefill_activated_down_static_tile8_enabled();
        let use_static_tile8 = static_tile8_requested && batch > 1 && !use_prompt_q8_down;
        if static_tile8_requested {
            EXACT_PREFILL_ACTIVATED_DOWN_TILE8_REQUESTS.fetch_add(1, Ordering::Relaxed);
        }
        if let Some(plan) = bf16 {
            plan.project(
                driver,
                stream,
                &[down_weight],
                &[0],
                &[Q1_Q8_FFN_HIDDEN_SIZE as u64],
                gate_arg.cast(),
                up_arg.cast(),
                output,
                batch,
                Q1_Q8_FFN_INTERMEDIATE_SIZE,
            )?;
            plan.residual(driver, stream, output, residual, scale, batch)?;
        } else if use_prompt_q8_down {
            let scratch = state
                .prompt_q8_down_scratch
                .as_ref()
                .ok_or_else(|| "q1_prompt_q8_down_scratch_missing".to_string())?
                .pointer;
            if state.prompt_q8_down_function == 0 {
                return Err("q1_prompt_q8_down_function_missing".into());
            }
            let mut quantized_arg = scratch as *mut i8;
            let mut scales_arg = (scratch as *mut u8)
                .add(PROMPT_Q8_DOWN_VALUES)
                .cast::<f32>();
            let mut activation_values = batch
                .checked_mul(Q1_Q8_FFN_INTERMEDIATE_SIZE)
                .ok_or_else(|| "q1_prompt_q8_down_count_overflow".to_string())?
                as u64;
            let mut silu = 1u32;
            launch_config(
                driver,
                state.functions[0],
                (activation_values as usize).div_ceil(256) as u32,
                256,
                0,
                stream,
                &mut [
                    (&mut gate_arg as *mut *const f32).cast(),
                    (&mut up_arg as *mut *const f32).cast(),
                    (&mut quantized_arg as *mut *mut i8).cast(),
                    (&mut scales_arg as *mut *mut f32).cast(),
                    (&mut activation_values as *mut u64).cast(),
                    (&mut silu as *mut u32).cast(),
                ],
            )?;
            launch_grid(
                driver,
                state.prompt_q8_down_function,
                Q1_Q8_FFN_HIDDEN_SIZE.div_ceil(8),
                batch.div_ceil(4),
                1,
                stream,
                &mut [
                    (&mut quantized_arg as *mut *mut i8).cast(),
                    (&mut scales_arg as *mut *mut f32).cast(),
                    (&mut payload_arg as *mut *const u8).cast(),
                    (&mut residual_arg as *mut *const f32).cast(),
                    (&mut output_arg as *mut *mut f32).cast(),
                    (&mut batch_arg as *mut u64).cast(),
                    (&mut scale_arg as *mut f32).cast(),
                ],
            )?;
            PROMPT_Q8_DOWN_USES.fetch_add(1, Ordering::Relaxed);
            PROMPT_Q8_DOWN_ROWS.fetch_add(batch as u64, Ordering::Relaxed);
            PROMPT_Q8_DOWN_QUANTIZE_LAUNCHES.fetch_add(1, Ordering::Relaxed);
            PROMPT_Q8_DOWN_F32_LAUNCHES_AVOIDED.fetch_add(1, Ordering::Relaxed);
            PROMPT_Q8_DOWN_SILU_LAUNCHES_AVOIDED.fetch_add(1, Ordering::Relaxed);
        } else {
            if use_static_tile8 {
                EXACT_PREFILL_ACTIVATED_DOWN_TILE8_USES.fetch_add(1, Ordering::Relaxed);
                EXACT_PREFILL_ACTIVATED_DOWN_TILE8_ROWS.fetch_add(batch as u64, Ordering::Relaxed);
                let mut activation_values = up_offset_values as u64;
                launch_grid(
                    driver,
                    state.functions[27],
                    up_offset_values.div_ceil(256),
                    1,
                    1,
                    stream,
                    &mut [
                        (&mut gate_arg as *mut *const f32).cast(),
                        (&mut up_arg as *mut *const f32).cast(),
                        (&mut activation_values as *mut u64).cast(),
                    ],
                )?;
            }

            launch_grid(
                driver,
                state.functions[if use_static_tile8 { 28 } else { 19 }],
                Q1_Q8_FFN_HIDDEN_SIZE.div_ceil(8),
                if use_static_tile8 {
                    batch.div_ceil(8)
                } else {
                    batch
                },
                1,
                stream,
                &mut [
                    (&mut gate_arg as *mut *const f32).cast(),
                    (&mut up_arg as *mut *const f32).cast(),
                    (&mut payload_arg as *mut *const u8).cast(),
                    (&mut residual_arg as *mut *const f32).cast(),
                    (&mut output_arg as *mut *mut f32).cast(),
                    (&mut batch_arg as *mut u64).cast(),
                    (&mut rows as *mut u64).cast(),
                    (&mut cols as *mut u64).cast(),
                    (&mut scale_arg as *mut f32).cast(),
                    (&mut qtype_id as *mut u32).cast(),
                ],
            )?;
        }
        if let Some((runtime, block_ordinal, block_kind)) = profile {
            record_prompt_prefill_profile_marker(
                runtime,
                state,
                stream,
                block_ordinal,
                block_kind,
                6,
            )?;
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct Q1RowSetPreparedFfn {
    gate_weight: *const u8,
    up_weight: *const u8,
    down_weight: *const u8,
    gate_output: *mut c_void,
    up_output: *mut c_void,
    residual: *const c_void,
    output: *mut c_void,
    quantized: *mut c_void,
    scales: *mut c_void,
}

fn row_set_q8_scratch_offset(row: usize) -> Result<usize, String> {
    if row >= crate::q1_row_set_body_contract::Q1_ROW_SET_BODY_MAX_ROWS as usize {
        return Err(format!("q1_row_set_q8_scratch_row_invalid:{row}"));
    }
    // Each group consumes its Q8 values on the same stream before the next
    // group overwrites these slots; persistent row/KV state is never aliased.
    (row % ROW_SET_Q8_SCRATCH_SLOTS)
        .checked_mul(ROW_SET_Q8_SCRATCH_STRIDE)
        .ok_or_else(|| "q1_row_set_q8_scratch_offset_overflow".to_string())
}

fn row_set_q8_scratch(state: &State, row: usize) -> Result<(*mut c_void, *mut c_void), String> {
    let byte_offset = row_set_q8_scratch_offset(row)?;
    let allocation = state
        .row_set_q8_scratch
        .as_ref()
        .ok_or_else(|| "q1_row_set_q8_scratch_missing".to_string())?;
    if byte_offset.saturating_add(ROW_SET_Q8_SCRATCH_STRIDE) > allocation.bytes {
        return Err("q1_row_set_q8_scratch_capacity".into());
    }
    let quantized = unsafe {
        (allocation.pointer as *mut u8)
            .add(byte_offset)
            .cast::<c_void>()
    };
    let scales = unsafe {
        (allocation.pointer as *mut u8)
            .add(byte_offset + Q1_SCRATCH_BYTES)
            .cast::<c_void>()
    };
    Ok((quantized, scales))
}

unsafe fn launch_linear_block_prefix_for_paired_ffn(
    driver: DriverApi,
    state: &mut State,
    stream: CudaStream,
    call: &Q1LinearBlockExecuteCallV1,
    row: usize,
) -> Result<Q1RowSetPreparedFfn, String> {
    let (quantized, scales) = row_set_q8_scratch(state, row)?;
    unsafe {
        launch_linear_attention_stages(
            driver,
            state,
            stream,
            call.state_handle,
            call.block_ordinal,
            call.role_plan_fingerprint_sha256,
            call.attention_payload_device_addresses,
            call.attention_input_device_address,
            call.attention_core_output_device_address,
            true,
            None,
        )?;
        launch_attention_output_projection(
            driver,
            state,
            stream,
            call.ssm_out_payload_device_address as usize as *const u8,
            call.attention_core_output_device_address as usize as *const c_void,
            call.mixer_after_device_address as usize as *mut c_void,
            Q1_Q8_FFN_HIDDEN_SIZE,
            6_144,
            true,
        )?;
        let q8_ready = launch_residual_rmsnorm_pair_with_q8_scratch(
            driver,
            state,
            stream,
            call.residual_device_address as usize as *const c_void,
            call.mixer_after_device_address as usize as *mut c_void,
            call.post_attention_norm_device_address as usize as *const c_void,
            call.ffn_input_device_address as usize as *mut c_void,
            true,
            Some(quantized),
        )?;
        if !q8_ready {
            return Err("q1_row_set_paired_ffn_linear_q8_not_ready".into());
        }
    }
    Ok(Q1RowSetPreparedFfn {
        gate_weight: call.ffn_payload_device_addresses[0] as usize as *const u8,
        up_weight: call.ffn_payload_device_addresses[1] as usize as *const u8,
        down_weight: call.ffn_payload_device_addresses[2] as usize as *const u8,
        gate_output: call.gate_output_device_address as usize as *mut c_void,
        up_output: call.up_output_device_address as usize as *mut c_void,
        residual: call.mixer_after_device_address as usize as *const c_void,
        output: call.output_device_address as usize as *mut c_void,
        quantized,
        scales,
    })
}

unsafe fn launch_full_block_prefix_for_paired_ffn(
    driver: DriverApi,
    state: &mut State,
    stream: CudaStream,
    call: &Q1FullBlockExecuteCallV1,
    row: usize,
) -> Result<Q1RowSetPreparedFfn, String> {
    let (quantized, scales) = row_set_q8_scratch(state, row)?;
    let projection_output = state
        .scratch
        .as_ref()
        .ok_or_else(|| "q1_row_set_full_projection_scratch_missing".to_string())?
        .pointer;
    let q_ptr = projection_output as *const f32;
    let k_ptr = unsafe { (projection_output as *mut f32).add(Q1_FULL_BLOCK_QUERY_SIZE as usize) }
        as *const f32;
    let v_ptr = unsafe {
        (projection_output as *mut f32)
            .add((Q1_FULL_BLOCK_QUERY_SIZE + Q1_FULL_BLOCK_KV_SIZE) as usize)
    } as *const f32;
    let attention_weights = call
        .attention_payload_device_addresses
        .map(|address| address as usize as *const u8);
    unsafe {
        launch_attention_input_projection(
            driver,
            state,
            stream,
            &attention_weights,
            &[
                0,
                Q1_FULL_BLOCK_QUERY_SIZE,
                Q1_FULL_BLOCK_QUERY_SIZE + Q1_FULL_BLOCK_KV_SIZE,
            ],
            &[
                Q1_FULL_BLOCK_QUERY_SIZE,
                Q1_FULL_BLOCK_KV_SIZE,
                Q1_FULL_BLOCK_KV_SIZE,
            ],
            call.attention_input_device_address as usize as *const c_void,
            projection_output,
            Q1_FULL_BLOCK_QUERY_SIZE as usize,
            Q1_FULL_BLOCK_HIDDEN_SIZE as usize,
            true,
        )?;
        launch_full_attention(
            driver,
            state,
            stream,
            call.is_primary_bf16(),
            call.has_q8_history(),
            q_ptr,
            k_ptr,
            v_ptr,
            call.q_norm_device_address as usize as *const f32,
            call.k_norm_device_address as usize as *const f32,
            call.k_cache_device_address as usize as *mut f32,
            call.v_cache_device_address as usize as *mut f32,
            call.attention_core_output_device_address as usize as *mut f32,
            call.cache_rows_before,
            call.rope_theta,
            call.eps,
        )?;
        launch_attention_output_projection(
            driver,
            state,
            stream,
            call.attention_output_payload_device_address as usize as *const u8,
            call.attention_core_output_device_address as usize as *const c_void,
            call.mixer_after_device_address as usize as *mut c_void,
            Q1_FULL_BLOCK_HIDDEN_SIZE as usize,
            Q1_FULL_BLOCK_ATTENTION_OUTPUT_SIZE as usize,
            true,
        )?;
        let q8_ready = launch_residual_rmsnorm_pair_with_q8_scratch(
            driver,
            state,
            stream,
            call.residual_device_address as usize as *const c_void,
            call.mixer_after_device_address as usize as *mut c_void,
            call.post_attention_norm_device_address as usize as *const c_void,
            call.ffn_input_device_address as usize as *mut c_void,
            true,
            Some(quantized),
        )?;
        if !q8_ready {
            return Err("q1_row_set_paired_ffn_full_q8_not_ready".into());
        }
    }
    Ok(Q1RowSetPreparedFfn {
        gate_weight: call.ffn_payload_device_addresses[0] as usize as *const u8,
        up_weight: call.ffn_payload_device_addresses[1] as usize as *const u8,
        down_weight: call.ffn_payload_device_addresses[2] as usize as *const u8,
        gate_output: call.gate_output_device_address as usize as *mut c_void,
        up_output: call.up_output_device_address as usize as *mut c_void,
        residual: call.mixer_after_device_address as usize as *const c_void,
        output: call.output_device_address as usize as *mut c_void,
        quantized,
        scales,
    })
}

unsafe fn launch_row_set_q8_activation_quantize(
    driver: DriverApi,
    state: &State,
    stream: CudaStream,
    prepared: &Q1RowSetPreparedFfn,
) -> Result<(), String> {
    let mut gate_input = prepared.gate_output as *const c_void;
    let mut up_input = prepared.up_output as *const c_void;
    let mut quantized = prepared.quantized;
    let mut scales = prepared.scales;
    let mut count = 17_408u64;
    let mut silu = 1u32;
    launch(
        driver,
        state.functions[0],
        (count as usize).div_ceil(256),
        stream,
        &mut [
            (&mut gate_input as *mut *const c_void).cast(),
            (&mut up_input as *mut *const c_void).cast(),
            (&mut quantized as *mut *mut c_void).cast(),
            (&mut scales as *mut *mut c_void).cast(),
            (&mut count as *mut u64).cast(),
            (&mut silu as *mut u32).cast(),
        ],
    )
}

unsafe fn launch_row_set_q8_activation_quantize_group4(
    driver: DriverApi,
    state: &State,
    stream: CudaStream,
    rows: &[Q1RowSetPreparedFfn; 4],
) -> Result<(), String> {
    let mut gate_input0 = rows[0].gate_output as *const c_void;
    let mut up_input0 = rows[0].up_output as *const c_void;
    let mut quantized0 = rows[0].quantized;
    let mut scales0 = rows[0].scales;
    let mut gate_input1 = rows[1].gate_output as *const c_void;
    let mut up_input1 = rows[1].up_output as *const c_void;
    let mut quantized1 = rows[1].quantized;
    let mut scales1 = rows[1].scales;
    let mut gate_input2 = rows[2].gate_output as *const c_void;
    let mut up_input2 = rows[2].up_output as *const c_void;
    let mut quantized2 = rows[2].quantized;
    let mut scales2 = rows[2].scales;
    let mut gate_input3 = rows[3].gate_output as *const c_void;
    let mut up_input3 = rows[3].up_output as *const c_void;
    let mut quantized3 = rows[3].quantized;
    let mut scales3 = rows[3].scales;
    let mut count = 17_408u64;
    let mut silu = 1u32;
    unsafe {
        launch_config(
            driver,
            state.row_set_group4_quantize_function,
            (count as usize * 4).div_ceil(256) as u32,
            256,
            0,
            stream,
            &mut [
                (&mut gate_input0 as *mut *const c_void).cast(),
                (&mut up_input0 as *mut *const c_void).cast(),
                (&mut quantized0 as *mut *mut c_void).cast(),
                (&mut scales0 as *mut *mut c_void).cast(),
                (&mut gate_input1 as *mut *const c_void).cast(),
                (&mut up_input1 as *mut *const c_void).cast(),
                (&mut quantized1 as *mut *mut c_void).cast(),
                (&mut scales1 as *mut *mut c_void).cast(),
                (&mut gate_input2 as *mut *const c_void).cast(),
                (&mut up_input2 as *mut *const c_void).cast(),
                (&mut quantized2 as *mut *mut c_void).cast(),
                (&mut scales2 as *mut *mut c_void).cast(),
                (&mut gate_input3 as *mut *const c_void).cast(),
                (&mut up_input3 as *mut *const c_void).cast(),
                (&mut quantized3 as *mut *mut c_void).cast(),
                (&mut scales3 as *mut *mut c_void).cast(),
                (&mut count as *mut u64).cast(),
                (&mut silu as *mut u32).cast(),
            ],
        )?;
    }
    ROW_SET_GROUP4_FFN_QUANTIZE_LAUNCHES.fetch_add(1, Ordering::Relaxed);
    ROW_SET_GROUP4_FFN_QUANTIZE_LAUNCHES_AVOIDED.fetch_add(3, Ordering::Relaxed);
    Ok(())
}

unsafe fn launch_paired_ffn_body(
    driver: DriverApi,
    state: &State,
    stream: CudaStream,
    rows: &[Q1RowSetPreparedFfn; 2],
) -> Result<(), String> {
    if rows[0].gate_weight != rows[1].gate_weight
        || rows[0].up_weight != rows[1].up_weight
        || rows[0].down_weight != rows[1].down_weight
    {
        return Err("q1_row_set_paired_ffn_source_identity_changed".into());
    }

    let mut x0 = rows[0].quantized as *const i8;
    let mut scales0 = rows[0].scales as *const f32;
    let mut x1 = rows[1].quantized as *const i8;
    let mut scales1 = rows[1].scales as *const f32;
    let mut gate = rows[0].gate_weight;
    let mut up = rows[0].up_weight;
    let mut gate_up0 = rows[0].gate_output as *mut f32;
    let mut gate_up1 = rows[1].gate_output as *mut f32;
    unsafe {
        launch_config(
            driver,
            state.row_set_pair_function,
            17_408,
            128,
            0,
            stream,
            &mut [
                (&mut x0 as *mut *const i8).cast(),
                (&mut scales0 as *mut *const f32).cast(),
                (&mut x1 as *mut *const i8).cast(),
                (&mut scales1 as *mut *const f32).cast(),
                (&mut gate as *mut *const u8).cast(),
                (&mut up as *mut *const u8).cast(),
                (&mut gate_up0 as *mut *mut f32).cast(),
                (&mut gate_up1 as *mut *mut f32).cast(),
            ],
        )?;
        launch_row_set_q8_activation_quantize(driver, state, stream, &rows[0])?;
        launch_row_set_q8_activation_quantize(driver, state, stream, &rows[1])?;
    }

    let mut activated0 = rows[0].quantized as *const i8;
    let mut activated_scales0 = rows[0].scales as *const f32;
    let mut activated1 = rows[1].quantized as *const i8;
    let mut activated_scales1 = rows[1].scales as *const f32;
    let mut down = rows[0].down_weight;
    let mut residual0 = rows[0].residual as *const f32;
    let mut residual1 = rows[1].residual as *const f32;
    let mut output0 = rows[0].output as *mut f32;
    let mut output1 = rows[1].output as *mut f32;
    let mut scale = 1.0f32;
    unsafe {
        launch_config(
            driver,
            state.row_set_down_function,
            5_120,
            128,
            0,
            stream,
            &mut [
                (&mut activated0 as *mut *const i8).cast(),
                (&mut activated_scales0 as *mut *const f32).cast(),
                (&mut activated1 as *mut *const i8).cast(),
                (&mut activated_scales1 as *mut *const f32).cast(),
                (&mut down as *mut *const u8).cast(),
                (&mut residual0 as *mut *const f32).cast(),
                (&mut residual1 as *mut *const f32).cast(),
                (&mut output0 as *mut *mut f32).cast(),
                (&mut output1 as *mut *mut f32).cast(),
                (&mut scale as *mut f32).cast(),
            ],
        )?;
    }
    ROW_SET_PAIRED_FFN_PAIR_LAUNCHES.fetch_add(1, Ordering::Relaxed);
    ROW_SET_PAIRED_FFN_DOWN_LAUNCHES.fetch_add(1, Ordering::Relaxed);
    ROW_SET_PAIRED_FFN_PROJECTION_LAUNCHES_AVOIDED.fetch_add(2, Ordering::Relaxed);
    Ok(())
}

unsafe fn launch_group4_ffn_body(
    driver: DriverApi,
    state: &State,
    stream: CudaStream,
    rows: &[Q1RowSetPreparedFfn; 4],
) -> Result<(), String> {
    for row in &rows[1..] {
        if rows[0].gate_weight != row.gate_weight
            || rows[0].up_weight != row.up_weight
            || rows[0].down_weight != row.down_weight
        {
            return Err("q1_row_set_group4_ffn_source_identity_changed".into());
        }
    }

    let mut x0 = rows[0].quantized as *const i8;
    let mut scales0 = rows[0].scales as *const f32;
    let mut x1 = rows[1].quantized as *const i8;
    let mut scales1 = rows[1].scales as *const f32;
    let mut x2 = rows[2].quantized as *const i8;
    let mut scales2 = rows[2].scales as *const f32;
    let mut x3 = rows[3].quantized as *const i8;
    let mut scales3 = rows[3].scales as *const f32;
    let mut gate = rows[0].gate_weight;
    let mut up = rows[0].up_weight;
    let mut gate_up0 = rows[0].gate_output as *mut f32;
    let mut gate_up1 = rows[1].gate_output as *mut f32;
    let mut gate_up2 = rows[2].gate_output as *mut f32;
    let mut gate_up3 = rows[3].gate_output as *mut f32;
    unsafe {
        launch_config(
            driver,
            state.row_set_group4_pair_function,
            17_408,
            128,
            0,
            stream,
            &mut [
                (&mut x0 as *mut *const i8).cast(),
                (&mut scales0 as *mut *const f32).cast(),
                (&mut x1 as *mut *const i8).cast(),
                (&mut scales1 as *mut *const f32).cast(),
                (&mut x2 as *mut *const i8).cast(),
                (&mut scales2 as *mut *const f32).cast(),
                (&mut x3 as *mut *const i8).cast(),
                (&mut scales3 as *mut *const f32).cast(),
                (&mut gate as *mut *const u8).cast(),
                (&mut up as *mut *const u8).cast(),
                (&mut gate_up0 as *mut *mut f32).cast(),
                (&mut gate_up1 as *mut *mut f32).cast(),
                (&mut gate_up2 as *mut *mut f32).cast(),
                (&mut gate_up3 as *mut *mut f32).cast(),
            ],
        )?;
        launch_row_set_q8_activation_quantize_group4(driver, state, stream, rows)?;
    }

    let mut activated0 = rows[0].quantized as *const i8;
    let mut activated_scales0 = rows[0].scales as *const f32;
    let mut activated1 = rows[1].quantized as *const i8;
    let mut activated_scales1 = rows[1].scales as *const f32;
    let mut activated2 = rows[2].quantized as *const i8;
    let mut activated_scales2 = rows[2].scales as *const f32;
    let mut activated3 = rows[3].quantized as *const i8;
    let mut activated_scales3 = rows[3].scales as *const f32;
    let mut down = rows[0].down_weight;
    let mut residual0 = rows[0].residual as *const f32;
    let mut residual1 = rows[1].residual as *const f32;
    let mut residual2 = rows[2].residual as *const f32;
    let mut residual3 = rows[3].residual as *const f32;
    let mut output0 = rows[0].output as *mut f32;
    let mut output1 = rows[1].output as *mut f32;
    let mut output2 = rows[2].output as *mut f32;
    let mut output3 = rows[3].output as *mut f32;
    let mut scale = 1.0f32;
    unsafe {
        launch_config(
            driver,
            state.row_set_group4_down_function,
            5_120,
            128,
            0,
            stream,
            &mut [
                (&mut activated0 as *mut *const i8).cast(),
                (&mut activated_scales0 as *mut *const f32).cast(),
                (&mut activated1 as *mut *const i8).cast(),
                (&mut activated_scales1 as *mut *const f32).cast(),
                (&mut activated2 as *mut *const i8).cast(),
                (&mut activated_scales2 as *mut *const f32).cast(),
                (&mut activated3 as *mut *const i8).cast(),
                (&mut activated_scales3 as *mut *const f32).cast(),
                (&mut down as *mut *const u8).cast(),
                (&mut residual0 as *mut *const f32).cast(),
                (&mut residual1 as *mut *const f32).cast(),
                (&mut residual2 as *mut *const f32).cast(),
                (&mut residual3 as *mut *const f32).cast(),
                (&mut output0 as *mut *mut f32).cast(),
                (&mut output1 as *mut *mut f32).cast(),
                (&mut output2 as *mut *mut f32).cast(),
                (&mut output3 as *mut *mut f32).cast(),
                (&mut scale as *mut f32).cast(),
            ],
        )?;
    }
    ROW_SET_GROUP4_FFN_PAIR_LAUNCHES.fetch_add(1, Ordering::Relaxed);
    ROW_SET_GROUP4_FFN_DOWN_LAUNCHES.fetch_add(1, Ordering::Relaxed);
    ROW_SET_GROUP4_FFN_PROJECTION_LAUNCHES_AVOIDED.fetch_add(6, Ordering::Relaxed);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
unsafe fn launch_ffn_body_stages(
    driver: DriverApi,
    state: &State,
    stream: CudaStream,
    gate_weight: *const u8,
    up_weight: *const u8,
    down_weight: *const u8,
    input: *const c_void,
    gate_output: *mut c_void,
    up_output: *mut c_void,
    residual: *const c_void,
    output: *mut c_void,
    scale: f32,
    input_q8_ready: bool,
) -> Result<(), String> {
    unsafe {
        launch_stage(
            driver,
            state,
            stream,
            input,
            std::ptr::null(),
            gate_weight,
            up_weight,
            std::ptr::null(),
            gate_output,
            1.0,
            true,
            input_q8_ready,
        )?;
        launch_stage(
            driver,
            state,
            stream,
            gate_output,
            up_output,
            down_weight,
            std::ptr::null(),
            residual,
            output,
            scale,
            false,
            false,
        )
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn launch_ffn_body_stages_profiled(
    driver: DriverApi,
    state: &mut State,
    stream: CudaStream,
    gate_weight: *const u8,
    up_weight: *const u8,
    down_weight: *const u8,
    input: *const c_void,
    gate_output: *mut c_void,
    up_output: *mut c_void,
    residual: *const c_void,
    output: *mut c_void,
    scale: f32,
    input_q8_ready: bool,
    profile: (RuntimeApi, u32, u32),
) -> Result<(), String> {
    let (runtime, block_ordinal, block_kind) = profile;
    unsafe {
        launch_stage(
            driver,
            state,
            stream,
            input,
            std::ptr::null(),
            gate_weight,
            up_weight,
            std::ptr::null(),
            gate_output,
            1.0,
            true,
            input_q8_ready,
        )?;
        record_prompt_prefill_profile_marker(runtime, state, stream, block_ordinal, block_kind, 5)?;
        launch_stage(
            driver,
            state,
            stream,
            gate_output,
            up_output,
            down_weight,
            std::ptr::null(),
            residual,
            output,
            scale,
            false,
            false,
        )?;
        record_prompt_prefill_profile_marker(runtime, state, stream, block_ordinal, block_kind, 6)
    }
}

pub unsafe fn destroy_linear_attention_state(
    call: &Q1LinearAttentionDestroyCallV1,
) -> Result<Q1LinearAttentionStateReceipt, String> {
    if !call.is_well_formed() {
        return Err("q1_linear_attention_destroy_contract".into());
    }
    let started = Instant::now();
    let driver = driver_api()?;
    let mut guard = STATE
        .get_or_init(|| Mutex::new(None))
        .lock()
        .map_err(|_| "q1_linear_attention_backend_lock".to_string())?;
    let state = guard
        .as_mut()
        .ok_or_else(|| "q1_linear_attention_backend_not_initialized".to_string())?;
    let linear = state
        .linear_states
        .get(&call.state_handle)
        .ok_or_else(|| "q1_linear_attention_state_missing".to_string())?;
    if linear.block_ordinal != call.block_ordinal
        || linear.role_plan_fingerprint_sha256 != call.role_plan_fingerprint_sha256
    {
        return Err("q1_linear_attention_state_identity_mismatch".into());
    }
    let status = unsafe { (driver.stream_synchronize)(state.stream as CudaStream) };
    if status != 0 {
        return Err(format!("q1_linear_attention_destroy_stream_sync:{status}"));
    }
    state.pending_submission = false;
    state.recorded = false;
    let linear = state
        .linear_states
        .remove(&call.state_handle)
        .expect("state identity was verified above");
    let state_bytes = linear.bytes();
    let cache_rows = linear.cache_rows;
    drop(linear);
    if state.linear_states.is_empty() {
        let retired_graphs = u64::from(state.token_body_linear_graph.take().is_some())
            .saturating_add(u64::from(state.token_body_whole_graph.take().is_some()));
        state.token_chain_profile = None;
        state.token_body_policy_flags = None;
        state.stream = 0;
        IDLE_STREAM_RELEASES.fetch_add(1, Ordering::Relaxed);
        TOKEN_BODY_GRAPH_IDLE_RETIRES.fetch_add(retired_graphs, Ordering::Relaxed);
    }
    LINEAR_STATE_DESTROYS.fetch_add(1, Ordering::Relaxed);
    Ok(Q1LinearAttentionStateReceipt {
        state_handle: call.state_handle,
        state_bytes,
        cache_rows,
        elapsed_us: started.elapsed().as_micros().min(u64::MAX as u128) as u64,
    })
}

unsafe fn build_linear_attention_state(
    runtime: RuntimeApi,
    call: &Q1LinearAttentionCreateCallV1,
) -> Result<LinearAttentionState, String> {
    unsafe { build_host_linear_attention_state(runtime, call, true) }
}

unsafe fn build_mlf_native_linear_attention_state(
    runtime: RuntimeApi,
    call: &Q1LinearAttentionCreateCallV1,
) -> Result<LinearAttentionState, String> {
    unsafe { build_host_linear_attention_state(runtime, call, false) }
}

unsafe fn build_host_linear_attention_state(
    runtime: RuntimeApi,
    call: &Q1LinearAttentionCreateCallV1,
    transpose_kernel_major_conv: bool,
) -> Result<LinearAttentionState, String> {
    let source_tail = unsafe {
        host_f32(
            call.conv_tail_host_address,
            call.conv_tail_values,
            "conv_tail",
        )?
    };
    let recurrent = unsafe {
        host_f32(
            call.recurrent_host_address,
            call.recurrent_values,
            "recurrent",
        )?
    };
    let conv_source = unsafe { host_f32(call.conv_host_address, call.conv_values, "conv")? };
    let ssm_a = unsafe { host_f32(call.ssm_a_host_address, call.ssm_a_values, "ssm_a")? };
    let dt_bias = unsafe { host_f32(call.dt_bias_host_address, call.dt_bias_values, "dt_bias")? };
    let linear_norm = unsafe {
        host_f32(
            call.linear_norm_host_address,
            call.linear_norm_values,
            "linear_norm",
        )?
    };
    let padded_tail_values = usize::try_from((Q1_LINEAR_CONV_KERNEL - 1) * Q1_LINEAR_QKV_DIM)
        .map_err(|_| "q1_linear_attention_padded_tail_overflow".to_string())?;
    let mut padded_tail = vec![0.0f32; padded_tail_values];
    let tail_start = padded_tail
        .len()
        .checked_sub(source_tail.len())
        .ok_or_else(|| "q1_linear_attention_tail_too_large".to_string())?;
    padded_tail[tail_start..].copy_from_slice(source_tail);

    let qkv_dim = Q1_LINEAR_QKV_DIM as usize;
    let conv_kernel = Q1_LINEAR_CONV_KERNEL as usize;
    let conv_channel_major = if transpose_kernel_major_conv {
        let mut converted = vec![0.0f32; conv_source.len()];
        for kernel in 0..conv_kernel {
            for channel in 0..qkv_dim {
                converted[channel * conv_kernel + kernel] = conv_source[kernel * qkv_dim + channel];
            }
        }
        converted
    } else {
        conv_source.to_vec()
    };
    let mut a_state = Vec::with_capacity(ssm_a.len());
    for (index, value) in ssm_a.iter().copied().enumerate() {
        if !value.is_finite() || value >= 0.0 {
            return Err(format!("q1_linear_attention_ssm_a_invalid:{index}:{value}"));
        }
        a_state.push((-value).ln());
    }

    Ok(LinearAttentionState {
        block_ordinal: call.block_ordinal,
        role_plan_fingerprint_sha256: call.role_plan_fingerprint_sha256,
        cache_rows: call.cache_rows,
        conv_tail: unsafe { upload_device_f32(runtime, &padded_tail, "conv_tail")? },
        recurrent: unsafe { upload_device_f32(runtime, recurrent, "recurrent")? },
        conv: unsafe { upload_device_f32(runtime, &conv_channel_major, "conv")? },
        a_state: unsafe { upload_device_f32(runtime, &a_state, "a_state")? },
        dt_bias: unsafe { upload_device_f32(runtime, dt_bias, "dt_bias")? },
        linear_norm: unsafe { upload_device_f32(runtime, linear_norm, "linear_norm")? },
    })
}

unsafe fn copy_linear_attention_state_from_device(
    runtime: RuntimeApi,
    call: &Q1LinearAttentionCreateCallV1,
) -> Result<LinearAttentionState, String> {
    Ok(LinearAttentionState {
        block_ordinal: call.block_ordinal,
        role_plan_fingerprint_sha256: call.role_plan_fingerprint_sha256,
        cache_rows: call.cache_rows,
        conv_tail: unsafe {
            copy_device_f32(
                runtime,
                call.conv_tail_host_address,
                call.conv_tail_values,
                "conv_tail",
            )?
        },
        recurrent: unsafe {
            copy_device_f32(
                runtime,
                call.recurrent_host_address,
                call.recurrent_values,
                "recurrent",
            )?
        },
        conv: unsafe {
            copy_device_f32(runtime, call.conv_host_address, call.conv_values, "conv")?
        },
        a_state: unsafe {
            copy_device_f32(
                runtime,
                call.ssm_a_host_address,
                call.ssm_a_values,
                "a_state",
            )?
        },
        dt_bias: unsafe {
            copy_device_f32(
                runtime,
                call.dt_bias_host_address,
                call.dt_bias_values,
                "dt_bias",
            )?
        },
        linear_norm: unsafe {
            copy_device_f32(
                runtime,
                call.linear_norm_host_address,
                call.linear_norm_values,
                "linear_norm",
            )?
        },
    })
}

unsafe fn host_f32<'a>(address: u64, values: u64, label: &str) -> Result<&'a [f32], String> {
    let values = usize::try_from(values)
        .map_err(|_| format!("q1_linear_attention_host_values_overflow:{label}"))?;
    if values == 0 {
        return Ok(&[]);
    }
    let pointer = address as usize as *const f32;
    if pointer.is_null() || (pointer as usize) % std::mem::align_of::<f32>() != 0 {
        return Err(format!("q1_linear_attention_host_pointer_invalid:{label}"));
    }
    Ok(unsafe { slice::from_raw_parts(pointer, values) })
}

unsafe fn upload_device_f32(
    runtime: RuntimeApi,
    values: &[f32],
    label: &str,
) -> Result<DeviceAllocation, String> {
    let bytes = values
        .len()
        .checked_mul(size_of::<f32>())
        .ok_or_else(|| format!("q1_linear_attention_upload_overflow:{label}"))?;
    let allocation = unsafe { allocate_device_bytes(runtime, bytes, label)? };
    let status = unsafe { (runtime.memcpy)(allocation.pointer, values.as_ptr().cast(), bytes, 1) };
    if status != 0 {
        return Err(format!(
            "q1_linear_attention_upload_failed:{label}:{status}"
        ));
    }
    Ok(allocation)
}

unsafe fn upload_device_u64(
    runtime: RuntimeApi,
    value: u64,
    label: &str,
) -> Result<DeviceAllocation, String> {
    let bytes = size_of::<u64>();
    let allocation = unsafe { allocate_device_bytes(runtime, bytes, label)? };
    let status =
        unsafe { (runtime.memcpy)(allocation.pointer, (&value as *const u64).cast(), bytes, 1) };
    if status != 0 {
        return Err(format!("q1_token_body_u64_upload_failed:{label}:{status}"));
    }
    Ok(allocation)
}

unsafe fn upload_device_u64s(
    runtime: RuntimeApi,
    values: &[u64],
    label: &str,
) -> Result<DeviceAllocation, String> {
    let bytes = values
        .len()
        .checked_mul(size_of::<u64>())
        .ok_or_else(|| format!("q1_u64_upload_overflow:{label}"))?;
    let allocation = unsafe { allocate_device_bytes(runtime, bytes, label)? };
    let status = unsafe { (runtime.memcpy)(allocation.pointer, values.as_ptr().cast(), bytes, 1) };
    if status != 0 {
        return Err(format!("q1_u64_upload_failed:{label}:{status}"));
    }
    Ok(allocation)
}

unsafe fn copy_device_f32(
    runtime: RuntimeApi,
    source_address: u64,
    values: u64,
    label: &str,
) -> Result<DeviceAllocation, String> {
    let values = usize::try_from(values)
        .map_err(|_| format!("q1_linear_attention_device_values_overflow:{label}"))?;
    let bytes = values
        .checked_mul(size_of::<f32>())
        .ok_or_else(|| format!("q1_linear_attention_device_copy_overflow:{label}"))?;
    let source = source_address as usize as *const c_void;
    if source.is_null() || (source as usize) % std::mem::align_of::<f32>() != 0 {
        return Err(format!(
            "q1_linear_attention_device_pointer_invalid:{label}"
        ));
    }
    let allocation = unsafe { allocate_device_bytes(runtime, bytes, label)? };
    const CUDA_MEMCPY_DEVICE_TO_DEVICE: c_int = 3;
    let status = unsafe {
        (runtime.memcpy)(
            allocation.pointer,
            source,
            bytes,
            CUDA_MEMCPY_DEVICE_TO_DEVICE,
        )
    };
    if status != 0 {
        return Err(format!(
            "q1_linear_attention_device_copy_failed:{label}:{status}"
        ));
    }
    Ok(allocation)
}

unsafe fn allocate_device_bytes(
    runtime: RuntimeApi,
    bytes: usize,
    label: &str,
) -> Result<DeviceAllocation, String> {
    if bytes == 0 {
        return Err(format!("q1_linear_attention_alloc_empty:{label}"));
    }
    let mut pointer = std::ptr::null_mut();
    let status = unsafe { (runtime.malloc)(&mut pointer, bytes) };
    if status != 0 || pointer.is_null() {
        return Err(format!("q1_linear_attention_alloc_failed:{label}:{status}"));
    }
    ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
    Ok(DeviceAllocation {
        pointer,
        bytes,
        free: runtime.free,
    })
}

unsafe fn ensure_decode_split_source_workspace(
    state: &mut State, chunks: usize,
) -> Result<DecodeSplitSourceWorkspaceView, String> {
    let capacity = split_workspace_chunks(chunks)?;
    let needed = split_source_bytes(capacity);
    if state.decode_split_source_workspace.as_ref().is_none_or(|v| v.bytes < needed) {
        state.decode_split_source_workspace = Some(unsafe {
            allocate_device_bytes(runtime_api()?, needed, "decode_split_source_attention")?
        });
    }
    let allocation = state.decode_split_source_workspace.as_ref()
        .ok_or_else(|| "q1_decode_split_source_workspace_missing".to_string())?;
    let partial_count = capacity * Q1_FULL_BLOCK_HEADS as usize;
    let prepared_query = allocation.pointer.cast::<f32>();
    let partial_values = unsafe { prepared_query.add(DECODE_SPLIT_SOURCE_PREPARED_VALUES) };
    let partial_max = unsafe { partial_values.add(partial_count * Q1_FULL_BLOCK_HEAD_DIM as usize) };
    let partial_sum = unsafe { partial_max.add(partial_count) };
    Ok(DecodeSplitSourceWorkspaceView {
        prepared_query,
        partial_values,
        partial_max,
        partial_sum,
    })
}

unsafe fn launch_config(
    driver: DriverApi,
    function: usize,
    grid_x: u32,
    block_x: u32,
    shared_bytes: u32,
    stream: CudaStream,
    args: &mut [*mut c_void],
) -> Result<(), String> {
    if function == 0 || grid_x == 0 || block_x == 0 || block_x > 1_024 {
        return Err("q1_linear_attention_launch_config_invalid".into());
    }
    let status = unsafe {
        (driver.launch_kernel)(
            function as CudaFunction,
            grid_x,
            1,
            1,
            block_x,
            1,
            1,
            shared_bytes,
            stream,
            args.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    if status == 0 {
        Ok(())
    } else {
        Err(format!("q1_linear_attention_launch:{status}"))
    }
}

unsafe fn launch_cooperative_config(
    driver: DriverApi,
    function: usize,
    grid_x: u32,
    block_x: u32,
    shared_bytes: u32,
    stream: CudaStream,
    args: &mut [*mut c_void],
) -> Result<(), String> {
    if function == 0 || grid_x == 0 || block_x == 0 || block_x > 1_024 {
        return Err("q1_linear_cooperative_launch_config_invalid".into());
    }
    let status = unsafe {
        (driver.launch_cooperative_kernel)(
            function as CudaFunction,
            grid_x,
            1,
            1,
            block_x,
            1,
            1,
            shared_bytes,
            stream,
            args.as_mut_ptr(),
        )
    };
    if status == 0 {
        Ok(())
    } else {
        Err(format!("q1_linear_cooperative_launch:{status}"))
    }
}

fn bind_cooperative_linear_split64_plan(
    driver: DriverApi,
    function: usize,
) -> Result<CooperativeLinearSplit64Plan, String> {
    if function == 0 {
        return Err("q1_linear_cooperative_function_missing".into());
    }
    let mut device = 0;
    let status = unsafe { (driver.ctx_get_device)(&mut device) };
    if status != 0 {
        return Err(format!("q1_linear_cooperative_device:{status}"));
    }
    let mut cooperative = 0;
    let status = unsafe {
        (driver.device_get_attribute)(
            &mut cooperative,
            CUDA_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH,
            device,
        )
    };
    if status != 0 || cooperative == 0 {
        return Err(format!(
            "q1_linear_cooperative_unsupported:{status}:{cooperative}"
        ));
    }
    let mut multiprocessors = 0;
    let status = unsafe {
        (driver.device_get_attribute)(
            &mut multiprocessors,
            CUDA_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
            device,
        )
    };
    if status != 0 || multiprocessors <= 0 {
        return Err(format!(
            "q1_linear_cooperative_multiprocessors:{status}:{multiprocessors}"
        ));
    }
    let shared_bytes = ((2 * Q1_LINEAR_HEAD_K_DIM + 3) * 4) as usize;
    let mut active_blocks = 0;
    let status = unsafe {
        (driver.occupancy_max_active_blocks_per_multiprocessor)(
            &mut active_blocks,
            function as CudaFunction,
            64,
            shared_bytes,
        )
    };
    if status != 0 || active_blocks <= 0 {
        return Err(format!(
            "q1_linear_cooperative_occupancy:{status}:{active_blocks}"
        ));
    }
    let grid_blocks = u32::try_from(Q1_LINEAR_NUM_V_HEADS.saturating_mul(2))
        .map_err(|_| "q1_linear_cooperative_grid_overflow".to_string())?;
    let capacity = u64::try_from(active_blocks)
        .ok()
        .and_then(|blocks| blocks.checked_mul(multiprocessors as u64))
        .ok_or_else(|| "q1_linear_cooperative_capacity_overflow".to_string())?;
    if capacity < grid_blocks as u64 {
        return Err(format!(
            "q1_linear_cooperative_capacity_insufficient:{capacity}:{grid_blocks}"
        ));
    }
    Ok(CooperativeLinearSplit64Plan {
        grid_blocks,
        blocks_per_multiprocessor: active_blocks as u32,
        multiprocessor_count: multiprocessors as u32,
    })
}

fn bind_rendezvous_linear_split64_plan(
    driver: DriverApi,
    function: usize,
) -> Result<CooperativeLinearSplit64Plan, String> {
    if function == 0 {
        return Err("q1_linear_rendezvous_function_missing".into());
    }
    let mut device = 0;
    let status = unsafe { (driver.ctx_get_device)(&mut device) };
    if status != 0 {
        return Err(format!("q1_linear_rendezvous_device:{status}"));
    }
    let mut multiprocessors = 0;
    let status = unsafe {
        (driver.device_get_attribute)(
            &mut multiprocessors,
            CUDA_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
            device,
        )
    };
    if status != 0 || multiprocessors <= 0 {
        return Err(format!(
            "q1_linear_rendezvous_multiprocessors:{status}:{multiprocessors}"
        ));
    }
    let shared_bytes = ((2 * Q1_LINEAR_HEAD_K_DIM + 3) * 4) as usize;
    let mut active_blocks = 0;
    let status = unsafe {
        (driver.occupancy_max_active_blocks_per_multiprocessor)(
            &mut active_blocks,
            function as CudaFunction,
            64,
            shared_bytes,
        )
    };
    if status != 0 || active_blocks <= 0 {
        return Err(format!(
            "q1_linear_rendezvous_occupancy:{status}:{active_blocks}"
        ));
    }
    let grid_blocks = u32::try_from(Q1_LINEAR_NUM_V_HEADS.saturating_mul(2))
        .map_err(|_| "q1_linear_rendezvous_grid_overflow".to_string())?;
    let capacity = u64::try_from(active_blocks)
        .ok()
        .and_then(|blocks| blocks.checked_mul(multiprocessors as u64))
        .ok_or_else(|| "q1_linear_rendezvous_capacity_overflow".to_string())?;
    if capacity < grid_blocks as u64 {
        return Err(format!(
            "q1_linear_rendezvous_capacity_insufficient:{capacity}:{grid_blocks}"
        ));
    }
    Ok(CooperativeLinearSplit64Plan {
        grid_blocks,
        blocks_per_multiprocessor: active_blocks as u32,
        multiprocessor_count: multiprocessors as u32,
    })
}

#[allow(clippy::too_many_arguments)]
unsafe fn launch_config_grid(
    driver: DriverApi,
    function: usize,
    grid_x: u32,
    grid_y: u32,
    grid_z: u32,
    block_x: u32,
    shared_bytes: u32,
    stream: CudaStream,
    args: &mut [*mut c_void],
) -> Result<(), String> {
    if function == 0 || grid_x == 0 || grid_y == 0 || grid_z == 0 || block_x == 0 || block_x > 1_024
    {
        return Err("q1_launch_config_grid_invalid".into());
    }
    let status = unsafe {
        (driver.launch_kernel)(
            function as CudaFunction,
            grid_x,
            grid_y,
            grid_z,
            block_x,
            1,
            1,
            shared_bytes,
            stream,
            args.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    if status == 0 {
        Ok(())
    } else {
        Err(format!("q1_launch_config_grid:{status}"))
    }
}

fn validate_plan(plan: Q1Q8FfnPlan, operation: Q1Q8FfnOperation) -> Result<(), String> {
    let valid = plan.schema_version == "lokai.cuda_q1_q8_ffn_plan.v1"
        && plan.operation == operation
        && plan.batch_size == 1
        && plan.scratch_bytes == SCRATCH_BYTES
        && plan.launches == 2
        && match operation {
            Q1Q8FfnOperation::GateUpPair => {
                plan.rows == Q1_Q8_FFN_INTERMEDIATE_SIZE
                    && plan.cols == Q1_Q8_FFN_HIDDEN_SIZE
                    && plan.scale == 1.0
            }
            Q1Q8FfnOperation::DownSiluResidual => {
                plan.rows == Q1_Q8_FFN_HIDDEN_SIZE
                    && plan.cols == Q1_Q8_FFN_INTERMEDIATE_SIZE
                    && plan.scale.is_finite()
            }
            Q1Q8FfnOperation::FullBody => false,
        };
    if valid {
        Ok(())
    } else {
        Err("q1_q8_backend_invalid_plan".into())
    }
}

fn launch_receipt(plan: Q1Q8FfnPlan, elapsed_us: u64) -> Result<Q1Q8FfnLaunchReceipt, String> {
    let source = source_selection()?;
    Ok(Q1Q8FfnLaunchReceipt {
        schema_version: "lokai.cuda_q1_q8_ffn_launch.v1",
        control_owner: "lokai_backend_cuda",
        plan,
        source_origin: source.origin,
        source_sha256: source.source_sha256.clone(),
        source_pack_artifact_sha256: source.artifact_sha256.clone(),
        elapsed_us,
    })
}

#[allow(clippy::too_many_arguments)]
unsafe fn run(
    input: *const c_void,
    up_input: *const c_void,
    weight: *const u8,
    up_weight: *const u8,
    residual: *const c_void,
    output: *mut c_void,
    scale: f32,
    pair: bool,
    stream_address: usize,
    shadow: Option<ShadowCapture<'_>>,
) -> Result<u64, String> {
    if input.is_null()
        || weight.is_null()
        || output.is_null()
        || (pair && up_weight.is_null())
        || (!pair && (up_input.is_null() || residual.is_null()))
    {
        return Err("q1_q8_null_pointer".into());
    }
    let started = Instant::now();
    let driver = driver_api()?;
    let runtime = runtime_api()?;
    let (context, major, minor) = device_identity(driver)?;
    let stream = stream_address as CudaStream;
    let mut guard = STATE
        .get_or_init(|| Mutex::new(None))
        .lock()
        .map_err(|_| "q1_q8_backend_lock".to_string())?;
    if guard.is_none() {
        *guard = Some(initialize(runtime, driver, context, major, minor, stream)?);
    }
    let state = guard.as_mut().expect("state initialized above");
    if state.context != context || state.poisoned {
        return Err("q1_q8_backend_owner_or_context_changed".into());
    }
    if !state.supported {
        HARDWARE_SKIPS.fetch_add(1, Ordering::Relaxed);
        return Err("q1_q8_backend_sm61_required".into());
    }
    let result = (|| {
        unsafe { bind_stream(driver, state, stream, stream_address)? };
        let scratch = state.scratch.as_ref().unwrap().pointer;
        let target = if shadow.is_some() {
            unsafe {
                (scratch as *mut u8)
                    .add(Q1_SCRATCH_BYTES + SCALE_SCRATCH_BYTES)
                    .cast::<c_void>()
            }
        } else {
            output
        };
        unsafe {
            launch_stage(
                driver, state, stream, input, up_input, weight, up_weight, residual, target, scale,
                pair, false,
            )?
        };

        let counter = if pair { &PAIRS } else { &DOWNS };
        let index = counter.load(Ordering::Relaxed);
        if let Some(capture) = shadow {
            capture_shadow(
                runtime,
                driver,
                stream,
                index,
                pair,
                input,
                up_input,
                residual,
                capture.reference,
                target,
                capture.directory,
                capture.label,
            )?;
        }
        unsafe { finish_submission(driver, state, stream)? };
        counter.fetch_add(1, Ordering::Relaxed);
        Ok(started.elapsed().as_micros().min(u64::MAX as u128) as u64)
    })();
    if result.is_err() {
        state.poisoned = true;
        FAILS.fetch_add(1, Ordering::Relaxed);
    }
    result
}

#[allow(clippy::too_many_arguments)]
unsafe fn run_body(
    gate_weight: *const u8,
    up_weight: *const u8,
    down_weight: *const u8,
    input: *const c_void,
    gate_output: *mut c_void,
    up_output: *mut c_void,
    residual: *const c_void,
    output: *mut c_void,
    scale: f32,
    stream_address: usize,
) -> Result<u64, String> {
    if gate_weight.is_null()
        || up_weight.is_null()
        || down_weight.is_null()
        || input.is_null()
        || gate_output.is_null()
        || up_output.is_null()
        || residual.is_null()
        || output.is_null()
    {
        return Err("q1_q8_body_null_pointer".into());
    }
    let started = Instant::now();
    let driver = driver_api()?;
    let runtime = runtime_api()?;
    let (context, major, minor) = device_identity(driver)?;
    let stream = stream_address as CudaStream;
    let mut guard = STATE
        .get_or_init(|| Mutex::new(None))
        .lock()
        .map_err(|_| "q1_q8_backend_lock".to_string())?;
    if guard.is_none() {
        *guard = Some(initialize(runtime, driver, context, major, minor, stream)?);
    }
    let state = guard.as_mut().expect("state initialized above");
    if state.context != context || state.poisoned {
        return Err("q1_q8_backend_owner_or_context_changed".into());
    }
    if !state.supported {
        HARDWARE_SKIPS.fetch_add(1, Ordering::Relaxed);
        return Err("q1_q8_backend_sm61_required".into());
    }
    let result = (|| {
        unsafe { bind_stream(driver, state, stream, stream_address)? };
        unsafe {
            launch_stage(
                driver,
                state,
                stream,
                input,
                std::ptr::null(),
                gate_weight,
                up_weight,
                std::ptr::null(),
                gate_output,
                1.0,
                true,
                false,
            )?;
            launch_stage(
                driver,
                state,
                stream,
                gate_output,
                up_output,
                down_weight,
                std::ptr::null(),
                residual,
                output,
                scale,
                false,
                false,
            )?;
            finish_submission(driver, state, stream)?;
        }
        PAIRS.fetch_add(1, Ordering::Relaxed);
        DOWNS.fetch_add(1, Ordering::Relaxed);
        BODIES.fetch_add(1, Ordering::Relaxed);
        Ok(started.elapsed().as_micros().min(u64::MAX as u128) as u64)
    })();
    if result.is_err() {
        state.poisoned = true;
        FAILS.fetch_add(1, Ordering::Relaxed);
    }
    result
}

unsafe fn bind_stream(
    driver: DriverApi,
    state: &mut State,
    stream: CudaStream,
    stream_address: usize,
) -> Result<(), String> {
    if state.stream == stream_address {
        return Ok(());
    }
    if state.stream == 0 {
        state.stream = stream_address;
        state.pending_submission = false;
        state.recorded = false;
        STREAM_HANDOFFS.fetch_add(1, Ordering::Relaxed);
        IDLE_STREAM_REBINDS.fetch_add(1, Ordering::Relaxed);
        return Ok(());
    }
    if state.pending_submission {
        let prior_stream = state.stream as CudaStream;
        unsafe { record_completion(driver, state, prior_stream)? };
        HANDOFF_COMPLETION_EVENT_RECORDS.fetch_add(1, Ordering::Relaxed);
    }
    if !state.recorded {
        return Err("q1_q8_backend_completion_missing".into());
    }
    let status = unsafe {
        (driver.stream_wait_event)(stream, state.completion.as_ref().unwrap().pointer, 0)
    };
    if status != 0 {
        return Err(format!("q1_q8_backend_stream_wait:{status}"));
    }
    state.stream = stream_address;
    state.recorded = false;
    STREAM_HANDOFFS.fetch_add(1, Ordering::Relaxed);
    Ok(())
}

unsafe fn finish_submission(
    driver: DriverApi,
    state: &mut State,
    stream: CudaStream,
) -> Result<(), String> {
    if defer_completion_event_enabled() {
        state.pending_submission = true;
        state.recorded = false;
        DEFERRED_COMPLETION_EVENT_RECORDS_AVOIDED.fetch_add(1, Ordering::Relaxed);
        Ok(())
    } else {
        unsafe { record_completion(driver, state, stream) }
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn launch_stage(
    driver: DriverApi,
    state: &State,
    stream: CudaStream,
    input: *const c_void,
    up_input: *const c_void,
    weight: *const u8,
    up_weight: *const u8,
    residual: *const c_void,
    target: *mut c_void,
    scale: f32,
    pair: bool,
    prequantized: bool,
) -> Result<(), String> {
    if prequantized && !pair {
        return Err("q1_q8_prequantized_input_requires_pair_stage".into());
    }
    let scratch = state.scratch.as_ref().unwrap().pointer;
    let mut quantized = scratch;
    let mut scales = unsafe { (scratch as *mut u8).add(Q1_SCRATCH_BYTES).cast::<c_void>() };
    if !prequantized {
        let mut input_arg = input;
        let mut up_arg = up_input;
        let mut count = if pair { 5_120u64 } else { 17_408u64 };
        let mut silu = if pair { 0u32 } else { 1u32 };
        launch(
            driver,
            state.functions[0],
            (count as usize).div_ceil(256),
            stream,
            &mut [
                (&mut input_arg as *mut *const c_void).cast(),
                (&mut up_arg as *mut *const c_void).cast(),
                (&mut quantized as *mut *mut c_void).cast(),
                (&mut scales as *mut *mut c_void).cast(),
                (&mut count as *mut u64).cast(),
                (&mut silu as *mut u32).cast(),
            ],
        )?;
    }

    let mut weight_arg = weight;
    let mut up_weight_arg = up_weight;
    let mut residual_arg = residual;
    let mut target_arg = target;
    let mut scale_arg = scale;
    let mut args = [
        (&mut quantized as *mut *mut c_void).cast(),
        (&mut scales as *mut *mut c_void).cast(),
        (&mut weight_arg as *mut *const u8).cast(),
        if pair {
            (&mut up_weight_arg as *mut *const u8).cast()
        } else {
            (&mut residual_arg as *mut *const c_void).cast()
        },
        (&mut target_arg as *mut *mut c_void).cast(),
        (&mut scale_arg as *mut f32).cast(),
    ];
    let split_k4 = if pair {
        let enabled = q1_q8_split_k4_pair_enabled();
        if enabled {
            Q1_Q8_SPLIT_K4_PAIR_REQUESTS.fetch_add(1, Ordering::Relaxed);
            Q1_Q8_SPLIT_K4_PAIR_USES.fetch_add(1, Ordering::Relaxed);
        }
        enabled
    } else {
        let enabled = q1_q8_split_k4_down_enabled();
        if enabled {
            Q1_Q8_SPLIT_K4_DOWN_REQUESTS.fetch_add(1, Ordering::Relaxed);
            Q1_Q8_SPLIT_K4_DOWN_USES.fetch_add(1, Ordering::Relaxed);
        }
        enabled
    };
    if split_k4 {
        let packed_factors = q1_q8_split_k4_packed_factors_enabled();
        let vector_activation = q1_q8_split_k4_vector_activation_enabled();
        let warp_row = state.warp_ffn && vector_activation;
        let pair_occupancy12 = pair && !warp_row && q1_q8_split_k4_pair_occupancy12_enabled();
        if vector_activation && !packed_factors {
            return Err("q1_q8_split_k4_vector_activation_requires_packed_factors".into());
        }
        if pair_occupancy12 && !vector_activation {
            return Err("q1_q8_split_k4_pair_occupancy12_requires_vector_activation".into());
        }
        if packed_factors && state.token_body_policy_flags.unwrap_or(0) != 0 {
            return Err("q1_q8_split_k4_packed_factors_graph_policy_unsupported".into());
        }
        if packed_factors {
            if pair {
                Q1_Q8_PACKED_FACTORS_PAIR_REQUESTS.fetch_add(1, Ordering::Relaxed);
            } else {
                Q1_Q8_PACKED_FACTORS_DOWN_REQUESTS.fetch_add(1, Ordering::Relaxed);
            }
        }
        if vector_activation {
            if pair {
                Q1_Q8_VECTOR_ACTIVATION_PAIR_REQUESTS.fetch_add(1, Ordering::Relaxed);
            } else {
                Q1_Q8_VECTOR_ACTIVATION_DOWN_REQUESTS.fetch_add(1, Ordering::Relaxed);
            }
        }
        if pair_occupancy12 {
            Q1_Q8_PAIR_OCCUPANCY12_REQUESTS.fetch_add(1, Ordering::Relaxed);
        }
        let result = launch_config(
            driver,
            state.functions[if pair_occupancy12 {
                53
            } else if vector_activation {
                if pair {
                    42
                } else {
                    43
                }
            } else if packed_factors {
                if pair {
                    39
                } else {
                    40
                }
            } else if pair {
                34
            } else {
                35
            }],
            (if pair { 17_408 } else { 5_120 }) / if warp_row { 2 } else { 1 },
            if warp_row { 64 } else { 128 },
            0,
            stream,
            &mut args[..if pair { 5 } else { 6 }],
        );
        if result.is_ok() && packed_factors {
            if pair {
                Q1_Q8_PACKED_FACTORS_PAIR_USES.fetch_add(1, Ordering::Relaxed);
            } else {
                Q1_Q8_PACKED_FACTORS_DOWN_USES.fetch_add(1, Ordering::Relaxed);
            }
        }
        if result.is_ok() && vector_activation {
            if pair {
                Q1_Q8_VECTOR_ACTIVATION_PAIR_USES.fetch_add(1, Ordering::Relaxed);
            } else {
                Q1_Q8_VECTOR_ACTIVATION_DOWN_USES.fetch_add(1, Ordering::Relaxed);
            }
        }
        if result.is_ok() && pair_occupancy12 {
            Q1_Q8_PAIR_OCCUPANCY12_USES.fetch_add(1, Ordering::Relaxed);
        }
        result
    } else {
        launch(
            driver,
            state.functions[if pair { 1 } else { 2 }],
            if pair { 2_176 } else { 640 },
            stream,
            &mut args[..if pair { 5 } else { 6 }],
        )
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn launch_grouped_projection(
    driver: DriverApi,
    state: &State,
    stream: CudaStream,
    weights: &[*const u8],
    output_offsets: &[u64],
    output_rows: &[u64],
    input: *const c_void,
    output: *mut c_void,
    cols: usize,
    chunked_kind: Option<ChunkedQ8ProjectionKind>,
) -> Result<(), String> {
    let scratch = state
        .projection_q8_scratch
        .as_ref()
        .ok_or_else(|| "q1_q8_projection_scratch_missing".to_string())?
        .pointer;
    let mut quantized = scratch;
    let mut scales = unsafe { (scratch as *mut u8).add(Q1_SCRATCH_BYTES).cast::<c_void>() };
    let mut input_arg = input;
    let mut up_arg = std::ptr::null::<c_void>();
    let mut count = cols as u64;
    let mut silu = 0u32;
    let prequantized_attention_input =
        matches!(chunked_kind, Some(ChunkedQ8ProjectionKind::AttentionInput))
            && fused_attention_norm_q8_enabled();
    if !prequantized_attention_input {
        launch(
            driver,
            state.functions[0],
            cols.div_ceil(256),
            stream,
            &mut [
                (&mut input_arg as *mut *const c_void).cast(),
                (&mut up_arg as *mut *const c_void).cast(),
                (&mut quantized as *mut *mut c_void).cast(),
                (&mut scales as *mut *mut c_void).cast(),
                (&mut count as *mut u64).cast(),
                (&mut silu as *mut u32).cast(),
            ],
        )?;
    }

    let mut fixed_weights = [std::ptr::null::<u8>(); 4];
    let mut fixed_offsets = [0u64; 4];
    let mut fixed_rows = [0u64; 4];
    for index in 0..weights.len() {
        fixed_weights[index] = weights[index];
        fixed_offsets[index] = output_offsets[index];
        fixed_rows[index] = output_rows[index];
    }
    let mut output_arg = output;
    let mut spec_count = weights.len() as u64;
    let mut max_rows = output_rows.iter().copied().max().unwrap_or(0);
    let chunked_k4_row_pair = chunked_kind.is_some();
    let packed_factors = chunked_k4_row_pair && chunked_q8_attention_packed_factors_enabled();
    let vector_activation = chunked_k4_row_pair && chunked_q8_attention_vector_activation_enabled();
    let occupancy10 = chunked_k4_row_pair && chunked_q8_attention_occupancy10_enabled();
    let static_attention_input =
        matches!(chunked_kind, Some(ChunkedQ8ProjectionKind::AttentionInput))
            && static_attention_input_enabled();
    if vector_activation && !packed_factors {
        return Err("q1_q8_chunked_attention_vector_activation_requires_packed_factors".into());
    }
    if occupancy10 && !vector_activation {
        return Err("q1_q8_chunked_attention_occupancy10_requires_vector_activation".into());
    }
    if static_attention_input && !occupancy10 {
        return Err("q1_q8_static_attention_input_requires_occupancy10".into());
    }
    if packed_factors && state.token_body_policy_flags.unwrap_or(0) != 0 {
        return Err("q1_q8_chunked_attention_packed_factors_graph_policy_unsupported".into());
    }
    let static_input_plan = if static_attention_input {
        STATIC_ATTENTION_INPUT_REQUESTS.fetch_add(1, Ordering::Relaxed);
        Some(static_attention_input_plan(
            output_offsets,
            output_rows,
            weights.len(),
            cols,
        )?)
    } else {
        None
    };
    let flattened = chunked_k4_row_pair || flat_grouped_projection_enabled();
    let (grid_x, grid_z, total_rows, rectangular_rows) =
        grouped_projection_launch_geometry(output_rows, flattened)?;
    if let Some(kind) = chunked_kind {
        match kind {
            ChunkedQ8ProjectionKind::AttentionInput => {
                CHUNKED_Q8_ATTENTION_INPUT_REQUESTS.fetch_add(1, Ordering::Relaxed);
                if packed_factors {
                    CHUNKED_Q8_ATTENTION_PACKED_INPUT_REQUESTS.fetch_add(1, Ordering::Relaxed);
                }
                if vector_activation {
                    CHUNKED_Q8_ATTENTION_VECTOR_INPUT_REQUESTS.fetch_add(1, Ordering::Relaxed);
                }
                if occupancy10 {
                    CHUNKED_Q8_ATTENTION_OCCUPANCY10_INPUT_REQUESTS.fetch_add(1, Ordering::Relaxed);
                }
            }
            ChunkedQ8ProjectionKind::AttentionOutput => {
                CHUNKED_Q8_ATTENTION_OUTPUT_REQUESTS.fetch_add(1, Ordering::Relaxed);
                if packed_factors {
                    CHUNKED_Q8_ATTENTION_PACKED_OUTPUT_REQUESTS.fetch_add(1, Ordering::Relaxed);
                }
                if vector_activation {
                    CHUNKED_Q8_ATTENTION_VECTOR_OUTPUT_REQUESTS.fetch_add(1, Ordering::Relaxed);
                }
                if occupancy10 {
                    CHUNKED_Q8_ATTENTION_OCCUPANCY10_OUTPUT_REQUESTS
                        .fetch_add(1, Ordering::Relaxed);
                }
            }
        }
    } else if flattened {
        FLAT_GROUPED_PROJECTION_REQUESTS.fetch_add(1, Ordering::Relaxed);
    }
    let mut cols_arg = cols as u64;
    let mut args = [
        (&mut quantized as *mut *mut c_void).cast(),
        (&mut scales as *mut *mut c_void).cast(),
        (&mut fixed_weights[0] as *mut *const u8).cast(),
        (&mut fixed_weights[1] as *mut *const u8).cast(),
        (&mut fixed_weights[2] as *mut *const u8).cast(),
        (&mut fixed_weights[3] as *mut *const u8).cast(),
        (&mut fixed_offsets[0] as *mut u64).cast(),
        (&mut fixed_offsets[1] as *mut u64).cast(),
        (&mut fixed_offsets[2] as *mut u64).cast(),
        (&mut fixed_offsets[3] as *mut u64).cast(),
        (&mut fixed_rows[0] as *mut u64).cast(),
        (&mut fixed_rows[1] as *mut u64).cast(),
        (&mut fixed_rows[2] as *mut u64).cast(),
        (&mut fixed_rows[3] as *mut u64).cast(),
        (&mut output_arg as *mut *mut c_void).cast(),
        (&mut spec_count as *mut u64).cast(),
        (&mut max_rows as *mut u64).cast(),
        (&mut cols_arg as *mut u64).cast(),
    ];
    // The warp kernels share the same compact ABI as the static inputs.
    // All other layouts keep the generic projection and its tail handling.
    let warp_output = occupancy10
        && state.warp_projections.is_some()
        && matches!(chunked_kind, Some(ChunkedQ8ProjectionKind::AttentionOutput))
        && warp_projection_output_shape(output_offsets, output_rows, weights.len(), cols);
    let use_warp = state.warp_projections.is_some() && (static_input_plan.is_some() || warp_output);
    let compact = match (static_input_plan, state.warp_projections) {
        (Some((_, rows, linear)), Some(kernels)) => {
            Some((kernels[if linear { 0 } else { 1 }], rows, 64))
        }
        (Some((slot, rows, _)), None) => Some((state.functions[slot], rows, 128)),
        (None, Some(kernels)) if warp_output => Some((kernels[2], total_rows, 64)),
        _ => None,
    };
    let result = if let Some((function, static_rows, threads)) = compact {
        let static_grid_x = u32::try_from(static_rows / 2)
            .map_err(|_| "q1_q8_static_attention_input_grid_overflow".to_string())?;
        let mut static_args = [
            (&mut quantized as *mut *mut c_void).cast(),
            (&mut scales as *mut *mut c_void).cast(),
            (&mut fixed_weights[0] as *mut *const u8).cast(),
            (&mut fixed_weights[1] as *mut *const u8).cast(),
            (&mut fixed_weights[2] as *mut *const u8).cast(),
            (&mut fixed_weights[3] as *mut *const u8).cast(),
            (&mut output_arg as *mut *mut c_void).cast(),
        ];
        launch_config(
            driver,
            function,
            static_grid_x,
            threads,
            0,
            stream,
            &mut static_args,
        )
    } else if chunked_k4_row_pair {
        let chunked_grid_x = u32::try_from(total_rows.div_ceil(2))
            .map_err(|_| "q1_q8_chunked_attention_grid_overflow".to_string())?;
        launch_config(
            driver,
            state.functions[if occupancy10 {
                50
            } else if vector_activation {
                44
            } else if packed_factors {
                41
            } else {
                36
            }],
            chunked_grid_x,
            128,
            0,
            stream,
            &mut args,
        )
    } else {
        launch_grid(
            driver,
            state.functions[if flattened { 29 } else { 3 }],
            grid_x,
            1,
            grid_z,
            stream,
            &mut args,
        )
    };
    if result.is_ok() {
        if use_warp {
            SubmissionCounts::record(|counts| {
                if warp_output {
                    counts.warp_projection_outputs += 1;
                } else {
                    counts.warp_projection_inputs += 1;
                }
            });
        }
        if let Some((_, static_rows, linear)) = static_input_plan {
            if linear {
                STATIC_ATTENTION_INPUT_LINEAR_USES.fetch_add(1, Ordering::Relaxed);
            } else {
                STATIC_ATTENTION_INPUT_FULL_USES.fetch_add(1, Ordering::Relaxed);
            }
            STATIC_ATTENTION_INPUT_GENERIC_LOOKUPS_AVOIDED
                .fetch_add(static_rows, Ordering::Relaxed);
            STATIC_ATTENTION_INPUT_TAIL_BRANCHES_AVOIDED
                .fetch_add(static_rows / 2, Ordering::Relaxed);
        }
        if prequantized_attention_input {
            FUSED_ATTENTION_NORM_Q8_QUANTIZER_LAUNCHES_AVOIDED.fetch_add(1, Ordering::Relaxed);
        }
        match chunked_kind {
            Some(ChunkedQ8ProjectionKind::AttentionInput) => {
                CHUNKED_Q8_ATTENTION_INPUT_USES.fetch_add(1, Ordering::Relaxed);
                CHUNKED_Q8_ATTENTION_INPUT_LOGICAL_ROWS.fetch_add(total_rows, Ordering::Relaxed);
                if packed_factors {
                    CHUNKED_Q8_ATTENTION_PACKED_INPUT_USES.fetch_add(1, Ordering::Relaxed);
                }
                if vector_activation {
                    CHUNKED_Q8_ATTENTION_VECTOR_INPUT_USES.fetch_add(1, Ordering::Relaxed);
                }
                if occupancy10 && !use_warp {
                    CHUNKED_Q8_ATTENTION_OCCUPANCY10_INPUT_USES.fetch_add(1, Ordering::Relaxed);
                }
            }
            Some(ChunkedQ8ProjectionKind::AttentionOutput) => {
                CHUNKED_Q8_ATTENTION_OUTPUT_USES.fetch_add(1, Ordering::Relaxed);
                CHUNKED_Q8_ATTENTION_OUTPUT_LOGICAL_ROWS.fetch_add(total_rows, Ordering::Relaxed);
                if packed_factors {
                    CHUNKED_Q8_ATTENTION_PACKED_OUTPUT_USES.fetch_add(1, Ordering::Relaxed);
                }
                if vector_activation {
                    CHUNKED_Q8_ATTENTION_VECTOR_OUTPUT_USES.fetch_add(1, Ordering::Relaxed);
                }
                if occupancy10 && !use_warp {
                    CHUNKED_Q8_ATTENTION_OCCUPANCY10_OUTPUT_USES.fetch_add(1, Ordering::Relaxed);
                }
            }
            None if flattened => {
                FLAT_GROUPED_PROJECTION_USES.fetch_add(1, Ordering::Relaxed);
                FLAT_GROUPED_PROJECTION_LOGICAL_ROWS.fetch_add(total_rows, Ordering::Relaxed);
                FLAT_GROUPED_PROJECTION_RECTANGULAR_ROWS
                    .fetch_add(rectangular_rows, Ordering::Relaxed);
                FLAT_GROUPED_PROJECTION_ROWS_AVOIDED.fetch_add(
                    rectangular_rows.saturating_sub(total_rows),
                    Ordering::Relaxed,
                );
            }
            None => {}
        }
    }
    result
}

#[allow(clippy::too_many_arguments)]
unsafe fn launch_attention_input_projection(
    driver: DriverApi,
    state: &State,
    stream: CudaStream,
    weights: &[*const u8],
    output_offsets: &[u64],
    output_rows: &[u64],
    input: *const c_void,
    output: *mut c_void,
    max_rows: usize,
    cols: usize,
    candidate_allowed: bool,
) -> Result<(), String> {
    if candidate_allowed && chunked_q8_attention_input_enabled() {
        unsafe {
            launch_grouped_projection(
                driver,
                state,
                stream,
                weights,
                output_offsets,
                output_rows,
                input,
                output,
                cols,
                Some(ChunkedQ8ProjectionKind::AttentionInput),
            )
        }
    } else {
        unsafe {
            launch_grouped_projection_f32(
                driver,
                state,
                stream,
                weights,
                output_offsets,
                output_rows,
                input,
                output,
                max_rows,
                cols,
                1.0,
                0.0,
            )
        }
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn launch_attention_output_projection(
    driver: DriverApi,
    state: &State,
    stream: CudaStream,
    weight: *const u8,
    input: *const c_void,
    output: *mut c_void,
    rows: usize,
    cols: usize,
    candidate_allowed: bool,
) -> Result<(), String> {
    if candidate_allowed && chunked_q8_attention_output_enabled() {
        unsafe {
            launch_grouped_projection(
                driver,
                state,
                stream,
                &[weight],
                &[0],
                &[rows as u64],
                input,
                output,
                cols,
                Some(ChunkedQ8ProjectionKind::AttentionOutput),
            )
        }
    } else {
        unsafe {
            launch_grouped_projection_f32(
                driver,
                state,
                stream,
                &[weight],
                &[0],
                &[rows as u64],
                input,
                output,
                rows,
                cols,
                1.0,
                0.0,
            )
        }
    }
}

fn grouped_projection_launch_geometry(
    output_rows: &[u64],
    flattened: bool,
) -> Result<(usize, usize, u64, u64), String> {
    let max_rows = output_rows.iter().copied().max().unwrap_or(0);
    let total_rows = output_rows.iter().try_fold(0u64, |total, rows| {
        total
            .checked_add(*rows)
            .ok_or_else(|| "q1_q8_grouped_projection_row_overflow".to_string())
    })?;
    let rectangular_rows = max_rows
        .checked_mul(output_rows.len() as u64)
        .ok_or_else(|| "q1_q8_grouped_projection_rectangular_row_overflow".to_string())?;
    let launch_rows = if flattened { total_rows } else { max_rows };
    let launch_rows = usize::try_from(launch_rows)
        .map_err(|_| "q1_q8_grouped_projection_launch_rows_overflow".to_string())?;
    Ok((
        launch_rows.div_ceil(8),
        if flattened { 1 } else { output_rows.len() },
        total_rows,
        rectangular_rows,
    ))
}

const WARP_PROJECTION_KERNELS: [&str; 3] = [
    "q1_q8_linear_input_warp_row",
    "q1_q8_full_input_warp_row",
    "q1_q8_attention_output_warp_row",
];

fn warp_projection_output_shape(
    offsets: &[u64], rows: &[u64], weight_count: usize, cols: usize,
) -> bool {
    weight_count == 1 && offsets == [0] && rows == [5_120] && cols == 6_144
}

fn static_attention_input_plan(
    output_offsets: &[u64],
    output_rows: &[u64],
    weight_count: usize,
    cols: usize,
) -> Result<(usize, u64, bool), String> {
    if cols != 5_120 || output_offsets.len() != output_rows.len() {
        return Err("q1_q8_static_attention_input_shape".into());
    }
    if output_offsets == [0, 10_240, 16_384, 16_432]
        && output_rows == [10_240, 6_144, 48, 48]
        && weight_count == 4
    {
        return Ok((57, 16_480, true));
    }
    if output_offsets == [0, 12_288, 13_312]
        && output_rows == [12_288, 1_024, 1_024]
        && weight_count == 3
    {
        return Ok((58, 14_336, false));
    }
    Err("q1_q8_static_attention_input_unqualified_geometry".into())
}

#[allow(clippy::too_many_arguments)]
unsafe fn launch_grouped_projection_f32(
    driver: DriverApi,
    state: &State,
    stream: CudaStream,
    weights: &[*const u8],
    output_offsets: &[u64],
    output_rows: &[u64],
    input: *const c_void,
    output: *mut c_void,
    max_rows: usize,
    cols: usize,
    alpha: f32,
    beta: f32,
) -> Result<(), String> {
    unsafe {
        launch_grouped_projection_f32_batch(
            driver,
            state,
            stream,
            weights,
            output_offsets,
            output_rows,
            input,
            output,
            1,
            max_rows,
            cols,
            alpha,
            beta,
        )
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn launch_prompt_attention_output_projection_batch(
    driver: DriverApi,
    state: &State,
    stream: CudaStream,
    weight: *const u8,
    input: *const c_void,
    output: *mut c_void,
    batch: usize,
) -> Result<(), String> {
    if let Some(plan) = prompt_bf16::eligible(state, batch) {
        return unsafe {
            plan.project(
                driver,
                stream,
                &[weight],
                &[0],
                &[Q1_Q8_FFN_HIDDEN_SIZE as u64],
                input,
                std::ptr::null(),
                output,
                batch,
                Q1_LINEAR_VALUE_DIM as usize,
            )
        };
    }
    let requested = prompt_attention_output_tile8_enabled();
    if requested {
        PROMPT_ATTENTION_OUTPUT_TILE8_REQUESTS.fetch_add(1, Ordering::Relaxed);
    }
    if !requested || batch <= 1 {
        return unsafe {
            launch_grouped_projection_f32_batch(
                driver,
                state,
                stream,
                &[weight],
                &[0],
                &[Q1_Q8_FFN_HIDDEN_SIZE as u64],
                input,
                output,
                batch,
                Q1_Q8_FFN_HIDDEN_SIZE,
                Q1_LINEAR_VALUE_DIM as usize,
                1.0,
                0.0,
            )
        };
    }
    if batch > Q1_PROMPT_PREFILL_MAX_ROWS {
        return Err(format!(
            "q1_prompt_attention_output_tile8_batch_invalid:{batch}"
        ));
    }
    if weight.is_null() || input.is_null() || output.is_null() {
        return Err("q1_prompt_attention_output_tile8_address_missing".into());
    }
    if state.prompt_attention_output_tile8_function == 0 {
        return Err("q1_prompt_attention_output_tile8_function_missing".into());
    }

    let mut input_arg = input;
    let mut weight_arg = weight;
    let mut output_arg = output;
    let mut batch_arg = batch as u64;
    let mut rows_arg = Q1_Q8_FFN_HIDDEN_SIZE as u64;
    let mut cols_arg = Q1_LINEAR_VALUE_DIM;
    let mut alpha_arg = 1.0f32;
    let mut beta_arg = 0.0f32;
    let mut batch_tile = 8u32;
    let mut args = [
        (&mut input_arg as *mut *const c_void).cast(),
        (&mut weight_arg as *mut *const u8).cast(),
        (&mut output_arg as *mut *mut c_void).cast(),
        (&mut batch_arg as *mut u64).cast(),
        (&mut rows_arg as *mut u64).cast(),
        (&mut cols_arg as *mut u64).cast(),
        (&mut alpha_arg as *mut f32).cast(),
        (&mut beta_arg as *mut f32).cast(),
        (&mut batch_tile as *mut u32).cast(),
    ];
    launch_grid(
        driver,
        state.prompt_attention_output_tile8_function,
        Q1_Q8_FFN_HIDDEN_SIZE.div_ceil(8),
        batch.div_ceil(8),
        1,
        stream,
        &mut args,
    )?;
    PROMPT_ATTENTION_OUTPUT_TILE8_USES.fetch_add(1, Ordering::Relaxed);
    PROMPT_ATTENTION_OUTPUT_TILE8_ROWS.fetch_add(batch as u64, Ordering::Relaxed);
    PROMPT_ATTENTION_OUTPUT_TILE8_GENERIC_F32_LAUNCHES_AVOIDED.fetch_add(1, Ordering::Relaxed);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
unsafe fn launch_grouped_projection_f32_batch(
    driver: DriverApi,
    state: &State,
    stream: CudaStream,
    weights: &[*const u8],
    output_offsets: &[u64],
    output_rows: &[u64],
    input: *const c_void,
    output: *mut c_void,
    batch: usize,
    max_rows: usize,
    cols: usize,
    alpha: f32,
    beta: f32,
) -> Result<(), String> {
    if batch == 0 || batch > Q1_PROMPT_PREFILL_MAX_ROWS {
        return Err(format!("q1_grouped_projection_f32_batch_invalid:{batch}"));
    }
    if cols == Q1_FULL_BLOCK_ATTENTION_OUTPUT_SIZE as usize && alpha == 1.0 && beta == 0.0 {
        if let Some(plan) = prompt_bf16::eligible(state, batch) {
            return unsafe {
                plan.project(
                    driver,
                    stream,
                    weights,
                    output_offsets,
                    output_rows,
                    input,
                    std::ptr::null(),
                    output,
                    batch,
                    cols,
                )
            };
        }
    }
    let mut fixed_weights = [std::ptr::null::<u8>(); 4];
    let mut fixed_offsets = [0u64; 4];
    let mut fixed_rows = [0u64; 4];
    for index in 0..weights.len() {
        fixed_weights[index] = weights[index];
        fixed_offsets[index] = output_offsets[index];
        fixed_rows[index] = output_rows[index];
    }
    let mut input_arg = input;
    let mut output_arg = output;
    let mut spec_count = weights.len() as u64;
    let mut batch_arg = batch as u64;
    let mut max_rows_arg = max_rows as u64;
    let mut cols_arg = cols as u64;
    let mut alpha_arg = alpha;
    let mut beta_arg = beta;
    let use_static_tile8 = batch > 1 && cols == Q1_Q8_FFN_HIDDEN_SIZE;
    let use_flattened_row_pair = batch == 1 && flat_row_pair_f32_projection_enabled();
    let use_flattened_decode = batch == 1 && flat_grouped_f32_projection_enabled();
    let (flattened_grid_x, _, logical_rows, rectangular_rows) =
        grouped_projection_launch_geometry(output_rows, true)?;
    if use_flattened_decode {
        FLAT_GROUPED_F32_PROJECTION_REQUESTS.fetch_add(1, Ordering::Relaxed);
    }
    if use_flattened_row_pair {
        FLAT_ROW_PAIR_F32_PROJECTION_REQUESTS.fetch_add(1, Ordering::Relaxed);
    }
    let mut batch_tile = 8u32;
    let mut args = [
        (&mut input_arg as *mut *const c_void).cast(),
        (&mut fixed_weights[0] as *mut *const u8).cast(),
        (&mut fixed_weights[1] as *mut *const u8).cast(),
        (&mut fixed_weights[2] as *mut *const u8).cast(),
        (&mut fixed_weights[3] as *mut *const u8).cast(),
        (&mut fixed_offsets[0] as *mut u64).cast(),
        (&mut fixed_offsets[1] as *mut u64).cast(),
        (&mut fixed_offsets[2] as *mut u64).cast(),
        (&mut fixed_offsets[3] as *mut u64).cast(),
        (&mut fixed_rows[0] as *mut u64).cast(),
        (&mut fixed_rows[1] as *mut u64).cast(),
        (&mut fixed_rows[2] as *mut u64).cast(),
        (&mut fixed_rows[3] as *mut u64).cast(),
        (&mut output_arg as *mut *mut c_void).cast(),
        (&mut spec_count as *mut u64).cast(),
        (&mut batch_arg as *mut u64).cast(),
        (&mut max_rows_arg as *mut u64).cast(),
        (&mut cols_arg as *mut u64).cast(),
        (&mut alpha_arg as *mut f32).cast(),
        (&mut beta_arg as *mut f32).cast(),
        (&mut batch_tile as *mut u32).cast(),
    ];
    let result = if use_static_tile8 {
        launch_grid(
            driver,
            state.functions[26],
            max_rows.div_ceil(8),
            batch.div_ceil(8),
            weights.len(),
            stream,
            &mut args,
        )
    } else if use_flattened_row_pair {
        launch_grid(
            driver,
            state.functions[31],
            (logical_rows as usize).div_ceil(16),
            1,
            1,
            stream,
            &mut args[..20],
        )
    } else if use_flattened_decode {
        launch_grid(
            driver,
            state.functions[30],
            flattened_grid_x,
            1,
            1,
            stream,
            &mut args[..20],
        )
    } else {
        launch_grid(
            driver,
            state.functions[4],
            max_rows.div_ceil(8),
            batch,
            weights.len(),
            stream,
            &mut args[..20],
        )
    };
    if result.is_ok() && use_flattened_decode {
        FLAT_GROUPED_F32_PROJECTION_USES.fetch_add(1, Ordering::Relaxed);
        FLAT_GROUPED_F32_PROJECTION_LOGICAL_ROWS.fetch_add(logical_rows, Ordering::Relaxed);
        FLAT_GROUPED_F32_PROJECTION_RECTANGULAR_ROWS.fetch_add(rectangular_rows, Ordering::Relaxed);
        FLAT_GROUPED_F32_PROJECTION_ROWS_AVOIDED.fetch_add(
            rectangular_rows.saturating_sub(logical_rows),
            Ordering::Relaxed,
        );
    }
    if result.is_ok() && use_flattened_row_pair {
        FLAT_ROW_PAIR_F32_PROJECTION_USES.fetch_add(1, Ordering::Relaxed);
        FLAT_ROW_PAIR_F32_PROJECTION_LOGICAL_ROWS.fetch_add(logical_rows, Ordering::Relaxed);
        FLAT_ROW_PAIR_F32_PROJECTION_WARPS_AVOIDED.fetch_add(logical_rows / 2, Ordering::Relaxed);
    }
    result
}

#[allow(clippy::too_many_arguments)]
unsafe fn launch_prompt_attention_input_projection_batch(
    driver: DriverApi,
    state: &State,
    stream: CudaStream,
    weights: &[*const u8],
    output_offsets: &[u64],
    output_rows: &[u64],
    input: *const c_void,
    output: *mut c_void,
    batch: usize,
    max_rows: usize,
) -> Result<(), String> {
    if let Some(plan) = prompt_bf16::eligible(state, batch) {
        return unsafe {
            plan.project(
                driver,
                stream,
                weights,
                output_offsets,
                output_rows,
                input,
                std::ptr::null(),
                output,
                batch,
                Q1_Q8_FFN_HIDDEN_SIZE,
            )
        };
    }
    if batch > Q1_PROMPT_PREFILL_BASE_ROWS {
        return Err("q1_wide_attention_input_requires_bf16".into());
    }
    let requested = prompt_q8_attention_input_tile4_enabled();
    if requested {
        PROMPT_Q8_ATTENTION_INPUT_REQUESTS.fetch_add(1, Ordering::Relaxed);
    }
    if !requested || batch <= 1 {
        return unsafe {
            launch_grouped_projection_f32_batch(
                driver,
                state,
                stream,
                weights,
                output_offsets,
                output_rows,
                input,
                output,
                batch,
                max_rows,
                Q1_Q8_FFN_HIDDEN_SIZE,
                1.0,
                0.0,
            )
        };
    }
    if weights.is_empty()
        || weights.len() > 4
        || output_offsets.len() != weights.len()
        || output_rows.len() != weights.len()
    {
        return Err("q1_prompt_q8_attention_input_spec_shape".into());
    }
    let scratch = state
        .prompt_q8_scratch
        .as_ref()
        .ok_or_else(|| "q1_prompt_q8_attention_input_scratch_missing".to_string())?
        .pointer;
    if state.prompt_q8_attention_input_function == 0 {
        return Err("q1_prompt_q8_attention_input_function_missing".into());
    }
    let mut quantized = scratch;
    let mut scales = unsafe { (scratch as *mut u8).add(PROMPT_Q8_VALUES).cast::<c_void>() };
    let mut input_arg = input;
    let mut up_arg = std::ptr::null::<c_void>();
    let mut count = batch
        .checked_mul(Q1_Q8_FFN_HIDDEN_SIZE)
        .ok_or_else(|| "q1_prompt_q8_attention_input_count_overflow".to_string())?
        as u64;
    let mut silu = 0u32;
    launch(
        driver,
        state.functions[0],
        (count as usize).div_ceil(256),
        stream,
        &mut [
            (&mut input_arg as *mut *const c_void).cast(),
            (&mut up_arg as *mut *const c_void).cast(),
            (&mut quantized as *mut *mut c_void).cast(),
            (&mut scales as *mut *mut c_void).cast(),
            (&mut count as *mut u64).cast(),
            (&mut silu as *mut u32).cast(),
        ],
    )?;

    let mut fixed_weights = [std::ptr::null::<u8>(); 4];
    let mut fixed_offsets = [0u64; 4];
    let mut fixed_rows = [0u64; 4];
    for index in 0..weights.len() {
        fixed_weights[index] = weights[index];
        fixed_offsets[index] = output_offsets[index];
        fixed_rows[index] = output_rows[index];
    }
    let mut output_arg = output;
    let mut spec_count = weights.len() as u64;
    let mut batch_arg = batch as u64;
    let mut max_rows_arg = max_rows as u64;
    let result = launch_grid(
        driver,
        state.prompt_q8_attention_input_function,
        max_rows.div_ceil(8),
        batch.div_ceil(4),
        weights.len(),
        stream,
        &mut [
            (&mut quantized as *mut *mut c_void).cast(),
            (&mut scales as *mut *mut c_void).cast(),
            (&mut fixed_weights[0] as *mut *const u8).cast(),
            (&mut fixed_weights[1] as *mut *const u8).cast(),
            (&mut fixed_weights[2] as *mut *const u8).cast(),
            (&mut fixed_weights[3] as *mut *const u8).cast(),
            (&mut fixed_offsets[0] as *mut u64).cast(),
            (&mut fixed_offsets[1] as *mut u64).cast(),
            (&mut fixed_offsets[2] as *mut u64).cast(),
            (&mut fixed_offsets[3] as *mut u64).cast(),
            (&mut fixed_rows[0] as *mut u64).cast(),
            (&mut fixed_rows[1] as *mut u64).cast(),
            (&mut fixed_rows[2] as *mut u64).cast(),
            (&mut fixed_rows[3] as *mut u64).cast(),
            (&mut output_arg as *mut *mut c_void).cast(),
            (&mut spec_count as *mut u64).cast(),
            (&mut batch_arg as *mut u64).cast(),
            (&mut max_rows_arg as *mut u64).cast(),
        ],
    );
    if result.is_ok() {
        PROMPT_Q8_ATTENTION_INPUT_USES.fetch_add(1, Ordering::Relaxed);
        PROMPT_Q8_ATTENTION_INPUT_ROWS.fetch_add(batch as u64, Ordering::Relaxed);
        PROMPT_Q8_ATTENTION_INPUT_QUANTIZE_LAUNCHES.fetch_add(1, Ordering::Relaxed);
        PROMPT_Q8_ATTENTION_INPUT_F32_LAUNCHES_AVOIDED.fetch_add(1, Ordering::Relaxed);
    }
    result
}

unsafe fn record_completion(
    driver: DriverApi,
    state: &mut State,
    stream: CudaStream,
) -> Result<(), String> {
    let status =
        unsafe { (driver.event_record)(state.completion.as_ref().unwrap().pointer, stream) };
    if status != 0 {
        return Err(format!("q1_q8_backend_event_record:{status}"));
    }
    state.recorded = true;
    state.pending_submission = false;
    COMPLETION_EVENT_RECORDS.fetch_add(1, Ordering::Relaxed);
    Ok(())
}

fn defer_completion_event_enabled() -> bool {
    std::env::var("LOKAI_ENGINE_CUDA_Q1_Q8_FFN_DEFER_COMPLETION_EVENT")
        .ok()
        .map(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

fn exact_prefill_activated_down_static_tile8_enabled() -> bool {
    std::env::var("LOKAI_Q1_EXACT_PREFILL_ACTIVATED_DOWN_STATIC_TILE8")
        .ok()
        .map(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

fn prompt_q8_gate_up_tile4_enabled() -> bool {
    std::env::var("LOKAI_Q1_PROMPT_Q8_GATE_UP_TILE4")
        .ok()
        .map(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

fn prompt_q8_attention_input_tile4_enabled() -> bool {
    std::env::var("LOKAI_Q1_PROMPT_Q8_ATTENTION_INPUT_TILE4")
        .ok()
        .map(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

fn prompt_attention_output_tile8_enabled() -> bool {
    std::env::var("LOKAI_Q1_PROMPT_ATTENTION_OUTPUT_TILE8")
        .ok()
        .map(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

fn prompt_segmented_full_attention_gqa2_requested() -> bool {
    std::env::var("LOKAI_Q1_PROMPT_SEGMENTED_FULL_ATTENTION_GQA2")
        .ok()
        .map(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

fn decode_segmented_full_attention_gqa2_requested() -> bool {
    std::env::var("LOKAI_Q1_DECODE_SEGMENTED_FULL_ATTENTION_GQA2")
        .ok()
        .map(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

fn decode_segmented_full_attention_gqa2_architecture_admitted(architecture: &str) -> bool {
    architecture == "compute_86"
}

fn decode_segmented_full_attention_gqa2_context_admitted(rows_after: u64) -> bool {
    rows_after >= DECODE_SEGMENTED_FULL_ATTENTION_GQA2_MINIMUM_CONTEXT_ROWS
        && rows_after <= Q1_FULL_BLOCK_MAX_QUALIFIED_ROWS
}

fn decode_split_source_attention_requested() -> bool {
    std::env::var("LOKAI_Q1_DECODE_SPLIT_SOURCE_ATTENTION")
        .ok()
        .map(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

fn decode_split_source_attention_architecture_admitted(architecture: &str) -> bool {
    architecture == "compute_86"
}

fn prompt_scratch_fits(
    memory: Option<(usize, usize)>,
    arena: usize,
    stage: usize,
) -> bool {
    let Some((free, total)) = memory else { return false };
    // Leave room for lazy attention and cuBLAS workspaces. The old arena,
    // weights and KV are still live and already excluded from free.
    let reserve = (total / 32).max(512 << 20);
    free <= total && arena.checked_add(stage)
        .and_then(|bytes| bytes.checked_add(reserve))
        .is_some_and(|bytes| bytes <= free)
}

/// Called only at a turn boundary when a larger prompt scratch arena would
/// remove body passes. Do not use the budget probe in a layer or token loop.
pub fn reserve_q1_projection_batch(rows: usize, arena_bytes: usize) -> Result<bool, String> {
    let Some(bytes) = prompt_bf16::wide_bytes(rows) else { return Ok(false) };
    if tiled_prompt_mode() != Some(TiledMode::Bf16)
        || std::env::var("LOKAI_Q1_PROMPT_ONLINE_ATTENTION").as_deref() != Ok("1")
    {
        return Ok(false);
    }
    let Some(shared) = STATE.get() else { return Ok(false) };
    let mut guard = shared.lock().map_err(|_| "q1_q8_backend_lock")?;
    let Some(state) = guard.as_mut() else { return Ok(false) };
    if state.architecture != "compute_86" || state.prompt_linear.is_none()
        || !state.supported || state.poisoned || state.pending_submission
        || state.context != device_identity(driver_api()?)?.0
    {
        return Ok(false);
    }
    let Some(plan) = state.prompt_bf16.as_mut() else { return Ok(false) };
    let stage = if bytes > plan.wide_bytes_allocated() { bytes } else { 0 };
    if !prompt_scratch_fits(
        crate::qwen35_block_tail_runtime::device_memory_bytes(), arena_bytes, stage,
    ) {
        return Ok(false);
    }
    plan.reserve_input(runtime_api()?, rows)?;
    Ok(true)
}

#[cfg(test)]
#[test]
fn q1_prompt_budget_accounts_for_resident_bytes_and_lazy_workspace() {
    let gib = 1usize << 30;
    let fits = prompt_scratch_fits;
    assert!(!fits(None, 10, 10));
    assert!(!fits(Some((5 * gib, 4 * gib)), gib, gib));
    assert!(!fits(Some((2 * gib, 8 * gib)), usize::MAX, gib));
    assert!(!fits(Some((2 * gib, 8 * gib)), gib, gib));
    assert!(fits(Some((2 * gib, 8 * gib)), gib, gib / 2));
    assert!(!fits(Some((2 * gib, 24 * gib)), gib, gib / 2));
    assert!(fits(Some((2 * gib, 24 * gib)), gib, gib / 4));
}

pub fn validate_tiled_context_device() -> Result<(), String> {
    validate_tiled_context_device_with_dtype(KvCacheDtype::F32)
}

pub fn validate_q8_history_schedule() -> Result<(), String> {
    validate_tiled_context_device_with_dtype(KvCacheDtype::Bf16)?;
    if std::env::var("LOKAI_Q1_PROMPT_ONLINE_ATTENTION").as_deref() != Ok("1")
        || !SplitSchedule::from_env("compute_86").admits_q8_history(decode_split_source_attention_chunk_rows())
    {
        return Err("q1_history_requires_online_bf16_and_fused_striped_128".into());
    }
    Ok(())
}

pub fn validate_tiled_context_device_with_dtype(dtype: KvCacheDtype) -> Result<(), String> {
    if dtype == KvCacheDtype::Bf16 && tiled_prompt_mode() != Some(TiledMode::Bf16) {
        return Err("q1_bf16_kv_requires_direct_tiled_attention".into());
    }
    let (_, major, minor) = device_identity(driver_api()?)?;
    if tiled_prompt_mode().is_none()
        || !decode_split_source_attention_requested()
        || !decode_split_source_attention_architecture_admitted(&format!("compute_{major}{minor}"))
    {
        return Err("q1_extended_context_requires_tiled_and_split_sm86".into());
    }
    Ok(())
}

fn decode_split_source_attention_context_admitted(rows_after: u64) -> bool {
    rows_after >= DECODE_SPLIT_SOURCE_ATTENTION_MINIMUM_CONTEXT_ROWS
        && rows_after <= crate::q1_full_block_contract::Q1_FULL_BLOCK_MAX_F32_TILED_ROWS
}

fn decode_dynamic_attention_policy_admitted(policy_flags: u64) -> bool {
    policy_flags == 0 || policy_flags == Q1_TOKEN_BODY_EXECUTION_POLICY_LINEAR_GRAPH
}

fn decode_split_source_attention_chunk_rows() -> usize {
    std::env::var("LOKAI_Q1_DECODE_SPLIT_SOURCE_CHUNK_ROWS")
        .ok()
        .and_then(|value| value.trim().parse::<usize>().ok())
        .filter(|value| matches!(value, 64 | 128 | 256 | 512))
        .unwrap_or(DECODE_SPLIT_SOURCE_ATTENTION_DEFAULT_CHUNK_ROWS)
}

fn state_architecture_is_decode_split_source_admitted() -> bool {
    STATE
        .get()
        .and_then(|state| state.lock().ok())
        .and_then(|state| {
            state.as_ref().map(|state| {
                decode_split_source_attention_architecture_admitted(&state.architecture)
            })
        })
        .unwrap_or(false)
}

fn state_architecture_is_decode_segmented_admitted() -> bool {
    STATE
        .get()
        .and_then(|state| state.lock().ok())
        .and_then(|state| {
            state
                .as_ref()
                .map(|state| state.architecture.as_str() == "compute_86")
        })
        .unwrap_or(false)
}

fn prompt_segmented_full_attention_gqa2_architecture_admitted(architecture: &str) -> bool {
    architecture == "compute_86"
}

fn prompt_segmented_full_attention_gqa2_context_admitted(rows_after: u64) -> bool {
    rows_after >= PROMPT_SEGMENTED_FULL_ATTENTION_GQA2_MINIMUM_CONTEXT_ROWS
}

fn prompt_q8_down_tile4_enabled() -> bool {
    std::env::var("LOKAI_Q1_PROMPT_Q8_DOWN_TILE4")
        .ok()
        .map(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

fn flat_grouped_projection_enabled() -> bool {
    std::env::var("LOKAI_Q1_DECODE_FLAT_GROUPED_PROJECTION")
        .ok()
        .map(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

fn flat_grouped_f32_projection_enabled() -> bool {
    std::env::var("LOKAI_Q1_DECODE_FLAT_GROUPED_F32_PROJECTION")
        .ok()
        .map(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

fn flat_row_pair_f32_projection_enabled() -> bool {
    std::env::var("LOKAI_Q1_DECODE_FLAT_ROW_PAIR_F32_PROJECTION")
        .ok()
        .map(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

fn chunked_q8_attention_input_enabled() -> bool {
    std::env::var("LOKAI_Q1_DECODE_CHUNKED_Q8_ATTENTION_INPUT")
        .ok()
        .map(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

fn chunked_q8_attention_output_enabled() -> bool {
    std::env::var("LOKAI_Q1_DECODE_CHUNKED_Q8_ATTENTION_OUTPUT")
        .ok()
        .map(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

fn chunked_q8_attention_packed_factors_enabled() -> bool {
    std::env::var("LOKAI_Q1_DECODE_CHUNKED_Q8_ATTENTION_PACKED_FACTORS")
        .ok()
        .map(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

fn chunked_q8_attention_vector_activation_enabled() -> bool {
    std::env::var("LOKAI_Q1_DECODE_CHUNKED_Q8_ATTENTION_VECTOR_ACTIVATION")
        .ok()
        .map(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

fn chunked_q8_attention_occupancy10_enabled() -> bool {
    std::env::var("LOKAI_Q1_DECODE_CHUNKED_Q8_ATTENTION_OCCUPANCY10")
        .ok()
        .map(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

fn static_attention_input_enabled() -> bool {
    std::env::var("LOKAI_Q1_DECODE_STATIC_ATTENTION_INPUT")
        .ok()
        .map(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

fn fused_ffn_norm_q8_enabled() -> bool {
    std::env::var("LOKAI_Q1_DECODE_FUSED_FFN_NORM_Q8")
        .ok()
        .map(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

fn row_set_paired_ffn_enabled() -> bool {
    std::env::var("LOKAI_Q1_ROW_SET_PAIRED_FFN")
        .ok()
        .map(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

fn row_set_group4_ffn_enabled() -> bool {
    std::env::var("LOKAI_Q1_ROW_SET_GROUP4_FFN")
        .ok()
        .map(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

fn fused_attention_norm_q8_enabled() -> bool {
    std::env::var("LOKAI_Q1_DECODE_FUSED_ATTENTION_NORM_Q8")
        .ok()
        .map(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

fn fused_linear_recurrent_update_output_enabled() -> bool {
    std::env::var("LOKAI_Q1_FUSED_LINEAR_RECURRENT_UPDATE_OUTPUT")
        .ok()
        .map(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

fn shared_qk_linear_recurrent_enabled() -> bool {
    std::env::var("LOKAI_Q1_LINEAR_RECURRENT_SHARED_QK")
        .ok()
        .map(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

fn shared_qk_update_output_enabled() -> bool {
    std::env::var("LOKAI_Q1_LINEAR_RECURRENT_SHARED_QK_UPDATE_OUTPUT")
        .ok()
        .map(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

fn parallel_state_linear_recurrent_enabled() -> bool {
    std::env::var("LOKAI_Q1_LINEAR_RECURRENT_PARALLEL_STATE")
        .ok()
        .map(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

fn output_head_q8_candidate_repair_enabled() -> bool {
    std::env::var("LOKAI_Q1_OUTPUT_HEAD_Q8_CANDIDATE_REPAIR")
        .ok()
        .map(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

fn cooperative_split64_linear_recurrent_enabled() -> bool {
    std::env::var("LOKAI_Q1_LINEAR_RECURRENT_COOPERATIVE_SPLIT64")
        .ok()
        .map(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

fn rendezvous_split64_linear_recurrent_enabled() -> bool {
    std::env::var("LOKAI_Q1_LINEAR_RECURRENT_RENDEZVOUS_SPLIT64")
        .ok()
        .map(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

fn shared_q_linear_recurrent_enabled() -> bool {
    std::env::var("LOKAI_Q1_LINEAR_RECURRENT_SHARED_Q")
        .ok()
        .map(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

fn shared_k_linear_recurrent_enabled() -> bool {
    std::env::var("LOKAI_Q1_LINEAR_RECURRENT_SHARED_K")
        .ok()
        .map(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

fn full_append_kv_parallel_enabled() -> bool {
    std::env::var("LOKAI_Q1_FULL_APPEND_KV_PARALLEL")
        .ok()
        .map(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

fn full_query_parallel_enabled() -> bool {
    std::env::var("LOKAI_Q1_FULL_QUERY_PARALLEL")
        .ok()
        .map(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

fn q1_q8_split_k4_pair_enabled() -> bool {
    std::env::var("LOKAI_Q1_Q8_FFN_SPLIT_K4_PAIR")
        .ok()
        .map(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

fn q1_q8_split_k4_down_enabled() -> bool {
    std::env::var("LOKAI_Q1_Q8_FFN_SPLIT_K4_DOWN")
        .ok()
        .map(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

fn q1_q8_split_k4_packed_factors_enabled() -> bool {
    std::env::var("LOKAI_Q1_Q8_FFN_SPLIT_K4_PACKED_FACTORS")
        .ok()
        .map(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

fn q1_q8_split_k4_vector_activation_enabled() -> bool {
    std::env::var("LOKAI_Q1_Q8_FFN_SPLIT_K4_VECTOR_ACTIVATION")
        .ok()
        .map(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

fn q1_q8_split_k4_pair_occupancy12_enabled() -> bool {
    std::env::var("LOKAI_Q1_Q8_FFN_PAIR_OCCUPANCY12")
        .ok()
        .map(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

fn q8_norm_threads(requested: bool, hidden_size: usize, source: &str) -> u32 {
    if requested
        && hidden_size == 5_120
        && source.contains("q1_token_input_rmsnorm_q8_wide_f32")
        && source.contains("q1_residual_rmsnorm_pair_inplace_q8_wide_f32")
    {
        1_024
    } else {
        256
    }
}

fn initialize(
    runtime: RuntimeApi,
    driver: DriverApi,
    context: usize,
    major: i32,
    minor: i32,
    stream: CudaStream,
) -> Result<State, String> {
    let trace_initialization = std::env::var("LOKAI_Q1_INITIALIZE_TRACE").as_deref() == Ok("1");
    let initialize_started = Instant::now();
    let architecture = format!("compute_{major}{minor}");
    let supported = (major, minor) >= (6, 1);
    if !supported {
        return Ok(State {
            context,
            stream: stream as usize,
            architecture,
            poisoned: false,
            recorded: false,
            pending_submission: false,
            supported: false,
            _modules: [0; 3],
            functions: [0; 65],
            q8_norm_threads: 256,
            warp_ffn: false,
            warp_projections: None,
            decode_column: None,
            packed_head: false,
            quad_head: None,
            cooperative_linear_split64: None,
            rendezvous_linear_split64: None,
            rendezvous_ready_epochs: None,
            rendezvous_launch_epoch: 0,
            scratch: None,
            projection_q8_scratch: None,
            row_set_q8_scratch: None,
            prompt_bf16: None,
            prompt_linear: None,
            tiled_attention: None,
            prompt_q8_scratch: None,
            prompt_q8_down_scratch: None,
            prompt_q8_gate_up_function: 0,
            prompt_q8_attention_input_function: 0,
            prompt_q8_down_function: 0,
            prompt_attention_output_tile8_function: 0,
            prompt_attention_kernels: None,
            history: None,
            decode_split_source_workspace: None,
            split_schedule: SplitSchedule::default(),
            paired_decode: None,
            row_set_pair_function: 0,
            row_set_down_function: 0,
            row_set_group4_pair_function: 0,
            row_set_group4_down_function: 0,
            row_set_group4_quantize_function: 0,
            token_chain_history: None,
            token_chain_history_capacity: 0,
            completion: None,
            linear_states: BTreeMap::new(),
            next_linear_state_handle: 1,
            token_body_policy_flags: None,
            token_body_linear_graph: None,
            token_body_whole_graph: None,
            token_chain_profile: None,
            prompt_prefill_profile: None,
        });
    }
    let q8_norm_threads = q8_norm_threads(
        std::env::var("LOKAI_Q1_DECODE_WIDE_NORM_Q8").as_deref() == Ok("1"),
        Q1_Q8_FFN_HIDDEN_SIZE,
        &source_selection()?.source,
    );
    let source = &source_selection()?.source;
    let warp_ffn = std::env::var("LOKAI_Q1_DECODE_WARP_FFN").as_deref() == Ok("1")
        && source.contains("q1_q8_pair_warp_row")
        && source.contains("q1_q8_down_warp_row");
    let packed_head = std::env::var("LOKAI_Q1_DECODE_PACKED_HEAD").as_deref() == Ok("1")
        && source.contains("q1_output_head_top2_stage_q8_packed");
    let projection_ptx_started = Instant::now();
    let projection_ptx = compile_ptx(&architecture, false)?;
    let projection_ptx_us = projection_ptx_started.elapsed().as_micros() as u64;
    let projection_load_started = Instant::now();
    let mut projection_module = std::ptr::null_mut();
    let status = unsafe {
        (driver.module_load_data)(&mut projection_module, projection_ptx.as_ptr().cast())
    };
    if status != 0 || projection_module.is_null() {
        return Err(format!("q1_q8_backend_projection_module_load:{status}"));
    }
    let projection_load_us = projection_load_started.elapsed().as_micros() as u64;
    let linear_ptx_started = Instant::now();
    let linear_ptx = compile_ptx(&architecture, true)?;
    let linear_ptx_us = linear_ptx_started.elapsed().as_micros() as u64;
    let linear_load_started = Instant::now();
    let mut linear_module = std::ptr::null_mut();
    let status =
        unsafe { (driver.module_load_data)(&mut linear_module, linear_ptx.as_ptr().cast()) };
    if status != 0 || linear_module.is_null() {
        return Err(format!("q1_q8_backend_linear_module_load:{status}"));
    }
    let linear_load_us = linear_load_started.elapsed().as_micros() as u64;
    let function_bind_started = Instant::now();
    let mut functions = [0usize; 65];
    for (index, name) in [
        "q1_q8_quantize",
        "q1_q8_pair",
        "q1_q8_down",
        "q1_q8_grouped_projection",
        "q1_grouped_projection_f32",
        "q1_linear_conv_silu_qk_norm_f32",
        "q1_linear_recurrent_f32",
        "q1_residual_rmsnorm_pair_inplace_f32",
    ]
    .iter()
    .enumerate()
    {
        let name = CString::new(*name).map_err(|error| error.to_string())?;
        let mut function = std::ptr::null_mut();
        let module = if index < 5 || index == 7 {
            projection_module
        } else {
            linear_module
        };
        let status = unsafe { (driver.module_get_function)(&mut function, module, name.as_ptr()) };
        if status != 0 || function.is_null() {
            return Err(format!("q1_q8_backend_function_load:{name:?}:{status}"));
        }
        functions[index] = function as usize;
    }
    let token_norm_name =
        CString::new("q1_token_input_rmsnorm_f32").map_err(|error| error.to_string())?;
    let mut token_norm_function = std::ptr::null_mut();
    let status = unsafe {
        (driver.module_get_function)(
            &mut token_norm_function,
            projection_module,
            token_norm_name.as_ptr(),
        )
    };
    if status != 0 || token_norm_function.is_null() {
        return Err(format!(
            "q1_q8_backend_function_load:{token_norm_name:?}:{status}"
        ));
    }
    functions[10] = token_norm_function as usize;
    let fused_token_norm_name = CString::new(if q8_norm_threads == 1_024 {
        "q1_token_input_rmsnorm_q8_wide_f32"
    } else {
        "q1_token_input_rmsnorm_q8_f32"
    })
    .map_err(|error| error.to_string())?;
    let mut fused_token_norm_function = std::ptr::null_mut();
    let status = unsafe {
        (driver.module_get_function)(
            &mut fused_token_norm_function,
            projection_module,
            fused_token_norm_name.as_ptr(),
        )
    };
    if status != 0 || fused_token_norm_function.is_null() {
        return Err(format!(
            "q1_q8_backend_function_load:{fused_token_norm_name:?}:{status}"
        ));
    }
    functions[48] = fused_token_norm_function as usize;
    for (slot, name) in [
        (14usize, "q1_output_head_reset_top2_f32"),
        (15usize, "q1_output_head_top2_stage_f32"),
        (16usize, "q1_output_head_top2_finalize_f32"),
        (17usize, "q1_token_chain_commit_embedding_f32"),
        (18usize, "q1_prompt_embedding_f32"),
        (
            55usize,
            if packed_head {
                "q1_output_head_top2_stage_q8_packed"
            } else {
                "q1_output_head_top2_stage_q8"
            },
        ),
        (56usize, "q1_output_head_top2_finalize_exact_repair_f32"),
    ] {
        let name = CString::new(name).map_err(|error| error.to_string())?;
        let mut function = std::ptr::null_mut();
        let status = unsafe {
            (driver.module_get_function)(&mut function, projection_module, name.as_ptr())
        };
        if status != 0 || function.is_null() {
            return Err(format!("q1_q8_backend_function_load:{name:?}:{status}"));
        }
        functions[slot] = function as usize;
    }
    let recurrent_update_output_name = CString::new("q1_linear_recurrent_cached_update_output_f32")
        .map_err(|error| error.to_string())?;
    let mut recurrent_update_output_function = std::ptr::null_mut();
    let status = unsafe {
        (driver.module_get_function)(
            &mut recurrent_update_output_function,
            linear_module,
            recurrent_update_output_name.as_ptr(),
        )
    };
    if status != 0 || recurrent_update_output_function.is_null() {
        return Err(format!(
            "q1_q8_backend_function_load:{recurrent_update_output_name:?}:{status}"
        ));
    }
    functions[38] = recurrent_update_output_function as usize;
    let exact_prefill_down_name = CString::new("q1_down_from_gate_up_silu_residual_f32")
        .map_err(|error| error.to_string())?;
    let mut exact_prefill_down_function = std::ptr::null_mut();
    let status = unsafe {
        (driver.module_get_function)(
            &mut exact_prefill_down_function,
            projection_module,
            exact_prefill_down_name.as_ptr(),
        )
    };
    if status != 0 || exact_prefill_down_function.is_null() {
        return Err(format!(
            "q1_q8_backend_function_load:{exact_prefill_down_name:?}:{status}"
        ));
    }
    functions[19] = exact_prefill_down_function as usize;
    let token_norm_rows_name =
        CString::new("q1_token_input_rmsnorm_rows_f32").map_err(|error| error.to_string())?;
    let mut token_norm_rows_function = std::ptr::null_mut();
    let status = unsafe {
        (driver.module_get_function)(
            &mut token_norm_rows_function,
            projection_module,
            token_norm_rows_name.as_ptr(),
        )
    };
    if status != 0 || token_norm_rows_function.is_null() {
        return Err(format!(
            "q1_q8_backend_function_load:{token_norm_rows_name:?}:{status}"
        ));
    }
    functions[20] = token_norm_rows_function as usize;
    let grouped_static_tile8_name = CString::new("q1_grouped_projection_static_tile8_cols5120_f32")
        .map_err(|error| error.to_string())?;
    let mut grouped_static_tile8_function = std::ptr::null_mut();
    let status = unsafe {
        (driver.module_get_function)(
            &mut grouped_static_tile8_function,
            projection_module,
            grouped_static_tile8_name.as_ptr(),
        )
    };
    if status != 0 || grouped_static_tile8_function.is_null() {
        return Err(format!(
            "q1_q8_backend_function_load:{grouped_static_tile8_name:?}:{status}"
        ));
    }
    functions[26] = grouped_static_tile8_function as usize;
    let prompt_attention_output_tile8_name =
        CString::new("q1_prompt_attention_output_tile8_cols6144_f32")
            .map_err(|error| error.to_string())?;
    let mut prompt_attention_output_tile8_function = std::ptr::null_mut();
    let status = unsafe {
        (driver.module_get_function)(
            &mut prompt_attention_output_tile8_function,
            projection_module,
            prompt_attention_output_tile8_name.as_ptr(),
        )
    };
    if status != 0 || prompt_attention_output_tile8_function.is_null() {
        return Err(format!(
            "q1_q8_backend_function_load:{prompt_attention_output_tile8_name:?}:{status}"
        ));
    }
    let prompt_q8_gate_up_name = CString::new("q1_q8_prompt_gate_up_tile4_cols5120_f32")
        .map_err(|error| error.to_string())?;
    let mut prompt_q8_gate_up_function = std::ptr::null_mut();
    let status = unsafe {
        (driver.module_get_function)(
            &mut prompt_q8_gate_up_function,
            projection_module,
            prompt_q8_gate_up_name.as_ptr(),
        )
    };
    if status != 0 || prompt_q8_gate_up_function.is_null() {
        return Err(format!(
            "q1_q8_backend_function_load:{prompt_q8_gate_up_name:?}:{status}"
        ));
    }
    let prompt_q8_attention_input_name =
        CString::new("q1_q8_prompt_attention_input_tile4_cols5120_f32")
            .map_err(|error| error.to_string())?;
    let mut prompt_q8_attention_input_function = std::ptr::null_mut();
    let status = unsafe {
        (driver.module_get_function)(
            &mut prompt_q8_attention_input_function,
            projection_module,
            prompt_q8_attention_input_name.as_ptr(),
        )
    };
    if status != 0 || prompt_q8_attention_input_function.is_null() {
        return Err(format!(
            "q1_q8_backend_function_load:{prompt_q8_attention_input_name:?}:{status}"
        ));
    }
    let prompt_q8_down_name = CString::new("q1_q8_prompt_down_tile4_cols17408_residual_f32")
        .map_err(|error| error.to_string())?;
    let mut prompt_q8_down_function = std::ptr::null_mut();
    let status = unsafe {
        (driver.module_get_function)(
            &mut prompt_q8_down_function,
            projection_module,
            prompt_q8_down_name.as_ptr(),
        )
    };
    if status != 0 || prompt_q8_down_function.is_null() {
        return Err(format!(
            "q1_q8_backend_function_load:{prompt_q8_down_name:?}:{status}"
        ));
    }
    for (slot, name) in [
        (27usize, "q1_silu_gate_mul_up_inplace_f32"),
        (28usize, "q1_down_activated_silu_residual_static_tile8_f32"),
        (29usize, "q1_q8_grouped_projection_flattened"),
        (30usize, "q1_grouped_projection_flattened_f32"),
        (31usize, "q1_grouped_projection_flattened_row_pair_f32"),
        (34usize, "q1_q8_pair_split_k4"),
        (35usize, "q1_q8_down_split_k4"),
        (36usize, "q1_q8_grouped_projection_chunked_k4_row_pair"),
        (
            37usize,
            if q8_norm_threads == 1_024 {
                "q1_residual_rmsnorm_pair_inplace_q8_wide_f32"
            } else {
                "q1_residual_rmsnorm_pair_inplace_q8_f32"
            },
        ),
        (39usize, "q1_q8_pair_split_k4_packed_factors"),
        (40usize, "q1_q8_down_split_k4_packed_factors"),
        (
            42usize,
            if warp_ffn {
                "q1_q8_pair_warp_row"
            } else {
                "q1_q8_pair_split_k4_packed_factors_vector_activation"
            },
        ),
        (
            43usize,
            if warp_ffn {
                "q1_q8_down_warp_row"
            } else {
                "q1_q8_down_split_k4_packed_factors_vector_activation"
            },
        ),
        (
            41usize,
            "q1_q8_grouped_projection_chunked_k4_row_pair_packed_factors",
        ),
        (
            44usize,
            "q1_q8_grouped_projection_chunked_k4_row_pair_packed_factors_vector_activation",
        ),
        (
            50usize,
            "q1_q8_grouped_projection_chunked_k4_row_pair_packed_factors_vector_activation_occupancy10",
        ),
        (
            53usize,
            "q1_q8_pair_split_k4_packed_factors_vector_activation_occupancy12",
        ),
        (
            57usize,
            "q1_q8_static_linear_attention_input_row_pair_occupancy12",
        ),
        (
            58usize,
            "q1_q8_static_full_attention_input_row_pair_occupancy12",
        ),
    ] {
        let name = CString::new(name).map_err(|error| error.to_string())?;
        let mut function = std::ptr::null_mut();
        let status = unsafe {
            (driver.module_get_function)(&mut function, projection_module, name.as_ptr())
        };
        if status != 0 || function.is_null() {
            return Err(format!("q1_q8_backend_function_load:{name:?}:{status}"));
        }
        functions[slot] = function as usize;
    }
    let quad_head = if packed_head
        && std::env::var("LOKAI_Q1_DECODE_QUAD_HEAD").as_deref() == Ok("1")
        && source.contains(QUAD_HEAD_KERNEL)
    {
        let name = CString::new(QUAD_HEAD_KERNEL).map_err(|error| error.to_string())?;
        let mut function = std::ptr::null_mut();
        let status = unsafe {
            (driver.module_get_function)(&mut function, projection_module, name.as_ptr())
        };
        if status != 0 || function.is_null() {
            return Err(format!("q1_q8_backend_function_load:{name:?}:{status}"));
        }
        Some(function as usize)
    } else {
        None
    };
    let warp_projections = if std::env::var("LOKAI_Q1_DECODE_WARP_PROJECTIONS").as_deref() == Ok("1")
        && WARP_PROJECTION_KERNELS.iter().all(|name| source.contains(*name))
    {
        let mut handles = [0usize; 3];
        for (index, name) in WARP_PROJECTION_KERNELS.iter().enumerate() {
            let name = CString::new(*name).map_err(|error| error.to_string())?;
            let mut function = std::ptr::null_mut();
            let status = unsafe {
                (driver.module_get_function)(&mut function, projection_module, name.as_ptr())
            };
            if status != 0 || function.is_null() {
                return Err(format!("q1_q8_backend_function_load:{name:?}:{status}"));
            }
            handles[index] = function as usize;
        }
        Some(handles)
    } else {
        None
    };
    for (slot, name) in STRICT_LINEAR_RECURRENT_CANDIDATES {
        let name = CString::new(name).map_err(|error| error.to_string())?;
        let mut function = std::ptr::null_mut();
        let status =
            unsafe { (driver.module_get_function)(&mut function, linear_module, name.as_ptr()) };
        if status != 0 || function.is_null() {
            return Err(format!("q1_q8_backend_function_load:{name:?}:{status}"));
        }
        functions[slot] = function as usize;
    }
    // The column path must use the strict module: contraction would change retained state.
    let decode_column = if std::env::var("LOKAI_Q1_DECODE_COLUMN_STATE").as_deref() == Ok("1")
        && source.contains("q1_linear_recurrent_decode_column_f32")
    {
        let name = CString::new("q1_linear_recurrent_decode_column_f32").unwrap();
        let mut function = std::ptr::null_mut();
        let status =
            unsafe { (driver.module_get_function)(&mut function, linear_module, name.as_ptr()) };
        if status != 0 || function.is_null() {
            return Err(format!("q1_q8_backend_function_load:{name:?}:{status}"));
        }
        Some(function as usize)
    } else {
        None
    };
    let cooperative_linear_split64 = if cooperative_split64_linear_recurrent_enabled() {
        let plan = bind_cooperative_linear_split64_plan(driver, functions[51])?;
        COOPERATIVE_SPLIT64_BLOCKS_PER_SM
            .store(plan.blocks_per_multiprocessor as u64, Ordering::Relaxed);
        COOPERATIVE_SPLIT64_SM_COUNT.store(plan.multiprocessor_count as u64, Ordering::Relaxed);
        Some(plan)
    } else {
        None
    };
    let rendezvous_linear_split64 = if rendezvous_split64_linear_recurrent_enabled() {
        let plan = bind_rendezvous_linear_split64_plan(driver, functions[52])?;
        RENDEZVOUS_SPLIT64_BLOCKS_PER_SM
            .store(plan.blocks_per_multiprocessor as u64, Ordering::Relaxed);
        RENDEZVOUS_SPLIT64_SM_COUNT.store(plan.multiprocessor_count as u64, Ordering::Relaxed);
        Some(plan)
    } else {
        None
    };
    for (slot, name) in [
        (21usize, "q1_linear_conv_silu_qk_norm_rows_f32"),
        (22usize, "q1_linear_recurrent_rows_f32"),
        (23usize, "q1_residual_rmsnorm_pair_rows_f32"),
    ] {
        let name = CString::new(name).map_err(|error| error.to_string())?;
        let mut function = std::ptr::null_mut();
        // Keep the batched linear-attention kernels on the same strict
        // numerical contract as their single-row counterparts. Residual and
        // RMSNorm intentionally remain part of the projection module.
        let module = if slot == 23 {
            projection_module
        } else {
            linear_module
        };
        let status = unsafe { (driver.module_get_function)(&mut function, module, name.as_ptr()) };
        if status != 0 || function.is_null() {
            return Err(format!("q1_q8_backend_function_load:{name:?}:{status}"));
        }
        functions[slot] = function as usize;
    }
    let mut row_set_pair_function = std::ptr::null_mut();
    let row_set_pair_name =
        CString::new("q1_q8_pair_split_k4_packed_factors_vector_activation_row2")
            .map_err(|error| error.to_string())?;
    let status = unsafe {
        (driver.module_get_function)(
            &mut row_set_pair_function,
            projection_module,
            row_set_pair_name.as_ptr(),
        )
    };
    if status != 0 || row_set_pair_function.is_null() {
        return Err(format!(
            "q1_q8_backend_function_load:{row_set_pair_name:?}:{status}"
        ));
    }
    let mut row_set_down_function = std::ptr::null_mut();
    let row_set_down_name =
        CString::new("q1_q8_down_split_k4_packed_factors_vector_activation_row2")
            .map_err(|error| error.to_string())?;
    let status = unsafe {
        (driver.module_get_function)(
            &mut row_set_down_function,
            projection_module,
            row_set_down_name.as_ptr(),
        )
    };
    if status != 0 || row_set_down_function.is_null() {
        return Err(format!(
            "q1_q8_backend_function_load:{row_set_down_name:?}:{status}"
        ));
    }
    let mut row_set_group4_pair_function = std::ptr::null_mut();
    let row_set_group4_pair_name =
        CString::new("q1_q8_pair_split_k4_packed_factors_vector_activation_row4")
            .map_err(|error| error.to_string())?;
    let status = unsafe {
        (driver.module_get_function)(
            &mut row_set_group4_pair_function,
            projection_module,
            row_set_group4_pair_name.as_ptr(),
        )
    };
    if status != 0 || row_set_group4_pair_function.is_null() {
        return Err(format!(
            "q1_q8_backend_function_load:{row_set_group4_pair_name:?}:{status}"
        ));
    }
    let mut row_set_group4_down_function = std::ptr::null_mut();
    let row_set_group4_down_name =
        CString::new("q1_q8_down_split_k4_packed_factors_vector_activation_row4")
            .map_err(|error| error.to_string())?;
    let status = unsafe {
        (driver.module_get_function)(
            &mut row_set_group4_down_function,
            projection_module,
            row_set_group4_down_name.as_ptr(),
        )
    };
    if status != 0 || row_set_group4_down_function.is_null() {
        return Err(format!(
            "q1_q8_backend_function_load:{row_set_group4_down_name:?}:{status}"
        ));
    }
    let mut row_set_group4_quantize_function = std::ptr::null_mut();
    let row_set_group4_quantize_name =
        CString::new("q1_q8_quantize_row4").map_err(|error| error.to_string())?;
    let status = unsafe {
        (driver.module_get_function)(
            &mut row_set_group4_quantize_function,
            projection_module,
            row_set_group4_quantize_name.as_ptr(),
        )
    };
    if status != 0 || row_set_group4_quantize_function.is_null() {
        return Err(format!(
            "q1_q8_backend_function_load:{row_set_group4_quantize_name:?}:{status}"
        ));
    }
    let function_bind_us = function_bind_started.elapsed().as_micros() as u64;
    let resource_create_started = Instant::now();
    let mut scratch = std::ptr::null_mut();
    let status = unsafe { (runtime.malloc)(&mut scratch, SCRATCH_BYTES) };
    if status != 0 || scratch.is_null() {
        return Err(format!("q1_q8_backend_alloc:{status}"));
    }
    let scratch = DeviceAllocation {
        pointer: scratch,
        bytes: SCRATCH_BYTES,
        free: runtime.free,
    };
    let projection_q8_scratch_bytes = Q1_SCRATCH_BYTES + SCALE_SCRATCH_BYTES;
    let mut projection_q8_scratch = std::ptr::null_mut();
    let status =
        unsafe { (runtime.malloc)(&mut projection_q8_scratch, projection_q8_scratch_bytes) };
    if status != 0 || projection_q8_scratch.is_null() {
        return Err(format!("q1_q8_projection_scratch_alloc:{status}"));
    }
    let projection_q8_scratch = DeviceAllocation {
        pointer: projection_q8_scratch,
        bytes: projection_q8_scratch_bytes,
        free: runtime.free,
    };
    let mut row_set_q8_scratch = std::ptr::null_mut();
    let status = unsafe { (runtime.malloc)(&mut row_set_q8_scratch, ROW_SET_Q8_SCRATCH_BYTES) };
    if status != 0 || row_set_q8_scratch.is_null() {
        return Err(format!("q1_q8_row_set_scratch_alloc:{status}"));
    }
    let row_set_q8_scratch = DeviceAllocation {
        pointer: row_set_q8_scratch,
        bytes: ROW_SET_Q8_SCRATCH_BYTES,
        free: runtime.free,
    };
    let prompt_q8_scratch =
        if prompt_q8_gate_up_tile4_enabled() || prompt_q8_attention_input_tile4_enabled() {
            let mut pointer = std::ptr::null_mut();
            let status = unsafe { (runtime.malloc)(&mut pointer, PROMPT_Q8_SCRATCH_BYTES) };
            if status != 0 || pointer.is_null() {
                return Err(format!("q1_prompt_q8_scratch_alloc:{status}"));
            }
            Some(DeviceAllocation {
                pointer,
                bytes: PROMPT_Q8_SCRATCH_BYTES,
                free: runtime.free,
            })
        } else {
            None
        };
    let prompt_q8_down_scratch = if prompt_q8_down_tile4_enabled() {
        let mut pointer = std::ptr::null_mut();
        let status = unsafe { (runtime.malloc)(&mut pointer, PROMPT_Q8_DOWN_SCRATCH_BYTES) };
        if status != 0 || pointer.is_null() {
            return Err(format!("q1_prompt_q8_down_scratch_alloc:{status}"));
        }
        Some(DeviceAllocation {
            pointer,
            bytes: PROMPT_Q8_DOWN_SCRATCH_BYTES,
            free: runtime.free,
        })
    } else {
        None
    };
    let rendezvous_ready_epochs = if rendezvous_linear_split64.is_some() {
        Some(unsafe {
            upload_device_u64s(
                runtime,
                &vec![0; Q1_LINEAR_NUM_V_HEADS as usize],
                "rendezvous_ready_epochs",
            )?
        })
    } else {
        None
    };
    let mut event = std::ptr::null_mut();
    let status = unsafe { (runtime.event_create_with_flags)(&mut event, 2) };
    if status != 0 || event.is_null() {
        return Err(format!("q1_q8_backend_event_create:{status}"));
    }
    let resource_create_us = resource_create_started.elapsed().as_micros() as u64;
    ALLOCATIONS.fetch_add(
        3 + u64::from(prompt_q8_scratch.is_some())
            + u64::from(prompt_q8_down_scratch.is_some())
            + u64::from(rendezvous_ready_epochs.is_some()),
        Ordering::Relaxed,
    );
    if trace_initialization {
        eprintln!(
            "q1_q8_initialize_trace={}",
            json!({
                "schema_version": "lokai.cuda.q1_q8_initialize_trace.v1",
                "architecture": architecture,
                "projection_ptx_bytes": projection_ptx.len(),
                "projection_ptx_us": projection_ptx_us,
                "projection_module_load_us": projection_load_us,
                "linear_ptx_bytes": linear_ptx.len(),
                "linear_ptx_us": linear_ptx_us,
                "linear_module_load_us": linear_load_us,
                "function_bind_us": function_bind_us,
                "resource_create_us": resource_create_us,
                "total_us": initialize_started.elapsed().as_micros() as u64,
                "ptx_cache": crate::nvrtc_ptx_cache::snapshot(),
            })
        );
    }
    Ok(State {
        tiled_attention: None,
        prompt_linear: bind_prompt_linear_columns(driver, linear_module, &architecture)?,
        context,
        stream: stream as usize,
        architecture,
        poisoned: false,
        recorded: false,
        pending_submission: false,
        supported: true,
        _modules: [projection_module as usize, linear_module as usize, 0],
        functions,
        q8_norm_threads,
        warp_ffn,
        warp_projections,
        decode_column,
        packed_head,
        quad_head,
        cooperative_linear_split64,
        rendezvous_linear_split64,
        rendezvous_ready_epochs,
        rendezvous_launch_epoch: 0,
        scratch: Some(scratch),
        projection_q8_scratch: Some(projection_q8_scratch),
        row_set_q8_scratch: Some(row_set_q8_scratch),
        prompt_bf16: prompt_bf16::open(runtime, driver, projection_module, major)?,
        prompt_q8_scratch,
        prompt_q8_down_scratch,
        prompt_q8_gate_up_function: prompt_q8_gate_up_function as usize,
        prompt_q8_attention_input_function: prompt_q8_attention_input_function as usize,
        prompt_q8_down_function: prompt_q8_down_function as usize,
        prompt_attention_output_tile8_function: prompt_attention_output_tile8_function as usize,
        prompt_attention_kernels: None,
        history: None,
        decode_split_source_workspace: None,
        split_schedule: SplitSchedule::default(),
        paired_decode: None,
        row_set_pair_function: row_set_pair_function as usize,
        row_set_down_function: row_set_down_function as usize,
        row_set_group4_pair_function: row_set_group4_pair_function as usize,
        row_set_group4_down_function: row_set_group4_down_function as usize,
        row_set_group4_quantize_function: row_set_group4_quantize_function as usize,
        token_chain_history: None,
        token_chain_history_capacity: 0,
        completion: Some(Event {
            pointer: event,
            destroy: runtime.event_destroy,
        }),
        linear_states: BTreeMap::new(),
        next_linear_state_handle: 1,
        token_body_policy_flags: None,
        token_body_linear_graph: None,
        token_body_whole_graph: None,
        token_chain_profile: None,
        prompt_prefill_profile: None,
    })
}

#[derive(Clone, Copy)]
struct PairedDecode {
    function: usize,
    min_blocks: u64,
}

impl PairedDecode {
    // Resolve once, never call the driver for topology from a layer launch.
    fn bind(driver: DriverApi, module: CudaModule) -> Option<Self> {
        let mut device = 0;
        let mut sms = 0;
        let mut function = std::ptr::null_mut();
        let name = CString::new("lokai_q1_full_attention_source_split_pair_bf16").ok()?;
        unsafe {
            if (driver.ctx_get_device)(&mut device) != 0
                || (driver.device_get_attribute)(
                    &mut sms,
                    CUDA_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
                    device,
                ) != 0
                || sms <= 0
                || (driver.module_get_function)(&mut function, module, name.as_ptr()) != 0
                || function.is_null()
            {
                return None;
            }
        }
        // SM86, 128 rows per block: ties at ~25 blocks/SM, wins by ~48.
        Some(Self {
            function: function as usize,
            min_blocks: sms as u64 * 40,
        })
    }

    fn eligible(self, bf16: bool, rows: usize, blocks: u64, values: usize, partials: usize) -> bool {
        bf16 && rows == 128 && blocks >= self.min_blocks && values % 4 == 0 && partials % 8 == 0
    }
}

fn full_attention_function_count(functions: &[usize; 65]) -> usize {
    FULL_ATTENTION_FUNCTION_SLOTS
        .iter()
        .filter(|index| functions[**index] != 0)
        .count()
}

fn ensure_full_attention_runtime(
    driver: DriverApi,
    state: &mut State,
    architecture: &str,
) -> Result<(), String> {
    let loaded = full_attention_function_count(&state.functions);
    if state._modules[2] != 0 && loaded == FULL_ATTENTION_FUNCTION_SLOTS.len() {
        return Ok(());
    }
    if state._modules[2] != 0 || loaded != 0 {
        return Err("q1_full_block_attention_runtime_partial_state".into());
    }
    let schedule = SplitSchedule::from_env(architecture);
    let ptx = compile_full_attention_ptx(architecture, schedule)?;
    let mut module = std::ptr::null_mut();
    let status = unsafe { (driver.module_load_data)(&mut module, ptx.as_ptr().cast()) };
    if status != 0 || module.is_null() {
        return Err(format!("q1_full_block_attention_module_load:{status}"));
    }
    let mut functions = [0usize; 15];
    for (index, name) in [
        "lokai_q1_full_append_kv_f32",
        "lokai_q1_full_attention_parallel_dot_f32",
        "lokai_q1_full_append_kv_device_row_f32",
        "lokai_q1_full_attention_parallel_dot_device_rows_f32",
        "lokai_q1_full_advance_device_row_u64",
        "lokai_q1_full_append_kv_rows_f32",
        "lokai_q1_full_attention_parallel_dot_rows_f32",
        "lokai_q1_full_append_kv_parallel_f32",
        "lokai_q1_full_attention_parallel_query_dot_f32",
        "lokai_q1_full_prepare_split_query_f32",
        "lokai_q1_full_attention_source_split_f32",
        "lokai_q1_full_attention_source_split_merge_f32",
        "lokai_q1_full_append_kv_rows_bf16",
        "lokai_q1_full_attention_source_split_bf16",
        "lokai_q1_prepare_qkv_decode_bf16",
    ]
    .iter()
    .enumerate()
    {
        let name = CString::new(*name).map_err(|error| error.to_string())?;
        let mut function = std::ptr::null_mut();
        let status = unsafe { (driver.module_get_function)(&mut function, module, name.as_ptr()) };
        if status != 0 || function.is_null() {
            return Err(format!(
                "q1_full_block_attention_function_load:{name:?}:{status}"
            ));
        }
        functions[index] = function as usize;
    }
    if schedule.striped_kv && schedule.cache_query {
        state.paired_decode = PairedDecode::bind(driver, module);
        if schedule.admits_q8_history(Q1_HISTORY_PAGE as usize) {
            state.history = HistoryKernels::bind(driver, module);
        }
    }
    state._modules[2] = module as usize;
    state.functions[8] = functions[0];
    state.functions[9] = functions[1];
    state.functions[11] = functions[2];
    state.functions[12] = functions[3];
    state.functions[13] = functions[4];
    state.functions[24] = functions[5];
    state.functions[25] = functions[6];
    state.functions[32] = functions[7];
    state.functions[33] = functions[8];
    state.functions[59] = functions[9];
    state.functions[60] = functions[10];
    state.functions[61] = functions[11];
    state.functions[62] = functions[12];
    state.functions[63] = functions[13];
    state.functions[64] = functions[14];
    state.split_schedule = schedule;
    Ok(())
}

fn launch(
    driver: DriverApi,
    function: usize,
    grid: usize,
    stream: CudaStream,
    args: &mut [*mut c_void],
) -> Result<(), String> {
    let status = unsafe {
        (driver.launch_kernel)(
            function as CudaFunction,
            grid as u32,
            1,
            1,
            256,
            1,
            1,
            0,
            stream,
            args.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    if status == 0 {
        Ok(())
    } else {
        Err(format!("q1_q8_backend_launch:{status}"))
    }
}

fn launch_grid(
    driver: DriverApi,
    function: usize,
    grid_x: usize,
    grid_y: usize,
    grid_z: usize,
    stream: CudaStream,
    args: &mut [*mut c_void],
) -> Result<(), String> {
    let status = unsafe {
        (driver.launch_kernel)(
            function as CudaFunction,
            grid_x as u32,
            grid_y as u32,
            grid_z as u32,
            256,
            1,
            1,
            0,
            stream,
            args.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    if status == 0 {
        Ok(())
    } else {
        Err(format!("q1_q8_backend_launch_grid:{status}"))
    }
}

#[allow(clippy::too_many_arguments)]
fn capture_shadow(
    runtime: RuntimeApi,
    driver: DriverApi,
    stream: CudaStream,
    index: u64,
    pair: bool,
    input: *const c_void,
    up: *const c_void,
    residual: *const c_void,
    reference: *const c_void,
    candidate: *const c_void,
    directory: &Path,
    label: &str,
) -> Result<(), String> {
    if index >= 64 {
        return Ok(());
    }
    if !directory.is_absolute() || !directory.is_dir() || reference.is_null() {
        return Err("q1_q8_shadow_existing_absolute_dir_required".into());
    }
    let status = unsafe { (driver.stream_synchronize)(stream) };
    if status != 0 {
        return Err(format!("q1_q8_shadow_sync:{status}"));
    }
    let (input_len, output_len) = if pair {
        (5_120, 34_816)
    } else {
        (17_408, 5_120)
    };
    let mut arrays = vec![
        ("input", copy_device(runtime, input, input_len)?),
        ("reference", copy_device(runtime, reference, output_len)?),
        ("candidate", copy_device(runtime, candidate, output_len)?),
    ];
    if !pair {
        arrays.push(("up", copy_device(runtime, up, input_len)?));
        arrays.push(("residual", copy_device(runtime, residual, output_len)?));
    }
    let stem = format!("{}_{index:03}", if pair { "pair" } else { "down" });
    let mut bytes = Vec::new();
    let mut spans = Vec::new();
    for (name, values) in arrays {
        let offset = bytes.len();
        for value in &values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        spans.push(json!({"name": name, "offset": offset, "f32_count": values.len()}));
    }
    let mut payload_file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(directory.join(format!("{stem}.bin")))
        .map_err(|error| error.to_string())?;
    payload_file
        .write_all(&bytes)
        .map_err(|error| error.to_string())?;
    let metadata = json!({
        "schema": "lokai.q1_q8_real_activation.v1",
        "label": label,
        "dtype": "f32_le",
        "spans": spans,
        "sha256": format!("{:x}", Sha256::digest(&bytes)),
        "authoritative_output": "f32_reference",
        "diagnostic_host_sync": true,
        "device_lifecycle_owner": "lokai_backend_cuda"
    });
    let mut metadata_file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(directory.join(format!("{stem}.json")))
        .map_err(|error| error.to_string())?;
    metadata_file
        .write_all(serde_json::to_string_pretty(&metadata).unwrap().as_bytes())
        .map_err(|error| error.to_string())?;
    SHADOW_SAMPLES.fetch_add(1, Ordering::Relaxed);
    Ok(())
}

fn copy_device(
    runtime: RuntimeApi,
    pointer: *const c_void,
    len: usize,
) -> Result<Vec<f32>, String> {
    if pointer.is_null() {
        return Err("q1_q8_shadow_null_pointer".into());
    }
    let mut output = vec![0.0f32; len];
    let status = unsafe { (runtime.memcpy)(output.as_mut_ptr().cast(), pointer, len * 4, 2) };
    if status == 0 {
        Ok(output)
    } else {
        Err(format!("q1_q8_shadow_copy:{status}"))
    }
}

fn compile_ptx(architecture: &str, strict_linear_math: bool) -> Result<Vec<u8>, String> {
    let selection = source_selection()?;
    let mut options = vec![
        CString::new("--std=c++14").unwrap(),
        CString::new(format!("--gpu-architecture={architecture}")).unwrap(),
    ];
    if strict_linear_math {
        options.extend([
            CString::new("--fmad=false").unwrap(),
            CString::new("--prec-div=true").unwrap(),
            CString::new("--prec-sqrt=true").unwrap(),
        ]);
    }
    let option_bytes = options
        .iter()
        .map(|option| option.as_bytes())
        .collect::<Vec<_>>();
    let cache_label = if strict_linear_math {
        "q1_linear_attention_runtime_v1"
    } else {
        "q1_q8_ffn_runtime_v1"
    };
    if let Some(ptx) =
        crate::nvrtc_ptx_cache::read(cache_label, selection.source.as_bytes(), &option_bytes)?
    {
        return Ok(ptx);
    }
    let api = nvrtc_api()?;
    let source = CString::new(selection.source.as_str()).map_err(|error| error.to_string())?;
    let name = CString::new("lokai_q1_q8_ffn_runtime.cu").unwrap();
    let option_pointers = options
        .iter()
        .map(|value| value.as_ptr())
        .collect::<Vec<_>>();
    let mut program = std::ptr::null_mut();
    let status = unsafe {
        (api.create_program)(
            &mut program,
            source.as_ptr(),
            name.as_ptr(),
            0,
            std::ptr::null(),
            std::ptr::null(),
        )
    };
    if status != 0 || program.is_null() {
        return Err(format!("q1_q8_nvrtc_create:{status}"));
    }
    let result = (|| {
        let status = unsafe {
            (api.compile_program)(
                program,
                option_pointers.len() as i32,
                option_pointers.as_ptr(),
            )
        };
        if status != 0 {
            return Err(format!(
                "q1_q8_nvrtc_compile:{status}:{}",
                nvrtc_log(api, program)
            ));
        }
        let mut size = 0usize;
        if unsafe { (api.get_ptx_size)(program, &mut size) } != 0 || size == 0 {
            return Err("q1_q8_nvrtc_ptx_size".into());
        }
        let mut ptx = vec![0u8; size];
        if unsafe { (api.get_ptx)(program, ptx.as_mut_ptr().cast()) } != 0 {
            return Err("q1_q8_nvrtc_ptx".into());
        }
        crate::nvrtc_ptx_cache::write(
            cache_label,
            selection.source.as_bytes(),
            &option_bytes,
            &ptx,
        )?;
        Ok(ptx)
    })();
    unsafe {
        let _ = (api.destroy_program)(&mut program);
    }
    result
}

#[derive(Clone, Copy, Default, PartialEq, Debug)]
struct SplitSchedule {
    fused_qkv: bool,
    striped_kv: bool,
    group: u32,
    register_merge: bool,
    warp_merge: bool,
    cache_query: bool,
    chunk_softmax: bool,
}

impl SplitSchedule {
    fn admits_q8_history(self, chunk: usize) -> bool {
        self.group == 6 && self.fused_qkv && self.cache_query
            && self.striped_kv && self.chunk_softmax && chunk == Q1_HISTORY_PAGE as usize
    }

    fn validate_chunk(self, rows: usize) -> Result<(), String> {
        if self.striped_kv && !self.chunk_softmax {
            return Err("q1_striped_kv_requires_chunk_softmax".into());
        }
        if self.chunk_softmax && (self.group != 6 || !matches!(rows, 64 | 128)) {
            return Err("q1_chunk_softmax_requires_group6_and_64_or_128_sources".into());
        }
        Ok(())
    }

    fn select(architecture: &str, group: Option<u32>, register_merge: bool) -> Self {
        if !decode_split_source_attention_architecture_admitted(architecture)
            || (Q1_FULL_BLOCK_HEADS, Q1_FULL_BLOCK_KV_HEADS, Q1_FULL_BLOCK_HEAD_DIM) != (24, 4, 256)
        {
            return Self::default();
        }
        Self { group: group.filter(|v| matches!(v, 1 | 2 | 3 | 6)).unwrap_or(0), register_merge, ..Self::default() }
    }

    fn from_env(architecture: &str) -> Self {
        let mut plan = Self::select(architecture,
            std::env::var("LOKAI_Q1_DECODE_SPLIT_GROUP").ok().and_then(|s| s.parse().ok()),
            std::env::var("LOKAI_Q1_DECODE_REGISTER_MERGE").as_deref() == Ok("1"));
        plan.warp_merge = plan.register_merge && std::env::var("LOKAI_Q1_DECODE_WARP_MERGE").as_deref() == Ok("1");
        plan.cache_query = plan.group > 0 && std::env::var("LOKAI_Q1_DECODE_CACHE_QUERY").as_deref() == Ok("1");
        plan.fused_qkv = plan.group > 0
            && std::env::var("LOKAI_Q1_DECODE_FUSED_QKV").as_deref() == Ok("1");
        plan.chunk_softmax = plan.group == 6
            && std::env::var("LOKAI_Q1_DECODE_CHUNK_SOFTMAX").as_deref() == Ok("1");
        plan.striped_kv = plan.chunk_softmax
            && std::env::var("LOKAI_Q1_DECODE_STRIPED_KV").as_deref() == Ok("1");
        plan
    }

    fn heads_per_cta(self) -> u64 {
        u64::from(self.group.max(1))
    }
}

fn compile_full_attention_ptx(architecture: &str, schedule: SplitSchedule) -> Result<Vec<u8>, String> {
    let options = [
        CString::new(format!("-DLOKAI_Q1_GROUP={}",schedule.group)).unwrap(),
        CString::new(format!("-DLOKAI_Q1_WARP_MERGE={}",u8::from(schedule.warp_merge))).unwrap(),
        CString::new(format!("-DLOKAI_Q1_CACHE_QUERY={}",u8::from(schedule.cache_query))).unwrap(),
        CString::new(format!("-DLOKAI_Q1_CHUNK_SOFTMAX={}",u8::from(schedule.chunk_softmax))).unwrap(),
        CString::new(format!("-DLOKAI_Q1_STRIPED_KV={}",u8::from(schedule.striped_kv))).unwrap(),
        CString::new(format!("-DLOKAI_Q1_REGISTER_MERGE={}",u8::from(schedule.register_merge))).unwrap(),
        CString::new("--std=c++14").unwrap(),
        CString::new(format!("--gpu-architecture={architecture}")).unwrap(),
        CString::new("--fmad=false").unwrap(),
        CString::new("--prec-div=true").unwrap(),
        CString::new("--prec-sqrt=true").unwrap(),
    ];
    let option_bytes = options
        .iter()
        .map(|option| option.as_bytes())
        .collect::<Vec<_>>();
    if let Some(ptx) = crate::nvrtc_ptx_cache::read(
        "q1_full_attention_runtime_v1",
        FULL_ATTENTION_SOURCE.as_bytes(),
        &option_bytes,
    )? {
        return Ok(ptx);
    }
    let api = nvrtc_api()?;
    let source = CString::new(FULL_ATTENTION_SOURCE).map_err(|error| error.to_string())?;
    let name = CString::new("lokai_q1_full_attention_runtime.cu").unwrap();
    let option_pointers = options
        .iter()
        .map(|value| value.as_ptr())
        .collect::<Vec<_>>();
    let mut program = std::ptr::null_mut();
    let status = unsafe {
        (api.create_program)(
            &mut program,
            source.as_ptr(),
            name.as_ptr(),
            0,
            std::ptr::null(),
            std::ptr::null(),
        )
    };
    if status != 0 || program.is_null() {
        return Err(format!("q1_full_attention_nvrtc_create:{status}"));
    }
    let result = (|| {
        let status = unsafe {
            (api.compile_program)(
                program,
                option_pointers.len() as i32,
                option_pointers.as_ptr(),
            )
        };
        if status != 0 {
            return Err(format!(
                "q1_full_attention_nvrtc_compile:{status}:{}",
                nvrtc_log(api, program)
            ));
        }
        let mut size = 0usize;
        if unsafe { (api.get_ptx_size)(program, &mut size) } != 0 || size == 0 {
            return Err("q1_full_attention_nvrtc_ptx_size".into());
        }
        let mut ptx = vec![0u8; size];
        if unsafe { (api.get_ptx)(program, ptx.as_mut_ptr().cast()) } != 0 {
            return Err("q1_full_attention_nvrtc_ptx".into());
        }
        crate::nvrtc_ptx_cache::write(
            "q1_full_attention_runtime_v1",
            FULL_ATTENTION_SOURCE.as_bytes(),
            &option_bytes,
            &ptx,
        )?;
        Ok(ptx)
    })();
    unsafe {
        let _ = (api.destroy_program)(&mut program);
    }
    result
}

fn nvrtc_log(api: NvrtcApi, program: NvrtcProgram) -> String {
    let mut size = 0usize;
    if unsafe { (api.get_log_size)(program, &mut size) } != 0 || size == 0 {
        return "no_log".into();
    }
    let mut bytes = vec![0u8; size];
    if unsafe { (api.get_log)(program, bytes.as_mut_ptr().cast()) } != 0 {
        return "log_read_failed".into();
    }
    String::from_utf8_lossy(&bytes)
        .trim_matches('\0')
        .to_string()
}

fn source_selection() -> Result<&'static SourceSelection, String> {
    SOURCE_SELECTION
        .get_or_init(resolve_source_selection)
        .as_ref()
        .map_err(Clone::clone)
}

fn resolve_source_selection() -> Result<SourceSelection, String> {
    let path = std::env::var("LOKAI_ENGINE_CUDA_Q1_Q8_FFN_SOURCE_PACK_PATH")
        .unwrap_or_default()
        .trim()
        .to_owned();
    let expected = std::env::var("LOKAI_ENGINE_CUDA_Q1_Q8_FFN_SOURCE_PACK_SHA256")
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase();
    if path.is_empty() {
        if !expected.is_empty() {
            return Err("q1_q8_source_pack_path_required".into());
        }
        validate_projection_source_capabilities(SOURCE)?;
        return Ok(SourceSelection {
            source: SOURCE.to_owned(),
            source_sha256: format!("{:x}", Sha256::digest(SOURCE.as_bytes())),
            origin: "backend_bundled_nvrtc",
            artifact_sha256: None,
        });
    }
    if expected.len() != 64 || !expected.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err("q1_q8_source_pack_sha256_required".into());
    }
    let path = PathBuf::from(path);
    if !path.is_absolute() || !path.is_file() {
        return Err("q1_q8_source_pack_existing_absolute_file_required".into());
    }
    let artifact =
        std::fs::read(path).map_err(|error| format!("q1_q8_source_pack_read:{error}"))?;
    let actual = crate::q1_q8_ffn_source_pack::sha256_hex(&artifact);
    if actual != expected {
        return Err(format!(
            "q1_q8_source_pack_sha256_mismatch:{actual}!={expected}"
        ));
    }
    let pack = crate::q1_q8_ffn_source_pack::decode_q1_q8_ffn_source_pack(&artifact)
        .map_err(|error| format!("q1_q8_source_pack_invalid:{error}"))?;
    validate_projection_source_capabilities(&pack.source)?;
    Ok(SourceSelection {
        source_sha256: crate::q1_q8_ffn_source_pack::sha256_hex(pack.source.as_bytes()),
        source: pack.source,
        origin: "backend_source_pack_nvrtc",
        artifact_sha256: Some(actual),
    })
}

fn validate_projection_source_capabilities(source: &str) -> Result<(), String> {
    for symbol in REQUIRED_PROJECTION_SOURCE_SYMBOLS {
        if !source.contains(symbol) {
            return Err(format!("q1_q8_source_capability_missing:{symbol}"));
        }
    }
    if !source.contains("q1_output_head_top2_stage_f32") {
        return Err("q1_q8_source_capability_missing:q1_output_head_top2_stage_f32".into());
    }
    Ok(())
}

fn device_identity(driver: DriverApi) -> Result<(usize, i32, i32), String> {
    let mut context = std::ptr::null_mut();
    let mut device = 0;
    let mut major = 0;
    let mut minor = 0;
    if unsafe { (driver.ctx_get_current)(&mut context) } != 0
        || context.is_null()
        || unsafe { (driver.ctx_get_device)(&mut device) } != 0
        || unsafe { (driver.compute_capability)(&mut major, &mut minor, device) } != 0
    {
        return Err("q1_q8_device_identity".into());
    }
    Ok((context as usize, major, minor))
}

fn driver_api() -> Result<DriverApi, String> {
    DRIVER.get_or_init(load_driver_api).clone()
}

fn runtime_api() -> Result<RuntimeApi, String> {
    RUNTIME.get_or_init(load_runtime_api).clone()
}

fn nvrtc_api() -> Result<NvrtcApi, String> {
    NVRTC.get_or_init(load_nvrtc_api).clone()
}

fn load_driver_api() -> Result<DriverApi, String> {
    let handle = open_first(&["libcuda.so.1", "libcuda.so"])?;
    unsafe {
        Ok(DriverApi {
            _handle: handle,
            ctx_get_current: symbol(handle, "cuCtxGetCurrent")?,
            ctx_get_device: symbol(handle, "cuCtxGetDevice")?,
            compute_capability: symbol(handle, "cuDeviceComputeCapability")?,
            module_load_data: symbol(handle, "cuModuleLoadData")?,
            module_get_function: symbol(handle, "cuModuleGetFunction")?,
            launch_kernel: symbol(handle, "cuLaunchKernel")?,
            device_get_attribute: symbol(handle, "cuDeviceGetAttribute")?,
            occupancy_max_active_blocks_per_multiprocessor: symbol(
                handle,
                "cuOccupancyMaxActiveBlocksPerMultiprocessor",
            )?,
            launch_cooperative_kernel: symbol(handle, "cuLaunchCooperativeKernel")?,
            stream_synchronize: symbol(handle, "cuStreamSynchronize")?,
            stream_wait_event: symbol(handle, "cuStreamWaitEvent")?,
            event_record: symbol(handle, "cuEventRecord")?,
        })
    }
}

fn load_runtime_api() -> Result<RuntimeApi, String> {
    let handle = open_first(&[
        "libcudart.so.13",
        "libcudart.so.12",
        "libcudart.so.11.0",
        "libcudart.so",
    ])?;
    unsafe {
        Ok(RuntimeApi {
            _handle: handle,
            malloc: symbol(handle, "cudaMalloc")?,
            free: symbol(handle, "cudaFree")?,
            memcpy: symbol(handle, "cudaMemcpy")?,
            memset_async: symbol(handle, "cudaMemsetAsync")?,
            event_create_with_flags: symbol(handle, "cudaEventCreateWithFlags")?,
            event_destroy: symbol(handle, "cudaEventDestroy")?,
            event_record: symbol(handle, "cudaEventRecord")?,
            event_query: symbol(handle, "cudaEventQuery")?,
            event_elapsed_time: symbol(handle, "cudaEventElapsedTime")?,
        })
    }
}

fn load_nvrtc_api() -> Result<NvrtcApi, String> {
    let handle = open_first(&["libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so"])?;
    unsafe {
        Ok(NvrtcApi {
            _handle: handle,
            create_program: symbol(handle, "nvrtcCreateProgram")?,
            compile_program: symbol(handle, "nvrtcCompileProgram")?,
            get_ptx_size: symbol(handle, "nvrtcGetPTXSize")?,
            get_ptx: symbol(handle, "nvrtcGetPTX")?,
            get_log_size: symbol(handle, "nvrtcGetProgramLogSize")?,
            get_log: symbol(handle, "nvrtcGetProgramLog")?,
            destroy_program: symbol(handle, "nvrtcDestroyProgram")?,
        })
    }
}

fn open_first(names: &[&str]) -> Result<usize, String> {
    let mut candidates = names
        .iter()
        .map(|name| PathBuf::from(name))
        .collect::<Vec<_>>();
    for directory in crate::qwen35_block_tail_runtime::cuda_library_search_directories() {
        for name in names {
            candidates.push(directory.join(name));
        }
    }
    let mut seen = HashSet::new();
    let mut failures = Vec::new();
    for candidate in candidates {
        let name = candidate.to_string_lossy().into_owned();
        if !seen.insert(name.clone()) {
            continue;
        }
        let c_name = CString::new(name.as_str()).map_err(|error| error.to_string())?;
        let handle = unsafe { libc::dlopen(c_name.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if !handle.is_null() {
            return Ok(handle as usize);
        }
        failures.push(format!("{name}:{}", dlerror_text()));
    }
    Err(format!(
        "q1_q8_cuda_library_load_failed:{}",
        failures
            .into_iter()
            .rev()
            .take(8)
            .collect::<Vec<_>>()
            .join("|")
    ))
}

unsafe fn symbol<T: Copy>(handle: usize, name: &str) -> Result<T, String> {
    let name = CString::new(name).map_err(|error| error.to_string())?;
    libc::dlerror();
    let pointer = libc::dlsym(handle as *mut c_void, name.as_ptr());
    if pointer.is_null() {
        return Err(format!(
            "q1_q8_cuda_symbol_missing:{}:{}",
            name.to_string_lossy(),
            dlerror_text()
        ));
    }
    Ok(std::mem::transmute_copy::<*mut c_void, T>(&pointer))
}

fn dlerror_text() -> String {
    let pointer = unsafe { libc::dlerror() };
    if pointer.is_null() {
        return "unknown_dlerror".into();
    }
    unsafe { CStr::from_ptr(pointer) }
        .to_string_lossy()
        .into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segmented_prompt_attention_is_admitted_only_on_qualified_sm86() {
        assert!(prompt_segmented_full_attention_gqa2_architecture_admitted(
            "compute_86"
        ));
        for architecture in [
            "compute_61",
            "compute_75",
            "compute_80",
            "compute_89",
            "sm_86",
        ] {
            assert!(
                !prompt_segmented_full_attention_gqa2_architecture_admitted(architecture),
                "unexpected prompt-attention admission for {architecture}"
            );
        }
        assert!(!prompt_segmented_full_attention_gqa2_context_admitted(0));
        assert!(!prompt_segmented_full_attention_gqa2_context_admitted(
            1_024
        ));
        assert!(prompt_segmented_full_attention_gqa2_context_admitted(1_025));
        assert!(prompt_segmented_full_attention_gqa2_context_admitted(8_192));
    }

    #[test]
    fn segmented_decode_attention_is_shape_and_sm86_scoped() {
        assert!(decode_segmented_full_attention_gqa2_architecture_admitted(
            "compute_86"
        ));
        for architecture in [
            "compute_61",
            "compute_75",
            "compute_80",
            "compute_89",
            "sm_86",
        ] {
            assert!(
                !decode_segmented_full_attention_gqa2_architecture_admitted(architecture),
                "unexpected decode-attention admission for {architecture}"
            );
        }
        assert!(!decode_segmented_full_attention_gqa2_context_admitted(255));
        assert!(decode_segmented_full_attention_gqa2_context_admitted(256));
        assert!(decode_segmented_full_attention_gqa2_context_admitted(8_192));
        assert!(!decode_segmented_full_attention_gqa2_context_admitted(
            8_193
        ));
    }

    #[test]
    fn receipt_excludes_prior_requests_and_other_threads() {
        let start = SubmissionCounts::snapshot();
        SubmissionCounts::record(|c| { c.split_blocks += 4; c.q8_head_steps += 3; c.quad_head_steps += 2; c.group = 3; c.chunk_rows = 128; });
        let a = SubmissionCounts::snapshot();
        assert_eq!(a.since(start)["split_blocks"], 4);
        assert_eq!(a.since(start)["query_group"], 3);
        assert_eq!(a.since(start)["q8_head_steps"], 3);
        assert_eq!(a.since(start)["quad_head_steps"], 2);
        std::thread::spawn(|| SubmissionCounts::record(|c| c.projections += 1000)).join().unwrap();
        SubmissionCounts::record(|c| c.projections += 7);
        let b = SubmissionCounts::snapshot().since(a);
        assert_eq!(b["bf16_projections"], 7);
        assert_eq!(b["split_blocks"], 0);
        assert_eq!(b["q8_head_steps"], 0);
        assert_eq!(b["quad_head_steps"], 0);
        assert!(b.get("query_group").is_none());
    }

    #[test]
    fn append_windows_preserve_every_unsealed_row() {
        for (before, expected) in [
            (0, 8192), (8192, 8192), (8193, 8191), (8319, 8065),
            (8320, 8192), (16383, 8065), (253951, 8065),
        ] {
            assert_eq!(q8_append_window(before, 8192), expected);
        }
        for before in 0..Q1_FULL_BLOCK_MAX_TILED_ROWS {
            let available = (Q1_FULL_BLOCK_MAX_TILED_ROWS - before) as usize;
            let batch = available.min(Q1_FULL_BLOCK_MAX_QUALIFIED_ROWS as usize);
            let n = q8_append_window(before, batch);
            assert!(n > 0 && n <= batch);
            let prefix = u64::from(sealed_q8_rows(before));
            assert_eq!(prefix % 128, 0);
            assert!(before + n as u64 - prefix <= u64::from(Q1_RING_ROWS));
            let left = batch - n;
            assert_eq!(q8_append_window(before + n as u64, left), left);
        }
    }

    #[test]
    fn first_q8_page_starts_before_the_bf16_ring_wraps() {
        let first = u64::from(Q1_EXACT_TAIL + Q1_HISTORY_PAGE);
        assert!(first <= u64::from(Q1_RING_ROWS));
        assert_eq!(sealed_q8_rows(first - 1), 0);
        assert_eq!(sealed_q8_rows(first), Q1_HISTORY_PAGE);
        assert_eq!(sealed_q8_rows(first + 1), Q1_HISTORY_PAGE);
    }

    #[test]
    fn history_schedule_requires_the_matching_dot_product_geometry() {
        let s = SplitSchedule {
            fused_qkv: true, cache_query: true, striped_kv: true, chunk_softmax: true, group: 6,
            ..SplitSchedule::default()
        };
        assert!(s.admits_q8_history(128));
        assert!(!s.admits_q8_history(64));
        assert!(!s.admits_q8_history(256));
        for invalid in [
            SplitSchedule { group: 3, ..s }, SplitSchedule { fused_qkv: false, ..s },
            SplitSchedule { striped_kv: false, ..s }, SplitSchedule { chunk_softmax: false, ..s },
            SplitSchedule { cache_query: false, ..s },
        ] {
            assert!(!invalid.admits_q8_history(128));
        }
    }

    #[test]
    fn split_schedule_only_groups_queries_of_a_single_kv_head() {
        for g in [1,2,3,6] {
            let s = SplitSchedule::select("compute_86",Some(g),true);
            assert_eq!(s.heads_per_cta(), u64::from(g));
            assert_eq!((Q1_FULL_BLOCK_HEADS / Q1_FULL_BLOCK_KV_HEADS) % s.heads_per_cta(),0);
            assert!(s.register_merge);
        }
        for g in [0,4,5,7,12,u32::MAX] {
            assert_eq!(SplitSchedule::select("compute_86",Some(g),false), SplitSchedule::default());
        }
        assert_eq!(SplitSchedule::select("compute_80",Some(6),true),SplitSchedule::default());
    }

    #[test]
    fn paired_values_follow_live_grid_and_storage_not_context_capacity() {
        let plan = PairedDecode { function: 1, min_blocks: 82 * 40 };
        assert!(!plan.eligible(true, 128, 4 * 452, 4, 8));
        assert!(!plan.eligible(true, 128, 82 * 40 - 1, 4, 8));
        assert!(plan.eligible(true, 128, 82 * 40, 4, 8));
        assert!(plan.eligible(true, 128, 4 * 999, 4, 8));
        assert!(!plan.eligible(false, 128, 4 * 999, 4, 8));
        assert!(!plan.eligible(true, 64, 4 * 999, 4, 8));
        assert!(!plan.eligible(true, 128, 4 * 999, 2, 8));
        assert!(!plan.eligible(true, 128, 4 * 999, 4, 4));
    }

    #[test]
    fn striped_kv_requires_a_whole_valid_kv_group() {
        let mut s = SplitSchedule::select("compute_86", Some(6), true);
        s.striped_kv = true;
        assert!(s.validate_chunk(128).is_err());
        s.chunk_softmax = true;
        assert!(s.validate_chunk(128).is_ok());
        s.group = 3;
        assert!(s.validate_chunk(128).is_err());
    }

    #[test]
    fn chunk_softmax_bounds_are_checked_before_launch() {
        let mut plan = SplitSchedule::select("compute_86", Some(6), true);
        assert!(plan.validate_chunk(512).is_ok());
        plan.chunk_softmax = true;
        for rows in [64, 128] {
            assert!(plan.validate_chunk(rows).is_ok());
        }
        for rows in [0, 129, 256, 512] {
            assert!(plan.validate_chunk(rows).is_err());
        }
        plan.group = 3;
        assert!(plan.validate_chunk(128).is_err());
    }

    #[test]
    fn split_source_decode_attention_is_shape_and_sm86_scoped() {
        assert!(decode_split_source_attention_architecture_admitted(
            "compute_86"
        ));
        for architecture in [
            "compute_61",
            "compute_75",
            "compute_80",
            "compute_89",
            "sm_86",
        ] {
            assert!(
                !decode_split_source_attention_architecture_admitted(architecture),
                "unexpected split-source admission for {architecture}"
            );
        }
        assert!(!decode_split_source_attention_context_admitted(255));
        assert!(decode_split_source_attention_context_admitted(256));
        assert!(decode_split_source_attention_context_admitted(8_192));
        assert!(decode_split_source_attention_context_admitted(8_193));
        assert!(decode_split_source_attention_context_admitted(65_536));
        assert!(!decode_split_source_attention_context_admitted(65_537));
        assert_eq!(DECODE_SPLIT_SOURCE_ATTENTION_MAX_CHUNKS, 4_096);
        assert_eq!(q1_causal_tile_rows(131_072), 256);
        assert_eq!(q1_causal_tile_rows(131_073), 128);
        assert_eq!(q1_causal_tile_rows(262_144), 128);
        assert_eq!(split_source_bytes(split_workspace_chunks(1).unwrap()), 1_609_728);
        assert_eq!(split_source_bytes(split_workspace_chunks(512).unwrap()), 12_705_792);
        assert_eq!(split_workspace_chunks(513).unwrap(), 1_024);
        assert!(split_workspace_chunks(0).is_err());
        assert_eq!(split_workspace_chunks(2049).unwrap(), 4096);
        assert!(split_workspace_chunks(4097).is_err());
        assert!(decode_dynamic_attention_policy_admitted(0));
        assert!(decode_dynamic_attention_policy_admitted(
            Q1_TOKEN_BODY_EXECUTION_POLICY_LINEAR_GRAPH
        ));
        assert!(!decode_dynamic_attention_policy_admitted(
            Q1_TOKEN_BODY_EXECUTION_POLICY_WHOLE_GRAPH
        ));
        assert!(!decode_dynamic_attention_policy_admitted(
            Q1_TOKEN_BODY_EXECUTION_POLICY_MASK
        ));
    }

    #[test]
    fn recurrent_decode_column_layout_matches_linear_contract() {
        assert!(SOURCE.contains("q1_linear_recurrent_decode_column_f32"));
        assert_eq!((Q1_LINEAR_NUM_K_HEADS, Q1_LINEAR_NUM_V_HEADS), (16, 48));
        assert_eq!((Q1_LINEAR_HEAD_K_DIM, Q1_LINEAR_HEAD_V_DIM), (128, 128));
    }

    #[test]
    fn recurrent_candidates_are_bound_to_strict_linear_module_slots() {
        assert_eq!(
            STRICT_LINEAR_RECURRENT_CANDIDATES,
            [
                (45, "q1_linear_recurrent_cached_shared_qk_f32"),
                (46, "q1_linear_recurrent_cached_shared_q_f32"),
                (47, "q1_linear_recurrent_cached_shared_k_f32"),
                (49, "q1_linear_recurrent_cached_shared_qk_update_output_f32"),
                (
                    54,
                    "q1_linear_recurrent_cached_shared_qk_update_output_parallel_state_f32",
                ),
                (
                    51,
                    "q1_linear_recurrent_cached_shared_qk_update_output_cooperative_split64_f32",
                ),
                (
                    52,
                    "q1_linear_recurrent_cached_shared_qk_update_output_rendezvous_split64_f32",
                ),
            ]
        );
    }

    #[test]
    fn wide_norm_requires_both_kernels_and_the_pb1_width() {
        assert_eq!(q8_norm_threads(false, 5_120, SOURCE), 256);
        assert_eq!(q8_norm_threads(true, 4_096, SOURCE), 256);
        for missing in [
            "q1_token_input_rmsnorm_q8_wide_f32",
            "q1_residual_rmsnorm_pair_inplace_q8_wide_f32",
        ] {
            assert_eq!(q8_norm_threads(true, 5_120, &SOURCE.replace(missing, "")), 256);
        }
        assert_eq!(q8_norm_threads(true, 5_120, SOURCE), 1_024);
    }

    #[test]
    fn linear_attention_activation_stream_policy_admits_only_owned_or_clean_idle_state() {
        assert!(linear_attention_activation_stream_policy(41, 41, true, true).unwrap());
        assert!(!linear_attention_activation_stream_policy(0, 41, false, false).unwrap());
        assert_eq!(
            linear_attention_activation_stream_policy(42, 41, false, false).unwrap_err(),
            "q1_linear_attention_activation_stream_changed"
        );
        assert_eq!(
            linear_attention_activation_stream_policy(0, 41, true, false).unwrap_err(),
            "q1_linear_attention_activation_idle_state_inconsistent"
        );
        assert_eq!(
            linear_attention_activation_stream_policy(0, 41, false, true).unwrap_err(),
            "q1_linear_attention_activation_idle_state_inconsistent"
        );
        assert_eq!(
            linear_attention_activation_stream_policy(0, 0, false, false).unwrap_err(),
            "q1_linear_attention_activation_contract"
        );
    }

    #[test]
    fn row_set_scratch_keeps_each_live_microtile_disjoint() {
        let maximum = crate::q1_row_set_body_contract::Q1_ROW_SET_BODY_MAX_ROWS as usize;
        for width in [2usize, 4] {
            for first in (0..maximum).step_by(width) {
                let offsets = (first..first + width)
                    .map(|row| row_set_q8_scratch_offset(row).unwrap())
                    .collect::<std::collections::BTreeSet<_>>();
                assert_eq!(offsets.len(), width);
                assert!(offsets
                    .iter()
                    .all(|offset| offset + ROW_SET_Q8_SCRATCH_STRIDE <= ROW_SET_Q8_SCRATCH_BYTES));
            }
        }
        assert!(row_set_q8_scratch_offset(maximum).is_err());
        if cfg!(feature = "q1-wide-row-set") {
            assert_eq!(ROW_SET_Q8_SCRATCH_BYTES, 4 * ROW_SET_Q8_SCRATCH_STRIDE);
            assert_eq!(row_set_q8_scratch_offset(0), row_set_q8_scratch_offset(4));
        }
    }

    #[test]
    fn full_attention_slots_exclude_token_input_norm() {
        let mut functions = [0usize; 65];
        functions[10] = 1;
        assert_eq!(full_attention_function_count(&functions), 0);
        for slot in FULL_ATTENTION_FUNCTION_SLOTS {
            functions[slot] = 1;
        }
        assert_eq!(full_attention_function_count(&functions), FULL_ATTENTION_FUNCTION_SLOTS.len());
    }

    #[test]
    fn flattened_grouped_projection_packs_disjoint_attention_rows() {
        let (grid_x, grid_z, logical, rectangular) =
            grouped_projection_launch_geometry(&[10_240, 6_144, 48, 48], true).unwrap();
        assert_eq!((grid_x, grid_z), (2_060, 1));
        assert_eq!(logical, 16_480);
        assert_eq!(rectangular, 40_960);
        assert_eq!(rectangular - logical, 24_480);

        let (grid_x, grid_z, logical, rectangular) =
            grouped_projection_launch_geometry(&[6_144, 1_024, 1_024], true).unwrap();
        assert_eq!((grid_x, grid_z), (1_024, 1));
        assert_eq!(logical, 8_192);
        assert_eq!(rectangular, 18_432);
        assert_eq!(rectangular - logical, 10_240);

        let (grid_x, grid_z, _, _) =
            grouped_projection_launch_geometry(&[10_240, 6_144, 48, 48], false).unwrap();
        assert_eq!((grid_x, grid_z), (1_280, 4));
    }

    #[test]
    fn quad_head_requires_complete_groups_and_the_original_stage_geometry() {
        assert!(include_str!("q1_q8_ffn_runtime.cu").contains(QUAD_HEAD_KERNEL));
        assert!(quad_head_shape(248_320, 5_120, 1_024));
        assert!(quad_head_shape(32, 5_120, 1_024));
        assert!(!quad_head_shape(0, 5_120, 1_024));
        assert!(!quad_head_shape(248_319, 5_120, 1_024));
        assert!(!quad_head_shape(248_320, 5_120, 256));
        assert!(!quad_head_shape(248_320, 4_096, 1_024));
    }

    #[test]
    fn warp_projection_only_accepts_the_exact_output_shape() {
        for name in WARP_PROJECTION_KERNELS {
            assert!(SOURCE.contains(name));
        }
        assert!(warp_projection_output_shape(&[0], &[5_120], 1, 6_144));
        assert!(!warp_projection_output_shape(&[1], &[5_120], 1, 6_144));
        assert!(!warp_projection_output_shape(&[0], &[5_119], 1, 6_144));
        assert!(!warp_projection_output_shape(&[0], &[5_120], 1, 5_120));
        assert!(!warp_projection_output_shape(&[0], &[5_120], 2, 6_144));
    }

    #[test]
    fn static_attention_input_admits_only_the_two_exact_even_boundary_shapes() {
        assert_eq!(
            static_attention_input_plan(
                &[0, 10_240, 16_384, 16_432],
                &[10_240, 6_144, 48, 48],
                4,
                5_120,
            )
            .unwrap(),
            (57, 16_480, true)
        );
        assert_eq!(
            static_attention_input_plan(&[0, 12_288, 13_312], &[12_288, 1_024, 1_024], 3, 5_120,)
                .unwrap(),
            (58, 14_336, false)
        );
        assert_eq!(
            static_attention_input_plan(&[0, 12_288], &[12_288, 2_048], 2, 5_120).unwrap_err(),
            "q1_q8_static_attention_input_unqualified_geometry"
        );
        assert_eq!(
            static_attention_input_plan(&[0, 10_240], &[10_240], 1, 5_120).unwrap_err(),
            "q1_q8_static_attention_input_shape"
        );
    }

    #[test]
    fn bundled_source_identity_and_scratch_contract_are_stable() {
        let selection = resolve_source_selection().unwrap();
        assert_eq!(selection.origin, "backend_bundled_nvrtc");
        assert_eq!(selection.source_sha256.len(), 64);
        assert!(selection.source.contains("q1_q8_pair_dot"));
        assert!(selection.source.contains("q1_q8_grouped_projection"));
        assert!(selection
            .source
            .contains("q1_q8_grouped_projection_flattened"));
        assert!(selection
            .source
            .contains("q1_grouped_projection_flattened_f32"));
        assert!(selection
            .source
            .contains("q1_grouped_projection_flattened_row_pair_f32"));
        assert!(selection
            .source
            .contains("q1_prompt_attention_output_tile8_cols6144_f32"));
        assert!(selection.source.contains(
            "q1_q8_grouped_projection_chunked_k4_row_pair_packed_factors_vector_activation_occupancy10"
        ));
        assert!(selection
            .source
            .contains("q1_q8_static_linear_attention_input_row_pair_occupancy12"));
        assert!(selection
            .source
            .contains("q1_q8_static_full_attention_input_row_pair_occupancy12"));
        assert!(selection
            .source
            .contains("q1_q8_pair_split_k4_packed_factors_vector_activation_occupancy12"));
        assert!(selection.source.contains(
            "q1_linear_recurrent_cached_shared_qk_update_output_cooperative_split64_f32"
        ));
        assert!(selection
            .source
            .contains("q1_linear_recurrent_cached_shared_qk_update_output_parallel_state_f32"));
        assert!(selection
            .source
            .contains("q1_linear_recurrent_cached_shared_qk_update_output_rendezvous_split64_f32"));
        assert!(selection.source.contains("q1_token_input_rmsnorm_f32"));
        assert!(selection.source.contains("q1_token_input_rmsnorm_q8_f32"));
        assert!(selection.source.contains("q1_output_head_reset_top2_f32"));
        assert!(selection.source.contains("q1_output_head_top2_stage_q8"));
        assert!(selection.source.contains("q1_output_head_top2_stage_f32"));
        assert!(selection
            .source
            .contains("q1_output_head_top2_finalize_f32"));
        assert!(selection
            .source
            .contains("q1_output_head_top2_finalize_exact_repair_f32"));
        assert_eq!(SCRATCH_BYTES, 158_848);
    }

    #[test]
    fn source_capability_validation_rejects_pre_token_execution_packs() {
        let error = validate_projection_source_capabilities(
            "q1_q8_quantize q1_q8_pair q1_q8_down q1_q8_grouped_projection",
        )
        .unwrap_err();
        assert!(error.starts_with("q1_q8_source_capability_missing:"));
    }

    fn token_body_fixture() -> (
        Vec<Q1TokenBodyBlockPlanV1>,
        Vec<Q1LinearBlockExecuteCallV1>,
        Vec<Q1FullBlockExecuteCallV1>,
        Q1TokenBodyExecuteCallV1,
    ) {
        let role_fingerprint = [9; 32];
        let stream = 77;
        let mut plan = Vec::with_capacity(64);
        let mut linear = Vec::with_capacity(48);
        let mut full = Vec::with_capacity(16);
        let mut current = 1_000u64;
        for block in 0..64u32 {
            let output = if current == 1_000 { 2_000 } else { 1_000 };
            let attention_input = 3_000 + block as u64;
            let gate = 100_000 + block as u64 * 200_000;
            let common_tail = [block as u8 + 1; 32];
            if block % 4 == 3 {
                let call_index = full.len() as u32;
                full.push(Q1FullBlockExecuteCallV1 {
                    abi_version: crate::q1_full_block_contract::Q1_FULL_BLOCK_COMPONENT_ABI_V1,
                    struct_size: size_of::<Q1FullBlockExecuteCallV1>() as u32,
                    block_ordinal: block,
                    reserved_u32: 0,
                    attention_payload_device_addresses: [10, 11, 12],
                    attention_output_payload_device_address: 13,
                    ffn_payload_device_addresses: [14, 15, 16],
                    attention_input_device_address: attention_input,
                    attention_core_output_device_address: 17,
                    residual_device_address: current,
                    post_attention_norm_device_address: 18,
                    mixer_after_device_address: 19,
                    ffn_input_device_address: 20,
                    gate_output_device_address: gate,
                    up_output_device_address: gate + 17_408 * 4,
                    output_device_address: output,
                    q_norm_device_address: 21,
                    k_norm_device_address: 22,
                    k_cache_device_address: 23 + block as u64,
                    v_cache_device_address: 100 + block as u64,
                    cache_rows_before: 31,
                    cache_capacity_rows: 256,
                    rope_theta: 10_000.0,
                    eps: 1.0e-6,
                    stream_address: stream,
                    role_plan_fingerprint_sha256: role_fingerprint,
                    tail_plan_fingerprint_sha256: common_tail,
                    reserved: [0; 8],
                });
                plan.push(Q1TokenBodyBlockPlanV1 {
                    block_ordinal: block,
                    block_kind: Q1_TOKEN_BODY_BLOCK_KIND_FULL,
                    call_index,
                    reserved_u32: 0,
                    attention_norm_device_address: 500 + block as u64,
                    current_device_address: current,
                    attention_input_device_address: attention_input,
                    reserved: [0; 4],
                });
            } else {
                let call_index = linear.len() as u32;
                linear.push(Q1LinearBlockExecuteCallV1 {
                    abi_version: crate::q1_linear_block_contract::Q1_LINEAR_BLOCK_COMPONENT_ABI_V1,
                    struct_size: size_of::<Q1LinearBlockExecuteCallV1>() as u32,
                    state_handle: block as u64 + 1,
                    block_ordinal: block,
                    reserved_u32: 0,
                    attention_payload_device_addresses: [10, 11, 12, 13],
                    ssm_out_payload_device_address: 14,
                    ffn_payload_device_addresses: [15, 16, 17],
                    attention_input_device_address: attention_input,
                    attention_core_output_device_address: 18,
                    residual_device_address: current,
                    post_attention_norm_device_address: 19,
                    mixer_after_device_address: 20,
                    ffn_input_device_address: 21,
                    gate_output_device_address: gate,
                    up_output_device_address: gate + 17_408 * 4,
                    output_device_address: output,
                    stream_address: stream,
                    role_plan_fingerprint_sha256: role_fingerprint,
                    tail_plan_fingerprint_sha256: common_tail,
                    reserved: [0; 8],
                });
                plan.push(Q1TokenBodyBlockPlanV1 {
                    block_ordinal: block,
                    block_kind: Q1_TOKEN_BODY_BLOCK_KIND_LINEAR,
                    call_index,
                    reserved_u32: 0,
                    attention_norm_device_address: 500 + block as u64,
                    current_device_address: current,
                    attention_input_device_address: attention_input,
                    reserved: [0; 4],
                });
            }
            current = output;
        }
        let call = Q1TokenBodyExecuteCallV1 {
            abi_version: crate::q1_token_body_contract::Q1_TOKEN_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<Q1TokenBodyExecuteCallV1>() as u32,
            block_plan_address: plan.as_ptr() as usize as u64,
            block_count: plan.len() as u64,
            linear_calls_address: linear.as_ptr() as usize as u64,
            linear_call_count: linear.len() as u64,
            full_calls_address: full.as_ptr() as usize as u64,
            full_call_count: full.len() as u64,
            stream_address: stream,
            cache_rows_before: 31,
            initial_hidden_device_address: 1_000,
            final_hidden_device_address: current,
            role_plan_fingerprint_sha256: role_fingerprint,
            token_plan_fingerprint_sha256: [8; 32],
            execution_policy_flags: Q1_TOKEN_BODY_EXECUTION_POLICY_LINEAR_GRAPH,
            reserved: [0; 7],
        };
        (plan, linear, full, call)
    }

    #[test]
    fn token_body_deep_validation_binds_all_blocks_and_hidden_transitions() {
        let (_plan, _linear, _full, call) = token_body_fixture();
        let (blocks, linear, full) = unsafe { validate_token_body_call(&call) }.unwrap();
        assert_eq!(blocks.len(), 64);
        assert_eq!(linear.len(), 48);
        assert_eq!(full.len(), 16);
    }

    #[test]
    fn token_body_rejects_unimplemented_policy_before_device_access() {
        let (_plan, _linear, _full, mut call) = token_body_fixture();
        call.execution_policy_flags = 1 << 17;
        assert!(call.is_well_formed());
        let error = unsafe { validate_token_body_call(&call) }.unwrap_err();
        assert_eq!(error, "q1_token_body_execution_policy_unsupported");
    }

    #[test]
    fn token_body_deep_validation_rejects_a_broken_hidden_chain() {
        let (mut plan, linear, full, mut call) = token_body_fixture();
        plan[17].current_device_address = 9_999;
        call.block_plan_address = plan.as_ptr() as usize as u64;
        call.linear_calls_address = linear.as_ptr() as usize as u64;
        call.full_calls_address = full.as_ptr() as usize as u64;
        let error = unsafe { validate_token_body_call(&call) }.unwrap_err();
        assert!(error.contains("q1_token_body_block_plan_invalid:17"));
    }
}
