//! Bundled Q4/Q8 body source; selection happens when the native function table binds.

use sha2::{Digest, Sha256};
use std::sync::OnceLock;

const BASE: &str = include_str!("../kernels/q4_q6_projection.cu");
const GATE_UP: &str = include_str!("../kernels/q4_gate_up_q8_projection.cu");
const FACTORS: &str = include_str!("../experiments/q4_ffn_packed_factors.cu");
const TILED: &str = include_str!("../experiments/q4_ffn_q8_tiled.cu");
const HALF: &str = include_str!("../kernels/q4_q8_half.cuh");
const ACTIVE_BATCH: &str = include_str!("../kernels/q4_batch_warp_active.cu");
const ACTIVE_TILED: &str = include_str!("../kernels/q4_q8_tiled_active.cu");
const PROMPT_TILED8: &str = include_str!("../kernels/q4_q8_prompt_tile8.cu");
const PROMPT_SHARED_TILE8: &str = include_str!("../kernels/q4_q8_prompt_shared_tile8.cu");
const PROMPT_SOURCE_ROW_TILE8: &str = include_str!("../kernels/q4_q8_prompt_source_row_tile8.cu");
const COOPERATIVE_FFN_ISLAND: &str = include_str!("../kernels/q4_q8_cooperative_ffn_island.cu");
const GATE_UP_OUTPUT_QUANT: &str = include_str!("../kernels/q4_q8_gate_up_output_quant.cu");
const PROMPT_VECTOR_TILE4: &str = include_str!("../kernels/q4_q8_prompt_vector_tile4.cu");
const PROMPT_ROW_PARALLEL4: &str = include_str!("../kernels/q4_q8_prompt_row_parallel4.cu");
const PROMPT_GATE_UP_ROLE_PARALLEL4: &str =
    include_str!("../kernels/q4_q8_prompt_gate_up_role_parallel4.cu");
const PB1_VECTOR_HEADERS: &str = include_str!("../kernels/q4_q8_pb1_vector_headers.cu");
const PB1_MULTIWARP_DOWN: &str = include_str!("../experiments/q4_ffn_q8_multiwarp_row.cu");
const PB1_MMVQ4X128_FFN: &str = include_str!("../experiments/q4_ffn_q8_mmvq4x128.cu");
const PB1_MMVQ4X128_GATE_ROWS2_SHARED: &str =
    include_str!("../experiments/q4_ffn_q8_mmvq4x128_gate_rows2_shared.cu");
const PB1_MMVQ8X256_FFN: &str = include_str!("../experiments/q4_ffn_q8_mmvq8x256.cu");
const PB1_MMVQ4X128_FFN_BROADCAST: &str =
    include_str!("../experiments/q4_ffn_q8_mmvq4x128_broadcast.cu");
const PB1_MMVQ4X128_FFN_FACTOR_SHARE: &str =
    include_str!("../experiments/q4_ffn_q8_mmvq4x128_factor_share.cu");
const PB1_MMVQ4X128_DOWN_ROW_PAIR: &str =
    include_str!("../experiments/q4_ffn_q8_mmvq4x128_down_row_pair.cu");
const PB1_MMVQ4X128_FFN_SEQUENTIAL_ROWS2: &str =
    include_str!("../experiments/q4_ffn_q8_mmvq4x128_sequential_rows2.cu");
const PB1_MMVQ4X128_FFN_INDEX32: &str =
    include_str!("../experiments/q4_ffn_q8_mmvq4x128_index32.cu");
const PB1_MMVQ4X128_MIXER: &str = include_str!("../experiments/q4_mixer_q8_mmvq4x128.cu");
const PB1_MMVQ4X128_MIXER_INDEX32: &str =
    include_str!("../experiments/q4_mixer_q8_mmvq4x128_index32.cu");
const PB1_MMVQ4X128_GROUPED_ATTENTION: &str =
    include_str!("../experiments/q4_attention_grouped_q8_mmvq4x128.cu");
const PB1_MMVQ4X128_BRANCHLESS_FACTORS: &str =
    include_str!("../experiments/q4_mmvq_branchless_factors.cu");
const PB1_MMVQ4X128_NARROW_HEADER: &str = include_str!("../experiments/q4_mmvq_narrow_header.cu");
const PB1_ROW_PAIR: &str = include_str!("../experiments/q4_ffn_q8_row_pair.cu");
const PB1_PRECOMPUTED_PARTIAL_SUMS: &str =
    include_str!("../experiments/q4_q8_precomputed_partial_sums.cu");
const PB1_COMPACT_PARTIAL_SUMS: &str = include_str!("../experiments/q4_q8_compact_partial_sums.cu");
const TOKEN_IO: &str = include_str!("q4_token_io_runtime.cu");
const BATCH_SYMBOL: &str = "lokai_mlf_q4_k_flat_linear_direct_batch_warp_tile4_f32";
const PB1_DIRECT_SYMBOL: &str = "lokai_mlf_q4_k_q8_1_flat_linear_direct_warp_row_f32";
const PB1_DOWN_RESIDUAL_SYMBOL: &str =
    "lokai_mlf_q4_k_q8_1_flat_linear_direct_warp_row_residual_f32";
const PB1_MULTIWARP4_DOWN_WRAPPER: &str = r#"
extern "C" __global__ void lokai_mlf_q4_k_q8_1_flat_linear_direct_warp_row_residual_f32(
    const signed char* q8, const float* q8_scales, const unsigned char* payload,
    const float* residual, float* out, unsigned long long batch,
    unsigned long long rows, unsigned long long cols, float alpha,
    float residual_scale
) {
    lokai_probe_q4_q8_multiwarp_row<false, true, 4>(
        q8, q8_scales, payload, 0, residual, out, batch, rows, cols, alpha, 0.0f,
        residual_scale
    );
}
"#;
const PB1_MULTIWARP4_FFN_WRAPPERS: &str = r#"
extern "C" __global__ void lokai_mlf_q4_k_q8_1_flat_linear_direct_warp_row_residual_f32(
    const signed char* q8, const float* q8_scales, const unsigned char* payload,
    const float* residual, float* out, unsigned long long batch,
    unsigned long long rows, unsigned long long cols, float alpha,
    float residual_scale
) {
    lokai_probe_q4_q8_multiwarp_row<false, true, 4>(
        q8, q8_scales, payload, 0, residual, out, batch, rows, cols, alpha, 0.0f,
        residual_scale
    );
}

extern "C" __global__ void lokai_mlf_q4_k_gate_up_silu_q8_1_dp4a_warp_row_f32(
    const signed char* q8, const float* q8_scales,
    const unsigned char* gate_payload, const unsigned char* up_payload,
    float* out, unsigned long long batch, unsigned long long rows,
    unsigned long long cols
) {
    lokai_probe_q4_q8_multiwarp_row<true, false, 4>(
        q8, q8_scales, gate_payload, up_payload, 0, out, batch, rows, cols,
        1.0f, 0.0f, 0.0f
    );
}
"#;
const Q8_QUANTIZE_SYMBOL: &str = "lokai_mlf_q8_1_quantize_f32";
const Q8_PARTIAL_SUMS_QUANTIZE_SYMBOL: &str = "lokai_probe_q8_1_quantize_f32_partial_sums";
const Q8_COMPACT_SUMS_QUANTIZE_SYMBOL: &str = "lokai_probe_q8_1_quantize_f32_compact_partial_sums";
const PB1_GATE_UP_SYMBOL: &str = "lokai_mlf_q4_k_gate_up_silu_q8_1_dp4a_warp_row_f32";
const PB1_ROW_PAIR_DIRECT_SYMBOL: &str = "lokai_probe_q4_k_q8_row_pair_f32";
const PB1_ROW_PAIR_RESIDUAL_SYMBOL: &str = "lokai_probe_q4_k_q8_row_pair_residual_f32";
const PB1_ROW_PAIR_GATE_UP_SYMBOL: &str = "lokai_probe_q4_k_gate_up_silu_q8_row_pair_f32";
const PB1_ROW_PAIR_SUMS_DIRECT_SYMBOL: &str = "lokai_probe_q4_k_q8_row_pair_partial_sums_f32";
const PB1_ROW_PAIR_SUMS_RESIDUAL_SYMBOL: &str =
    "lokai_probe_q4_k_q8_row_pair_partial_sums_residual_f32";
const PB1_ROW_PAIR_SUMS_GATE_UP_SYMBOL: &str =
    "lokai_probe_q4_k_gate_up_silu_q8_row_pair_partial_sums_f32";
const ALIASED_SYMBOLS: [&str; 6] = [
    "lokai_mlf_q4_k_gate_up_silu_q8_1_dp4a_warp_row_f32",
    "lokai_probe_q4_q8_tiled",
    "lokai_probe_q4_k_q8_tile1_f32",
    "lokai_probe_q4_k_q8_tile4_f32",
    "lokai_probe_q4_k_gate_up_silu_q8_tile1_f32",
    "lokai_probe_q4_k_gate_up_silu_q8_tile4_f32",
];
const FORWARD: &str = "__device__ __forceinline__ unsigned int lokai_probe_q4_factor_word(const unsigned char*, unsigned int);\n";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CudaQ4Q8BodyVariant {
    Reference,
    Optimized,
    Pb1VectorHeaders,
    Pb1VectorHeadersMultiwarpDown,
    Pb1VectorHeadersMultiwarpFfn4x128,
    Pb1VectorHeadersRowPair,
    Pb1VectorHeadersRowPairFfn,
    Pb1VectorHeadersRowPairQ8Sums,
    Pb1VectorHeadersMmvqFfn4x128,
    Pb1VectorHeadersMmvqFfnMixer4x128,
    Pb1VectorHeadersMmvqFfnMixerAttention4x128,
    Pb1VectorHeadersMmvqFfnMixerAttentionBroadcast4x128,
    Pb1VectorHeadersMmvqFfnMixerAttentionIndex32_4x128,
    Pb1VectorHeadersMmvqFfnMixerAttentionBranchlessFactors4x128,
    Pb1VectorHeadersMmvqFfnMixerAttentionNarrowHeaders4x128,
    Pb1VectorHeadersMmvqFfnMixerAttentionFastMath4x128,
    Pb1VectorHeadersMmvqFfnMixerAttentionFusedNormQ8_4x128,
    Pb1VectorHeadersMmvqFfnMixerAttentionQ8Sums4x128,
    Pb1VectorHeadersMmvqFfnMixerAttentionPromptTile8_4x128,
    Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4_4x128,
    Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8_4x128,
    Pb1VectorHeadersMmvqFfn8x256MixerAttentionPromptVectorTile4FusedNormQ8,
    Pb1VectorHeadersMmvqFfn2x64MixerAttentionPromptVectorTile4FusedNormQ8,
    Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8RecurrentUpdateOutput,
    Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8RecurrentSplit64,
    Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8CompactDownSums4x128,
    Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactors4x128,
    Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsHalfBroadcast4x128,
    Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsNarrowPairHeaders4x128,
    Pb1VectorHeadersMmvqFfnMixerAttentionPromptRowParallel4FusedNormQ8PairFactors4x128,
    Pb1VectorHeadersMmvqFfnMixerAttentionPromptGateUpRoleParallel4FusedNormQ8PairFactors4x128,
    Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8AllPairFactors4x128,
    Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsGate8x256Down4x128,
    Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8DecodePairFactors4x128,
    Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsDownRowPair4x128,
    Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsFusedFullAttention4x128,
    Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsSequentialRows2_4x128,
    Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsLaunchBounds14_4x128,
    Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsStreamingLoads4x128,
    Pb1VectorHeadersMmvqFfnMixerAttentionPromptSharedTile8FusedNormQ8PairFactors8x256,
    Pb1VectorHeadersMmvqFfnMixerAttentionPromptSourceRowTile8FusedNormQ8PairFactors2x64,
    Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsCooperativeFfn4x128,
    Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsGateUpOutputQ8_2x128,
    Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsDecodeNarrowHeaders4x128,
    Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsParallelState4x128,
}

impl CudaQ4Q8BodyVariant {
    pub const COUNT: usize = 45;

    pub const fn name(self) -> &'static str {
        match self {
            Self::Reference => "reference",
            Self::Optimized => "optimized",
            Self::Pb1VectorHeaders => "pb1_vector_headers",
            Self::Pb1VectorHeadersMultiwarpDown => "pb1_vector_headers_multiwarp_down",
            Self::Pb1VectorHeadersMultiwarpFfn4x128 => "pb1_vector_headers_multiwarp_ffn4x128",
            Self::Pb1VectorHeadersRowPair => "pb1_vector_headers_row_pair",
            Self::Pb1VectorHeadersRowPairFfn => "pb1_vector_headers_row_pair_ffn",
            Self::Pb1VectorHeadersRowPairQ8Sums => "pb1_vector_headers_row_pair_q8_sums",
            Self::Pb1VectorHeadersMmvqFfn4x128 => "pb1_vector_headers_mmvq_ffn4x128",
            Self::Pb1VectorHeadersMmvqFfnMixer4x128 => "pb1_vector_headers_mmvq_ffn_mixer4x128",
            Self::Pb1VectorHeadersMmvqFfnMixerAttention4x128 => {
                "pb1_vector_headers_mmvq_ffn_mixer_attention4x128"
            }
            Self::Pb1VectorHeadersMmvqFfnMixerAttentionBroadcast4x128 => {
                "pb1_vector_headers_mmvq_ffn_mixer_attention_broadcast4x128"
            }
            Self::Pb1VectorHeadersMmvqFfnMixerAttentionIndex32_4x128 => {
                "pb1_vector_headers_mmvq_ffn_mixer_attention_index32_4x128"
            }
            Self::Pb1VectorHeadersMmvqFfnMixerAttentionBranchlessFactors4x128 => {
                "pb1_vector_headers_mmvq_ffn_mixer_attention_branchless_factors4x128"
            }
            Self::Pb1VectorHeadersMmvqFfnMixerAttentionNarrowHeaders4x128 => {
                "pb1_vector_headers_mmvq_ffn_mixer_attention_narrow_headers4x128"
            }
            Self::Pb1VectorHeadersMmvqFfnMixerAttentionFastMath4x128 => {
                "pb1_vector_headers_mmvq_ffn_mixer_attention_fast_math4x128"
            }
            Self::Pb1VectorHeadersMmvqFfnMixerAttentionFusedNormQ8_4x128 => {
                "pb1_vector_headers_mmvq_ffn_mixer_attention_fused_norm_q8_4x128"
            }
            Self::Pb1VectorHeadersMmvqFfnMixerAttentionQ8Sums4x128 => {
                "pb1_vector_headers_mmvq_ffn_mixer_attention_q8_sums4x128"
            }
            Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptTile8_4x128 => {
                "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_tile8_4x128"
            }
            Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4_4x128 => {
                "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_4x128"
            }
            Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8_4x128 => {
                "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_4x128"
            }
            Self::Pb1VectorHeadersMmvqFfn8x256MixerAttentionPromptVectorTile4FusedNormQ8 => {
                "pb1_vector_headers_mmvq_ffn8x256_mixer_attention_prompt_vector_tile4_fused_norm_q8"
            }
            Self::Pb1VectorHeadersMmvqFfn2x64MixerAttentionPromptVectorTile4FusedNormQ8 => {
                "pb1_vector_headers_mmvq_ffn2x64_mixer_attention_prompt_vector_tile4_fused_norm_q8"
            }
            Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8RecurrentUpdateOutput => {
                "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_recurrent_update_output"
            }
            Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8RecurrentSplit64 => {
                "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_recurrent_split64"
            }
            Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8CompactDownSums4x128 => {
                "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_compact_down_sums4x128"
            }
            Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactors4x128 => {
                "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_pair_factors4x128"
            }
            Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsHalfBroadcast4x128 => {
                "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_pair_factors_half_broadcast4x128"
            }
            Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsNarrowPairHeaders4x128 => {
                "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_pair_factors_narrow_pair_headers4x128"
            }
            Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptRowParallel4FusedNormQ8PairFactors4x128 => {
                "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_row_parallel4_fused_norm_q8_pair_factors4x128"
            }
            Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptGateUpRoleParallel4FusedNormQ8PairFactors4x128 => {
                "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_gate_up_role_parallel4_fused_norm_q8_pair_factors4x128"
            }
            Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8AllPairFactors4x128 => {
                "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_all_pair_factors4x128"
            }
            Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsGate8x256Down4x128 => {
                "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_pair_factors_gate8x256_down4x128"
            }
            Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8DecodePairFactors4x128 => {
                "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_decode_pair_factors4x128"
            }
            Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsDownRowPair4x128 => {
                "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_pair_factors_down_row_pair4x128"
            }
            Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsFusedFullAttention4x128 => {
                "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_pair_factors_fused_full_attention4x128"
            }
            Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsSequentialRows2_4x128 => {
                "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_pair_factors_sequential_rows2_4x128"
            }
            Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsLaunchBounds14_4x128 => {
                "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_pair_factors_launch_bounds14_4x128"
            }
            Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsStreamingLoads4x128 => {
                "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_pair_factors_streaming_loads4x128"
            }
            Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptSharedTile8FusedNormQ8PairFactors8x256 => {
                "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_shared_tile8_fused_norm_q8_pair_factors8x256"
            }
            Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptSourceRowTile8FusedNormQ8PairFactors2x64 => {
                "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_source_row_tile8_fused_norm_q8_pair_factors2x64"
            }
            Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsCooperativeFfn4x128 => {
                "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_pair_factors_cooperative_ffn4x128"
            }
            Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsGateUpOutputQ8_2x128 => {
                "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_pair_factors_gate_up_output_q8_2x128"
            }
            Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsDecodeNarrowHeaders4x128 => {
                "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_pair_factors_decode_narrow_headers4x128"
            }
            Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsParallelState4x128 => {
                "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_pair_factors_parallel_state4x128"
            }
        }
    }

    pub const fn code(self) -> u32 {
        match self {
            Self::Reference => 0,
            Self::Optimized => 1,
            Self::Pb1VectorHeaders => 2,
            Self::Pb1VectorHeadersMultiwarpDown => 3,
            Self::Pb1VectorHeadersRowPair => 4,
            Self::Pb1VectorHeadersRowPairQ8Sums => 5,
            Self::Pb1VectorHeadersMultiwarpFfn4x128 => 6,
            Self::Pb1VectorHeadersRowPairFfn => 7,
            Self::Pb1VectorHeadersMmvqFfn4x128 => 8,
            Self::Pb1VectorHeadersMmvqFfnMixer4x128 => 9,
            Self::Pb1VectorHeadersMmvqFfnMixerAttention4x128 => 10,
            Self::Pb1VectorHeadersMmvqFfnMixerAttentionBroadcast4x128 => 11,
            Self::Pb1VectorHeadersMmvqFfnMixerAttentionIndex32_4x128 => 12,
            Self::Pb1VectorHeadersMmvqFfnMixerAttentionBranchlessFactors4x128 => 13,
            Self::Pb1VectorHeadersMmvqFfnMixerAttentionNarrowHeaders4x128 => 14,
            Self::Pb1VectorHeadersMmvqFfnMixerAttentionFastMath4x128 => 15,
            Self::Pb1VectorHeadersMmvqFfnMixerAttentionFusedNormQ8_4x128 => 16,
            Self::Pb1VectorHeadersMmvqFfnMixerAttentionQ8Sums4x128 => 17,
            Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptTile8_4x128 => 18,
            Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4_4x128 => 19,
            Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8_4x128 => 20,
            Self::Pb1VectorHeadersMmvqFfn8x256MixerAttentionPromptVectorTile4FusedNormQ8 => 21,
            Self::Pb1VectorHeadersMmvqFfn2x64MixerAttentionPromptVectorTile4FusedNormQ8 => 22,
            Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8RecurrentUpdateOutput => 23,
            Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8RecurrentSplit64 => 24,
            Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8CompactDownSums4x128 => 25,
            Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactors4x128 => 26,
            Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsHalfBroadcast4x128 => 27,
            Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsNarrowPairHeaders4x128 => 28,
            Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptRowParallel4FusedNormQ8PairFactors4x128 => 29,
            Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptGateUpRoleParallel4FusedNormQ8PairFactors4x128 => 30,
            Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8AllPairFactors4x128 => 31,
            Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsGate8x256Down4x128 => 32,
            Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8DecodePairFactors4x128 => 33,
            Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsDownRowPair4x128 => 34,
            Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsFusedFullAttention4x128 => 35,
            Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsSequentialRows2_4x128 => 36,
            Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsLaunchBounds14_4x128 => 37,
            Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsStreamingLoads4x128 => 38,
            Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptSharedTile8FusedNormQ8PairFactors8x256 => 39,
            Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptSourceRowTile8FusedNormQ8PairFactors2x64 => 40,
            Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsCooperativeFfn4x128 => 41,
            Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsGateUpOutputQ8_2x128 => 42,
            Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsDecodeNarrowHeaders4x128 => 43,
            Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsParallelState4x128 => 44,
        }
    }

    pub fn from_name(value: &str) -> Result<Self, String> {
        match value.trim().to_ascii_lowercase().as_str() {
            "reference" => Ok(Self::Reference),
            "optimized" => Ok(Self::Optimized),
            "pb1_vector_headers" => Ok(Self::Pb1VectorHeaders),
            "pb1_vector_headers_multiwarp_down" => Ok(Self::Pb1VectorHeadersMultiwarpDown),
            "pb1_vector_headers_multiwarp_ffn4x128" => Ok(Self::Pb1VectorHeadersMultiwarpFfn4x128),
            "pb1_vector_headers_row_pair" => Ok(Self::Pb1VectorHeadersRowPair),
            "pb1_vector_headers_row_pair_ffn" => Ok(Self::Pb1VectorHeadersRowPairFfn),
            "pb1_vector_headers_row_pair_q8_sums" => Ok(Self::Pb1VectorHeadersRowPairQ8Sums),
            "pb1_vector_headers_mmvq_ffn4x128" => Ok(Self::Pb1VectorHeadersMmvqFfn4x128),
            "pb1_vector_headers_mmvq_ffn_mixer4x128" => Ok(Self::Pb1VectorHeadersMmvqFfnMixer4x128),
            "pb1_vector_headers_mmvq_ffn_mixer_attention4x128" => {
                Ok(Self::Pb1VectorHeadersMmvqFfnMixerAttention4x128)
            }
            "pb1_vector_headers_mmvq_ffn_mixer_attention_broadcast4x128" => {
                Ok(Self::Pb1VectorHeadersMmvqFfnMixerAttentionBroadcast4x128)
            }
            "pb1_vector_headers_mmvq_ffn_mixer_attention_index32_4x128" => {
                Ok(Self::Pb1VectorHeadersMmvqFfnMixerAttentionIndex32_4x128)
            }
            "pb1_vector_headers_mmvq_ffn_mixer_attention_branchless_factors4x128" => {
                Ok(Self::Pb1VectorHeadersMmvqFfnMixerAttentionBranchlessFactors4x128)
            }
            "pb1_vector_headers_mmvq_ffn_mixer_attention_narrow_headers4x128" => {
                Ok(Self::Pb1VectorHeadersMmvqFfnMixerAttentionNarrowHeaders4x128)
            }
            "pb1_vector_headers_mmvq_ffn_mixer_attention_fast_math4x128" => {
                Ok(Self::Pb1VectorHeadersMmvqFfnMixerAttentionFastMath4x128)
            }
            "pb1_vector_headers_mmvq_ffn_mixer_attention_fused_norm_q8_4x128" => {
                Ok(Self::Pb1VectorHeadersMmvqFfnMixerAttentionFusedNormQ8_4x128)
            }
            "pb1_vector_headers_mmvq_ffn_mixer_attention_q8_sums4x128" => {
                Ok(Self::Pb1VectorHeadersMmvqFfnMixerAttentionQ8Sums4x128)
            }
            "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_tile8_4x128" => {
                Ok(Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptTile8_4x128)
            }
            "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_4x128" => {
                Ok(Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4_4x128)
            }
            "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_4x128" => {
                Ok(Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8_4x128)
            }
            "pb1_vector_headers_mmvq_ffn8x256_mixer_attention_prompt_vector_tile4_fused_norm_q8" => {
                Ok(Self::Pb1VectorHeadersMmvqFfn8x256MixerAttentionPromptVectorTile4FusedNormQ8)
            }
            "pb1_vector_headers_mmvq_ffn2x64_mixer_attention_prompt_vector_tile4_fused_norm_q8" => {
                Ok(Self::Pb1VectorHeadersMmvqFfn2x64MixerAttentionPromptVectorTile4FusedNormQ8)
            }
            "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_recurrent_update_output" => {
                Ok(Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8RecurrentUpdateOutput)
            }
            "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_recurrent_split64" => {
                Ok(Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8RecurrentSplit64)
            }
            "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_compact_down_sums4x128" => {
                Ok(Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8CompactDownSums4x128)
            }
            "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_pair_factors4x128" => {
                Ok(Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactors4x128)
            }
            "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_pair_factors_half_broadcast4x128" => {
                Ok(Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsHalfBroadcast4x128)
            }
            "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_pair_factors_narrow_pair_headers4x128" => {
                Ok(Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsNarrowPairHeaders4x128)
            }
            "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_row_parallel4_fused_norm_q8_pair_factors4x128" => {
                Ok(Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptRowParallel4FusedNormQ8PairFactors4x128)
            }
            "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_gate_up_role_parallel4_fused_norm_q8_pair_factors4x128" => {
                Ok(Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptGateUpRoleParallel4FusedNormQ8PairFactors4x128)
            }
            "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_all_pair_factors4x128" => {
                Ok(Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8AllPairFactors4x128)
            }
            "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_pair_factors_gate8x256_down4x128" => {
                Ok(Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsGate8x256Down4x128)
            }
            "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_decode_pair_factors4x128" => {
                Ok(Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8DecodePairFactors4x128)
            }
            "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_pair_factors_down_row_pair4x128" => {
                Ok(Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsDownRowPair4x128)
            }
            "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_pair_factors_fused_full_attention4x128" => {
                Ok(Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsFusedFullAttention4x128)
            }
            "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_pair_factors_sequential_rows2_4x128" => {
                Ok(Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsSequentialRows2_4x128)
            }
            "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_pair_factors_launch_bounds14_4x128" => {
                Ok(Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsLaunchBounds14_4x128)
            }
            "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_pair_factors_streaming_loads4x128" => {
                Ok(Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsStreamingLoads4x128)
            }
            "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_shared_tile8_fused_norm_q8_pair_factors8x256" => {
                Ok(Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptSharedTile8FusedNormQ8PairFactors8x256)
            }
            "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_source_row_tile8_fused_norm_q8_pair_factors2x64" => {
                Ok(Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptSourceRowTile8FusedNormQ8PairFactors2x64)
            }
            "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_pair_factors_cooperative_ffn4x128" => {
                Ok(Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsCooperativeFfn4x128)
            }
            "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_pair_factors_gate_up_output_q8_2x128" => {
                Ok(Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsGateUpOutputQ8_2x128)
            }
            "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_pair_factors_decode_narrow_headers4x128" => {
                Ok(Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsDecodeNarrowHeaders4x128)
            }
            "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_pair_factors_parallel_state4x128" => {
                Ok(Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsParallelState4x128)
            }
            _ => Err("q4_q8_body_variant_invalid".into()),
        }
    }

    pub const fn from_code(value: u32) -> Option<Self> {
        match value {
            0 => Some(Self::Reference),
            1 => Some(Self::Optimized),
            2 => Some(Self::Pb1VectorHeaders),
            3 => Some(Self::Pb1VectorHeadersMultiwarpDown),
            4 => Some(Self::Pb1VectorHeadersRowPair),
            5 => Some(Self::Pb1VectorHeadersRowPairQ8Sums),
            6 => Some(Self::Pb1VectorHeadersMultiwarpFfn4x128),
            7 => Some(Self::Pb1VectorHeadersRowPairFfn),
            8 => Some(Self::Pb1VectorHeadersMmvqFfn4x128),
            9 => Some(Self::Pb1VectorHeadersMmvqFfnMixer4x128),
            10 => Some(Self::Pb1VectorHeadersMmvqFfnMixerAttention4x128),
            11 => Some(Self::Pb1VectorHeadersMmvqFfnMixerAttentionBroadcast4x128),
            12 => Some(Self::Pb1VectorHeadersMmvqFfnMixerAttentionIndex32_4x128),
            13 => Some(Self::Pb1VectorHeadersMmvqFfnMixerAttentionBranchlessFactors4x128),
            14 => Some(Self::Pb1VectorHeadersMmvqFfnMixerAttentionNarrowHeaders4x128),
            15 => Some(Self::Pb1VectorHeadersMmvqFfnMixerAttentionFastMath4x128),
            16 => Some(Self::Pb1VectorHeadersMmvqFfnMixerAttentionFusedNormQ8_4x128),
            17 => Some(Self::Pb1VectorHeadersMmvqFfnMixerAttentionQ8Sums4x128),
            18 => Some(Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptTile8_4x128),
            19 => Some(Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4_4x128),
            20 => Some(Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8_4x128),
            21 => Some(Self::Pb1VectorHeadersMmvqFfn8x256MixerAttentionPromptVectorTile4FusedNormQ8),
            22 => Some(Self::Pb1VectorHeadersMmvqFfn2x64MixerAttentionPromptVectorTile4FusedNormQ8),
            23 => Some(Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8RecurrentUpdateOutput),
            24 => Some(Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8RecurrentSplit64),
            25 => Some(Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8CompactDownSums4x128),
            26 => Some(Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactors4x128),
            27 => Some(Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsHalfBroadcast4x128),
            28 => Some(Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsNarrowPairHeaders4x128),
            29 => Some(Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptRowParallel4FusedNormQ8PairFactors4x128),
            30 => Some(Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptGateUpRoleParallel4FusedNormQ8PairFactors4x128),
            31 => Some(Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8AllPairFactors4x128),
            32 => Some(Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsGate8x256Down4x128),
            33 => Some(Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8DecodePairFactors4x128),
            34 => Some(Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsDownRowPair4x128),
            35 => Some(Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsFusedFullAttention4x128),
            36 => Some(Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsSequentialRows2_4x128),
            37 => Some(Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsLaunchBounds14_4x128),
            38 => Some(Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsStreamingLoads4x128),
            39 => Some(Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptSharedTile8FusedNormQ8PairFactors8x256),
            40 => Some(Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptSourceRowTile8FusedNormQ8PairFactors2x64),
            41 => Some(Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsCooperativeFfn4x128),
            42 => Some(Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsGateUpOutputQ8_2x128),
            43 => Some(Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsDecodeNarrowHeaders4x128),
            44 => Some(Self::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsParallelState4x128),
            _ => None,
        }
    }
}

pub fn projection_source_sha256(variant: CudaQ4Q8BodyVariant) -> [u8; 32] {
    static HASHES: [OnceLock<[u8; 32]>; CudaQ4Q8BodyVariant::COUNT] =
        [const { OnceLock::new() }; CudaQ4Q8BodyVariant::COUNT];
    *HASHES[variant.code() as usize]
        .get_or_init(|| Sha256::digest(projection_source(None, variant).as_bytes()).into())
}

pub fn select_body_variant(
    q8_batch_mode: &str,
    requested: Option<&str>,
    external_source: bool,
) -> Result<CudaQ4Q8BodyVariant, String> {
    let eligible = q8_batch_mode.trim().eq_ignore_ascii_case("tile4") && !external_source;
    match requested.unwrap_or("auto").trim() {
        "auto" => Ok(if eligible {
            CudaQ4Q8BodyVariant::Optimized
        } else {
            CudaQ4Q8BodyVariant::Reference
        }),
        "reference" => Ok(CudaQ4Q8BodyVariant::Reference),
        "pb1_vector_headers" if !external_source => Ok(CudaQ4Q8BodyVariant::Pb1VectorHeaders),
        "pb1_vector_headers" => Err("q4_q8_pb1_vector_headers_requires_bundled_source".into()),
        "pb1_vector_headers_multiwarp_down" if !external_source => {
            Ok(CudaQ4Q8BodyVariant::Pb1VectorHeadersMultiwarpDown)
        }
        "pb1_vector_headers_multiwarp_down" => {
            Err("q4_q8_pb1_multiwarp_down_requires_bundled_source".into())
        }
        "pb1_vector_headers_multiwarp_ffn4x128" if !external_source => {
            Ok(CudaQ4Q8BodyVariant::Pb1VectorHeadersMultiwarpFfn4x128)
        }
        "pb1_vector_headers_multiwarp_ffn4x128" => {
            Err("q4_q8_pb1_multiwarp_ffn4x128_requires_bundled_source".into())
        }
        "pb1_vector_headers_row_pair" if !external_source => {
            Ok(CudaQ4Q8BodyVariant::Pb1VectorHeadersRowPair)
        }
        "pb1_vector_headers_row_pair" => Err("q4_q8_pb1_row_pair_requires_bundled_source".into()),
        "pb1_vector_headers_row_pair_ffn" if !external_source => {
            Ok(CudaQ4Q8BodyVariant::Pb1VectorHeadersRowPairFfn)
        }
        "pb1_vector_headers_row_pair_ffn" => {
            Err("q4_q8_pb1_row_pair_ffn_requires_bundled_source".into())
        }
        "pb1_vector_headers_row_pair_q8_sums" if !external_source => {
            Ok(CudaQ4Q8BodyVariant::Pb1VectorHeadersRowPairQ8Sums)
        }
        "pb1_vector_headers_row_pair_q8_sums" => {
            Err("q4_q8_pb1_row_pair_q8_sums_requires_bundled_source".into())
        }
        "pb1_vector_headers_mmvq_ffn4x128" if !external_source => {
            Ok(CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfn4x128)
        }
        "pb1_vector_headers_mmvq_ffn4x128" => {
            Err("q4_q8_pb1_mmvq_ffn4x128_requires_bundled_source".into())
        }
        "pb1_vector_headers_mmvq_ffn_mixer4x128" if !external_source => {
            Ok(CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixer4x128)
        }
        "pb1_vector_headers_mmvq_ffn_mixer4x128" => {
            Err("q4_q8_pb1_mmvq_ffn_mixer4x128_requires_bundled_source".into())
        }
        "pb1_vector_headers_mmvq_ffn_mixer_attention4x128" if !external_source => {
            Ok(CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttention4x128)
        }
        "pb1_vector_headers_mmvq_ffn_mixer_attention4x128" => {
            Err("q4_q8_pb1_mmvq_ffn_mixer_attention4x128_requires_bundled_source".into())
        }
        "pb1_vector_headers_mmvq_ffn_mixer_attention_broadcast4x128" if !external_source => {
            Ok(CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionBroadcast4x128)
        }
        "pb1_vector_headers_mmvq_ffn_mixer_attention_broadcast4x128" => {
            Err("q4_q8_pb1_mmvq_ffn_mixer_attention_broadcast4x128_requires_bundled_source".into())
        }
        "pb1_vector_headers_mmvq_ffn_mixer_attention_index32_4x128" if !external_source => {
            Ok(CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionIndex32_4x128)
        }
        "pb1_vector_headers_mmvq_ffn_mixer_attention_index32_4x128" => {
            Err("q4_q8_pb1_mmvq_ffn_mixer_attention_index32_4x128_requires_bundled_source".into())
        }
        "pb1_vector_headers_mmvq_ffn_mixer_attention_branchless_factors4x128"
            if !external_source =>
        {
            Ok(CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionBranchlessFactors4x128)
        }
        "pb1_vector_headers_mmvq_ffn_mixer_attention_branchless_factors4x128" => Err(
            "q4_q8_pb1_mmvq_ffn_mixer_attention_branchless_factors4x128_requires_bundled_source"
                .into(),
        ),
        "pb1_vector_headers_mmvq_ffn_mixer_attention_narrow_headers4x128" if !external_source => {
            Ok(CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionNarrowHeaders4x128)
        }
        "pb1_vector_headers_mmvq_ffn_mixer_attention_narrow_headers4x128" => Err(
            "q4_q8_pb1_mmvq_ffn_mixer_attention_narrow_headers4x128_requires_bundled_source".into(),
        ),
        "pb1_vector_headers_mmvq_ffn_mixer_attention_fast_math4x128" if !external_source => {
            Ok(CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionFastMath4x128)
        }
        "pb1_vector_headers_mmvq_ffn_mixer_attention_fast_math4x128" => {
            Err("q4_q8_pb1_mmvq_ffn_mixer_attention_fast_math4x128_requires_bundled_source".into())
        }
        "pb1_vector_headers_mmvq_ffn_mixer_attention_fused_norm_q8_4x128" if !external_source => {
            Ok(CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionFusedNormQ8_4x128)
        }
        "pb1_vector_headers_mmvq_ffn_mixer_attention_fused_norm_q8_4x128" => Err(
            "q4_q8_pb1_mmvq_ffn_mixer_attention_fused_norm_q8_4x128_requires_bundled_source".into(),
        ),
        "pb1_vector_headers_mmvq_ffn_mixer_attention_q8_sums4x128" if !external_source => {
            Ok(CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionQ8Sums4x128)
        }
        "pb1_vector_headers_mmvq_ffn_mixer_attention_q8_sums4x128" => {
            Err("q4_q8_pb1_mmvq_ffn_mixer_attention_q8_sums4x128_requires_bundled_source".into())
        }
        "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_tile8_4x128" if !external_source => {
            Ok(CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptTile8_4x128)
        }
        "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_tile8_4x128" => Err(
            "q4_q8_pb1_mmvq_ffn_mixer_attention_prompt_tile8_4x128_requires_bundled_source".into(),
        ),
        "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_4x128"
            if !external_source =>
        {
            Ok(CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4_4x128)
        }
        "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_4x128" => Err(
            "q4_q8_pb1_mmvq_ffn_mixer_attention_prompt_vector_tile4_4x128_requires_bundled_source"
                .into(),
        ),
        "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_4x128"
            if !external_source =>
        {
            Ok(CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8_4x128)
        }
        "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_4x128" => Err(
            "q4_q8_pb1_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_4x128_requires_bundled_source"
                .into(),
        ),
        "pb1_vector_headers_mmvq_ffn8x256_mixer_attention_prompt_vector_tile4_fused_norm_q8"
            if !external_source =>
        {
            Ok(CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfn8x256MixerAttentionPromptVectorTile4FusedNormQ8)
        }
        "pb1_vector_headers_mmvq_ffn8x256_mixer_attention_prompt_vector_tile4_fused_norm_q8" => Err(
            "q4_q8_pb1_mmvq_ffn8x256_mixer_attention_prompt_vector_tile4_fused_norm_q8_requires_bundled_source"
                .into(),
        ),
        "pb1_vector_headers_mmvq_ffn2x64_mixer_attention_prompt_vector_tile4_fused_norm_q8"
            if !external_source =>
        {
            Ok(CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfn2x64MixerAttentionPromptVectorTile4FusedNormQ8)
        }
        "pb1_vector_headers_mmvq_ffn2x64_mixer_attention_prompt_vector_tile4_fused_norm_q8" => Err(
            "q4_q8_pb1_mmvq_ffn2x64_mixer_attention_prompt_vector_tile4_fused_norm_q8_requires_bundled_source"
                .into(),
        ),
        "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_recurrent_update_output"
            if !external_source =>
        {
            Ok(CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8RecurrentUpdateOutput)
        }
        "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_recurrent_update_output" => Err(
            "q4_q8_pb1_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_recurrent_update_output_requires_bundled_source"
                .into(),
        ),
        "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_recurrent_split64"
            if !external_source =>
        {
            Ok(CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8RecurrentSplit64)
        }
        "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_recurrent_split64" => Err(
            "q4_q8_pb1_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_recurrent_split64_requires_bundled_source"
                .into(),
        ),
        "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_compact_down_sums4x128"
            if !external_source =>
        {
            Ok(CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8CompactDownSums4x128)
        }
        "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_compact_down_sums4x128" => Err(
            "q4_q8_pb1_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_compact_down_sums4x128_requires_bundled_source"
                .into(),
        ),
        "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_row_parallel4_fused_norm_q8_pair_factors4x128"
            if !external_source =>
        {
            Ok(CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptRowParallel4FusedNormQ8PairFactors4x128)
        }
        "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_row_parallel4_fused_norm_q8_pair_factors4x128" => Err(
            "q4_q8_pb1_mmvq_ffn_mixer_attention_prompt_row_parallel4_fused_norm_q8_pair_factors4x128_requires_bundled_source"
                .into(),
        ),
        "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_gate_up_role_parallel4_fused_norm_q8_pair_factors4x128"
            if !external_source =>
        {
            Ok(CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptGateUpRoleParallel4FusedNormQ8PairFactors4x128)
        }
        "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_gate_up_role_parallel4_fused_norm_q8_pair_factors4x128" => Err(
            "q4_q8_pb1_mmvq_ffn_mixer_attention_prompt_gate_up_role_parallel4_fused_norm_q8_pair_factors4x128_requires_bundled_source"
                .into(),
        ),
        "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_all_pair_factors4x128"
            if !external_source =>
        {
            Ok(CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8AllPairFactors4x128)
        }
        "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_all_pair_factors4x128" => Err(
            "q4_q8_pb1_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_all_pair_factors4x128_requires_bundled_source"
                .into(),
        ),
        "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_pair_factors_decode_narrow_headers4x128"
            if !external_source =>
        {
            Ok(CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsDecodeNarrowHeaders4x128)
        }
        "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_pair_factors_decode_narrow_headers4x128" => Err(
            "q4_q8_pb1_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_pair_factors_decode_narrow_headers4x128_requires_bundled_source"
                .into(),
        ),
        "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_pair_factors_parallel_state4x128"
            if !external_source =>
        {
            Ok(CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsParallelState4x128)
        }
        "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_pair_factors_parallel_state4x128" => Err(
            "q4_q8_pb1_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_pair_factors_parallel_state4x128_requires_bundled_source"
                .into(),
        ),
        "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_pair_factors_gate8x256_down4x128"
            if !external_source =>
        {
            Ok(CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsGate8x256Down4x128)
        }
        "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_pair_factors_gate8x256_down4x128" => Err(
            "q4_q8_pb1_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_pair_factors_gate8x256_down4x128_requires_bundled_source"
                .into(),
        ),
        "optimized" if eligible => Ok(CudaQ4Q8BodyVariant::Optimized),
        "optimized" => Err("q4_q8_optimized_body_requires_bundled_tile4".into()),
        _ => Err("q4_q8_body_variant_invalid".into()),
    }
}

fn narrow_mmvq_ffn_source() -> String {
    PB1_MMVQ4X128_FFN
        .replace(
            "uint4 header = *(const uint4*)(payload + base);",
            "unsigned int header_dm = *(const unsigned int*)(payload + base);",
        )
        .replace(
            "(unsigned short)(header.x >> 16U)",
            "(unsigned short)(header_dm >> 16U)",
        )
        .replace("(unsigned short)header.x", "(unsigned short)header_dm")
        .replace(
            "lokai_q4_q8_pb1_header_factors(header, pair)",
            "lokai_q4_q8_mmvq_narrow_factors(payload + base + 4ULL, pair)",
        )
        .replace(
            "uint4 second_header = *(const uint4*)(second_payload + base);",
            "unsigned int second_header_dm = *(const unsigned int*)(second_payload + base);",
        )
        .replace(
            "(unsigned short)(second_header.x >> 16U)",
            "(unsigned short)(second_header_dm >> 16U)",
        )
        .replace(
            "(unsigned short)second_header.x",
            "(unsigned short)second_header_dm",
        )
        .replace(
            "lokai_q4_q8_pb1_header_factors(second_header, pair)",
            "lokai_q4_q8_mmvq_narrow_factors(second_payload + base + 4ULL, pair)",
        )
}

fn narrow_mmvq_attention_source() -> String {
    PB1_MMVQ4X128_GROUPED_ATTENTION
        .replace(
            "uint4 header = *(const uint4*)(payload + base);",
            "unsigned int header_dm = *(const unsigned int*)(payload + base);",
        )
        .replace(
            "(unsigned short)(header.x >> 16U)",
            "(unsigned short)(header_dm >> 16U)",
        )
        .replace("(unsigned short)header.x", "(unsigned short)header_dm")
        .replace(
            "lokai_q4_q8_pb1_header_factors(header, pair)",
            "lokai_q4_q8_mmvq_narrow_factors(payload + base + 4ULL, pair)",
        )
}

fn pair_factor_prompt_vector_tile4_source() -> String {
    PROMPT_VECTOR_TILE4
        .replacen(
            "unsigned int word = lokai_q4_q8_pb1_header_factors(header, pair);",
            "unsigned int word;\n        if (Pair) {\n            word = (lane & 7U) == 0U\n                ? lokai_q4_q8_pb1_header_factors(header, pair)\n                : 0U;\n            word = __shfl_sync(0xFFFFFFFFU, word, pair << 3U);\n        } else {\n            word = lokai_q4_q8_pb1_header_factors(header, pair);\n        }",
            1,
        )
        .replace(
            "uw = lokai_q4_q8_pb1_header_factors(up_header, pair);",
            "uw = (lane & 7U) == 0U\n                ? lokai_q4_q8_pb1_header_factors(up_header, pair)\n                : 0U;\n            uw = __shfl_sync(0xFFFFFFFFU, uw, pair << 3U);",
        )
}

fn all_pair_factor_prompt_vector_tile4_source() -> String {
    PROMPT_VECTOR_TILE4
        .replace(
            "unsigned int word = lokai_q4_q8_pb1_header_factors(header, pair);",
            "unsigned int word = (lane & 7U) == 0U\n                ? lokai_q4_q8_pb1_header_factors(header, pair)\n                : 0U;\n        word = __shfl_sync(0xFFFFFFFFU, word, pair << 3U);",
        )
        .replace(
            "uw = lokai_q4_q8_pb1_header_factors(up_header, pair);",
            "uw = (lane & 7U) == 0U\n                ? lokai_q4_q8_pb1_header_factors(up_header, pair)\n                : 0U;\n            uw = __shfl_sync(0xFFFFFFFFU, uw, pair << 3U);",
        )
}

fn pair_factor_half_broadcast_prompt_vector_tile4_source() -> String {
    pair_factor_prompt_vector_tile4_source()
        .replacen(
            "float d = lokai_q4_q8_pb1_header_half((unsigned short)header.x);\n        float dm = lokai_q4_q8_pb1_header_half((unsigned short)(header.x >> 16U));",
            "float d;\n        float dm;\n        if (Pair) {\n            d = lane == 0U\n                ? lokai_q4_q8_pb1_header_half((unsigned short)header.x)\n                : 0.0f;\n            dm = lane == 0U\n                ? lokai_q4_q8_pb1_header_half((unsigned short)(header.x >> 16U))\n                : 0.0f;\n            d = __shfl_sync(0xFFFFFFFFU, d, 0U);\n            dm = __shfl_sync(0xFFFFFFFFU, dm, 0U);\n        } else {\n            d = lokai_q4_q8_pb1_header_half((unsigned short)header.x);\n            dm = lokai_q4_q8_pb1_header_half((unsigned short)(header.x >> 16U));\n        }",
            1,
        )
        .replacen(
            "ud = lokai_q4_q8_pb1_header_half((unsigned short)up_header.x);\n            udm = lokai_q4_q8_pb1_header_half((unsigned short)(up_header.x >> 16U));",
            "ud = lane == 0U\n                ? lokai_q4_q8_pb1_header_half((unsigned short)up_header.x)\n                : 0.0f;\n            udm = lane == 0U\n                ? lokai_q4_q8_pb1_header_half((unsigned short)(up_header.x >> 16U))\n                : 0.0f;\n            ud = __shfl_sync(0xFFFFFFFFU, ud, 0U);\n            udm = __shfl_sync(0xFFFFFFFFU, udm, 0U);",
            1,
        )
}

fn pair_factor_narrow_pair_headers_prompt_vector_tile4_source() -> String {
    pair_factor_prompt_vector_tile4_source()
        .replacen(
            "uint4 header = *(const uint4*)(gate + base);\n        float d = lokai_q4_q8_pb1_header_half((unsigned short)header.x);\n        float dm = lokai_q4_q8_pb1_header_half((unsigned short)(header.x >> 16U));\n        unsigned int word;\n        if (Pair) {\n            word = (lane & 7U) == 0U\n                ? lokai_q4_q8_pb1_header_factors(header, pair)\n                : 0U;\n            word = __shfl_sync(0xFFFFFFFFU, word, pair << 3U);\n        } else {\n            word = lokai_q4_q8_pb1_header_factors(header, pair);\n        }",
            "float d;\n        float dm;\n        unsigned int word;\n        if (Pair) {\n            unsigned int header_dm = *(const unsigned int*)(gate + base);\n            d = lokai_q4_q8_pb1_header_half((unsigned short)header_dm);\n            dm = lokai_q4_q8_pb1_header_half((unsigned short)(header_dm >> 16U));\n            word = 0U;\n            if ((lane & 7U) == 0U) {\n                uint4 factor_header = *(const uint4*)(gate + base);\n                word = lokai_q4_q8_pb1_header_factors(factor_header, pair);\n            }\n            word = __shfl_sync(0xFFFFFFFFU, word, pair << 3U);\n        } else {\n            uint4 header = *(const uint4*)(gate + base);\n            d = lokai_q4_q8_pb1_header_half((unsigned short)header.x);\n            dm = lokai_q4_q8_pb1_header_half((unsigned short)(header.x >> 16U));\n            word = lokai_q4_q8_pb1_header_factors(header, pair);\n        }",
            1,
        )
        .replacen(
            "uint4 up_header = *(const uint4*)(up + base);\n            ud = lokai_q4_q8_pb1_header_half((unsigned short)up_header.x);\n            udm = lokai_q4_q8_pb1_header_half((unsigned short)(up_header.x >> 16U));\n            uw = (lane & 7U) == 0U\n                ? lokai_q4_q8_pb1_header_factors(up_header, pair)\n                : 0U;\n            uw = __shfl_sync(0xFFFFFFFFU, uw, pair << 3U);",
            "unsigned int up_header_dm = *(const unsigned int*)(up + base);\n            ud = lokai_q4_q8_pb1_header_half((unsigned short)up_header_dm);\n            udm = lokai_q4_q8_pb1_header_half((unsigned short)(up_header_dm >> 16U));\n            uw = 0U;\n            if ((lane & 7U) == 0U) {\n                uint4 up_factor_header = *(const uint4*)(up + base);\n                uw = lokai_q4_q8_pb1_header_factors(up_factor_header, pair);\n            }\n            uw = __shfl_sync(0xFFFFFFFFU, uw, pair << 3U);",
            1,
        )
}

fn prompt_row_parallel4_source() -> String {
    let serial = pair_factor_prompt_vector_tile4_source();
    format!(
        "#define lokai_probe_q4_k_q8_vector_header_tile4_f32 lokai_probe_q4_k_q8_vector_header_tile4_serial_reference_f32\n\
#define lokai_probe_q4_k_q8_vector_header_tile4_residual_f32 lokai_probe_q4_k_q8_vector_header_tile4_residual_serial_reference_f32\n\
#define lokai_probe_q4_k_q8_grouped_vector_header_tile4_f32 lokai_probe_q4_k_q8_grouped_vector_header_tile4_serial_reference_f32\n\
#define lokai_probe_q4_k_gate_up_silu_q8_vector_header_tile4_f32 lokai_probe_q4_k_gate_up_silu_q8_vector_header_tile4_serial_reference_f32\n\
{serial}\n\
#undef lokai_probe_q4_k_gate_up_silu_q8_vector_header_tile4_f32\n\
#undef lokai_probe_q4_k_q8_grouped_vector_header_tile4_f32\n\
#undef lokai_probe_q4_k_q8_vector_header_tile4_residual_f32\n\
#undef lokai_probe_q4_k_q8_vector_header_tile4_f32\n\
{PROMPT_ROW_PARALLEL4}"
    )
}

fn prompt_gate_up_role_parallel4_source() -> String {
    let serial = pair_factor_prompt_vector_tile4_source();
    format!(
        "#define lokai_probe_q4_k_gate_up_silu_q8_vector_header_tile4_f32 lokai_probe_q4_k_gate_up_silu_q8_vector_header_tile4_serial_reference_f32\n\
{serial}\n\
#undef lokai_probe_q4_k_gate_up_silu_q8_vector_header_tile4_f32\n\
{PROMPT_GATE_UP_ROLE_PARALLEL4}"
    )
}

fn precomputed_sums_mmvq_ffn_source() -> String {
    PB1_MMVQ4X128_FFN
        .replace(
            "    float second_acc = 0.0f;",
            "    float second_acc = 0.0f;\n    const float* partial_sums = q8_scales + (cols >> 5U);",
        )
        .replace(
            "            int sum0 = lokai_dp4a_s32(0x01010101, activation00, 0);\n            sum0 = lokai_dp4a_s32(0x01010101, activation01, sum0);\n            int sum1 = lokai_dp4a_s32(0x01010101, activation10, 0);\n            sum1 = lokai_dp4a_s32(0x01010101, activation11, sum1);",
            "            unsigned long long partial0 =\n                ((block * 8ULL + (unsigned long long)group0) << 3U) +\n                (unsigned long long)quartet;\n            unsigned long long partial1 =\n                ((block * 8ULL + (unsigned long long)group1) << 3U) +\n                (unsigned long long)quartet;\n            int sum0 = __float2int_rn(\n                partial_sums[partial0] + partial_sums[partial0 + 4ULL]\n            );\n            int sum1 = __float2int_rn(\n                partial_sums[partial1] + partial_sums[partial1 + 4ULL]\n            );",
        )
}

fn compact_down_sums_mmvq_ffn_source() -> String {
    PB1_MMVQ4X128_FFN
        .replace(
            "template<bool Pair, bool Residual>",
            "template<bool Pair, bool Residual, bool CompactDownSums = false>",
        )
        .replace(
            "    float second_acc = 0.0f;",
            "    float second_acc = 0.0f;\n    const unsigned int* compact_sums =\n        (const unsigned int*)(q8_scales + (cols >> 5U));",
        )
        .replace(
            "            int sum0 = lokai_dp4a_s32(0x01010101, activation00, 0);\n            sum0 = lokai_dp4a_s32(0x01010101, activation01, sum0);\n            int sum1 = lokai_dp4a_s32(0x01010101, activation10, 0);\n            sum1 = lokai_dp4a_s32(0x01010101, activation11, sum1);",
            "            int sum0;\n            int sum1;\n            if (CompactDownSums) {\n                unsigned long long compact0 =\n                    (block * 8ULL + (unsigned long long)group0) * 4ULL +\n                    (unsigned long long)quartet;\n                unsigned long long compact1 =\n                    (block * 8ULL + (unsigned long long)group1) * 4ULL +\n                    (unsigned long long)quartet;\n                unsigned int packed_sum0 = compact_sums[compact0];\n                unsigned int packed_sum1 = compact_sums[compact1];\n                sum0 = (int)(short)(packed_sum0 & 0xFFFFU) +\n                    (int)(short)(packed_sum0 >> 16U);\n                sum1 = (int)(short)(packed_sum1 & 0xFFFFU) +\n                    (int)(short)(packed_sum1 >> 16U);\n            } else {\n                sum0 = lokai_dp4a_s32(0x01010101, activation00, 0);\n                sum0 = lokai_dp4a_s32(0x01010101, activation01, sum0);\n                sum1 = lokai_dp4a_s32(0x01010101, activation10, 0);\n                sum1 = lokai_dp4a_s32(0x01010101, activation11, sum1);\n            }",
        )
        .replace(
            "lokai_probe_q4_q8_mmvq4x128_row<false, true>(",
            "lokai_probe_q4_q8_mmvq4x128_row<false, true, true>(",
        )
        .replace(
            "lokai_probe_q4_q8_mmvq4x128_row<true, false>(",
            "lokai_probe_q4_q8_mmvq4x128_row<true, false, false>(",
        )
}

fn cooperative_mmvq_ffn_source(warps: u32) -> String {
    format!(
        "#define {PB1_DOWN_RESIDUAL_SYMBOL} {PB1_DOWN_RESIDUAL_SYMBOL}_mmvq4x128_internal\n#define {PB1_GATE_UP_SYMBOL} {PB1_GATE_UP_SYMBOL}_mmvq4x128_internal\n{PB1_MMVQ4X128_FFN}\n#undef {PB1_GATE_UP_SYMBOL}\n#undef {PB1_DOWN_RESIDUAL_SYMBOL}\n#define LOKAI_Q4_Q8_MMVQ_FFN_WARPS {warps}U\n{PB1_MMVQ8X256_FFN}"
    )
}

fn down_row_pair_mmvq_ffn_source() -> String {
    format!(
        "#define {PB1_DOWN_RESIDUAL_SYMBOL} {PB1_DOWN_RESIDUAL_SYMBOL}_single_row_internal\n{PB1_MMVQ4X128_FFN}\n#undef {PB1_DOWN_RESIDUAL_SYMBOL}\n{PB1_MMVQ4X128_DOWN_ROW_PAIR}"
    )
}

fn sequential_rows2_mmvq_ffn_source() -> String {
    format!(
        "#define {PB1_DOWN_RESIDUAL_SYMBOL} {PB1_DOWN_RESIDUAL_SYMBOL}_single_row_internal\n#define {PB1_GATE_UP_SYMBOL} {PB1_GATE_UP_SYMBOL}_single_row_internal\n{PB1_MMVQ4X128_FFN}\n#undef {PB1_GATE_UP_SYMBOL}\n#undef {PB1_DOWN_RESIDUAL_SYMBOL}\n{PB1_MMVQ4X128_FFN_SEQUENTIAL_ROWS2}"
    )
}

fn launch_bounds14_mmvq_ffn_source() -> String {
    PB1_MMVQ4X128_FFN
        .replacen(
            &format!("extern \"C\" __global__ void {PB1_DOWN_RESIDUAL_SYMBOL}("),
            &format!(
                "extern \"C\" __global__ __launch_bounds__(128, 14) void {PB1_DOWN_RESIDUAL_SYMBOL}("
            ),
            1,
        )
        .replacen(
            &format!("extern \"C\" __global__ void {PB1_GATE_UP_SYMBOL}("),
            &format!(
                "extern \"C\" __global__ __launch_bounds__(128, 14) void {PB1_GATE_UP_SYMBOL}("
            ),
            1,
        )
}

fn streaming_load_mmvq_ffn_source() -> String {
    PB1_MMVQ4X128_FFN
        .replace(
            "uint4 header = *(const uint4*)(payload + base);",
            "uint4 header = __ldcs((const uint4*)(payload + base));",
        )
        .replace(
            "uint4 second_header = *(const uint4*)(second_payload + base);",
            "uint4 second_header = __ldcs((const uint4*)(second_payload + base));",
        )
        .replace(
            "unsigned int packed0 = *(const unsigned int*)(payload + packed_base + position0);",
            "unsigned int packed0 = __ldcs((const unsigned int*)(payload + packed_base + position0));",
        )
        .replace(
            "unsigned int packed1 = *(const unsigned int*)(payload + packed_base + position1);",
            "unsigned int packed1 = __ldcs((const unsigned int*)(payload + packed_base + position1));",
        )
        .replace(
            "? *(const unsigned int*)(second_payload + packed_base + position0)",
            "? __ldcs((const unsigned int*)(second_payload + packed_base + position0))",
        )
        .replace(
            "? *(const unsigned int*)(second_payload + packed_base + position1)",
            "? __ldcs((const unsigned int*)(second_payload + packed_base + position1))",
        )
}

pub fn projection_source(external: Option<&str>, variant: CudaQ4Q8BodyVariant) -> String {
    if let Some(source) = external {
        return [source, GATE_UP, FACTORS, TILED, TOKEN_IO].join("\n");
    }
    if variant == CudaQ4Q8BodyVariant::Reference {
        return [BASE, GATE_UP, FACTORS, TILED, TOKEN_IO].join("\n");
    }
    // This candidate changes only the recurrent scheduler. Keep the accepted
    // code-26 projection source byte-for-byte identical.
    let variant = if variant
        == CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsParallelState4x128
    {
        CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactors4x128
    } else {
        variant
    };
    if matches!(
        variant,
        CudaQ4Q8BodyVariant::Pb1VectorHeaders
            | CudaQ4Q8BodyVariant::Pb1VectorHeadersMultiwarpDown
            | CudaQ4Q8BodyVariant::Pb1VectorHeadersMultiwarpFfn4x128
            | CudaQ4Q8BodyVariant::Pb1VectorHeadersRowPair
            | CudaQ4Q8BodyVariant::Pb1VectorHeadersRowPairFfn
            | CudaQ4Q8BodyVariant::Pb1VectorHeadersRowPairQ8Sums
            | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfn4x128
            | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixer4x128
            | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttention4x128
            | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptTile8_4x128
            | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4_4x128
            | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8_4x128
            | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfn8x256MixerAttentionPromptVectorTile4FusedNormQ8
            | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfn2x64MixerAttentionPromptVectorTile4FusedNormQ8
            | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8RecurrentUpdateOutput
            | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8RecurrentSplit64
            | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8CompactDownSums4x128
            | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactors4x128
            | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsFusedFullAttention4x128
            | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsHalfBroadcast4x128
            | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsNarrowPairHeaders4x128
            | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptRowParallel4FusedNormQ8PairFactors4x128
            | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptGateUpRoleParallel4FusedNormQ8PairFactors4x128
            | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8AllPairFactors4x128
            | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsGate8x256Down4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8DecodePairFactors4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsDownRowPair4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsSequentialRows2_4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsLaunchBounds14_4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsStreamingLoads4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptSharedTile8FusedNormQ8PairFactors8x256
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptSourceRowTile8FusedNormQ8PairFactors2x64
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsCooperativeFfn4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsGateUpOutputQ8_2x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsDecodeNarrowHeaders4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionBroadcast4x128
            | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionIndex32_4x128
            | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionBranchlessFactors4x128
            | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionNarrowHeaders4x128
            | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionFastMath4x128
            | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionFusedNormQ8_4x128
            | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionQ8Sums4x128
    ) {
        let replace_down = matches!(variant, CudaQ4Q8BodyVariant::Pb1VectorHeadersMultiwarpDown);
        let replace_multiwarp_ffn =
            variant == CudaQ4Q8BodyVariant::Pb1VectorHeadersMultiwarpFfn4x128;
        let replace_sums = matches!(
            variant,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersRowPairQ8Sums
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionQ8Sums4x128
        );
        let compact_down_sums = variant
            == CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8CompactDownSums4x128;
        let replace_gate_pair = variant == CudaQ4Q8BodyVariant::Pb1VectorHeadersRowPairFfn;
        let replace_mmvq_ffn = matches!(
            variant,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfn4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixer4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttention4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptTile8_4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4_4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8_4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfn8x256MixerAttentionPromptVectorTile4FusedNormQ8
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfn2x64MixerAttentionPromptVectorTile4FusedNormQ8
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8RecurrentUpdateOutput
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8RecurrentSplit64
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8CompactDownSums4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactors4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsFusedFullAttention4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsHalfBroadcast4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsNarrowPairHeaders4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptRowParallel4FusedNormQ8PairFactors4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptGateUpRoleParallel4FusedNormQ8PairFactors4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8AllPairFactors4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsGate8x256Down4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8DecodePairFactors4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsDownRowPair4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsSequentialRows2_4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsLaunchBounds14_4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsStreamingLoads4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptSharedTile8FusedNormQ8PairFactors8x256
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptSourceRowTile8FusedNormQ8PairFactors2x64
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsCooperativeFfn4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsGateUpOutputQ8_2x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsDecodeNarrowHeaders4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionBroadcast4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionIndex32_4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionBranchlessFactors4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionNarrowHeaders4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionFastMath4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionFusedNormQ8_4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionQ8Sums4x128
        );
        let replace_mmvq_mixer = matches!(
            variant,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixer4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttention4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptTile8_4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4_4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8_4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfn8x256MixerAttentionPromptVectorTile4FusedNormQ8
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfn2x64MixerAttentionPromptVectorTile4FusedNormQ8
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8RecurrentUpdateOutput
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8RecurrentSplit64
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8CompactDownSums4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactors4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsFusedFullAttention4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsHalfBroadcast4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsNarrowPairHeaders4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptRowParallel4FusedNormQ8PairFactors4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptGateUpRoleParallel4FusedNormQ8PairFactors4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8AllPairFactors4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsGate8x256Down4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8DecodePairFactors4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsDownRowPair4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsSequentialRows2_4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsLaunchBounds14_4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsStreamingLoads4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptSharedTile8FusedNormQ8PairFactors8x256
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptSourceRowTile8FusedNormQ8PairFactors2x64
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsCooperativeFfn4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsGateUpOutputQ8_2x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsDecodeNarrowHeaders4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionBroadcast4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionIndex32_4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionBranchlessFactors4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionNarrowHeaders4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionFastMath4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionFusedNormQ8_4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionQ8Sums4x128
        );
        let replace_mmvq_attention = matches!(
            variant,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttention4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptTile8_4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4_4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8_4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfn8x256MixerAttentionPromptVectorTile4FusedNormQ8
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfn2x64MixerAttentionPromptVectorTile4FusedNormQ8
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8RecurrentUpdateOutput
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8RecurrentSplit64
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8CompactDownSums4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactors4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsFusedFullAttention4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsHalfBroadcast4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsNarrowPairHeaders4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptRowParallel4FusedNormQ8PairFactors4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptGateUpRoleParallel4FusedNormQ8PairFactors4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8AllPairFactors4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsGate8x256Down4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8DecodePairFactors4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsDownRowPair4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsSequentialRows2_4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsLaunchBounds14_4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsStreamingLoads4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptSharedTile8FusedNormQ8PairFactors8x256
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptSourceRowTile8FusedNormQ8PairFactors2x64
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsCooperativeFfn4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsGateUpOutputQ8_2x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsDecodeNarrowHeaders4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionBroadcast4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionIndex32_4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionBranchlessFactors4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionNarrowHeaders4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionFastMath4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionFusedNormQ8_4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionQ8Sums4x128
        );
        let replace_rows = matches!(
            variant,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersRowPair
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersRowPairFfn
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersRowPairQ8Sums
        );
        let active_prompt_tiles = matches!(
            variant,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4_4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8_4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfn8x256MixerAttentionPromptVectorTile4FusedNormQ8
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfn2x64MixerAttentionPromptVectorTile4FusedNormQ8
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8RecurrentUpdateOutput
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8RecurrentSplit64
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8CompactDownSums4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactors4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsFusedFullAttention4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsHalfBroadcast4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsNarrowPairHeaders4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptRowParallel4FusedNormQ8PairFactors4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptGateUpRoleParallel4FusedNormQ8PairFactors4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8AllPairFactors4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsGate8x256Down4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8DecodePairFactors4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsDownRowPair4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsSequentialRows2_4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsLaunchBounds14_4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsStreamingLoads4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptSharedTile8FusedNormQ8PairFactors8x256
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptSourceRowTile8FusedNormQ8PairFactors2x64
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsCooperativeFfn4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsGateUpOutputQ8_2x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsDecodeNarrowHeaders4x128
        );
        let replace_quantizer = replace_sums || compact_down_sums;
        let quantizer_prefix = if replace_quantizer {
            format!("#define {Q8_QUANTIZE_SYMBOL} {Q8_QUANTIZE_SYMBOL}_reference\n")
        } else {
            String::new()
        };
        let quantizer_suffix = if replace_quantizer {
            format!("#undef {Q8_QUANTIZE_SYMBOL}")
        } else {
            String::new()
        };
        let base = if active_prompt_tiles {
            format!(
                "{quantizer_prefix}#define {PB1_DIRECT_SYMBOL} {PB1_DIRECT_SYMBOL}_reference\n#define {PB1_DOWN_RESIDUAL_SYMBOL} {PB1_DOWN_RESIDUAL_SYMBOL}_reference\n#define {BATCH_SYMBOL} {BATCH_SYMBOL}_static_prompt_reference\n{BASE}\n#undef {BATCH_SYMBOL}\n{ACTIVE_BATCH}\n#undef {PB1_DOWN_RESIDUAL_SYMBOL}\n#undef {PB1_DIRECT_SYMBOL}\n{quantizer_suffix}"
            )
        } else {
            format!(
                "{quantizer_prefix}#define {PB1_DIRECT_SYMBOL} {PB1_DIRECT_SYMBOL}_reference\n#define {PB1_DOWN_RESIDUAL_SYMBOL} {PB1_DOWN_RESIDUAL_SYMBOL}_reference\n{BASE}\n#undef {PB1_DOWN_RESIDUAL_SYMBOL}\n#undef {PB1_DIRECT_SYMBOL}\n{quantizer_suffix}"
            )
        };
        let gate = format!("#define {PB1_GATE_UP_SYMBOL} {PB1_GATE_UP_SYMBOL}_reference\n{GATE_UP}\n#undef {PB1_GATE_UP_SYMBOL}");
        let vector = if replace_multiwarp_ffn || replace_mmvq_ffn {
            format!(
                "#define {PB1_DOWN_RESIDUAL_SYMBOL} {PB1_DOWN_RESIDUAL_SYMBOL}_vector_reference\n#define {PB1_GATE_UP_SYMBOL} {PB1_GATE_UP_SYMBOL}_vector_reference\n{PB1_VECTOR_HEADERS}\n#undef {PB1_GATE_UP_SYMBOL}\n#undef {PB1_DOWN_RESIDUAL_SYMBOL}"
            )
        } else if replace_down {
            format!(
                "#define {PB1_DOWN_RESIDUAL_SYMBOL} {PB1_DOWN_RESIDUAL_SYMBOL}_vector_reference\n{PB1_VECTOR_HEADERS}\n#undef {PB1_DOWN_RESIDUAL_SYMBOL}"
            )
        } else if replace_sums {
            format!(
                "#define {PB1_DIRECT_SYMBOL} {PB1_DIRECT_SYMBOL}_vector_reference\n#define {PB1_DOWN_RESIDUAL_SYMBOL} {PB1_DOWN_RESIDUAL_SYMBOL}_vector_reference\n#define {PB1_GATE_UP_SYMBOL} {PB1_GATE_UP_SYMBOL}_vector_reference\n{PB1_VECTOR_HEADERS}\n#undef {PB1_GATE_UP_SYMBOL}\n#undef {PB1_DOWN_RESIDUAL_SYMBOL}\n#undef {PB1_DIRECT_SYMBOL}"
            )
        } else if replace_gate_pair {
            format!(
                "#define {PB1_DIRECT_SYMBOL} {PB1_DIRECT_SYMBOL}_vector_reference\n#define {PB1_DOWN_RESIDUAL_SYMBOL} {PB1_DOWN_RESIDUAL_SYMBOL}_vector_reference\n#define {PB1_GATE_UP_SYMBOL} {PB1_GATE_UP_SYMBOL}_vector_reference\n{PB1_VECTOR_HEADERS}\n#undef {PB1_GATE_UP_SYMBOL}\n#undef {PB1_DOWN_RESIDUAL_SYMBOL}\n#undef {PB1_DIRECT_SYMBOL}"
            )
        } else if replace_rows {
            format!(
                "#define {PB1_DIRECT_SYMBOL} {PB1_DIRECT_SYMBOL}_vector_reference\n#define {PB1_DOWN_RESIDUAL_SYMBOL} {PB1_DOWN_RESIDUAL_SYMBOL}_vector_reference\n{PB1_VECTOR_HEADERS}\n#undef {PB1_DOWN_RESIDUAL_SYMBOL}\n#undef {PB1_DIRECT_SYMBOL}"
            )
        } else {
            PB1_VECTOR_HEADERS.to_string()
        };
        let multiwarp = if replace_multiwarp_ffn {
            Some(format!(
                "{PB1_MULTIWARP_DOWN}\n{PB1_MULTIWARP4_FFN_WRAPPERS}"
            ))
        } else {
            replace_down.then(|| format!("{PB1_MULTIWARP_DOWN}\n{PB1_MULTIWARP4_DOWN_WRAPPER}"))
        };
        let narrow_all_headers =
            variant == CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionNarrowHeaders4x128;
        let narrow_ffn_headers = narrow_all_headers
            || variant
                == CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsDecodeNarrowHeaders4x128;
        let narrow_ffn_source = narrow_ffn_headers.then(narrow_mmvq_ffn_source);
        let narrow_attention_source = narrow_all_headers.then(narrow_mmvq_attention_source);
        let precomputed_sums_mmvq = (variant
            == CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionQ8Sums4x128)
            .then(precomputed_sums_mmvq_ffn_source);
        let compact_down_sums_mmvq = compact_down_sums.then(compact_down_sums_mmvq_ffn_source);
        let down_row_pair_mmvq = (variant
            == CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsDownRowPair4x128)
            .then(down_row_pair_mmvq_ffn_source);
        let sequential_rows2_mmvq = (variant
            == CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsSequentialRows2_4x128)
            .then(sequential_rows2_mmvq_ffn_source);
        let launch_bounds14_mmvq = (variant
            == CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsLaunchBounds14_4x128)
            .then(launch_bounds14_mmvq_ffn_source);
        let streaming_load_mmvq = (variant
            == CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsStreamingLoads4x128)
            .then(streaming_load_mmvq_ffn_source);
        let cooperative_ffn_source = match variant {
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfn8x256MixerAttentionPromptVectorTile4FusedNormQ8 => {
                Some(cooperative_mmvq_ffn_source(8))
            }
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfn2x64MixerAttentionPromptVectorTile4FusedNormQ8 => {
                Some(cooperative_mmvq_ffn_source(2))
            }
            _ => None,
        };
        let mmvq_ffn = if !replace_mmvq_ffn {
            None
        } else if narrow_ffn_headers {
            narrow_ffn_source.as_deref()
        } else if precomputed_sums_mmvq.is_some() {
            precomputed_sums_mmvq.as_deref()
        } else if compact_down_sums_mmvq.is_some() {
            compact_down_sums_mmvq.as_deref()
        } else if down_row_pair_mmvq.is_some() {
            down_row_pair_mmvq.as_deref()
        } else if sequential_rows2_mmvq.is_some() {
            sequential_rows2_mmvq.as_deref()
        } else if launch_bounds14_mmvq.is_some() {
            launch_bounds14_mmvq.as_deref()
        } else if streaming_load_mmvq.is_some() {
            streaming_load_mmvq.as_deref()
        } else if variant
            == CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionBroadcast4x128
        {
            Some(PB1_MMVQ4X128_FFN_BROADCAST)
        } else if variant
            == CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8DecodePairFactors4x128
        {
            Some(PB1_MMVQ4X128_FFN_FACTOR_SHARE)
        } else if variant == CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionIndex32_4x128
        {
            Some(PB1_MMVQ4X128_FFN_INDEX32)
        } else if cooperative_ffn_source.is_some() {
            cooperative_ffn_source.as_deref()
        } else {
            Some(PB1_MMVQ4X128_FFN)
        };
        let mmvq_mixer = replace_mmvq_mixer.then_some(
            if variant == CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionIndex32_4x128 {
                PB1_MMVQ4X128_MIXER_INDEX32
            } else {
                PB1_MMVQ4X128_MIXER
            },
        );
        let mmvq_attention = if !replace_mmvq_attention {
            None
        } else if narrow_all_headers {
            narrow_attention_source.as_deref()
        } else {
            Some(PB1_MMVQ4X128_GROUPED_ATTENTION)
        };
        let branchless_factors = (variant
            == CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionBranchlessFactors4x128)
            .then_some(PB1_MMVQ4X128_BRANCHLESS_FACTORS);
        let branchless_begin = branchless_factors.map(|source| {
            format!(
                "{source}\n#define lokai_q4_q8_pb1_header_factors lokai_q4_q8_pb1_header_factors_branchless"
            )
        });
        let branchless_end = branchless_factors.map(|_| "#undef lokai_q4_q8_pb1_header_factors");
        let partial_sums = replace_sums.then(|| {
            format!(
                "#define {Q8_PARTIAL_SUMS_QUANTIZE_SYMBOL} {Q8_QUANTIZE_SYMBOL}\n{PB1_PRECOMPUTED_PARTIAL_SUMS}\n#undef {Q8_PARTIAL_SUMS_QUANTIZE_SYMBOL}"
            )
        });
        let compact_partial_sums = compact_down_sums.then(|| {
            format!(
                "#define {Q8_COMPACT_SUMS_QUANTIZE_SYMBOL} {Q8_QUANTIZE_SYMBOL}\n{PB1_COMPACT_PARTIAL_SUMS}\n#undef {Q8_COMPACT_SUMS_QUANTIZE_SYMBOL}"
            )
        });
        let row_pair = replace_rows.then(|| {
            if replace_sums {
                format!(
                    "#define {PB1_ROW_PAIR_DIRECT_SYMBOL} {PB1_DIRECT_SYMBOL}_row_pair_unused\n#define {PB1_ROW_PAIR_RESIDUAL_SYMBOL} {PB1_DOWN_RESIDUAL_SYMBOL}_row_pair_unused\n#define {PB1_ROW_PAIR_GATE_UP_SYMBOL} {PB1_GATE_UP_SYMBOL}_row_pair_unused\n#define {PB1_ROW_PAIR_SUMS_DIRECT_SYMBOL} {PB1_DIRECT_SYMBOL}\n#define {PB1_ROW_PAIR_SUMS_RESIDUAL_SYMBOL} {PB1_DOWN_RESIDUAL_SYMBOL}\n#define {PB1_ROW_PAIR_SUMS_GATE_UP_SYMBOL} {PB1_GATE_UP_SYMBOL}\n{PB1_ROW_PAIR}\n#undef {PB1_ROW_PAIR_SUMS_GATE_UP_SYMBOL}\n#undef {PB1_ROW_PAIR_SUMS_RESIDUAL_SYMBOL}\n#undef {PB1_ROW_PAIR_SUMS_DIRECT_SYMBOL}\n#undef {PB1_ROW_PAIR_GATE_UP_SYMBOL}\n#undef {PB1_ROW_PAIR_RESIDUAL_SYMBOL}\n#undef {PB1_ROW_PAIR_DIRECT_SYMBOL}"
                )
            } else if replace_gate_pair {
                format!(
                    "#define {PB1_ROW_PAIR_DIRECT_SYMBOL} {PB1_DIRECT_SYMBOL}\n#define {PB1_ROW_PAIR_RESIDUAL_SYMBOL} {PB1_DOWN_RESIDUAL_SYMBOL}\n#define {PB1_ROW_PAIR_GATE_UP_SYMBOL} {PB1_GATE_UP_SYMBOL}\n{PB1_ROW_PAIR}\n#undef {PB1_ROW_PAIR_GATE_UP_SYMBOL}\n#undef {PB1_ROW_PAIR_RESIDUAL_SYMBOL}\n#undef {PB1_ROW_PAIR_DIRECT_SYMBOL}"
                )
            } else {
                format!(
                    "#define {PB1_ROW_PAIR_DIRECT_SYMBOL} {PB1_DIRECT_SYMBOL}\n#define {PB1_ROW_PAIR_RESIDUAL_SYMBOL} {PB1_DOWN_RESIDUAL_SYMBOL}\n#define {PB1_ROW_PAIR_GATE_UP_SYMBOL} {PB1_GATE_UP_SYMBOL}_row_pair_unused\n{PB1_ROW_PAIR}\n#undef {PB1_ROW_PAIR_GATE_UP_SYMBOL}\n#undef {PB1_ROW_PAIR_RESIDUAL_SYMBOL}\n#undef {PB1_ROW_PAIR_DIRECT_SYMBOL}"
                )
            }
        });
        let mut sources = vec![
            base.as_str(),
            gate.as_str(),
            vector.as_str(),
            multiwarp.as_deref().unwrap_or(""),
        ];
        if let Some(source) = branchless_begin.as_deref() {
            sources.push(source);
        }
        if narrow_ffn_headers {
            sources.push(PB1_MMVQ4X128_NARROW_HEADER);
        }
        sources.extend([
            mmvq_ffn.unwrap_or(""),
            mmvq_mixer.unwrap_or(""),
            mmvq_attention.unwrap_or(""),
        ]);
        if replace_mmvq_ffn {
            sources.push(PB1_MMVQ4X128_GATE_ROWS2_SHARED);
        }
        if let Some(source) = branchless_end {
            sources.push(source);
        }
        if variant == CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptTile8_4x128 {
            sources.push(PROMPT_TILED8);
        }
        let specialized_prompt_source = match variant {
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactors4x128 => {
                Some(pair_factor_prompt_vector_tile4_source())
            }
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsFusedFullAttention4x128 => {
                Some(pair_factor_prompt_vector_tile4_source())
            }
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsGate8x256Down4x128 => {
                Some(pair_factor_prompt_vector_tile4_source())
            }
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8DecodePairFactors4x128 => {
                Some(pair_factor_prompt_vector_tile4_source())
            }
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsDownRowPair4x128 => {
                Some(pair_factor_prompt_vector_tile4_source())
            }
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsSequentialRows2_4x128 => {
                Some(pair_factor_prompt_vector_tile4_source())
            }
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsLaunchBounds14_4x128 => {
                Some(pair_factor_prompt_vector_tile4_source())
            }
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsStreamingLoads4x128 => {
                Some(pair_factor_prompt_vector_tile4_source())
            }
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptSharedTile8FusedNormQ8PairFactors8x256 => {
                Some(pair_factor_prompt_vector_tile4_source())
            }
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptSourceRowTile8FusedNormQ8PairFactors2x64 => {
                Some(pair_factor_prompt_vector_tile4_source())
            }
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsCooperativeFfn4x128 => {
                Some(pair_factor_prompt_vector_tile4_source())
            }
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsGateUpOutputQ8_2x128 => {
                Some(pair_factor_prompt_vector_tile4_source())
            }
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsDecodeNarrowHeaders4x128 => {
                Some(pair_factor_prompt_vector_tile4_source())
            }
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsHalfBroadcast4x128 => {
                Some(pair_factor_half_broadcast_prompt_vector_tile4_source())
            }
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsNarrowPairHeaders4x128 => {
                Some(pair_factor_narrow_pair_headers_prompt_vector_tile4_source())
            }
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptRowParallel4FusedNormQ8PairFactors4x128 => {
                Some(prompt_row_parallel4_source())
            }
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptGateUpRoleParallel4FusedNormQ8PairFactors4x128 => {
                Some(prompt_gate_up_role_parallel4_source())
            }
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8AllPairFactors4x128 => {
                Some(all_pair_factor_prompt_vector_tile4_source())
            }
            _ => None,
        };
        if matches!(
            variant,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4_4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8_4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfn8x256MixerAttentionPromptVectorTile4FusedNormQ8
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfn2x64MixerAttentionPromptVectorTile4FusedNormQ8
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8RecurrentUpdateOutput
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8RecurrentSplit64
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8CompactDownSums4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactors4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsFusedFullAttention4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsHalfBroadcast4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsNarrowPairHeaders4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptRowParallel4FusedNormQ8PairFactors4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptGateUpRoleParallel4FusedNormQ8PairFactors4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8AllPairFactors4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsGate8x256Down4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8DecodePairFactors4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsDownRowPair4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsSequentialRows2_4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsLaunchBounds14_4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsStreamingLoads4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptSharedTile8FusedNormQ8PairFactors8x256
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptSourceRowTile8FusedNormQ8PairFactors2x64
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsCooperativeFfn4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsGateUpOutputQ8_2x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsDecodeNarrowHeaders4x128
        ) {
            sources.push(specialized_prompt_source.as_deref().unwrap_or(PROMPT_VECTOR_TILE4));
        }
        if variant
            == CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptSharedTile8FusedNormQ8PairFactors8x256
        {
            sources.push(PROMPT_SHARED_TILE8);
        }
        if variant
            == CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptSourceRowTile8FusedNormQ8PairFactors2x64
        {
            sources.push(PROMPT_SOURCE_ROW_TILE8);
        }
        if variant
            == CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsCooperativeFfn4x128
        {
            sources.push(COOPERATIVE_FFN_ISLAND);
        }
        if variant
            == CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsGateUpOutputQ8_2x128
        {
            sources.push(GATE_UP_OUTPUT_QUANT);
        }
        sources.extend([
            partial_sums.as_deref().unwrap_or(""),
            compact_partial_sums.as_deref().unwrap_or(""),
            row_pair.as_deref().unwrap_or(""),
            FACTORS,
            TILED,
            TOKEN_IO,
        ]);
        return sources.join("\n");
    }
    // Match the qualified external recipe byte-for-byte, retaining independent originals.
    let base = format!("#define {BATCH_SYMBOL} {BATCH_SYMBOL}_bundled_unused_batch\n{BASE}\n#undef {BATCH_SYMBOL}\n{ACTIVE_BATCH}");
    let gate = format!(
        "{HALF}{}",
        GATE_UP.replace("lokai_f16_to_f32(", "lokai_probe_q8_half_hw(")
    );
    let aliases = ALIASED_SYMBOLS
        .iter()
        .map(|s| format!("#define {s} {s}_bundled_unused\n"))
        .collect::<String>();
    [
        base.as_str(),
        gate.as_str(),
        FORWARD,
        ACTIVE_TILED,
        aliases.as_str(),
        GATE_UP,
        FACTORS,
        TILED,
        TOKEN_IO,
    ]
    .join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::Digest;

    #[test]
    fn automatic_selection_is_only_bundled_tile4() {
        for mode in ["off", "warp", "unknown"] {
            assert_eq!(
                select_body_variant(mode, None, false).unwrap(),
                CudaQ4Q8BodyVariant::Reference
            );
        }
        assert_eq!(
            select_body_variant("tile4", None, false).unwrap(),
            CudaQ4Q8BodyVariant::Optimized
        );
        assert_eq!(
            select_body_variant("off", Some("pb1_vector_headers"), false).unwrap(),
            CudaQ4Q8BodyVariant::Pb1VectorHeaders
        );
        assert_eq!(
            select_body_variant("tile4", None, true).unwrap(),
            CudaQ4Q8BodyVariant::Reference
        );
    }

    #[test]
    fn explicit_reference_and_invalid_requests_are_not_silent_fallbacks() {
        assert_eq!(
            select_body_variant("tile4", Some("reference"), false).unwrap(),
            CudaQ4Q8BodyVariant::Reference
        );
        assert!(select_body_variant("off", Some("optimized"), false).is_err());
        assert!(select_body_variant("off", Some("pb1_vector_headers"), true).is_err());
        assert!(select_body_variant("tile4", Some("optimized"), true).is_err());
        assert!(select_body_variant("tile4", Some("typo"), false).is_err());
    }

    #[test]
    fn original_sources_and_external_append_contract_are_retained() {
        assert_eq!(
            projection_source(None, CudaQ4Q8BodyVariant::Reference),
            [BASE, GATE_UP, FACTORS, TILED, TOKEN_IO].join("\n")
        );
        assert_eq!(
            projection_source(Some("external"), CudaQ4Q8BodyVariant::Optimized),
            ["external", GATE_UP, FACTORS, TILED, TOKEN_IO].join("\n")
        );
    }

    #[test]
    fn bundled_variants_retain_the_strict_down_residual_symbol() {
        for variant in [
            CudaQ4Q8BodyVariant::Reference,
            CudaQ4Q8BodyVariant::Optimized,
            CudaQ4Q8BodyVariant::Pb1VectorHeaders,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMultiwarpDown,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMultiwarpFfn4x128,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersRowPair,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersRowPairFfn,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersRowPairQ8Sums,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfn4x128,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixer4x128,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttention4x128,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionBroadcast4x128,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionIndex32_4x128,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionBranchlessFactors4x128,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionNarrowHeaders4x128,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionFastMath4x128,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionFusedNormQ8_4x128,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionQ8Sums4x128,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfn8x256MixerAttentionPromptVectorTile4FusedNormQ8,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfn2x64MixerAttentionPromptVectorTile4FusedNormQ8,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8RecurrentUpdateOutput,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8RecurrentSplit64,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8CompactDownSums4x128,
        ] {
            assert!(projection_source(None, variant).contains(PB1_DOWN_RESIDUAL_SYMBOL));
        }
        assert!(!projection_source(
            Some("external_without_fused_residual"),
            CudaQ4Q8BodyVariant::Reference,
        )
        .contains(PB1_DOWN_RESIDUAL_SYMBOL));
    }

    #[test]
    fn qualified_recipe_keeps_abi_math_and_original_aliases() {
        let source = projection_source(None, CudaQ4Q8BodyVariant::Optimized);
        assert_eq!(GATE_UP.matches("lokai_f16_to_f32(").count(), 4);
        assert!(source.contains("cvt.f32.f16"));
        assert!(!source.contains("if constexpr"));
        assert!(source.contains("float acc[Active] = {}, up_acc[Active] = {}"));
        assert!(source.ends_with(TOKEN_IO));
        for symbol in ALIASED_SYMBOLS {
            assert!(source.contains(&format!("#define {symbol} {symbol}_bundled_unused\n")));
        }
    }

    #[test]
    fn pb1_vector_header_variant_replaces_only_pb1_q8_symbols() {
        let source = projection_source(None, CudaQ4Q8BodyVariant::Pb1VectorHeaders);
        assert!(source.contains(&format!(
            "#define {PB1_DIRECT_SYMBOL} {PB1_DIRECT_SYMBOL}_reference"
        )));
        assert!(source.contains(&format!(
            "#define {PB1_GATE_UP_SYMBOL} {PB1_GATE_UP_SYMBOL}_reference"
        )));
        assert!(source.contains("lokai_q4_q8_pb1_vector_header_warp_row"));
        assert!(source.contains("lokai_mlf_q4_k_q8_1_grouped_flat4_warp_row_f32"));
        assert!(source.ends_with(TOKEN_IO));
    }

    #[test]
    fn pb1_multiwarp_down_variant_replaces_only_the_fused_down_symbol() {
        let source = projection_source(None, CudaQ4Q8BodyVariant::Pb1VectorHeadersMultiwarpDown);
        assert!(source.contains(&format!(
            "#define {PB1_DOWN_RESIDUAL_SYMBOL} {PB1_DOWN_RESIDUAL_SYMBOL}_reference"
        )));
        assert!(source.contains("lokai_probe_q4_q8_multiwarp_row<false, true, 4>"));
        assert!(source.contains("LOKAI_Q4_Q8_MULTIWARP_ROW(4)"));
        assert!(source.contains(PB1_GATE_UP_SYMBOL));
        assert!(source.ends_with(TOKEN_IO));
    }

    #[test]
    fn pb1_multiwarp_ffn4x128_replaces_all_pb1_ffn_symbols() {
        let source =
            projection_source(None, CudaQ4Q8BodyVariant::Pb1VectorHeadersMultiwarpFfn4x128);
        assert!(!source.contains(&format!(
            "#define {PB1_DIRECT_SYMBOL} {PB1_DIRECT_SYMBOL}_vector_reference"
        )));
        assert!(source.contains(&format!(
            "#define {PB1_DOWN_RESIDUAL_SYMBOL} {PB1_DOWN_RESIDUAL_SYMBOL}_vector_reference"
        )));
        assert!(source.contains(&format!(
            "#define {PB1_GATE_UP_SYMBOL} {PB1_GATE_UP_SYMBOL}_vector_reference"
        )));
        assert!(source.contains("lokai_probe_q4_q8_multiwarp_row<false, true, 4>"));
        assert!(source.contains("lokai_probe_q4_q8_multiwarp_row<true, false, 4>"));
        assert!(source.ends_with(TOKEN_IO));
    }

    #[test]
    fn pb1_mmvq_ffn4x128_replaces_only_pb1_ffn_symbols() {
        let source = projection_source(None, CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfn4x128);
        assert!(!source.contains(&format!(
            "#define {PB1_DIRECT_SYMBOL} {PB1_DIRECT_SYMBOL}_vector_reference"
        )));
        assert!(source.contains(&format!(
            "#define {PB1_DOWN_RESIDUAL_SYMBOL} {PB1_DOWN_RESIDUAL_SYMBOL}_vector_reference"
        )));
        assert!(source.contains(&format!(
            "#define {PB1_GATE_UP_SYMBOL} {PB1_GATE_UP_SYMBOL}_vector_reference"
        )));
        assert!(source.contains("lokai_probe_q4_q8_mmvq4x128_row<false, true>"));
        assert!(source.contains("lokai_probe_q4_q8_mmvq4x128_row<true, false>"));
        assert!(source.ends_with(TOKEN_IO));
    }

    #[test]
    fn pb1_mmvq_ffn8x256_keeps_code20_non_ffn_sources() {
        let candidate = projection_source(
            None,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfn8x256MixerAttentionPromptVectorTile4FusedNormQ8,
        );
        assert!(candidate.contains("#define LOKAI_Q4_Q8_MMVQ_FFN_WARPS 8U"));
        assert!(candidate.contains("false, true, LOKAI_Q4_Q8_MMVQ_FFN_WARPS"));
        assert!(candidate.contains("true, false, LOKAI_Q4_Q8_MMVQ_FFN_WARPS"));
        assert!(candidate.contains("void lokai_probe_q4_q8_mmvq4x128_row("));
        assert!(candidate.contains("_mmvq4x128_internal"));
        assert!(candidate.contains("lokai_probe_q4_k_q8_grouped_mmvq4x128_f32"));
        assert!(candidate.contains(PROMPT_VECTOR_TILE4));
        assert!(candidate.ends_with(TOKEN_IO));
    }

    #[test]
    fn pb1_mmvq_ffn2x64_keeps_code20_non_ffn_sources() {
        let candidate = projection_source(
            None,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfn2x64MixerAttentionPromptVectorTile4FusedNormQ8,
        );
        assert!(candidate.contains("#define LOKAI_Q4_Q8_MMVQ_FFN_WARPS 2U"));
        assert!(candidate.contains("false, true, LOKAI_Q4_Q8_MMVQ_FFN_WARPS"));
        assert!(candidate.contains("true, false, LOKAI_Q4_Q8_MMVQ_FFN_WARPS"));
        assert!(candidate.contains("void lokai_probe_q4_q8_mmvq4x128_row("));
        assert!(candidate.contains("_mmvq4x128_internal"));
        assert!(candidate.contains("lokai_probe_q4_k_q8_grouped_mmvq4x128_f32"));
        assert!(candidate.contains(PROMPT_VECTOR_TILE4));
        assert!(candidate.ends_with(TOKEN_IO));
    }

    #[test]
    fn recurrent_update_output_variant_keeps_code20_projection_source_exact() {
        let baseline = projection_source(
            None,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8_4x128,
        );
        let candidate = projection_source(
            None,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8RecurrentUpdateOutput,
        );
        assert_eq!(candidate, baseline);
    }

    #[test]
    fn recurrent_split64_variant_keeps_code20_projection_source_exact() {
        let baseline = projection_source(
            None,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8_4x128,
        );
        let candidate = projection_source(
            None,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8RecurrentSplit64,
        );
        assert_eq!(candidate, baseline);
    }

    #[test]
    fn compact_down_sums_variant_replaces_only_down_sum_preparation() {
        let baseline = projection_source(
            None,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8_4x128,
        );
        let candidate = projection_source(
            None,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8CompactDownSums4x128,
        );
        assert_ne!(candidate, baseline);
        assert!(candidate.contains(&format!(
            "#define {Q8_COMPACT_SUMS_QUANTIZE_SYMBOL} {Q8_QUANTIZE_SYMBOL}"
        )));
        assert!(candidate.contains("lokai_probe_q4_q8_mmvq4x128_row<false, true, true>("));
        assert!(candidate.contains("lokai_probe_q4_q8_mmvq4x128_row<true, false, false>("));
        assert!(candidate.contains("lokai_probe_q4_q8_mmvq4x128_row<false, false>("));
        assert!(candidate.contains("const unsigned int* compact_sums"));
        assert!(candidate.contains("(int)(short)(packed_sum0 & 0xFFFFU)"));
        assert!(candidate.contains("low_bits | (high_bits << 16U)"));
        assert!(candidate.contains("unsigned long long group_count = batch * groups_per_row;"));
        assert!(!PB1_COMPACT_PARTIAL_SUMS.contains("batch != 1ULL"));
        assert!(candidate.contains(PROMPT_VECTOR_TILE4));
        assert!(candidate.ends_with(TOKEN_IO));
    }

    #[test]
    fn pb1_mmvq_ffn_mixer4x128_keeps_output_symbol_separate() {
        let source =
            projection_source(None, CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixer4x128);
        assert!(source.contains("lokai_probe_q4_q8_mmvq4x128_row<false, false>"));
        assert!(source.contains("lokai_probe_q4_k_q8_mmvq4x128_row_f32"));
        assert!(source.contains(PB1_DIRECT_SYMBOL));
        assert!(source.ends_with(TOKEN_IO));
    }

    #[test]
    fn pb1_mmvq_attention4x128_adds_only_the_distinct_grouped_symbol() {
        let source = projection_source(
            None,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttention4x128,
        );
        assert!(source.contains("lokai_probe_q4_k_q8_grouped_mmvq4x128_f32"));
        assert!(source.contains("lokai_probe_q4_k_q8_mmvq4x128_row_f32"));
        assert!(source.contains("lokai_mlf_q4_k_q8_1_grouped_flat4_warp_row_f32"));
        assert!(source.ends_with(TOKEN_IO));
    }

    #[test]
    fn pb1_mmvq_broadcast4x128_reuses_invariants_without_changing_symbols() {
        let source = projection_source(
            None,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionBroadcast4x128,
        );
        assert!(source.contains("unsigned int half_mask"));
        assert!(source.contains("__shfl_sync(half_mask, header.x, half_base)"));
        assert!(source.contains("__shfl_sync(half_mask, scale0, pair_source_lane)"));
        assert!(source.contains(PB1_DOWN_RESIDUAL_SYMBOL));
        assert!(source.contains(PB1_GATE_UP_SYMBOL));
        assert!(source.contains("lokai_probe_q4_k_q8_grouped_mmvq4x128_f32"));
        assert!(source.ends_with(TOKEN_IO));
    }

    #[test]
    fn pb1_mmvq_index32_4x128_guards_span_and_keeps_exact_symbols() {
        let source = projection_source(
            None,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionIndex32_4x128,
        );
        assert!(source.contains("rows > 4294967295ULL / row_bytes_wide"));
        assert!(source.contains("unsigned int row_base"));
        assert!(source.contains("unsigned int activation_base"));
        assert!(source.contains("lokai_probe_q4_q8_mmvq4x128_index32_row<false, false>"));
        assert!(!source.contains("lokai_probe_q4_q8_mmvq4x128_row<false, false>"));
        assert!(source.contains(PB1_DOWN_RESIDUAL_SYMBOL));
        assert!(source.contains(PB1_GATE_UP_SYMBOL));
        assert!(source.contains("lokai_probe_q4_k_q8_grouped_mmvq4x128_f32"));
        assert!(source.ends_with(TOKEN_IO));
    }

    #[test]
    fn pb1_mmvq_branchless_factors_replaces_only_internal_factor_extraction() {
        let source = projection_source(
            None,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionBranchlessFactors4x128,
        );
        assert!(source.contains("unsigned int high_mask = 0U - (pair >> 1U)"));
        assert!(source.contains(
            "#define lokai_q4_q8_pb1_header_factors lokai_q4_q8_pb1_header_factors_branchless"
        ));
        assert!(source.contains("#undef lokai_q4_q8_pb1_header_factors"));
        assert!(source.contains(PB1_DOWN_RESIDUAL_SYMBOL));
        assert!(source.contains(PB1_GATE_UP_SYMBOL));
        assert!(source.contains("lokai_probe_q4_k_q8_grouped_mmvq4x128_f32"));
        assert!(source.ends_with(TOKEN_IO));
    }

    #[test]
    fn pb1_mmvq_narrow_headers_load_only_required_header_words() {
        let ffn = narrow_mmvq_ffn_source();
        let attention = narrow_mmvq_attention_source();
        for candidate in [&ffn, &attention] {
            assert!(candidate
                .contains("unsigned int header_dm = *(const unsigned int*)(payload + base);"));
            assert!(!candidate.contains("uint4 header = *(const uint4*)(payload + base);"));
            assert!(candidate.contains("lokai_q4_q8_mmvq_narrow_factors"));
        }
        assert!(ffn.contains(
            "unsigned int second_header_dm = *(const unsigned int*)(second_payload + base);"
        ));
        assert!(!ffn.contains("uint4 second_header ="));

        let source = projection_source(
            None,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionNarrowHeaders4x128,
        );
        assert!(source.contains("lokai_q4_q8_mmvq_narrow_factors"));
        assert!(source.contains(PB1_DOWN_RESIDUAL_SYMBOL));
        assert!(source.contains(PB1_GATE_UP_SYMBOL));
        assert!(source.contains("lokai_probe_q4_k_q8_grouped_mmvq4x128_f32"));
        assert!(source.contains("lokai_probe_q4_k_q8_mmvq4x128_row_f32"));
        assert!(source.ends_with(TOKEN_IO));
    }

    #[test]
    fn pb1_mmvq_fast_math_keeps_the_current_code10_source() {
        let control = projection_source(
            None,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttention4x128,
        );
        let candidate = projection_source(
            None,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionFastMath4x128,
        );
        assert_eq!(candidate, control);
        let digest = sha2::Sha256::digest(control.as_bytes());
        assert_eq!(
            format!("{digest:x}"),
            "e917af2a469f2e8ff9743c4a8312b2895a572436c62c92e6ac1921bda07aa2d6"
        );
        assert!(candidate.ends_with(TOKEN_IO));
    }

    #[test]
    fn pb1_mmvq_fused_norm_q8_keeps_the_current_code10_projection_source() {
        let control = projection_source(
            None,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttention4x128,
        );
        let candidate = projection_source(
            None,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionFusedNormQ8_4x128,
        );
        assert_eq!(candidate, control);
        let digest = sha2::Sha256::digest(control.as_bytes());
        assert_eq!(
            format!("{digest:x}"),
            "e917af2a469f2e8ff9743c4a8312b2895a572436c62c92e6ac1921bda07aa2d6"
        );
    }

    #[test]
    fn pb1_vector_headers_owns_the_exact_fused_down_symbol() {
        let source = projection_source(None, CudaQ4Q8BodyVariant::Pb1VectorHeaders);
        assert!(source.contains(&format!(
            "#define {PB1_DOWN_RESIDUAL_SYMBOL} {PB1_DOWN_RESIDUAL_SYMBOL}_reference"
        )));
        assert!(source.contains("float acc = lokai_q4_q8_pb1_vector_header_row_value("));
        assert!(source.contains("out[row] = residual[row] + residual_scale * projected;"));
    }

    #[test]
    fn pb1_row_pair_variant_replaces_only_direct_q8_symbols() {
        let source = projection_source(None, CudaQ4Q8BodyVariant::Pb1VectorHeadersRowPair);
        assert!(source.contains(&format!(
            "#define {PB1_ROW_PAIR_DIRECT_SYMBOL} {PB1_DIRECT_SYMBOL}"
        )));
        assert!(source.contains(&format!(
            "#define {PB1_ROW_PAIR_RESIDUAL_SYMBOL} {PB1_DOWN_RESIDUAL_SYMBOL}"
        )));
        assert!(source.contains(&format!(
            "#define {PB1_ROW_PAIR_GATE_UP_SYMBOL} {PB1_GATE_UP_SYMBOL}_row_pair_unused"
        )));
        assert!(source.contains("lokai_q4_q8_row_pair_warp<false, true, false>"));
        assert!(source.contains("out[row1] = residual[row1] + residual_scale * (alpha * value1);"));
        assert!(source.contains("lokai_mlf_q4_k_q8_1_grouped_flat4_warp_row_f32"));
        assert!(source.ends_with(TOKEN_IO));
    }

    #[test]
    fn pb1_row_pair_ffn_variant_replaces_gate_up_with_exact_row_pair() {
        let source = projection_source(None, CudaQ4Q8BodyVariant::Pb1VectorHeadersRowPairFfn);
        assert!(source.contains(&format!(
            "#define {PB1_ROW_PAIR_DIRECT_SYMBOL} {PB1_DIRECT_SYMBOL}"
        )));
        assert!(source.contains(&format!(
            "#define {PB1_ROW_PAIR_RESIDUAL_SYMBOL} {PB1_DOWN_RESIDUAL_SYMBOL}"
        )));
        assert!(source.contains(&format!(
            "#define {PB1_ROW_PAIR_GATE_UP_SYMBOL} {PB1_GATE_UP_SYMBOL}"
        )));
        assert!(source.contains(&format!(
            "#define {PB1_GATE_UP_SYMBOL} {PB1_GATE_UP_SYMBOL}_vector_reference"
        )));
        assert!(source.contains("lokai_q4_q8_row_pair_warp<true, false, false>"));
        assert!(source.ends_with(TOKEN_IO));
    }

    #[test]
    fn pb1_row_pair_q8_sums_replaces_quantizer_and_all_ffn_symbols() {
        let source = projection_source(None, CudaQ4Q8BodyVariant::Pb1VectorHeadersRowPairQ8Sums);
        assert!(source.contains(&format!(
            "#define {Q8_QUANTIZE_SYMBOL} {Q8_QUANTIZE_SYMBOL}_reference"
        )));
        assert!(source.contains(&format!(
            "#define {Q8_PARTIAL_SUMS_QUANTIZE_SYMBOL} {Q8_QUANTIZE_SYMBOL}"
        )));
        assert!(source.contains(&format!(
            "#define {PB1_ROW_PAIR_SUMS_DIRECT_SYMBOL} {PB1_DIRECT_SYMBOL}"
        )));
        assert!(source.contains(&format!(
            "#define {PB1_ROW_PAIR_SUMS_RESIDUAL_SYMBOL} {PB1_DOWN_RESIDUAL_SYMBOL}"
        )));
        assert!(source.contains(&format!(
            "#define {PB1_ROW_PAIR_SUMS_GATE_UP_SYMBOL} {PB1_GATE_UP_SYMBOL}"
        )));
        assert!(source.contains(&format!(
            "#define {PB1_GATE_UP_SYMBOL} {PB1_GATE_UP_SYMBOL}_vector_reference"
        )));
        assert!(source.contains("lokai_q4_q8_row_pair_warp<true, false, true>"));
        assert!(source.ends_with(TOKEN_IO));
    }

    #[test]
    fn pb1_mmvq_q8_sums_preserves_geometry_and_replaces_repeated_sum_dp4a() {
        let source = projection_source(
            None,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionQ8Sums4x128,
        );
        assert!(source.contains(&format!(
            "#define {Q8_PARTIAL_SUMS_QUANTIZE_SYMBOL} {Q8_QUANTIZE_SYMBOL}"
        )));
        assert!(source.contains("const float* partial_sums = q8_scales + (cols >> 5U);"));
        assert!(source.contains("partial_sums[partial0 + 4ULL]"));
        let repeated_sum = "int sum0 = lokai_dp4a_s32(0x01010101, activation00, 0);";
        let control = projection_source(
            None,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttention4x128,
        );
        assert!(source.matches(repeated_sum).count() < control.matches(repeated_sum).count());
        assert!(source.contains("blockDim.x != 128U"));
        assert!(source.contains(PB1_DOWN_RESIDUAL_SYMBOL));
        assert!(source.contains(PB1_GATE_UP_SYMBOL));
        assert!(source.contains("lokai_probe_q4_k_q8_grouped_mmvq4x128_f32"));
        assert!(source.ends_with(TOKEN_IO));
    }

    #[test]
    fn prompt_tile8_variant_adds_only_candidate_symbols_to_the_current_code10_family() {
        let control = projection_source(
            None,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttention4x128,
        );
        let candidate = projection_source(
            None,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptTile8_4x128,
        );
        assert!(!control.contains("lokai_probe_q4_k_q8_tile8_f32"));
        assert!(!control.contains("lokai_probe_q4_k_gate_up_silu_q8_tile8_f32"));
        assert!(candidate.contains("lokai_probe_q4_k_q8_tile8_f32"));
        assert!(candidate.contains("lokai_probe_q4_k_gate_up_silu_q8_tile8_f32"));
        assert!(candidate.contains("float lokai_prompt_q8_half_hw(unsigned short bits)"));
        assert!(candidate.contains("unsigned int lokai_prompt_q4_factor_word("));
        assert!(candidate.ends_with(TOKEN_IO));
        let digest = sha2::Sha256::digest(control.as_bytes());
        assert_eq!(
            format!("{digest:x}"),
            "e917af2a469f2e8ff9743c4a8312b2895a572436c62c92e6ac1921bda07aa2d6"
        );
    }

    #[test]
    fn prompt_vector_tile4_variant_adds_only_candidate_symbols_to_the_current_code10_family() {
        let control = projection_source(
            None,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttention4x128,
        );
        let candidate = projection_source(
            None,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4_4x128,
        );
        assert!(!control.contains("lokai_probe_q4_k_q8_vector_header_tile4_f32"));
        assert!(!control.contains("lokai_probe_q4_k_gate_up_silu_q8_vector_header_tile4_f32"));
        assert!(!control.contains("_static_prompt_reference"));
        assert!(!control.contains("lokai_q4_batch_warp_active<2>"));
        assert!(candidate.contains("lokai_probe_q4_k_q8_vector_header_tile4_f32"));
        assert!(candidate.contains("lokai_probe_q4_k_q8_grouped_vector_header_tile4_f32"));
        assert!(candidate.contains("lokai_probe_q4_k_gate_up_silu_q8_vector_header_tile4_f32"));
        assert!(candidate.contains("_static_prompt_reference"));
        assert!(candidate.contains("lokai_q4_batch_warp_active<2>"));
        assert!(candidate.contains("lokai_prompt_q4_q8_vector_tile4_impl<Pair, Residual, 2>"));
        assert!(candidate.contains("remaining == 2ULL"));
        assert!(candidate.ends_with(TOKEN_IO));
        let digest = sha2::Sha256::digest(control.as_bytes());
        assert_eq!(
            format!("{digest:x}"),
            "e917af2a469f2e8ff9743c4a8312b2895a572436c62c92e6ac1921bda07aa2d6"
        );
    }

    #[test]
    fn pb1_mmvq_rows_share_one_launch_without_changing_row_local_reduction() {
        let source = projection_source(
            None,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactors4x128,
        );
        assert!(source.contains("(unsigned long long)blockIdx.y >= batch"));
        assert!(source.contains("unsigned long long activation_row_base = batch_row * cols;"));
        assert!(source.contains("unsigned long long scale_row_base = batch_row * (cols >> 5U);"));
        assert!(source.contains("unsigned long long output_row = batch_row * rows + row;"));
        assert!(source.contains("for (unsigned long long block = (unsigned long long)block_slot;"));
        assert!(source.contains("for (unsigned int offset = 16U; offset > 0U; offset >>= 1U)"));
        assert!(!PB1_MMVQ4X128_FFN.contains("batch != 1ULL || rows == 0ULL || cols == 0ULL"));
        assert!(source.contains("lokai_mlf_q4_k_gate_up_silu_q8_1_rows2_shared_f32"));
    }

    #[test]
    fn prompt_vector_tile4_fused_norm_variant_keeps_the_code19_projection_source() {
        let control = projection_source(
            None,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4_4x128,
        );
        let candidate = projection_source(
            None,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8_4x128,
        );
        assert_eq!(candidate, control);
        assert!(candidate.contains("lokai_probe_q4_k_q8_vector_header_tile4_f32"));
        assert!(candidate.contains("lokai_probe_q4_k_q8_grouped_vector_header_tile4_f32"));
        assert!(candidate.contains("lokai_probe_q4_k_gate_up_silu_q8_vector_header_tile4_f32"));
        assert!(candidate.ends_with(TOKEN_IO));
    }

    #[test]
    fn prompt_vector_tile4_pair_factors_changes_only_integer_factor_ownership() {
        let baseline = projection_source(
            None,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8_4x128,
        );
        let candidate = projection_source(
            None,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactors4x128,
        );
        assert_ne!(candidate, baseline);
        assert_eq!(
            candidate
                .matches("__shfl_sync(0xFFFFFFFFU, word, pair << 3U)")
                .count(),
            1
        );
        assert_eq!(
            candidate
                .matches("__shfl_sync(0xFFFFFFFFU, uw, pair << 3U)")
                .count(),
            1
        );
        assert_eq!(
            candidate
                .matches("unsigned int word = lokai_q4_q8_pb1_header_factors(header, pair);")
                .count(),
            1
        );
        assert_eq!(candidate.matches("(lane & 7U) == 0U").count(), 2);
        assert_eq!(
            candidate
                .matches("unsigned int word;\n        if (Pair) {")
                .count(),
            1
        );
        assert_eq!(
            candidate
                .matches("lokai_q4_q8_pb1_header_factors(header, pair)")
                .count(),
            baseline
                .matches("lokai_q4_q8_pb1_header_factors(header, pair)")
                .count()
                + 1
        );
        assert_eq!(
            candidate
                .matches("lokai_q4_q8_pb1_header_factors(up_header, pair)")
                .count(),
            baseline
                .matches("lokai_q4_q8_pb1_header_factors(up_header, pair)")
                .count()
        );
        assert!(candidate.contains("lokai_probe_q4_k_q8_vector_header_tile4_f32"));
        assert!(candidate.contains("lokai_probe_q4_k_q8_grouped_vector_header_tile4_f32"));
        assert!(candidate.contains("lokai_probe_q4_k_gate_up_silu_q8_vector_header_tile4_f32"));
        assert!(candidate.ends_with(TOKEN_IO));
    }

    #[test]
    fn prompt_vector_tile4_all_pair_factors_share_every_prompt_factor_word() {
        let baseline = projection_source(
            None,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactors4x128,
        );
        let candidate = projection_source(
            None,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8AllPairFactors4x128,
        );
        assert_ne!(candidate, baseline);
        assert_eq!(
            candidate
                .matches("__shfl_sync(0xFFFFFFFFU, word, pair << 3U)")
                .count(),
            2
        );
        assert_eq!(
            candidate
                .matches("__shfl_sync(0xFFFFFFFFU, uw, pair << 3U)")
                .count(),
            1
        );
        assert_eq!(
            candidate
                .matches("unsigned int word = lokai_q4_q8_pb1_header_factors(header, pair);")
                .count(),
            0
        );
        assert_eq!(candidate.matches("(lane & 7U) == 0U").count(), 3);
        assert_eq!(
            candidate
                .matches("lokai_q4_q8_pb1_header_factors(header, pair)")
                .count()
                + 1,
            baseline
                .matches("lokai_q4_q8_pb1_header_factors(header, pair)")
                .count()
        );
        assert!(candidate.contains("lokai_probe_q4_k_q8_vector_header_tile4_f32"));
        assert!(candidate.contains("lokai_probe_q4_k_q8_grouped_vector_header_tile4_f32"));
        assert!(candidate.contains("lokai_probe_q4_k_gate_up_silu_q8_vector_header_tile4_f32"));
        assert!(candidate.ends_with(TOKEN_IO));
    }

    #[test]
    fn prompt_vector_tile4_split_gate_down_geometry_reuses_code26_math_source() {
        let control = projection_source(
            None,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactors4x128,
        );
        let candidate = projection_source(
            None,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsGate8x256Down4x128,
        );
        assert_eq!(candidate, control);
        assert_eq!(
            projection_source_sha256(
                CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsGate8x256Down4x128
            ),
            projection_source_sha256(
                CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactors4x128
            )
        );
    }

    #[test]
    fn prompt_vector_tile4_pair_factor_half_broadcast_changes_only_pair_scales() {
        let baseline = projection_source(
            None,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactors4x128,
        );
        let candidate = projection_source(
            None,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsHalfBroadcast4x128,
        );
        assert_ne!(candidate, baseline);
        for value in ["d", "dm", "ud", "udm"] {
            assert_eq!(
                candidate
                    .matches(&format!("__shfl_sync(0xFFFFFFFFU, {value}, 0U)"))
                    .count(),
                1
            );
        }
        assert_eq!(
            candidate
                .matches("__shfl_sync(0xFFFFFFFFU, word, pair << 3U)")
                .count(),
            baseline
                .matches("__shfl_sync(0xFFFFFFFFU, word, pair << 3U)")
                .count()
        );
        assert_eq!(
            candidate
                .matches("__shfl_sync(0xFFFFFFFFU, uw, pair << 3U)")
                .count(),
            baseline
                .matches("__shfl_sync(0xFFFFFFFFU, uw, pair << 3U)")
                .count()
        );
        assert_eq!(
            candidate.matches("if (Pair) {").count(),
            baseline.matches("if (Pair) {").count() + 1
        );
        assert!(candidate.contains("lokai_probe_q4_k_q8_vector_header_tile4_f32"));
        assert!(candidate.contains("lokai_probe_q4_k_q8_grouped_vector_header_tile4_f32"));
        assert!(candidate.contains("lokai_probe_q4_k_gate_up_silu_q8_vector_header_tile4_f32"));
        assert!(candidate.ends_with(TOKEN_IO));
    }

    #[test]
    fn prompt_vector_tile4_pair_factors_narrow_only_pair_headers() {
        let baseline = projection_source(
            None,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactors4x128,
        );
        let candidate = projection_source(
            None,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsNarrowPairHeaders4x128,
        );
        assert_ne!(candidate, baseline);
        assert_eq!(candidate.matches("unsigned int header_dm =").count(), 1);
        assert_eq!(candidate.matches("unsigned int up_header_dm =").count(), 1);
        assert_eq!(candidate.matches("uint4 factor_header =").count(), 1);
        assert_eq!(candidate.matches("uint4 up_factor_header =").count(), 1);
        assert_eq!(
            candidate
                .matches("__shfl_sync(0xFFFFFFFFU, word, pair << 3U)")
                .count(),
            baseline
                .matches("__shfl_sync(0xFFFFFFFFU, word, pair << 3U)")
                .count()
        );
        assert_eq!(
            candidate
                .matches("__shfl_sync(0xFFFFFFFFU, uw, pair << 3U)")
                .count(),
            baseline
                .matches("__shfl_sync(0xFFFFFFFFU, uw, pair << 3U)")
                .count()
        );
        for value in ["d", "dm", "ud", "udm"] {
            assert!(!candidate.contains(&format!("__shfl_sync(0xFFFFFFFFU, {value}, 0U)")));
        }
        assert!(candidate.contains("lokai_probe_q4_k_q8_vector_header_tile4_f32"));
        assert!(candidate.contains("lokai_probe_q4_k_q8_grouped_vector_header_tile4_f32"));
        assert!(candidate.contains("lokai_probe_q4_k_gate_up_silu_q8_vector_header_tile4_f32"));
        assert!(candidate.ends_with(TOKEN_IO));
    }

    #[test]
    fn prompt_row_parallel4_shares_one_source_tile_across_four_exact_row_chains() {
        let baseline = projection_source(
            None,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactors4x128,
        );
        let candidate = projection_source(
            None,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptRowParallel4FusedNormQ8PairFactors4x128,
        );
        assert_ne!(candidate, baseline);
        assert!(candidate.contains("lokai_prompt_q4_q8_row_parallel4_impl"));
        assert!(candidate.contains("unsigned int batch_row = threadIdx.x >> 5U"));
        assert!(candidate.contains("unsigned long long row = (unsigned long long)blockIdx.x"));
        assert!(candidate.contains("batch != 4ULL"));
        assert!(candidate.contains("__shared__ unsigned int gate_q_shared[32]"));
        assert!(candidate.contains("if (batch_row == 0U)"));
        assert!(candidate.contains("gate_q_shared[lane]"));
        assert!(candidate.contains("lokai_probe_q4_k_q8_grouped_vector_header_tile4_f32"));
        assert!(candidate.contains("lokai_prompt_q4_q8_vector_tile4_impl"));
        assert!(candidate.contains("lokai_probe_q4_k_q8_vector_header_tile4_serial_reference_f32"));
        assert!(candidate.contains("if (batch == 4ULL)"));
        assert!(candidate.ends_with(TOKEN_IO));
    }

    #[test]
    fn prompt_gate_up_role_parallel4_splits_roles_without_replacing_down() {
        let candidate = projection_source(
            None,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptGateUpRoleParallel4FusedNormQ8PairFactors4x128,
        );
        assert!(candidate.contains("lokai_prompt_q4_q8_gate_up_role_parallel4_impl"));
        assert!(candidate.contains("bool up_role = (warp & 1U) != 0U"));
        assert!(candidate.contains("__shared__ float role_values[8][4]"));
        assert!(candidate
            .contains("lokai_probe_q4_k_gate_up_silu_q8_vector_header_tile4_serial_reference_f32"));
        assert!(!candidate.contains("lokai_probe_q4_k_q8_vector_header_tile4_serial_reference_f32"));
        assert!(candidate.contains("lokai_probe_q4_k_q8_grouped_vector_header_tile4_f32"));
        assert!(candidate.ends_with(TOKEN_IO));
    }

    #[test]
    fn decode_pair_factors_changes_only_the_decode_ffn_source() {
        let source = projection_source(
            None,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8DecodePairFactors4x128,
        );
        assert!(source.contains("PB1 MMVQ FFN candidate that shares only Q4_K factor extraction"));
        assert!(source.contains("factors = __shfl_sync(half_mask, factors, pair_source_lane)"));
        assert!(source.contains("second_factors = __shfl_sync("));
        assert!(source.contains("lokai_probe_q4_k_gate_up_silu_q8_vector_header_tile4_f32"));
        assert!(source.contains("lokai_probe_q4_k_q8_grouped_mmvq4x128_f32"));
        assert!(source.ends_with(TOKEN_IO));
    }

    #[test]
    fn down_row_pair_changes_only_the_decode_down_source() {
        let source = projection_source(
            None,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsDownRowPair4x128,
        );
        assert!(source.contains("lokai_probe_q4_q8_mmvq4x128_down_row_pair"));
        assert!(source.contains("unsigned long long row0 = (unsigned long long)blockIdx.x << 1U"));
        assert!(source.contains(
            "lokai_mlf_q4_k_q8_1_flat_linear_direct_warp_row_residual_f32_single_row_internal"
        ));
        assert!(source.contains("lokai_mlf_q4_k_gate_up_silu_q8_1_dp4a_warp_row_f32"));
        assert!(source.contains("lokai_probe_q4_k_q8_grouped_mmvq4x128_f32"));
        assert!(source.ends_with(TOKEN_IO));
    }

    #[test]
    fn fused_full_attention_variant_preserves_the_accepted_projection_source() {
        let control = projection_source(
            None,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactors4x128,
        );
        let candidate = projection_source(
            None,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsFusedFullAttention4x128,
        );
        assert_eq!(candidate, control);
    }

    #[test]
    fn sequential_rows2_changes_only_the_decode_ffn_source() {
        let control = projection_source(
            None,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactors4x128,
        );
        let candidate = projection_source(
            None,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsSequentialRows2_4x128,
        );
        assert_ne!(candidate, control);
        assert!(candidate.contains("executes two adjacent output rows"));
        assert!(candidate.contains("void lokai_probe_q4_q8_mmvq4x128_row("));
        assert!(candidate.contains("_single_row_internal"));
        assert!(candidate.contains("first_row = (unsigned long long)blockIdx.x << 1U"));
        assert!(candidate.contains("#pragma unroll 1"));
        assert!(candidate.contains("lokai_probe_q4_q8_mmvq4x128_sequential_rows2<false, true>"));
        assert!(candidate.contains("lokai_probe_q4_q8_mmvq4x128_sequential_rows2<true, false>"));
        assert!(candidate.contains("lokai_probe_q4_k_q8_grouped_mmvq4x128_f32"));
        assert!(candidate.contains("lokai_probe_q4_k_q8_vector_header_tile4_f32"));
        assert!(candidate.ends_with(TOKEN_IO));
    }

    #[test]
    fn launch_bounds14_changes_only_the_two_decode_ffn_entry_points() {
        let control = projection_source(
            None,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactors4x128,
        );
        let candidate = projection_source(
            None,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsLaunchBounds14_4x128,
        );
        let launch_bounds = "__launch_bounds__(128, 14) ";
        assert_ne!(candidate, control);
        assert_eq!(candidate.matches(launch_bounds).count(), 2);
        assert_eq!(candidate.replace(launch_bounds, ""), control);
        assert!(candidate.ends_with(TOKEN_IO));
    }

    #[test]
    fn streaming_loads_change_only_decode_ffn_q4_payload_reads() {
        let control = projection_source(
            None,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactors4x128,
        );
        let candidate = projection_source(
            None,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsStreamingLoads4x128,
        );
        assert_ne!(candidate, control);
        assert_eq!(candidate.matches("__ldcs(").count(), 6);
        assert!(candidate.contains("uint4 header = __ldcs((const uint4*)(payload + base));"));
        assert!(candidate
            .contains("uint4 second_header = __ldcs((const uint4*)(second_payload + base));"));
        assert!(candidate
            .contains("int activation00 = *(const int*)(q8 + activation_group0 + position0);"));
        let restored = candidate
            .replace(
                "uint4 header = __ldcs((const uint4*)(payload + base));",
                "uint4 header = *(const uint4*)(payload + base);",
            )
            .replace(
                "uint4 second_header = __ldcs((const uint4*)(second_payload + base));",
                "uint4 second_header = *(const uint4*)(second_payload + base);",
            )
            .replace(
                "unsigned int packed0 = __ldcs((const unsigned int*)(payload + packed_base + position0));",
                "unsigned int packed0 = *(const unsigned int*)(payload + packed_base + position0);",
            )
            .replace(
                "unsigned int packed1 = __ldcs((const unsigned int*)(payload + packed_base + position1));",
                "unsigned int packed1 = *(const unsigned int*)(payload + packed_base + position1);",
            )
            .replace(
                "? __ldcs((const unsigned int*)(second_payload + packed_base + position0))",
                "? *(const unsigned int*)(second_payload + packed_base + position0)",
            )
            .replace(
                "? __ldcs((const unsigned int*)(second_payload + packed_base + position1))",
                "? *(const unsigned int*)(second_payload + packed_base + position1)",
            );
        assert_eq!(restored, control);
    }

    #[test]
    fn shared_tile8_changes_only_prompt_ffn_source_ownership() {
        let control = projection_source(
            None,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactors4x128,
        );
        let candidate = projection_source(
            None,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptSharedTile8FusedNormQ8PairFactors8x256,
        );
        assert_ne!(candidate, control);
        assert!(candidate.contains("lokai_prompt_q4_q8_shared_tile8_impl"));
        assert!(candidate.contains("__shared__ __align__(16) unsigned char source_tiles[4][288]"));
        assert!(candidate.contains("lokai_probe_q4_k_q8_tile8_f32"));
        assert!(candidate.contains("lokai_probe_q4_k_gate_up_silu_q8_tile8_f32"));
        assert!(candidate.contains("lokai_probe_q4_k_q8_grouped_vector_header_tile4_f32"));
        assert!(candidate.ends_with(TOKEN_IO));
    }

    #[test]
    fn source_row_tile8_stages_one_complete_output_row() {
        let control = projection_source(
            None,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactors4x128,
        );
        let candidate = projection_source(
            None,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptSourceRowTile8FusedNormQ8PairFactors2x64,
        );
        assert_ne!(candidate, control);
        assert!(candidate.contains("lokai_prompt_q4_q8_source_row_tile8_impl"));
        assert!(candidate.contains("unsigned char source_row[Pair ? 5760 : 9792]"));
        assert!(candidate.contains("blockDim.x != 64U"));
        assert!(candidate.contains("lokai_probe_q4_k_q8_tile8_f32"));
        assert!(candidate.contains("lokai_probe_q4_k_gate_up_silu_q8_tile8_f32"));
        assert!(candidate.contains("lokai_probe_q4_k_q8_grouped_vector_header_tile4_f32"));
        assert!(candidate.ends_with(TOKEN_IO));
    }

    #[test]
    fn cooperative_ffn_island_preserves_code26_sources_and_adds_one_entry_point() {
        let control = projection_source(
            None,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactors4x128,
        );
        let candidate = projection_source(
            None,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsCooperativeFfn4x128,
        );
        assert_ne!(candidate, control);
        assert!(candidate.contains("lokai_cooperative_grid_workspace"));
        assert!(candidate.contains("lokai_mlf_q4_k_q8_1_cooperative_ffn_island_f32"));
        assert!(candidate.contains("lokai_cooperative_grid_sync()"));
        assert!(candidate.contains("lokai_probe_q4_k_q8_grouped_vector_header_tile4_f32"));
        assert!(candidate.ends_with(TOKEN_IO));
    }

    #[test]
    fn gate_up_output_quant_preserves_code26_sources_and_adds_local_q8_output() {
        let control = projection_source(
            None,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactors4x128,
        );
        let candidate = projection_source(
            None,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsGateUpOutputQ8_2x128,
        );
        assert_ne!(candidate, control);
        assert!(candidate.contains("lokai_mlf_q4_k_gate_up_silu_q8_1_group32_f32_q8"));
        assert!(candidate.contains("__shared__ float group_values[32]"));
        assert!(candidate.contains("output_scales[blockIdx.x] = scale"));
        assert!(candidate.contains("lokai_probe_q4_k_q8_grouped_vector_header_tile4_f32"));
        assert!(candidate.ends_with(TOKEN_IO));
    }

    #[test]
    fn decode_narrow_headers_change_only_the_ffn_decode_source() {
        let control = projection_source(
            None,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactors4x128,
        );
        let candidate = projection_source(
            None,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsDecodeNarrowHeaders4x128,
        );
        assert_ne!(candidate, control);
        assert!(candidate.contains("lokai_q4_q8_mmvq_narrow_factors"));
        assert!(
            candidate.contains("unsigned int header_dm = *(const unsigned int*)(payload + base);")
        );
        assert!(candidate.contains("__shfl_sync(0xFFFFFFFFU, word, pair << 3U)"));
        assert_eq!(
            candidate
                .matches("lokai_q4_q8_mmvq_narrow_factors(")
                .count(),
            3
        );
        assert!(candidate.contains("lokai_probe_q4_k_q8_mmvq4x128_row_f32"));
        assert!(candidate.contains("uint4 header = *(const uint4*)(payload + base);"));
        assert!(!candidate.contains("lokai_mlf_q4_k_gate_up_silu_q8_1_group32_f32_q8"));
        assert!(candidate.ends_with(TOKEN_IO));
    }

    #[test]
    fn body_variant_names_and_codes_round_trip() {
        for variant in [
            CudaQ4Q8BodyVariant::Reference,
            CudaQ4Q8BodyVariant::Optimized,
            CudaQ4Q8BodyVariant::Pb1VectorHeaders,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMultiwarpDown,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMultiwarpFfn4x128,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersRowPair,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersRowPairFfn,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersRowPairQ8Sums,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfn4x128,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixer4x128,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttention4x128,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionBroadcast4x128,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionIndex32_4x128,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionBranchlessFactors4x128,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionNarrowHeaders4x128,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionFastMath4x128,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionFusedNormQ8_4x128,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionQ8Sums4x128,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptTile8_4x128,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4_4x128,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8_4x128,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfn8x256MixerAttentionPromptVectorTile4FusedNormQ8,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfn2x64MixerAttentionPromptVectorTile4FusedNormQ8,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8RecurrentUpdateOutput,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8RecurrentSplit64,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8CompactDownSums4x128,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactors4x128,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsHalfBroadcast4x128,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsNarrowPairHeaders4x128,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptRowParallel4FusedNormQ8PairFactors4x128,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptGateUpRoleParallel4FusedNormQ8PairFactors4x128,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8AllPairFactors4x128,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsGate8x256Down4x128,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8DecodePairFactors4x128,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsDownRowPair4x128,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsFusedFullAttention4x128,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsSequentialRows2_4x128,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsLaunchBounds14_4x128,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsStreamingLoads4x128,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptSharedTile8FusedNormQ8PairFactors8x256,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptSourceRowTile8FusedNormQ8PairFactors2x64,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsCooperativeFfn4x128,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsGateUpOutputQ8_2x128,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsDecodeNarrowHeaders4x128,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsParallelState4x128,
        ] {
            assert_eq!(
                CudaQ4Q8BodyVariant::from_name(variant.name()).unwrap(),
                variant
            );
            assert_eq!(
                CudaQ4Q8BodyVariant::from_code(variant.code()),
                Some(variant)
            );
        }
    }

    #[test]
    fn parallel_state_variant_reuses_accepted_code26_projection_source() {
        let control = CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactors4x128;
        let candidate = CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsParallelState4x128;
        assert_eq!(
            projection_source(None, candidate),
            projection_source(None, control)
        );
        assert_eq!(
            projection_source_sha256(candidate),
            projection_source_sha256(control)
        );
    }
}
