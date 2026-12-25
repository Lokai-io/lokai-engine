//! Qwen3.5/3.6/3.8 Q4 binding for the model-neutral prefill engine.
//!
//! This file binds model shape and context policy only. The prompt-wide CUDA
//! provider remains non-promoting until its qualified selected-block and
//! source-lease paths also close long-context memory, failure-rewind, and
//! production lifecycle requirements.

use crate::q4_row_set::{
    QWEN35_Q4_DEVICE_KV_MAX_SUPPORTED_CONTEXT_ROWS, QWEN35_Q4_PB1_MAX_QUALIFIED_CONTEXT_ROWS,
};
use lokai_backend_cuda::q4_token_body_contract::Q4_TOKEN_BODY_BLOCK_COUNT;
use lokai_runtime_core::{PrefillExecutionError, PrefillExecutionPlan, PrefillSequence};

pub const QWEN35_Q4_PROMPT_WIDE_PREFILL_PROVIDER_ID: &str =
    "lokai.model.qwen35.q4.prompt_wide_prefill.cuda.v1";
pub const QWEN35_Q4_PROMPT_WIDE_PREFILL_REQUIRED_ENTRYPOINT: &str =
    "lokai_cuda_q4_prompt_block_prefill_v1";
pub const QWEN35_Q4_PROMPT_WIDE_PREFILL_ADMISSION_STATUS: &str =
    "selected_block_source_lease_and_attention_append_tile_exact_candidate_query2_and_tile512_rejected_bf16_tensor_core_advances_to_broader_semantic_qualification_nondefault";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Qwen35Q4PrefillContextTier {
    QualifiedPb1,
    Candidate32k,
}

impl Qwen35Q4PrefillContextTier {
    pub const fn maximum_context_rows(self) -> u64 {
        match self {
            Self::QualifiedPb1 => QWEN35_Q4_PB1_MAX_QUALIFIED_CONTEXT_ROWS,
            Self::Candidate32k => QWEN35_Q4_DEVICE_KV_MAX_SUPPORTED_CONTEXT_ROWS,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::QualifiedPb1 => "qualified_pb1_16k",
            Self::Candidate32k => "candidate_32k_nonpromoting",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen35Q4PromptWidePrefillBinding {
    pub provider_id: &'static str,
    pub required_entrypoint: &'static str,
    pub admission_status: &'static str,
    pub context_tier: Qwen35Q4PrefillContextTier,
    pub plan: PrefillExecutionPlan,
}

impl Qwen35Q4PromptWidePrefillBinding {
    pub const fn provider_entrypoint_qualified(&self) -> bool {
        true
    }

    pub const fn physical_source_lease_qualified(&self) -> bool {
        true
    }

    pub const fn exact_attention_append_tile_qualified(&self) -> bool {
        true
    }

    pub const fn exact_attention_query2_rejected_for_performance(&self) -> bool {
        true
    }

    pub const fn tile512_rejected_for_performance_and_cross_geometry_drift(&self) -> bool {
        true
    }

    pub const fn bf16_tensor_core_advances_to_broader_semantic_qualification(&self) -> bool {
        true
    }

    pub const fn bf16_tensor_core_production_admitted(&self) -> bool {
        false
    }

    pub const fn provider_entrypoint_admitted(&self) -> bool {
        false
    }
}

pub fn bind_qwen35_q4_prompt_wide_prefill(
    context_tier: Qwen35Q4PrefillContextTier,
    tile_rows: u32,
    sequences: Vec<PrefillSequence>,
) -> Result<Qwen35Q4PromptWidePrefillBinding, PrefillExecutionError> {
    let block_count = u32::try_from(Q4_TOKEN_BODY_BLOCK_COUNT).map_err(|_| {
        PrefillExecutionError::InvalidPlan("qwen35_q4_block_count_exceeds_u32".into())
    })?;
    let plan = PrefillExecutionPlan::new(
        block_count,
        tile_rows,
        context_tier.maximum_context_rows(),
        sequences,
    )?;
    Ok(Qwen35Q4PromptWidePrefillBinding {
        provider_id: QWEN35_Q4_PROMPT_WIDE_PREFILL_PROVIDER_ID,
        required_entrypoint: QWEN35_Q4_PROMPT_WIDE_PREFILL_REQUIRED_ENTRYPOINT,
        admission_status: QWEN35_Q4_PROMPT_WIDE_PREFILL_ADMISSION_STATUS,
        context_tier,
        plan,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn candidate_32k_plan_binds_the_exact_qwen_block_shape() {
        let binding = bind_qwen35_q4_prompt_wide_prefill(
            Qwen35Q4PrefillContextTier::Candidate32k,
            4_096,
            vec![PrefillSequence {
                sequence_id: 1,
                cache_rows_before: 0,
                prompt_rows: 32_767,
            }],
        )
        .expect("candidate plan");

        assert_eq!(binding.plan.block_count, 64);
        assert_eq!(binding.plan.tiles_per_block().unwrap(), 8);
        assert_eq!(binding.plan.total_prompt_rows().unwrap(), 32_767);
        assert_eq!(binding.context_tier.as_str(), "candidate_32k_nonpromoting");
        assert!(binding.provider_entrypoint_qualified());
        assert!(binding.physical_source_lease_qualified());
        assert!(binding.exact_attention_append_tile_qualified());
        assert!(binding.exact_attention_query2_rejected_for_performance());
        assert!(binding.tile512_rejected_for_performance_and_cross_geometry_drift());
        assert!(binding.bf16_tensor_core_advances_to_broader_semantic_qualification());
        assert!(!binding.bf16_tensor_core_production_admitted());
        assert!(!binding.provider_entrypoint_admitted());
    }

    #[test]
    fn qualified_tier_rejects_a_candidate_32k_prompt() {
        let result = bind_qwen35_q4_prompt_wide_prefill(
            Qwen35Q4PrefillContextTier::QualifiedPb1,
            4_096,
            vec![PrefillSequence {
                sequence_id: 1,
                cache_rows_before: 0,
                prompt_rows: 32_767,
            }],
        );
        assert!(matches!(result, Err(PrefillExecutionError::InvalidPlan(_))));
    }

    #[test]
    fn multiple_sequences_share_one_block_major_plan() {
        let binding = bind_qwen35_q4_prompt_wide_prefill(
            Qwen35Q4PrefillContextTier::QualifiedPb1,
            2_048,
            vec![
                PrefillSequence {
                    sequence_id: 7,
                    cache_rows_before: 1_024,
                    prompt_rows: 4_096,
                },
                PrefillSequence {
                    sequence_id: 8,
                    cache_rows_before: 0,
                    prompt_rows: 3_000,
                },
            ],
        )
        .expect("multi-sequence plan");

        assert_eq!(binding.plan.sequences.len(), 2);
        assert_eq!(binding.plan.tiles_per_block().unwrap(), 4);
        assert_eq!(binding.plan.total_prompt_rows().unwrap(), 7_096);
    }
}
