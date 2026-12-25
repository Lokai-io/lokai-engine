//! Qwen3.6 dense device-authoritative block-tail contract.
//!
//! Tensor identity belongs to the model adapter. Backends execute these
//! explicit roles without inferring architecture from tensor-name suffixes.

use crate::{DenseBlockRolePlan, DenseTensorBinding};
use std::collections::BTreeSet;
use std::fmt;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DenseDeviceChainCapabilities {
    pub resident_block_input: bool,
    pub resident_mixer_output: bool,
    pub resident_post_attention_norm: bool,
    pub resident_gate_up: bool,
    pub resident_activation: bool,
    pub resident_down_projection: bool,
    pub resident_residual_output: bool,
    pub physical_completion_event: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DenseDeviceBlockContract {
    pub block_index: usize,
    pub active_rows: usize,
    pub post_attention_norm: DenseTensorBinding,
    pub gate: DenseTensorBinding,
    pub up: DenseTensorBinding,
    pub down: DenseTensorBinding,
    /// The block output remains device-authoritative. Host materialization is
    /// deferred to an explicit downstream boundary such as the output head.
    pub device_output_authoritative: bool,
    /// Every transient allocation and source lease is retained until this
    /// block's physical backend event completes.
    pub completion_owns_resource_leases: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DenseDeviceChainCapability {
    ResidentBlockInput,
    ResidentMixerOutput,
    ResidentPostAttentionNorm,
    ResidentGateUp,
    ResidentActivation,
    ResidentDownProjection,
    ResidentResidualOutput,
    PhysicalCompletionEvent,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DenseDeviceChainError {
    ZeroActiveRows,
    MissingCapability(DenseDeviceChainCapability),
    InvalidTensorRole {
        expected: &'static str,
        actual: &'static str,
    },
    EmptyTensorName(&'static str),
    DuplicateTensorName(String),
}

impl fmt::Display for DenseDeviceChainError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for DenseDeviceChainError {}

/// Admit one complete dense block tail without imposing an artificial PB2+
/// requirement. PB1 is valid when the backend owns every physical lifecycle
/// stage and can receipt one completion event for the complete tail.
pub fn plan_dense_device_block(
    block: &DenseBlockRolePlan,
    active_rows: usize,
    capabilities: DenseDeviceChainCapabilities,
) -> Result<DenseDeviceBlockContract, DenseDeviceChainError> {
    if active_rows == 0 {
        return Err(DenseDeviceChainError::ZeroActiveRows);
    }
    require_capabilities(capabilities)?;
    validate_binding(&block.post_attention_norm, "post_attention_norm")?;
    validate_binding(&block.gate, "ffn.gate")?;
    validate_binding(&block.up, "ffn.up")?;
    validate_binding(&block.down, "ffn.down")?;

    let mut names = BTreeSet::new();
    for binding in [
        &block.post_attention_norm,
        &block.gate,
        &block.up,
        &block.down,
    ] {
        if !names.insert(binding.name.as_str()) {
            return Err(DenseDeviceChainError::DuplicateTensorName(
                binding.name.clone(),
            ));
        }
    }

    Ok(DenseDeviceBlockContract {
        block_index: block.block_index,
        active_rows,
        post_attention_norm: block.post_attention_norm.clone(),
        gate: block.gate.clone(),
        up: block.up.clone(),
        down: block.down.clone(),
        device_output_authoritative: true,
        completion_owns_resource_leases: true,
    })
}

fn require_capabilities(
    capabilities: DenseDeviceChainCapabilities,
) -> Result<(), DenseDeviceChainError> {
    for (present, capability) in [
        (
            capabilities.resident_block_input,
            DenseDeviceChainCapability::ResidentBlockInput,
        ),
        (
            capabilities.resident_mixer_output,
            DenseDeviceChainCapability::ResidentMixerOutput,
        ),
        (
            capabilities.resident_post_attention_norm,
            DenseDeviceChainCapability::ResidentPostAttentionNorm,
        ),
        (
            capabilities.resident_gate_up,
            DenseDeviceChainCapability::ResidentGateUp,
        ),
        (
            capabilities.resident_activation,
            DenseDeviceChainCapability::ResidentActivation,
        ),
        (
            capabilities.resident_down_projection,
            DenseDeviceChainCapability::ResidentDownProjection,
        ),
        (
            capabilities.resident_residual_output,
            DenseDeviceChainCapability::ResidentResidualOutput,
        ),
        (
            capabilities.physical_completion_event,
            DenseDeviceChainCapability::PhysicalCompletionEvent,
        ),
    ] {
        if !present {
            return Err(DenseDeviceChainError::MissingCapability(capability));
        }
    }
    Ok(())
}

fn validate_binding(
    binding: &DenseTensorBinding,
    expected_role: &'static str,
) -> Result<(), DenseDeviceChainError> {
    if binding.role != expected_role {
        return Err(DenseDeviceChainError::InvalidTensorRole {
            expected: expected_role,
            actual: binding.role,
        });
    }
    if binding.name.trim().is_empty() {
        return Err(DenseDeviceChainError::EmptyTensorName(expected_role));
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DenseDeviceChainPromotionEvidence {
    pub baseline_total_token_wall_ns: u64,
    pub candidate_total_token_wall_ns: u64,
    pub baseline_host_visible_completions: u64,
    pub candidate_host_visible_completions: u64,
    pub accepted_tokens_exact: bool,
    pub ordered_topk_exact: bool,
    pub hidden_fallbacks: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DenseDeviceChainPromotionError {
    MissingBaseline,
    TokenWallNotLower,
    HostVisibleCompletionsNotLower,
    AcceptedTokensChanged,
    OrderedTopkChanged,
    HiddenFallback,
}

impl fmt::Display for DenseDeviceChainPromotionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for DenseDeviceChainPromotionError {}

pub fn validate_dense_device_chain_promotion(
    evidence: DenseDeviceChainPromotionEvidence,
) -> Result<(), DenseDeviceChainPromotionError> {
    if evidence.baseline_total_token_wall_ns == 0 || evidence.baseline_host_visible_completions == 0
    {
        return Err(DenseDeviceChainPromotionError::MissingBaseline);
    }
    if !evidence.accepted_tokens_exact {
        return Err(DenseDeviceChainPromotionError::AcceptedTokensChanged);
    }
    if !evidence.ordered_topk_exact {
        return Err(DenseDeviceChainPromotionError::OrderedTopkChanged);
    }
    if evidence.hidden_fallbacks != 0 {
        return Err(DenseDeviceChainPromotionError::HiddenFallback);
    }
    if evidence.candidate_total_token_wall_ns >= evidence.baseline_total_token_wall_ns {
        return Err(DenseDeviceChainPromotionError::TokenWallNotLower);
    }
    if evidence.candidate_host_visible_completions >= evidence.baseline_host_visible_completions {
        return Err(DenseDeviceChainPromotionError::HostVisibleCompletionsNotLower);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DenseFullAttentionRolePlan, DenseMixerRolePlan, DenseTensorBinding};

    fn binding(slot: u64, role: &'static str, name: &str) -> DenseTensorBinding {
        DenseTensorBinding {
            plan_slot: slot,
            role,
            name: name.to_string(),
            mlf_relative_path: format!("{name}.mlf"),
            shape: vec![4, 4],
            qtype: "Q4_K".to_string(),
            source_bytes: 16,
        }
    }

    fn block() -> DenseBlockRolePlan {
        let prefix = "model.language_model.layers.0";
        DenseBlockRolePlan {
            block_index: 0,
            input_norm: binding(1, "input_norm", &format!("{prefix}.input_layernorm.weight")),
            mixer: DenseMixerRolePlan::Full(Box::new(DenseFullAttentionRolePlan {
                q_proj: binding(
                    2,
                    "full.q_proj",
                    &format!("{prefix}.self_attn.q_proj.weight"),
                ),
                k_proj: binding(
                    3,
                    "full.k_proj",
                    &format!("{prefix}.self_attn.k_proj.weight"),
                ),
                v_proj: binding(
                    4,
                    "full.v_proj",
                    &format!("{prefix}.self_attn.v_proj.weight"),
                ),
                o_proj: binding(
                    5,
                    "full.o_proj",
                    &format!("{prefix}.self_attn.o_proj.weight"),
                ),
                q_norm: binding(
                    6,
                    "full.q_norm",
                    &format!("{prefix}.self_attn.q_norm.weight"),
                ),
                k_norm: binding(
                    7,
                    "full.k_norm",
                    &format!("{prefix}.self_attn.k_norm.weight"),
                ),
            })),
            post_attention_norm: binding(
                8,
                "post_attention_norm",
                &format!("{prefix}.post_attention_layernorm.weight"),
            ),
            gate: binding(9, "ffn.gate", &format!("{prefix}.mlp.gate_proj.weight")),
            up: binding(10, "ffn.up", &format!("{prefix}.mlp.up_proj.weight")),
            down: binding(11, "ffn.down", &format!("{prefix}.mlp.down_proj.weight")),
        }
    }

    fn capabilities() -> DenseDeviceChainCapabilities {
        DenseDeviceChainCapabilities {
            resident_block_input: true,
            resident_mixer_output: true,
            resident_post_attention_norm: true,
            resident_gate_up: true,
            resident_activation: true,
            resident_down_projection: true,
            resident_residual_output: true,
            physical_completion_event: true,
        }
    }

    #[test]
    fn pb1_admits_complete_device_owned_block_tail() {
        let plan = plan_dense_device_block(&block(), 1, capabilities()).unwrap();
        assert_eq!(plan.active_rows, 1);
        assert!(plan.device_output_authoritative);
        assert!(plan.completion_owns_resource_leases);
        assert!(plan.gate.name.ends_with(".mlp.gate_proj.weight"));
    }

    #[test]
    fn missing_physical_event_fails_closed() {
        let mut available = capabilities();
        available.physical_completion_event = false;
        assert_eq!(
            plan_dense_device_block(&block(), 1, available),
            Err(DenseDeviceChainError::MissingCapability(
                DenseDeviceChainCapability::PhysicalCompletionEvent
            ))
        );
    }

    #[test]
    fn architecture_roles_are_explicit_not_inferred_from_labels() {
        let mut block = block();
        block.gate.role = "ffn.up";
        assert_eq!(
            plan_dense_device_block(&block, 1, capabilities()),
            Err(DenseDeviceChainError::InvalidTensorRole {
                expected: "ffn.gate",
                actual: "ffn.up",
            })
        );
    }

    #[test]
    fn promotion_requires_wall_and_completion_reduction_with_exact_evidence() {
        let evidence = DenseDeviceChainPromotionEvidence {
            baseline_total_token_wall_ns: 100,
            candidate_total_token_wall_ns: 70,
            baseline_host_visible_completions: 6,
            candidate_host_visible_completions: 1,
            accepted_tokens_exact: true,
            ordered_topk_exact: true,
            hidden_fallbacks: 0,
        };
        validate_dense_device_chain_promotion(evidence).unwrap();

        assert_eq!(
            validate_dense_device_chain_promotion(DenseDeviceChainPromotionEvidence {
                candidate_total_token_wall_ns: 100,
                ..evidence
            }),
            Err(DenseDeviceChainPromotionError::TokenWallNotLower)
        );
        assert_eq!(
            validate_dense_device_chain_promotion(DenseDeviceChainPromotionEvidence {
                candidate_host_visible_completions: 6,
                ..evidence
            }),
            Err(DenseDeviceChainPromotionError::HostVisibleCompletionsNotLower)
        );
    }
}
