//! Compiled, content-bound execution plan for one dense Qwen3.6/3.8 BF16 session.
//!
//! Complete linear- and full-attention transformer-block components own every
//! model-body source. The terminal component owns embedding publication, final
//! norm, output-head projection, and device top-k. The plan performs no
//! inference and contains no compatibility-engine callback.

use crate::{
    DenseMixerRolePlan, DenseTensorBinding, DenseTensorRolePlan, Qwen35ModelGeometry,
    QWEN36_BF16_FULL_BLOCK_MODULE_ID, QWEN36_BF16_LINEAR_FULL_BLOCK_MODULE_ID,
    QWEN36_BF16_TERMINAL_MODULE_ID,
};
use lokai_runtime_core::MlfSourceCatalog;
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;

pub const QWEN36_BF16_SESSION_PLAN_SCHEMA_V1: &str = "lokai.qwen36_bf16_session_plan.v1";
pub const QWEN36_BF16_SESSION_BLOCKS: usize = 64;
pub const QWEN36_BF16_SESSION_LINEAR_BLOCKS: usize = 48;
pub const QWEN36_BF16_SESSION_FULL_BLOCKS: usize = 16;
pub const QWEN36_BF16_SESSION_HIDDEN: usize = 5_120;
pub const QWEN36_BF16_SESSION_FFN: usize = 17_408;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Qwen36Bf16MixerKind {
    Linear,
    Full,
}

impl Qwen36Bf16MixerKind {
    pub const fn id(self) -> &'static str {
        match self {
            Self::Linear => "linear",
            Self::Full => "full",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen36Bf16SessionSource {
    pub plan_slot: u64,
    pub source_bytes: u64,
    pub identity_sha256: [u8; 32],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen36Bf16SessionBlockPlan {
    pub block_index: usize,
    pub mixer_kind: Qwen36Bf16MixerKind,
    pub component_ids: Vec<&'static str>,
    pub component_sources: Vec<Qwen36Bf16SessionSource>,
    /// Reserved for boundaries not yet owned by a complete block component.
    pub composition_sources: Vec<Qwen36Bf16SessionSource>,
    pub exact_source_bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen36Bf16SessionPlan {
    pub schema_version: &'static str,
    pub role_plan_fingerprint_sha256: [u8; 32],
    pub catalog_sha256: [u8; 32],
    pub plan_fingerprint_sha256: [u8; 32],
    pub blocks: Vec<Qwen36Bf16SessionBlockPlan>,
    /// Embedding, final norm, and output head in execution order.
    pub terminal_component_id: &'static str,
    pub terminal_sources: Vec<Qwen36Bf16SessionSource>,
    pub linear_block_count: usize,
    pub full_block_count: usize,
    pub component_source_count: usize,
    pub composition_source_count: usize,
    pub terminal_source_count: usize,
    pub exact_source_count: usize,
    pub exact_source_bytes: u64,
}

/// Compile one immutable 64-block BF16 execution plan from admitted model
/// geometry, semantic roles, and exact MLF coordinates.
pub fn compile_qwen36_bf16_session_plan(
    catalog: &MlfSourceCatalog,
    role_plan: &DenseTensorRolePlan,
    geometry: &Qwen35ModelGeometry,
) -> Result<Qwen36Bf16SessionPlan, String> {
    validate_geometry(role_plan, geometry)?;
    if catalog.len() != role_plan.role_count() {
        return Err(format!(
            "qwen36_bf16_session_catalog_count:{}!={}",
            catalog.len(),
            role_plan.role_count()
        ));
    }

    let mut assigned_slots = BTreeSet::new();
    let mut blocks = Vec::with_capacity(role_plan.blocks.len());
    let mut linear_block_count = 0usize;
    let mut full_block_count = 0usize;
    let mut component_source_count = 0usize;
    let mut composition_source_count = 0usize;

    for block in &role_plan.blocks {
        if block.block_index != blocks.len() {
            return Err(format!(
                "qwen36_bf16_session_block_order:{}!={}",
                block.block_index,
                blocks.len()
            ));
        }
        let (mixer_kind, component_ids, component_bindings, composition_bindings) =
            match &block.mixer {
                DenseMixerRolePlan::Linear(linear) => {
                    linear_block_count += 1;
                    (
                        Qwen36Bf16MixerKind::Linear,
                        vec![QWEN36_BF16_LINEAR_FULL_BLOCK_MODULE_ID],
                        vec![
                            &block.input_norm,
                            &linear.in_proj_qkv,
                            &linear.in_proj_z,
                            &linear.in_proj_a,
                            &linear.in_proj_b,
                            &linear.conv1d,
                            &linear.a_log,
                            &linear.dt_bias,
                            &linear.norm,
                            &linear.out_proj,
                            &block.post_attention_norm,
                            &block.gate,
                            &block.up,
                            &block.down,
                        ],
                        vec![],
                    )
                }
                DenseMixerRolePlan::Full(full) => {
                    full_block_count += 1;
                    (
                        Qwen36Bf16MixerKind::Full,
                        vec![QWEN36_BF16_FULL_BLOCK_MODULE_ID],
                        vec![
                            &block.input_norm,
                            &full.q_proj,
                            &full.k_proj,
                            &full.v_proj,
                            &full.o_proj,
                            &full.q_norm,
                            &full.k_norm,
                            &block.post_attention_norm,
                            &block.gate,
                            &block.up,
                            &block.down,
                        ],
                        vec![],
                    )
                }
            };
        let component_sources = bind_sources(
            catalog,
            block.block_index,
            "component",
            &component_bindings,
            &mut assigned_slots,
        )?;
        let composition_sources = bind_sources(
            catalog,
            block.block_index,
            "composition",
            &composition_bindings,
            &mut assigned_slots,
        )?;
        component_source_count = component_source_count.saturating_add(component_sources.len());
        composition_source_count =
            composition_source_count.saturating_add(composition_sources.len());
        let exact_source_bytes = component_sources
            .iter()
            .chain(&composition_sources)
            .map(|source| source.source_bytes)
            .try_fold(0u64, |total, bytes| total.checked_add(bytes))
            .ok_or_else(|| {
                format!(
                    "qwen36_bf16_session_block_source_bytes_overflow:b{}",
                    block.block_index
                )
            })?;
        blocks.push(Qwen36Bf16SessionBlockPlan {
            block_index: block.block_index,
            mixer_kind,
            component_ids,
            component_sources,
            composition_sources,
            exact_source_bytes,
        });
    }

    if linear_block_count != QWEN36_BF16_SESSION_LINEAR_BLOCKS
        || full_block_count != QWEN36_BF16_SESSION_FULL_BLOCKS
    {
        return Err(format!(
            "qwen36_bf16_session_mixer_counts:linear={linear_block_count}:full={full_block_count}"
        ));
    }
    let terminal_bindings = vec![
        &role_plan.embedding,
        &role_plan.final_norm,
        &role_plan.output_head,
    ];
    let terminal_sources = bind_sources(
        catalog,
        usize::MAX,
        "terminal",
        &terminal_bindings,
        &mut assigned_slots,
    )?;
    let exact_source_count = assigned_slots.len();
    if exact_source_count != role_plan.role_count() || exact_source_count != catalog.len() {
        return Err(format!(
            "qwen36_bf16_session_source_coverage:{exact_source_count}!={}!={}",
            role_plan.role_count(),
            catalog.len()
        ));
    }
    let exact_source_bytes = blocks
        .iter()
        .map(|block| block.exact_source_bytes)
        .chain(terminal_sources.iter().map(|source| source.source_bytes))
        .try_fold(0u64, |total, bytes| total.checked_add(bytes))
        .ok_or_else(|| "qwen36_bf16_session_source_bytes_overflow".to_string())?;

    let mut plan = Qwen36Bf16SessionPlan {
        schema_version: QWEN36_BF16_SESSION_PLAN_SCHEMA_V1,
        role_plan_fingerprint_sha256: role_plan.fingerprint_sha256,
        catalog_sha256: catalog.catalog_sha256(),
        plan_fingerprint_sha256: [0; 32],
        blocks,
        terminal_component_id: QWEN36_BF16_TERMINAL_MODULE_ID,
        terminal_source_count: terminal_sources.len(),
        terminal_sources,
        linear_block_count,
        full_block_count,
        component_source_count,
        composition_source_count,
        exact_source_count,
        exact_source_bytes,
    };
    plan.plan_fingerprint_sha256 = session_plan_fingerprint(&plan);
    Ok(plan)
}

fn validate_geometry(
    role_plan: &DenseTensorRolePlan,
    geometry: &Qwen35ModelGeometry,
) -> Result<(), String> {
    if role_plan.fingerprint_sha256 == [0; 32] {
        return Err("qwen36_bf16_session_role_fingerprint_missing".into());
    }
    if geometry.blocks != QWEN36_BF16_SESSION_BLOCKS
        || role_plan.blocks.len() != QWEN36_BF16_SESSION_BLOCKS
        || geometry.hidden != QWEN36_BF16_SESSION_HIDDEN
        || geometry.ffn != QWEN36_BF16_SESSION_FFN
        || geometry.linear_num_k_heads != 16
        || geometry.linear_num_v_heads != 48
        || geometry.linear_head_k_dim != 128
        || geometry.linear_head_v_dim != 128
        || geometry.linear_conv_kernel != 4
        || geometry.full_heads != 24
        || geometry.full_kv_heads != 4
        || geometry.full_head_dim != 256
        || geometry.rope_dim != 64
        || geometry.vocabulary == 0
        || !geometry.rms_epsilon.is_finite()
        || geometry.rms_epsilon <= 0.0
    {
        return Err("qwen36_bf16_session_geometry_unqualified".into());
    }
    Ok(())
}

fn bind_sources(
    catalog: &MlfSourceCatalog,
    block_index: usize,
    owner: &str,
    bindings: &[&DenseTensorBinding],
    assigned_slots: &mut BTreeSet<u64>,
) -> Result<Vec<Qwen36Bf16SessionSource>, String> {
    bindings
        .iter()
        .map(|binding| {
            if !binding.qtype.eq_ignore_ascii_case("BF16") {
                return Err(format!(
                    "qwen36_bf16_session_qtype:{owner}:b{block_index}:{}:{}!=BF16",
                    binding.role, binding.qtype
                ));
            }
            if !assigned_slots.insert(binding.plan_slot) {
                return Err(format!(
                    "qwen36_bf16_session_duplicate_slot:{owner}:b{block_index}:{}",
                    binding.plan_slot
                ));
            }
            let coordinate = catalog.resolve(binding.plan_slot).map_err(|_| {
                format!(
                    "qwen36_bf16_session_catalog_slot_missing:{owner}:b{block_index}:{}",
                    binding.plan_slot
                )
            })?;
            let source_bytes = coordinate
                .source_end
                .checked_sub(coordinate.source_offset)
                .ok_or_else(|| {
                    format!(
                        "qwen36_bf16_session_source_range:{owner}:b{block_index}:{}",
                        binding.plan_slot
                    )
                })?;
            if source_bytes != binding.source_bytes {
                return Err(format!(
                    "qwen36_bf16_session_source_bytes:{owner}:b{block_index}:{}:{source_bytes}!={}",
                    binding.plan_slot, binding.source_bytes
                ));
            }
            Ok(Qwen36Bf16SessionSource {
                plan_slot: binding.plan_slot,
                source_bytes,
                identity_sha256: coordinate.identity_sha256,
            })
        })
        .collect()
}

fn session_plan_fingerprint(plan: &Qwen36Bf16SessionPlan) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(QWEN36_BF16_SESSION_PLAN_SCHEMA_V1.as_bytes());
    hasher.update(plan.role_plan_fingerprint_sha256);
    hasher.update(plan.catalog_sha256);
    for block in &plan.blocks {
        hasher.update((block.block_index as u64).to_le_bytes());
        hasher.update(block.mixer_kind.id().as_bytes());
        for component_id in &block.component_ids {
            hasher.update(component_id.as_bytes());
        }
        for source in block
            .component_sources
            .iter()
            .chain(&block.composition_sources)
        {
            hash_source(&mut hasher, source);
        }
    }
    for source in &plan.terminal_sources {
        hash_source(&mut hasher, source);
    }
    hasher.update(plan.terminal_component_id.as_bytes());
    hasher.finalize().into()
}

fn hash_source(hasher: &mut Sha256, source: &Qwen36Bf16SessionSource) {
    hasher.update(source.plan_slot.to_le_bytes());
    hasher.update(source.source_bytes.to_le_bytes());
    hasher.update(source.identity_sha256);
}
