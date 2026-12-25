//! Exact Q1 block-source binding for the independent CUDA model session.
//!
//! Phase A seals model semantics and MLF identities. This layer binds those
//! identities to process-local device addresses once, before the token loop.

use crate::{DenseMixerRolePlan, DenseTensorBinding, DenseTensorRolePlan};
use lokai_backend_cuda::exact_device_source::{
    CudaExactDeviceSourceStage, CudaExactDeviceSourceView,
};
use lokai_backend_cuda::exact_source_pipeline::{CudaExactSourcePayload, CudaExactSourceStage};
use lokai_backend_cuda::q1_linear_state_set::Q1LinearAttentionHostSources;
use lokai_backend_cuda::q1_token_body_session::Q1TokenBodySourceOwnership;
use lokai_backend_cuda::q4_token_body_session::Q4TokenBodySourceOwnership;
use lokai_runtime_core::MlfSourceCatalog;
use std::collections::BTreeMap;
use std::sync::Arc;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Qwen35Q1MixerDeviceSources {
    Linear {
        attention_payload_device_addresses: [u64; 4],
        ssm_out_payload_device_address: u64,
        conv_device_address: u64,
        a_log_device_address: u64,
        dt_bias_device_address: u64,
        linear_norm_device_address: u64,
    },
    Full {
        attention_payload_device_addresses: [u64; 3],
        attention_output_payload_device_address: u64,
        q_norm_device_address: u64,
        k_norm_device_address: u64,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen35Q1BlockDeviceSourcePlan {
    pub block_index: usize,
    pub role_plan_fingerprint_sha256: [u8; 32],
    pub input_norm_device_address: u64,
    pub post_attention_norm_device_address: u64,
    pub ffn_payload_device_addresses: [u64; 3],
    pub mixer: Qwen35Q1MixerDeviceSources,
    pub projection_identity_sha256: Vec<[u8; 32]>,
    pub projection_stable_identities: Vec<String>,
    pub exact_source_count: usize,
}

/// One packed arena and its model-semantic binding. Device addresses remain
/// valid because this owner moves into the completed token-body session.
pub struct Qwen35Q1PackedBlockSources {
    plan: Qwen35Q1BlockDeviceSourcePlan,
    stage: CudaExactDeviceSourceStage,
}

// The binder validates model semantics and exact MLF identities, not a
// particular projection quant. Keep the original names as compatibility
// aliases while new model runtimes use the quant-neutral boundary.
pub type Qwen35MixerDeviceSources = Qwen35Q1MixerDeviceSources;
pub type Qwen35BlockDeviceSourcePlan = Qwen35Q1BlockDeviceSourcePlan;
pub type Qwen35PackedBlockSources = Qwen35Q1PackedBlockSources;

/// Bind the four small canonical F32 tensors needed to construct one
/// recurrent linear-attention state. The returned slices are valid only while
/// the exact host stage is borrowed; the CUDA state constructor copies them.
pub fn bind_linear_attention_host_sources<'a>(
    catalog: &MlfSourceCatalog,
    role_plan: &DenseTensorRolePlan,
    stage: &'a CudaExactSourceStage,
) -> Result<Option<Q1LinearAttentionHostSources<'a>>, String> {
    let block_index = stage.first_block_ordinal as usize;
    let block = role_plan
        .blocks
        .get(block_index)
        .ok_or_else(|| format!("qwen35_q1_host_state_role_missing:b{block_index}"))?;
    if block.block_index != block_index {
        return Err(format!(
            "qwen35_q1_host_state_role_order:b{block_index}!={}",
            block.block_index
        ));
    }
    let DenseMixerRolePlan::Linear(linear) = &block.mixer else {
        return Ok(None);
    };
    validate_host_stage(catalog, block, stage)?;
    let by_slot = stage
        .payloads
        .iter()
        .map(|payload| (payload.plan_slot, payload))
        .collect::<BTreeMap<_, _>>();
    Ok(Some(Q1LinearAttentionHostSources {
        conv: f32_payload(&by_slot, &linear.conv1d, 4 * 10_240, block_index)?,
        ssm_a: f32_payload(&by_slot, &linear.a_log, 48, block_index)?,
        dt_bias: f32_payload(&by_slot, &linear.dt_bias, 48, block_index)?,
        linear_norm: f32_payload(&by_slot, &linear.norm, 128, block_index)?,
    }))
}

fn validate_host_stage(
    catalog: &MlfSourceCatalog,
    block: &crate::DenseBlockRolePlan,
    stage: &CudaExactSourceStage,
) -> Result<(), String> {
    let bindings = block.bindings();
    if stage.payloads.len() != bindings.len() {
        return Err(format!(
            "qwen35_q1_host_state_source_count:b{}:{}!={}",
            block.block_index,
            stage.payloads.len(),
            bindings.len()
        ));
    }
    for (ordinal, (binding, payload)) in bindings.iter().zip(&stage.payloads).enumerate() {
        if binding.plan_slot != payload.plan_slot {
            return Err(format!(
                "qwen35_q1_host_state_source_order:b{}:i{ordinal}:{}!={}",
                block.block_index, payload.plan_slot, binding.plan_slot
            ));
        }
        let coordinate = catalog.resolve(binding.plan_slot).map_err(|_| {
            format!(
                "qwen35_q1_host_state_catalog_slot_missing:b{}:slot{}",
                block.block_index, binding.plan_slot
            )
        })?;
        if payload.identity_sha256 != coordinate.identity_sha256 {
            return Err(format!(
                "qwen35_q1_host_state_identity_changed:b{}:slot{}",
                block.block_index, binding.plan_slot
            ));
        }
        let catalog_bytes = coordinate
            .source_end
            .saturating_sub(coordinate.source_offset);
        if payload.len() as u64 != binding.source_bytes || payload.len() as u64 != catalog_bytes {
            return Err(format!(
                "qwen35_q1_host_state_bytes_changed:b{}:slot{}:{}!={}!={catalog_bytes}",
                block.block_index,
                binding.plan_slot,
                payload.len(),
                binding.source_bytes
            ));
        }
    }
    Ok(())
}

fn f32_payload<'a>(
    by_slot: &BTreeMap<u64, &'a CudaExactSourcePayload>,
    binding: &DenseTensorBinding,
    expected_values: usize,
    block_index: usize,
) -> Result<&'a [f32], String> {
    if binding.qtype != "F32" {
        return Err(format!(
            "qwen35_q1_host_state_qtype:b{block_index}:{}:{}!=F32",
            binding.role, binding.qtype
        ));
    }
    let payload = by_slot.get(&binding.plan_slot).ok_or_else(|| {
        format!(
            "qwen35_q1_host_state_payload_missing:b{block_index}:{}:slot{}",
            binding.role, binding.plan_slot
        )
    })?;
    let expected_bytes = expected_values
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| format!("qwen35_q1_host_state_size_overflow:b{block_index}"))?;
    if payload.len() != expected_bytes {
        return Err(format!(
            "qwen35_q1_host_state_shape:b{block_index}:{}:{}!={expected_bytes}",
            binding.role,
            payload.len()
        ));
    }
    let pointer = payload.as_ptr();
    if (pointer as usize) % std::mem::align_of::<f32>() != 0 {
        return Err(format!(
            "qwen35_q1_host_state_alignment:b{block_index}:{}",
            binding.role
        ));
    }
    if cfg!(target_endian = "big") {
        return Err("qwen35_q1_host_state_big_endian_unsupported".into());
    }
    Ok(unsafe { std::slice::from_raw_parts(pointer.cast::<f32>(), expected_values) })
}

impl Qwen35Q1PackedBlockSources {
    pub fn bind(
        catalog: &MlfSourceCatalog,
        role_plan: &DenseTensorRolePlan,
        stage: CudaExactDeviceSourceStage,
    ) -> Result<Self, String> {
        let block_index = stage.first_block_ordinal() as usize;
        let block = role_plan
            .blocks
            .get(block_index)
            .ok_or_else(|| format!("qwen35_q1_block_source_role_missing:b{block_index}"))?;
        if block.block_index != block_index {
            return Err(format!(
                "qwen35_q1_block_source_role_order:b{block_index}!={}",
                block.block_index
            ));
        }
        let records = stage
            .views()
            .iter()
            .map(SourceViewRecord::from)
            .collect::<Vec<_>>();
        let plan = bind_source_plan(catalog, role_plan, block_index, &records)?;
        Ok(Self { plan, stage })
    }

    pub fn plan(&self) -> &Qwen35Q1BlockDeviceSourcePlan {
        &self.plan
    }

    pub fn into_token_body_ownership(
        self,
    ) -> Result<Q1TokenBodySourceOwnership<CudaExactDeviceSourceStage>, String> {
        Q1TokenBodySourceOwnership::new_packed(
            vec![self.stage],
            None,
            self.plan.projection_stable_identities,
        )
    }

    pub fn into_q4_token_body_ownership(
        self,
    ) -> Result<Q4TokenBodySourceOwnership<CudaExactDeviceSourceStage>, String> {
        Q4TokenBodySourceOwnership::new_packed(
            vec![self.stage],
            None,
            self.plan.projection_stable_identities,
        )
    }

    /// Promote one exact packed block source into a shareable immutable owner.
    /// Mutable recurrent, KV, scratch, and hidden state remains lineage-local.
    pub fn into_shared_parts(
        self,
    ) -> (
        Qwen35Q1BlockDeviceSourcePlan,
        Arc<Vec<CudaExactDeviceSourceStage>>,
    ) {
        (self.plan, Arc::new(vec![self.stage]))
    }

    pub fn into_shared_q4_parts(
        self,
    ) -> (
        Qwen35Q1BlockDeviceSourcePlan,
        Arc<Vec<CudaExactDeviceSourceStage>>,
    ) {
        self.into_shared_parts()
    }
}

#[derive(Clone, Copy)]
struct SourceViewRecord {
    identity_sha256: [u8; 32],
    plan_slot: u64,
    source_bytes: u64,
    device_address: u64,
}

impl From<&CudaExactDeviceSourceView> for SourceViewRecord {
    fn from(value: &CudaExactDeviceSourceView) -> Self {
        Self {
            identity_sha256: value.identity_sha256,
            plan_slot: value.plan_slot,
            source_bytes: value.source_bytes,
            device_address: value.device_pointer() as usize as u64,
        }
    }
}

fn bind_source_plan(
    catalog: &MlfSourceCatalog,
    role_plan: &DenseTensorRolePlan,
    block_index: usize,
    views: &[SourceViewRecord],
) -> Result<Qwen35Q1BlockDeviceSourcePlan, String> {
    if role_plan.fingerprint_sha256 == [0; 32] {
        return Err("qwen35_q1_block_source_role_fingerprint_missing".into());
    }
    let block = role_plan
        .blocks
        .get(block_index)
        .ok_or_else(|| format!("qwen35_q1_block_source_role_missing:b{block_index}"))?;
    let bindings = block.bindings();
    if views.len() != bindings.len() {
        return Err(format!(
            "qwen35_q1_block_source_count:b{block_index}:{}!={}",
            views.len(),
            bindings.len()
        ));
    }

    let mut by_slot = BTreeMap::new();
    for (ordinal, (binding, view)) in bindings.iter().zip(views).enumerate() {
        if view.plan_slot != binding.plan_slot {
            return Err(format!(
                "qwen35_q1_block_source_order:b{block_index}:i{ordinal}:{}!={}",
                view.plan_slot, binding.plan_slot
            ));
        }
        if view.device_address == 0 {
            return Err(format!(
                "qwen35_q1_block_source_device_address_missing:b{block_index}:slot{}",
                binding.plan_slot
            ));
        }
        let coordinate = catalog.resolve(binding.plan_slot).map_err(|_| {
            format!(
                "qwen35_q1_block_source_catalog_slot_missing:b{block_index}:slot{}",
                binding.plan_slot
            )
        })?;
        let catalog_bytes = coordinate
            .source_end
            .saturating_sub(coordinate.source_offset);
        if view.identity_sha256 != coordinate.identity_sha256 {
            return Err(format!(
                "qwen35_q1_block_source_identity_changed:b{block_index}:slot{}",
                binding.plan_slot
            ));
        }
        if view.source_bytes != binding.source_bytes || view.source_bytes != catalog_bytes {
            return Err(format!(
                "qwen35_q1_block_source_bytes_changed:b{block_index}:slot{}:{}!={}!={catalog_bytes}",
                binding.plan_slot, view.source_bytes, binding.source_bytes
            ));
        }
        if by_slot.insert(binding.plan_slot, *view).is_some() {
            return Err(format!(
                "qwen35_q1_block_source_slot_duplicate:b{block_index}:slot{}",
                binding.plan_slot
            ));
        }
    }

    let input_norm_device_address = address(&by_slot, &block.input_norm, block_index)?;
    let post_attention_norm_device_address =
        address(&by_slot, &block.post_attention_norm, block_index)?;
    let ffn_payload_device_addresses = [
        address(&by_slot, &block.gate, block_index)?,
        address(&by_slot, &block.up, block_index)?,
        address(&by_slot, &block.down, block_index)?,
    ];
    let (mixer, projection_bindings): (Qwen35Q1MixerDeviceSources, Vec<&DenseTensorBinding>) =
        match &block.mixer {
            DenseMixerRolePlan::Linear(linear) => (
                Qwen35Q1MixerDeviceSources::Linear {
                    attention_payload_device_addresses: [
                        address(&by_slot, &linear.in_proj_qkv, block_index)?,
                        address(&by_slot, &linear.in_proj_z, block_index)?,
                        address(&by_slot, &linear.in_proj_a, block_index)?,
                        address(&by_slot, &linear.in_proj_b, block_index)?,
                    ],
                    ssm_out_payload_device_address: address(
                        &by_slot,
                        &linear.out_proj,
                        block_index,
                    )?,
                    conv_device_address: address(&by_slot, &linear.conv1d, block_index)?,
                    a_log_device_address: address(&by_slot, &linear.a_log, block_index)?,
                    dt_bias_device_address: address(&by_slot, &linear.dt_bias, block_index)?,
                    linear_norm_device_address: address(&by_slot, &linear.norm, block_index)?,
                },
                vec![
                    &linear.in_proj_qkv,
                    &linear.in_proj_z,
                    &linear.in_proj_a,
                    &linear.in_proj_b,
                    &linear.out_proj,
                    &block.gate,
                    &block.up,
                    &block.down,
                ],
            ),
            DenseMixerRolePlan::Full(full) => (
                Qwen35Q1MixerDeviceSources::Full {
                    attention_payload_device_addresses: [
                        address(&by_slot, &full.q_proj, block_index)?,
                        address(&by_slot, &full.k_proj, block_index)?,
                        address(&by_slot, &full.v_proj, block_index)?,
                    ],
                    attention_output_payload_device_address: address(
                        &by_slot,
                        &full.o_proj,
                        block_index,
                    )?,
                    q_norm_device_address: address(&by_slot, &full.q_norm, block_index)?,
                    k_norm_device_address: address(&by_slot, &full.k_norm, block_index)?,
                },
                vec![
                    &full.q_proj,
                    &full.k_proj,
                    &full.v_proj,
                    &full.o_proj,
                    &block.gate,
                    &block.up,
                    &block.down,
                ],
            ),
        };
    let projection_identity_sha256 = projection_bindings
        .iter()
        .map(|binding| {
            by_slot
                .get(&binding.plan_slot)
                .expect("all role bindings were validated")
                .identity_sha256
        })
        .collect::<Vec<_>>();
    let projection_stable_identities = projection_identity_sha256
        .iter()
        .map(hex_digest)
        .collect::<Vec<_>>();

    Ok(Qwen35Q1BlockDeviceSourcePlan {
        block_index,
        role_plan_fingerprint_sha256: role_plan.fingerprint_sha256,
        input_norm_device_address,
        post_attention_norm_device_address,
        ffn_payload_device_addresses,
        mixer,
        projection_identity_sha256,
        projection_stable_identities,
        exact_source_count: views.len(),
    })
}

fn address(
    views: &BTreeMap<u64, SourceViewRecord>,
    binding: &DenseTensorBinding,
    block_index: usize,
) -> Result<u64, String> {
    views
        .get(&binding.plan_slot)
        .map(|view| view.device_address)
        .ok_or_else(|| {
            format!(
                "qwen35_q1_block_source_role_unbound:b{block_index}:{}:slot{}",
                binding.role, binding.plan_slot
            )
        })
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
    use crate::{
        DenseBlockRolePlan, DenseFamily, DenseFullAttentionRolePlan, DenseLinearAttentionRolePlan,
        DenseTensorNamespace,
    };
    use lokai_runtime_core::MlfSourceSpec;
    use std::fs;
    use std::path::Path;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn binding(slot: u64, role: &'static str) -> DenseTensorBinding {
        DenseTensorBinding {
            plan_slot: slot,
            role,
            name: format!("tensor_{slot}"),
            mlf_relative_path: format!("tensor_{slot}.mlf"),
            shape: vec![1],
            qtype: "Q1_0".into(),
            source_bytes: 4,
        }
    }

    fn write_mlf(path: &Path, name: &str) {
        let payload = [1u8, 2, 3, 4];
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"MLF1");
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.push(1);
        bytes.push(0);
        bytes.extend_from_slice(&(name.len() as u16).to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        bytes.extend_from_slice(name.as_bytes());
        bytes.extend_from_slice(&payload);
        fs::write(path, bytes).unwrap();
    }

    fn fixture(
        mixer: DenseMixerRolePlan,
        post_attention_slot: u64,
    ) -> (
        std::path::PathBuf,
        MlfSourceCatalog,
        DenseTensorRolePlan,
        Vec<SourceViewRecord>,
    ) {
        let block = DenseBlockRolePlan {
            block_index: 0,
            input_norm: binding(1, "input_norm"),
            mixer,
            post_attention_norm: binding(post_attention_slot, "post_attention_norm"),
            gate: binding(post_attention_slot + 1, "ffn_gate"),
            up: binding(post_attention_slot + 2, "ffn_up"),
            down: binding(post_attention_slot + 3, "ffn_down"),
        };
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!("lokai-q1-block-bind-{nonce}"));
        fs::create_dir_all(&root).unwrap();
        let specs = block
            .bindings()
            .into_iter()
            .map(|binding| {
                write_mlf(&root.join(&binding.mlf_relative_path), &binding.name);
                MlfSourceSpec {
                    plan_slot: binding.plan_slot,
                    relative_path: binding.mlf_relative_path.clone(),
                    expected_tensor_name: binding.name.clone(),
                    source_artifact_sha256: [binding.plan_slot as u8; 32],
                    payload_slice: None,
                }
            })
            .collect::<Vec<_>>();
        let catalog = MlfSourceCatalog::open(&root, [3; 32], specs).unwrap();
        let role_plan = DenseTensorRolePlan {
            family: DenseFamily::Qwen35Hybrid,
            tensor_namespace: DenseTensorNamespace::GgufQwen35CanonicalLowBit,
            embedding: binding(10_001, "embedding"),
            blocks: vec![block],
            final_norm: binding(10_002, "final_norm"),
            output_head: binding(10_003, "output_head"),
            fingerprint_sha256: [9; 32],
        };
        let records = role_plan.blocks[0]
            .bindings()
            .into_iter()
            .map(|binding| {
                let coordinate = catalog.resolve(binding.plan_slot).unwrap();
                SourceViewRecord {
                    identity_sha256: coordinate.identity_sha256,
                    plan_slot: binding.plan_slot,
                    source_bytes: 4,
                    device_address: 20_000 + binding.plan_slot,
                }
            })
            .collect();
        (root, catalog, role_plan, records)
    }

    #[test]
    fn binds_linear_block_sources_to_exact_projection_order() {
        let mixer = DenseMixerRolePlan::Linear(Box::new(DenseLinearAttentionRolePlan {
            in_proj_qkv: binding(2, "linear_qkv"),
            in_proj_z: binding(3, "linear_z"),
            in_proj_a: binding(4, "linear_a"),
            in_proj_b: binding(5, "linear_b"),
            conv1d: binding(6, "linear_conv"),
            a_log: binding(7, "linear_a_log"),
            dt_bias: binding(8, "linear_dt_bias"),
            norm: binding(9, "linear_norm"),
            out_proj: binding(10, "linear_out"),
        }));
        let (root, catalog, role_plan, records) = fixture(mixer, 11);
        let bound = bind_source_plan(&catalog, &role_plan, 0, &records).unwrap();
        assert_eq!(bound.exact_source_count, 14);
        assert_eq!(bound.projection_stable_identities.len(), 8);
        assert_eq!(bound.input_norm_device_address, 20_001);
        assert_eq!(bound.ffn_payload_device_addresses, [20_012, 20_013, 20_014]);
        match bound.mixer {
            Qwen35Q1MixerDeviceSources::Linear {
                attention_payload_device_addresses,
                ssm_out_payload_device_address,
                conv_device_address,
                ..
            } => {
                assert_eq!(
                    attention_payload_device_addresses,
                    [20_002, 20_003, 20_004, 20_005]
                );
                assert_eq!(ssm_out_payload_device_address, 20_010);
                assert_eq!(conv_device_address, 20_006);
            }
            _ => panic!("linear source plan expected"),
        }
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn rejects_device_identity_or_order_drift() {
        let mixer = DenseMixerRolePlan::Full(Box::new(DenseFullAttentionRolePlan {
            q_proj: binding(2, "full_q"),
            k_proj: binding(3, "full_k"),
            v_proj: binding(4, "full_v"),
            o_proj: binding(5, "full_o"),
            q_norm: binding(6, "full_q_norm"),
            k_norm: binding(7, "full_k_norm"),
        }));
        let (root, catalog, role_plan, records) = fixture(mixer, 8);
        let bound = bind_source_plan(&catalog, &role_plan, 0, &records).unwrap();
        assert_eq!(bound.exact_source_count, 11);
        assert_eq!(bound.projection_stable_identities.len(), 7);

        let mut identity_drift = records.clone();
        identity_drift[0].identity_sha256 = [0; 32];
        assert!(bind_source_plan(&catalog, &role_plan, 0, &identity_drift)
            .unwrap_err()
            .contains("identity_changed"));

        let mut order_drift = records;
        order_drift.swap(0, 1);
        assert!(bind_source_plan(&catalog, &role_plan, 0, &order_drift)
            .unwrap_err()
            .contains("source_order"));
        fs::remove_dir_all(root).unwrap();
    }
}
