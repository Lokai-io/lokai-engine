//! Hash-bound Qwen3.6 MTP assistant sidecar.
//!
//! The Q4 target pack intentionally contains no MTP tensors. This module
//! admits the exact 15-tensor BF16 assistant body as a separate capability so
//! target quantization and drafter fidelity remain independently auditable.

use lokai_runtime_core::{MlfSourceCatalog, MlfSourceSpec, MlfTensorCoordinate};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

pub const QWEN35_MTP_SIDECAR_SCHEMA_V1: &str = "lokai.qwen35.mtp_sidecar.v1";
pub const QWEN35_MTP_ROLE_COUNT: usize = 15;
const BF16_MLF_DTYPE: u8 = 1;
const MLF_VERSION: u16 = 1;
const SIDECAR_ID_DOMAIN: &[u8] = b"lokai.qwen35.mtp_sidecar.identity.v1\0";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Qwen35MtpRoleSpec {
    pub plan_slot: u64,
    pub name: &'static str,
    pub shape: &'static [u64],
}

const HIDDEN: u64 = 5_120;
const JOINED_HIDDEN: u64 = 10_240;
const INTERMEDIATE: u64 = 17_408;

pub const QWEN35_MTP_ROLES: [Qwen35MtpRoleSpec; QWEN35_MTP_ROLE_COUNT] = [
    Qwen35MtpRoleSpec {
        plan_slot: 0,
        name: "mtp.fc.weight",
        shape: &[HIDDEN, JOINED_HIDDEN],
    },
    Qwen35MtpRoleSpec {
        plan_slot: 1,
        name: "mtp.layers.0.input_layernorm.weight",
        shape: &[HIDDEN],
    },
    Qwen35MtpRoleSpec {
        plan_slot: 2,
        name: "mtp.layers.0.mlp.down_proj.weight",
        shape: &[HIDDEN, INTERMEDIATE],
    },
    Qwen35MtpRoleSpec {
        plan_slot: 3,
        name: "mtp.layers.0.mlp.gate_proj.weight",
        shape: &[INTERMEDIATE, HIDDEN],
    },
    Qwen35MtpRoleSpec {
        plan_slot: 4,
        name: "mtp.layers.0.mlp.up_proj.weight",
        shape: &[INTERMEDIATE, HIDDEN],
    },
    Qwen35MtpRoleSpec {
        plan_slot: 5,
        name: "mtp.layers.0.post_attention_layernorm.weight",
        shape: &[HIDDEN],
    },
    Qwen35MtpRoleSpec {
        plan_slot: 6,
        name: "mtp.layers.0.self_attn.k_norm.weight",
        shape: &[256],
    },
    Qwen35MtpRoleSpec {
        plan_slot: 7,
        name: "mtp.layers.0.self_attn.k_proj.weight",
        shape: &[1_024, HIDDEN],
    },
    Qwen35MtpRoleSpec {
        plan_slot: 8,
        name: "mtp.layers.0.self_attn.o_proj.weight",
        shape: &[HIDDEN, 6_144],
    },
    Qwen35MtpRoleSpec {
        plan_slot: 9,
        name: "mtp.layers.0.self_attn.q_norm.weight",
        shape: &[256],
    },
    Qwen35MtpRoleSpec {
        plan_slot: 10,
        name: "mtp.layers.0.self_attn.q_proj.weight",
        shape: &[12_288, HIDDEN],
    },
    Qwen35MtpRoleSpec {
        plan_slot: 11,
        name: "mtp.layers.0.self_attn.v_proj.weight",
        shape: &[1_024, HIDDEN],
    },
    Qwen35MtpRoleSpec {
        plan_slot: 12,
        name: "mtp.norm.weight",
        shape: &[HIDDEN],
    },
    Qwen35MtpRoleSpec {
        plan_slot: 13,
        name: "mtp.pre_fc_norm_embedding.weight",
        shape: &[HIDDEN],
    },
    Qwen35MtpRoleSpec {
        plan_slot: 14,
        name: "mtp.pre_fc_norm_hidden.weight",
        shape: &[HIDDEN],
    },
];

#[derive(Clone, Debug)]
pub struct Qwen35MtpSidecarConfig {
    pub model_id: String,
    pub pack_root: PathBuf,
    pub admitted_manifest_sha256: [u8; 32],
    pub model_config_sha256: [u8; 32],
    pub tokenizer_sha256: [u8; 32],
    pub sources: Vec<MlfSourceSpec>,
}

pub struct Qwen35MtpSidecar {
    model_id: String,
    model_config_sha256: [u8; 32],
    tokenizer_sha256: [u8; 32],
    binding_sha256: [u8; 32],
    catalog: MlfSourceCatalog,
}

impl Qwen35MtpSidecar {
    pub fn open(config: Qwen35MtpSidecarConfig) -> Result<Self, String> {
        if config.model_id.trim().is_empty() {
            return Err("qwen35_mtp_sidecar_model_id_empty".into());
        }
        if !config.pack_root.is_absolute() {
            return Err(format!(
                "qwen35_mtp_sidecar_pack_root_not_absolute:{}",
                config.pack_root.display()
            ));
        }
        for (label, digest) in [
            ("admitted_manifest", config.admitted_manifest_sha256),
            ("model_config", config.model_config_sha256),
            ("tokenizer", config.tokenizer_sha256),
        ] {
            if digest.iter().all(|byte| *byte == 0) {
                return Err(format!("qwen35_mtp_sidecar_{label}_sha256_zero"));
            }
        }
        validate_source_specs(&config.sources)?;
        verify_source_hashes(&config.pack_root, &config.sources)?;
        let catalog = MlfSourceCatalog::open(
            &config.pack_root,
            config.admitted_manifest_sha256,
            config.sources.clone(),
        )
        .map_err(|error| format!("qwen35_mtp_sidecar_catalog_open:{error}"))?;
        validate_catalog(&catalog)?;
        let binding_sha256 = sidecar_identity(
            &config.model_id,
            config.model_config_sha256,
            config.tokenizer_sha256,
            &catalog,
        )?;
        Ok(Self {
            model_id: config.model_id,
            model_config_sha256: config.model_config_sha256,
            tokenizer_sha256: config.tokenizer_sha256,
            binding_sha256,
            catalog,
        })
    }

    pub fn source(&self, tensor_name: &str) -> Result<&MlfTensorCoordinate, String> {
        let role = role_by_name(tensor_name)
            .ok_or_else(|| format!("qwen35_mtp_sidecar_unknown_role:{tensor_name}"))?;
        self.catalog
            .resolve(role.plan_slot)
            .map_err(|error| format!("qwen35_mtp_sidecar_resolve:{tensor_name}:{error}"))
    }

    #[doc(hidden)]
    pub fn read_bf16_values_for_validation(&self, tensor_name: &str) -> Result<Vec<f32>, String> {
        let coordinate = self.source(tensor_name)?;
        let value_count = usize::try_from(coordinate.header.payload_bytes / 2)
            .map_err(|_| format!("qwen35_mtp_sidecar_value_count_overflow:{tensor_name}"))?;
        let mut bytes = vec![0u8; value_count.saturating_mul(2)];
        let mut file = File::open(&coordinate.path)
            .map_err(|error| format!("qwen35_mtp_sidecar_read_open:{tensor_name}:{error}"))?;
        file.seek(SeekFrom::Start(coordinate.source_offset))
            .map_err(|error| format!("qwen35_mtp_sidecar_read_seek:{tensor_name}:{error}"))?;
        file.read_exact(&mut bytes)
            .map_err(|error| format!("qwen35_mtp_sidecar_read_payload:{tensor_name}:{error}"))?;
        Ok(bytes
            .chunks_exact(2)
            .map(|chunk| {
                let bf16 = u16::from_le_bytes([chunk[0], chunk[1]]);
                f32::from_bits((bf16 as u32) << 16)
            })
            .collect())
    }

    pub fn binding_sha256(&self) -> [u8; 32] {
        self.binding_sha256
    }

    pub fn receipt(&self) -> Value {
        json!({
            "schema_version": QWEN35_MTP_SIDECAR_SCHEMA_V1,
            "ok": true,
            "owner": "lokai_model_qwen36::mtp_sidecar",
            "model_id": self.model_id,
            "precision": "BF16",
            "role_count": self.catalog.len(),
            "model_config_sha256": hex_digest(&self.model_config_sha256),
            "tokenizer_sha256": hex_digest(&self.tokenizer_sha256),
            "admitted_manifest_sha256": hex_digest(&self.catalog.admitted_manifest_sha256()),
            "catalog_sha256": hex_digest(&self.catalog.catalog_sha256()),
            "binding_sha256": hex_digest(&self.binding_sha256),
            "target_pack_owns_mtp": false,
            "assistant_sidecar_bound": true,
            "source_hashes_verified": true,
            "torch_used": false,
            "monolith_callback": false,
        })
    }
}

pub fn default_mtp_source_specs(pack_root: &Path) -> Result<Vec<MlfSourceSpec>, String> {
    QWEN35_MTP_ROLES
        .iter()
        .map(|role| {
            let relative_path = format!("{}_s000000.mlf", role.name);
            let path = pack_root.join(&relative_path);
            let source_artifact_sha256 = sha256_file(&path)?;
            Ok(MlfSourceSpec {
                plan_slot: role.plan_slot,
                relative_path,
                expected_tensor_name: role.name.to_string(),
                source_artifact_sha256,
                payload_slice: None,
            })
        })
        .collect()
}

fn validate_source_specs(sources: &[MlfSourceSpec]) -> Result<(), String> {
    if sources.len() != QWEN35_MTP_ROLE_COUNT {
        return Err(format!(
            "qwen35_mtp_sidecar_source_count:{}!={QWEN35_MTP_ROLE_COUNT}",
            sources.len()
        ));
    }
    for role in QWEN35_MTP_ROLES {
        let source = sources
            .iter()
            .find(|source| source.plan_slot == role.plan_slot)
            .ok_or_else(|| format!("qwen35_mtp_sidecar_role_missing:{}", role.name))?;
        if source.expected_tensor_name != role.name || source.payload_slice.is_some() {
            return Err(format!(
                "qwen35_mtp_sidecar_role_invalid:{}:{}",
                role.name, source.expected_tensor_name
            ));
        }
        if source.source_artifact_sha256.iter().all(|byte| *byte == 0) {
            return Err(format!(
                "qwen35_mtp_sidecar_source_sha256_zero:{}",
                role.name
            ));
        }
    }
    Ok(())
}

fn verify_source_hashes(pack_root: &Path, sources: &[MlfSourceSpec]) -> Result<(), String> {
    for source in sources {
        let actual = sha256_file(&pack_root.join(&source.relative_path))?;
        if actual != source.source_artifact_sha256 {
            return Err(format!(
                "qwen35_mtp_sidecar_source_sha256_mismatch:{}",
                source.expected_tensor_name
            ));
        }
    }
    Ok(())
}

fn validate_catalog(catalog: &MlfSourceCatalog) -> Result<(), String> {
    for role in QWEN35_MTP_ROLES {
        let coordinate = catalog
            .resolve(role.plan_slot)
            .map_err(|error| format!("qwen35_mtp_sidecar_role_resolve:{}:{error}", role.name))?;
        let expected_values = role.shape.iter().try_fold(1u64, |total, dimension| {
            total
                .checked_mul(*dimension)
                .ok_or_else(|| format!("qwen35_mtp_sidecar_shape_overflow:{}", role.name))
        })?;
        let expected_bytes = expected_values
            .checked_mul(2)
            .ok_or_else(|| format!("qwen35_mtp_sidecar_bytes_overflow:{}", role.name))?;
        if coordinate.header.version != MLF_VERSION
            || coordinate.header.dtype != BF16_MLF_DTYPE
            || coordinate.header.tensor_name != role.name
            || coordinate.header.shape.as_slice() != role.shape
            || coordinate.header.payload_bytes != expected_bytes
        {
            return Err(format!(
                "qwen35_mtp_sidecar_tensor_contract:{}:version={}:dtype={}:shape={:?}:bytes={}",
                role.name,
                coordinate.header.version,
                coordinate.header.dtype,
                coordinate.header.shape,
                coordinate.header.payload_bytes
            ));
        }
    }
    Ok(())
}

fn sidecar_identity(
    model_id: &str,
    model_config_sha256: [u8; 32],
    tokenizer_sha256: [u8; 32],
    catalog: &MlfSourceCatalog,
) -> Result<[u8; 32], String> {
    let mut hasher = Sha256::new();
    hasher.update(SIDECAR_ID_DOMAIN);
    hasher.update((model_id.len() as u64).to_le_bytes());
    hasher.update(model_id.as_bytes());
    hasher.update(model_config_sha256);
    hasher.update(tokenizer_sha256);
    hasher.update(catalog.admitted_manifest_sha256());
    hasher.update(catalog.catalog_sha256());
    for role in QWEN35_MTP_ROLES {
        let coordinate = catalog
            .resolve(role.plan_slot)
            .map_err(|error| format!("qwen35_mtp_sidecar_identity_role:{}:{error}", role.name))?;
        hasher.update(role.plan_slot.to_le_bytes());
        hasher.update(coordinate.identity_sha256);
        hasher.update(coordinate.source_artifact_sha256);
    }
    Ok(hasher.finalize().into())
}

fn role_by_name(name: &str) -> Option<Qwen35MtpRoleSpec> {
    QWEN35_MTP_ROLES
        .iter()
        .copied()
        .find(|role| role.name == name)
}

fn sha256_file(path: &Path) -> Result<[u8; 32], String> {
    let mut file = File::open(path)
        .map_err(|error| format!("qwen35_mtp_sidecar_hash_open:{}:{error}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 8 * 1024 * 1024];
    loop {
        let count = file
            .read(&mut buffer)
            .map_err(|error| format!("qwen35_mtp_sidecar_hash_read:{}:{error}", path.display()))?;
        if count == 0 {
            break;
        }
        hasher.update(&buffer[..count]);
    }
    Ok(hasher.finalize().into())
}

fn hex_digest(value: &[u8; 32]) -> String {
    value.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_role_inventory_is_complete_and_stable() {
        assert_eq!(QWEN35_MTP_ROLES.len(), QWEN35_MTP_ROLE_COUNT);
        for (index, role) in QWEN35_MTP_ROLES.iter().enumerate() {
            assert_eq!(role.plan_slot, index as u64);
            assert!(role.name.starts_with("mtp."));
            assert!(!role.shape.is_empty());
        }
    }

    #[test]
    fn sidecar_rejects_missing_inventory_before_filesystem_admission() {
        let error = Qwen35MtpSidecar::open(Qwen35MtpSidecarConfig {
            model_id: "qwen3_6_27b_q4_k_pure".into(),
            pack_root: std::env::temp_dir(),
            admitted_manifest_sha256: [1; 32],
            model_config_sha256: [2; 32],
            tokenizer_sha256: [3; 32],
            sources: Vec::new(),
        })
        .err()
        .unwrap();
        assert!(error.contains("source_count"));
    }

    #[test]
    fn fixed_role_payload_is_bounded() {
        let total = QWEN35_MTP_ROLES.iter().fold(0u64, |sum, role| {
            sum + role.shape.iter().product::<u64>() * 2
        });
        assert_eq!(total, 849_398_784);
    }
}
