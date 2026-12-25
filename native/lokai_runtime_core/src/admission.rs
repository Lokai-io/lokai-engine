use lokai_runtime_abi::{
    LOKAI_MODULE_CLASS_EXTERNAL_OPAQUE_EXECUTOR, LOKAI_MODULE_FULL_GLASS_BOX_CAPABILITY_MASK,
    LOKAI_MODULE_KNOWN_CAPABILITY_MASK,
};
use sha2::{Digest, Sha256};
use std::fmt;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SessionAdmission {
    pub request_id: String,
    pub model_id: String,
    pub backend_id: String,
    pub runtime_payload_handle: Vec<u8>,
    pub sealed_phase_a_contract: Vec<u8>,
    pub sealed_phase_a_contract_sha256: [u8; 32],
    pub phase_a_epoch: u64,
    pub module_policy_flags: u64,
    pub module_capability_flags: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExecutionAdmission {
    pub requested_steps: u32,
    pub maximum_steps: u32,
    pub topk_trace_width: u32,
    pub execution_flags: u64,
    pub work_unit_contract: Vec<u8>,
    pub work_unit_contract_sha256: [u8; 32],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdmittedSession {
    pub request_id: String,
    pub model_id: String,
    pub backend_id: String,
    pub runtime_payload_handle: Vec<u8>,
    pub phase_a_contract_sha256: [u8; 32],
    pub phase_a_epoch: u64,
    pub module_policy_flags: u64,
    pub module_capability_flags: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdmittedExecution {
    pub requested_steps: u32,
    pub maximum_steps: u32,
    pub topk_trace_width: u32,
    pub execution_flags: u64,
    pub work_unit_contract_sha256: [u8; 32],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AdmissionError {
    MissingField(&'static str),
    InvalidPhaseAEpoch,
    InvalidStepBounds,
    ContractDigestMismatch(&'static str),
    ExternalOpaqueExecutor,
    InvalidCapabilityMask,
    MissingGlassBoxCapabilities { missing: u64 },
}

impl fmt::Display for AdmissionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingField(field) => write!(f, "missing required field: {field}"),
            Self::InvalidPhaseAEpoch => write!(f, "Phase A epoch must be nonzero"),
            Self::InvalidStepBounds => write!(f, "requested steps exceed maximum steps"),
            Self::ContractDigestMismatch(name) => write!(f, "{name} digest mismatch"),
            Self::ExternalOpaqueExecutor => {
                write!(
                    f,
                    "external opaque executor cannot enter the full Lokai runtime"
                )
            }
            Self::InvalidCapabilityMask => write!(f, "invalid native capability mask"),
            Self::MissingGlassBoxCapabilities { missing } => {
                write!(
                    f,
                    "native module is missing glass-box capabilities: 0x{missing:016x}"
                )
            }
        }
    }
}

impl std::error::Error for AdmissionError {}

fn sha256(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

fn admit_session_with_required_capabilities(
    input: SessionAdmission,
    required_capability_flags: u64,
) -> Result<AdmittedSession, AdmissionError> {
    if input.request_id.trim().is_empty() {
        return Err(AdmissionError::MissingField("request_id"));
    }
    if input.model_id.trim().is_empty() {
        return Err(AdmissionError::MissingField("model_id"));
    }
    if input.backend_id.trim().is_empty() {
        return Err(AdmissionError::MissingField("backend_id"));
    }
    if input.runtime_payload_handle.is_empty() {
        return Err(AdmissionError::MissingField("runtime_payload_handle"));
    }
    if input.sealed_phase_a_contract.is_empty() {
        return Err(AdmissionError::MissingField("sealed_phase_a_contract"));
    }
    if input.phase_a_epoch == 0 {
        return Err(AdmissionError::InvalidPhaseAEpoch);
    }
    if sha256(&input.sealed_phase_a_contract) != input.sealed_phase_a_contract_sha256 {
        return Err(AdmissionError::ContractDigestMismatch(
            "sealed_phase_a_contract",
        ));
    }
    if input.module_capability_flags & LOKAI_MODULE_CLASS_EXTERNAL_OPAQUE_EXECUTOR != 0 {
        return Err(AdmissionError::ExternalOpaqueExecutor);
    }
    if required_capability_flags & !LOKAI_MODULE_KNOWN_CAPABILITY_MASK != 0
        || input.module_capability_flags & !LOKAI_MODULE_KNOWN_CAPABILITY_MASK != 0
    {
        return Err(AdmissionError::InvalidCapabilityMask);
    }
    let missing = required_capability_flags & !input.module_capability_flags;
    if missing != 0 {
        return Err(AdmissionError::MissingGlassBoxCapabilities { missing });
    }

    Ok(AdmittedSession {
        request_id: input.request_id,
        model_id: input.model_id,
        backend_id: input.backend_id,
        runtime_payload_handle: input.runtime_payload_handle,
        phase_a_contract_sha256: input.sealed_phase_a_contract_sha256,
        phase_a_epoch: input.phase_a_epoch,
        module_policy_flags: input.module_policy_flags,
        module_capability_flags: input.module_capability_flags,
    })
}

pub fn admit_session(input: SessionAdmission) -> Result<AdmittedSession, AdmissionError> {
    admit_session_with_required_capabilities(input, LOKAI_MODULE_FULL_GLASS_BOX_CAPABILITY_MASK)
}

/// Admit a bounded canary/qualified session against only the capabilities the
/// selected path has actually proven. This never substitutes for production
/// admission, which continues to require the complete glass-box mask.
pub fn admit_candidate_session(
    input: SessionAdmission,
    required_capability_flags: u64,
) -> Result<AdmittedSession, AdmissionError> {
    admit_session_with_required_capabilities(input, required_capability_flags)
}

pub fn admit_execution(input: ExecutionAdmission) -> Result<AdmittedExecution, AdmissionError> {
    if input.maximum_steps == 0 || input.requested_steps > input.maximum_steps {
        return Err(AdmissionError::InvalidStepBounds);
    }
    if input.work_unit_contract.is_empty() {
        return Err(AdmissionError::MissingField("work_unit_contract"));
    }
    if sha256(&input.work_unit_contract) != input.work_unit_contract_sha256 {
        return Err(AdmissionError::ContractDigestMismatch("work_unit_contract"));
    }
    Ok(AdmittedExecution {
        requested_steps: input.requested_steps,
        maximum_steps: input.maximum_steps,
        topk_trace_width: input.topk_trace_width,
        execution_flags: input.execution_flags,
        work_unit_contract_sha256: input.work_unit_contract_sha256,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn full_session() -> SessionAdmission {
        let contract = b"sealed-phase-a".to_vec();
        SessionAdmission {
            request_id: "request-1".into(),
            model_id: "qwen3.6-27b".into(),
            backend_id: "cuda".into(),
            runtime_payload_handle: b"mlf:payload".to_vec(),
            sealed_phase_a_contract_sha256: sha256(&contract),
            sealed_phase_a_contract: contract,
            phase_a_epoch: 7,
            module_policy_flags: 0,
            module_capability_flags: LOKAI_MODULE_FULL_GLASS_BOX_CAPABILITY_MASK,
        }
    }

    #[test]
    fn admits_hash_bound_full_glass_box_session() {
        let admitted = admit_session(full_session()).unwrap();
        assert_eq!(admitted.phase_a_epoch, 7);
        assert_eq!(admitted.model_id, "qwen3.6-27b");
    }

    #[test]
    fn rejects_opaque_or_incomplete_runtime() {
        let mut opaque = full_session();
        opaque.module_capability_flags |= LOKAI_MODULE_CLASS_EXTERNAL_OPAQUE_EXECUTOR;
        assert_eq!(
            admit_session(opaque),
            Err(AdmissionError::ExternalOpaqueExecutor)
        );

        let mut incomplete = full_session();
        incomplete.module_capability_flags = 0;
        assert!(matches!(
            admit_session(incomplete),
            Err(AdmissionError::MissingGlassBoxCapabilities { .. })
        ));
    }

    #[test]
    fn candidate_admission_requires_only_its_declared_proven_subset() {
        let required = lokai_runtime_abi::LOKAI_MODULE_CAP_MLF_SOURCE_OWNERSHIP
            | lokai_runtime_abi::LOKAI_MODULE_CAP_NATIVE_DEVICE_TOKEN_STATE;
        let mut candidate = full_session();
        candidate.module_capability_flags = required;
        assert!(admit_candidate_session(candidate.clone(), required).is_ok());
        candidate.module_capability_flags &=
            !lokai_runtime_abi::LOKAI_MODULE_CAP_NATIVE_DEVICE_TOKEN_STATE;
        assert!(matches!(
            admit_candidate_session(candidate, required),
            Err(AdmissionError::MissingGlassBoxCapabilities { .. })
        ));
    }

    #[test]
    fn candidate_admission_accepts_known_multimodal_capability() {
        let required = lokai_runtime_abi::LOKAI_MODULE_CAP_NATIVE_WARDEN_TOKEN_CONTROL
            | lokai_runtime_abi::LOKAI_MODULE_CAP_MULTIMODAL_WORK_UNIT;
        let mut candidate = full_session();
        candidate.module_capability_flags = required;
        assert!(admit_candidate_session(candidate, required).is_ok());
    }

    #[test]
    fn candidate_admission_rejects_unknown_capability_bits() {
        let unknown = 1_u64 << 63;
        let mut candidate = full_session();
        candidate.module_capability_flags = unknown;
        assert_eq!(
            admit_candidate_session(candidate, unknown),
            Err(AdmissionError::InvalidCapabilityMask)
        );
    }

    #[test]
    fn rejects_contract_tampering() {
        let mut input = full_session();
        input.sealed_phase_a_contract.push(0);
        assert_eq!(
            admit_session(input),
            Err(AdmissionError::ContractDigestMismatch(
                "sealed_phase_a_contract"
            ))
        );
    }
}
