use lokai_runtime_abi::{
    LOKAI_MODULE_CAP_EXACT_LIFECYCLE_RECEIPTS, LOKAI_MODULE_CAP_MLF_SOURCE_OWNERSHIP,
    LOKAI_MODULE_CAP_NATIVE_DEVICE_TOKEN_STATE, LOKAI_MODULE_CAP_NATIVE_WARDEN_TOKEN_CONTROL,
    LOKAI_MODULE_CAP_TOPK_TRACE, LOKAI_MODULE_FULL_GLASS_BOX_CAPABILITY_MASK,
    LOKAI_RUNTIME_ABI_VERSION_V1,
};
use serde_json::json;
use std::fmt;

pub const QWEN36_DENSE_MODULE_ID: &str = "lokai.model.qwen36_dense";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DenseModuleReadiness {
    PlanningOnly,
    ExecutableCandidate,
    Promoted,
}

impl DenseModuleReadiness {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PlanningOnly => "planning_only",
            Self::ExecutableCandidate => "executable_candidate",
            Self::Promoted => "promoted",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DenseModuleDescriptor {
    pub module_id: &'static str,
    pub abi_version: u32,
    pub readiness: DenseModuleReadiness,
    pub architecture_families: &'static [&'static str],
    pub backend_families: &'static [&'static str],
    pub implemented_capability_flags: u64,
    pub required_capability_flags: u64,
    pub owns_native_token_loop: bool,
    pub owns_backend_executor: bool,
    pub owns_native_warden: bool,
    pub owns_tensor_touch_trace: bool,
    pub owns_device_token_state: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ModuleDescriptorError {
    InvalidModuleId,
    AbiVersionMismatch,
    InvalidCapabilityMask,
    CandidateMissingExecutionOwnership,
    PromotedWithoutFullAssurance,
}

impl fmt::Display for ModuleDescriptorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for ModuleDescriptorError {}

impl DenseModuleDescriptor {
    pub fn validate(&self) -> Result<(), ModuleDescriptorError> {
        if self.module_id.trim().is_empty() {
            return Err(ModuleDescriptorError::InvalidModuleId);
        }
        if self.abi_version != LOKAI_RUNTIME_ABI_VERSION_V1 {
            return Err(ModuleDescriptorError::AbiVersionMismatch);
        }
        if self.implemented_capability_flags & !self.required_capability_flags != 0 {
            return Err(ModuleDescriptorError::InvalidCapabilityMask);
        }
        if matches!(
            self.readiness,
            DenseModuleReadiness::ExecutableCandidate | DenseModuleReadiness::Promoted
        ) && !(self.owns_native_token_loop && self.owns_backend_executor)
        {
            return Err(ModuleDescriptorError::CandidateMissingExecutionOwnership);
        }
        if self.readiness == DenseModuleReadiness::Promoted
            && (self.implemented_capability_flags != self.required_capability_flags
                || self.required_capability_flags != LOKAI_MODULE_FULL_GLASS_BOX_CAPABILITY_MASK
                || !self.owns_native_warden
                || !self.owns_tensor_touch_trace
                || !self.owns_device_token_state)
        {
            return Err(ModuleDescriptorError::PromotedWithoutFullAssurance);
        }
        Ok(())
    }

    pub fn manifest_json(&self) -> Result<String, ModuleDescriptorError> {
        self.validate()?;
        Ok(json!({
            "schema_version": "lokai.native_model_module_manifest.v1",
            "module_id": self.module_id,
            "abi_version": self.abi_version,
            "readiness": self.readiness.as_str(),
            "architecture_families": self.architecture_families,
            "backend_families": self.backend_families,
            "implemented_capability_flags": self.implemented_capability_flags,
            "required_capability_flags": self.required_capability_flags,
            "ownership": {
                "native_token_loop": self.owns_native_token_loop,
                "backend_executor": self.owns_backend_executor,
                "native_warden": self.owns_native_warden,
                "tensor_touch_trace": self.owns_tensor_touch_trace,
                "device_token_state": self.owns_device_token_state,
            },
        })
        .to_string())
    }
}

/// Current source truth. The module has crossed the execution boundary on the
/// physically gated Qwen/Bonsai Vulkan path, but remains a candidate until the
/// rich tensor-touch trace, live repair, whole-session ABI execution, and
/// additional backend ports independently satisfy the promotion contract.
pub const fn qwen36_dense_module_descriptor() -> DenseModuleDescriptor {
    DenseModuleDescriptor {
        module_id: QWEN36_DENSE_MODULE_ID,
        abi_version: LOKAI_RUNTIME_ABI_VERSION_V1,
        readiness: DenseModuleReadiness::ExecutableCandidate,
        architecture_families: &["qwen3.6_dense", "qwen3.8_dense_validated_compatible"],
        backend_families: &["cuda", "vulkan_candidate"],
        implemented_capability_flags: LOKAI_MODULE_CAP_TOPK_TRACE
            | LOKAI_MODULE_CAP_MLF_SOURCE_OWNERSHIP
            | LOKAI_MODULE_CAP_EXACT_LIFECYCLE_RECEIPTS
            | LOKAI_MODULE_CAP_NATIVE_WARDEN_TOKEN_CONTROL
            | LOKAI_MODULE_CAP_NATIVE_DEVICE_TOKEN_STATE,
        required_capability_flags: LOKAI_MODULE_FULL_GLASS_BOX_CAPABILITY_MASK,
        owns_native_token_loop: true,
        owns_backend_executor: true,
        owns_native_warden: true,
        owns_tensor_touch_trace: false,
        owns_device_token_state: true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn current_module_is_executable_candidate_without_overclaiming_promotion() {
        let descriptor = qwen36_dense_module_descriptor();
        descriptor.validate().unwrap();
        assert_eq!(
            descriptor.readiness,
            DenseModuleReadiness::ExecutableCandidate
        );
        assert_ne!(descriptor.implemented_capability_flags, 0);
        let manifest: serde_json::Value =
            serde_json::from_str(&descriptor.manifest_json().unwrap()).unwrap();
        assert_eq!(manifest["readiness"], "executable_candidate");
        assert_eq!(manifest["ownership"]["native_token_loop"], true);
        assert_eq!(manifest["ownership"]["backend_executor"], true);
        assert_eq!(manifest["ownership"]["native_warden"], true);
        assert_eq!(manifest["ownership"]["tensor_touch_trace"], false);
    }

    #[test]
    fn promotion_fails_closed_without_every_glass_box_owner() {
        let mut descriptor = qwen36_dense_module_descriptor();
        descriptor.readiness = DenseModuleReadiness::Promoted;
        descriptor.owns_backend_executor = true;
        assert_eq!(
            descriptor.validate(),
            Err(ModuleDescriptorError::PromotedWithoutFullAssurance)
        );
    }
}
