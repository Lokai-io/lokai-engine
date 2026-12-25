use crate::AdmittedSession;
use lokai_runtime_abi::{
    LOKAI_MODULE_CAP_LIVE_REPAIR_CONTROL, LOKAI_MODULE_FULL_GLASS_BOX_CAPABILITY_MASK,
    LOKAI_MODULE_KNOWN_CAPABILITY_MASK,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::fmt;

const ROUTE_SCHEMA: &[u8] = b"lokai.runtime_path_binding.v1";
const COMPOSITION_SCHEMA: &[u8] = b"lokai.runtime_composition_binding.v1";
const MAX_IDENTIFIER_BYTES: usize = 256;
const MAX_LIST_ITEMS: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RuntimePathReadiness {
    Canary,
    Qualified,
    Promoted,
}

impl RuntimePathReadiness {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Canary => "canary",
            Self::Qualified => "qualified",
            Self::Promoted => "promoted",
        }
    }
}

/// Protected static binding between an ASR-visible semantic path and one
/// hash-bound native module. Lists must be sorted and unique so the same route
/// has one canonical identity on every coordinator and worker.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RuntimePathBinding {
    pub enabled: bool,
    pub path_id: String,
    pub module_id: String,
    pub readiness: RuntimePathReadiness,
    pub model_ids: Vec<String>,
    pub architecture_ids: Vec<String>,
    pub backend_ids: Vec<String>,
    pub qtypes: Vec<String>,
    pub phase_path_ids: Vec<String>,
    pub policy_ids: Vec<String>,
    pub artifact_sha256: [u8; 32],
    pub module_build_sha256: [u8; 32],
    pub implemented_capability_flags: u64,
    pub required_capability_flags: u64,
    pub min_device_bytes: u64,
    pub min_host_bytes: u64,
    pub required_hardware_features: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RuntimePathRequest {
    pub model_id: String,
    pub architecture_id: String,
    pub backend_id: String,
    pub qtype: String,
    pub required_phase_path_ids: Vec<String>,
    pub required_capability_flags: u64,
    pub allow_unpromoted: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HardwareCapabilitySnapshot {
    pub backend_id: String,
    pub device_identity_sha256: [u8; 32],
    pub available_device_bytes: u64,
    pub available_host_bytes: u64,
    pub feature_ids: Vec<String>,
}

impl HardwareCapabilitySnapshot {
    /// The admission digest includes live capacity; device identity is separate.
    pub fn snapshot_sha256(&self) -> [u8; 32] {
        hash_hardware(self)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdmittedRuntimePath {
    pub path_id: String,
    pub module_id: String,
    pub readiness: RuntimePathReadiness,
    pub model_id: String,
    pub architecture_id: String,
    pub backend_id: String,
    pub qtype: String,
    pub phase_path_ids: Vec<String>,
    pub policy_ids: Vec<String>,
    pub artifact_sha256: [u8; 32],
    pub module_build_sha256: [u8; 32],
    pub implemented_capability_flags: u64,
    pub route_binding_sha256: [u8; 32],
    pub hardware_snapshot_sha256: [u8; 32],
    pub admission_sha256: [u8; 32],
}

/// Loader-neutral identity copied from a hash-first module inspection. Keeping
/// this value free of loader implementation types preserves the ABI/loader/core
/// layering while still making the join compiled and fail closed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoadedRuntimeModuleIdentity {
    pub module_id: String,
    pub artifact_sha256: [u8; 32],
    pub module_build_sha256: [u8; 32],
    pub module_kind_flags: u64,
    pub cancellation_supported: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdmittedRuntimeModule {
    pub runtime_path: AdmittedRuntimePath,
    pub loaded_identity: LoadedRuntimeModuleIdentity,
    pub module_admission_sha256: [u8; 32],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RuntimeComponentRole {
    Coordinator,
    ModelLifecycle,
    Backend,
    Primitive,
    RuntimeService,
}

impl RuntimeComponentRole {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Coordinator => "coordinator",
            Self::ModelLifecycle => "model_lifecycle",
            Self::Backend => "backend",
            Self::Primitive => "primitive",
            Self::RuntimeService => "runtime_service",
        }
    }
}

/// One required native part of a model-shaped runtime. Component artifacts are
/// independently hash-bound so ASR can select a graph without granting a
/// mutable loader authority or treating a quant primitive as a whole model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RuntimeComponentBinding {
    pub component_id: String,
    pub role: RuntimeComponentRole,
    pub module_id: String,
    pub required: bool,
    pub artifact_sha256: [u8; 32],
    pub module_build_sha256: [u8; 32],
    pub provided_capability_flags: u64,
    pub cancellation_required: bool,
    pub backend_ids: Vec<String>,
    pub required_hardware_features: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RuntimeComponentEdge {
    pub from_component_id: String,
    pub to_component_id: String,
    pub contract_id: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RuntimeCompositionBinding {
    pub path_id: String,
    pub coordinator_component_id: String,
    pub components: Vec<RuntimeComponentBinding>,
    pub edges: Vec<RuntimeComponentEdge>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoadedRuntimeComponentIdentity {
    pub component_id: String,
    pub module_id: String,
    pub artifact_sha256: [u8; 32],
    pub module_build_sha256: [u8; 32],
    pub module_kind_flags: u64,
    pub cancellation_supported: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdmittedRuntimeComposition {
    pub runtime_path: AdmittedRuntimePath,
    pub coordinator_component_id: String,
    pub loaded_components: Vec<LoadedRuntimeComponentIdentity>,
    pub composition_binding_sha256: [u8; 32],
    pub composition_admission_sha256: [u8; 32],
}

impl AdmittedRuntimeComposition {
    pub fn receipt(&self) -> Value {
        json!({
            "schema_version": "lokai.runtime_composition_admission.v1",
            "path_id": self.runtime_path.path_id,
            "coordinator_component_id": self.coordinator_component_id,
            "component_ids": self.loaded_components.iter()
                .map(|component| component.component_id.as_str())
                .collect::<Vec<_>>(),
            "composition_binding_sha256": hex_digest(&self.composition_binding_sha256),
            "composition_admission_sha256": hex_digest(&self.composition_admission_sha256),
            "runtime_path_admission_sha256": hex_digest(&self.runtime_path.admission_sha256),
        })
    }
}

impl AdmittedRuntimePath {
    pub fn receipt(&self) -> Value {
        json!({
            "schema_version": "lokai.runtime_path_admission.v1",
            "path_id": self.path_id,
            "module_id": self.module_id,
            "readiness": self.readiness.as_str(),
            "model_id": self.model_id,
            "architecture_id": self.architecture_id,
            "backend_id": self.backend_id,
            "qtype": self.qtype,
            "phase_path_ids": self.phase_path_ids,
            "policy_ids": self.policy_ids,
            "artifact_sha256": hex_digest(&self.artifact_sha256),
            "module_build_sha256": hex_digest(&self.module_build_sha256),
            "implemented_capability_flags": self.implemented_capability_flags,
            "route_binding_sha256": hex_digest(&self.route_binding_sha256),
            "hardware_snapshot_sha256": hex_digest(&self.hardware_snapshot_sha256),
            "admission_sha256": hex_digest(&self.admission_sha256),
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComposedRuntimeSession {
    pub session: AdmittedSession,
    pub runtime_module: AdmittedRuntimeModule,
    pub composition_sha256: [u8; 32],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComposedRuntimeGraphSession {
    pub session: AdmittedSession,
    pub runtime_composition: AdmittedRuntimeComposition,
    pub composition_sha256: [u8; 32],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RuntimeRouteError {
    DisabledPath,
    InvalidIdentifier(&'static str),
    InvalidCanonicalList(&'static str),
    MissingArtifactIdentity(&'static str),
    InvalidCapabilityMask,
    UnpromotedPath,
    PromotedPathMissingFullAssurance,
    ModelMismatch,
    ArchitectureMismatch,
    BackendMismatch,
    QtypeMismatch,
    MissingPhasePath(String),
    MissingCapabilityFlags {
        missing: u64,
    },
    MissingHardwareFeature(String),
    InsufficientDeviceMemory {
        required: u64,
        available: u64,
    },
    InsufficientHostMemory {
        required: u64,
        available: u64,
    },
    HardwareIdentityMissing,
    ModuleIdMismatch,
    ModuleArtifactMismatch,
    ModuleBuildMismatch,
    ModuleCapabilityMismatch {
        missing: u64,
    },
    ModuleCancellationMissing,
    ProductionRouteNotPromoted,
    CandidateRouteAlreadyPromoted,
    SessionCapabilityMismatch,
    InvalidComposition(&'static str),
    MissingRuntimeComponent(String),
    UnexpectedRuntimeComponent(String),
    ComponentModuleMismatch(String),
    ComponentArtifactMismatch(String),
    ComponentBuildMismatch(String),
    ComponentCapabilityMismatch {
        component_id: String,
        missing: u64,
    },
    ComponentCancellationMissing(String),
    ComponentBackendMismatch(String),
    ComponentHardwareFeatureMissing {
        component_id: String,
        feature_id: String,
    },
    CompositionCapabilityMismatch {
        missing: u64,
    },
}

impl fmt::Display for RuntimeRouteError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for RuntimeRouteError {}

pub fn admit_runtime_path(
    binding: &RuntimePathBinding,
    request: &RuntimePathRequest,
    hardware: &HardwareCapabilitySnapshot,
) -> Result<AdmittedRuntimePath, RuntimeRouteError> {
    validate_binding(binding)?;
    validate_request(request)?;
    validate_hardware(hardware)?;

    if binding.readiness != RuntimePathReadiness::Promoted && !request.allow_unpromoted {
        return Err(RuntimeRouteError::UnpromotedPath);
    }
    if !binding.model_ids.contains(&request.model_id) {
        return Err(RuntimeRouteError::ModelMismatch);
    }
    if !binding.architecture_ids.contains(&request.architecture_id) {
        return Err(RuntimeRouteError::ArchitectureMismatch);
    }
    if request.backend_id != hardware.backend_id
        || !binding.backend_ids.contains(&request.backend_id)
    {
        return Err(RuntimeRouteError::BackendMismatch);
    }
    if !binding.qtypes.contains(&request.qtype) {
        return Err(RuntimeRouteError::QtypeMismatch);
    }
    for phase_path in &request.required_phase_path_ids {
        if !binding.phase_path_ids.contains(phase_path) {
            return Err(RuntimeRouteError::MissingPhasePath(phase_path.clone()));
        }
    }
    let required_flags = binding.required_capability_flags | request.required_capability_flags;
    let missing = required_flags & !binding.implemented_capability_flags;
    if missing != 0 {
        return Err(RuntimeRouteError::MissingCapabilityFlags { missing });
    }
    for feature in &binding.required_hardware_features {
        if !hardware.feature_ids.contains(feature) {
            return Err(RuntimeRouteError::MissingHardwareFeature(feature.clone()));
        }
    }
    if hardware.available_device_bytes < binding.min_device_bytes {
        return Err(RuntimeRouteError::InsufficientDeviceMemory {
            required: binding.min_device_bytes,
            available: hardware.available_device_bytes,
        });
    }
    if hardware.available_host_bytes < binding.min_host_bytes {
        return Err(RuntimeRouteError::InsufficientHostMemory {
            required: binding.min_host_bytes,
            available: hardware.available_host_bytes,
        });
    }

    let route_binding_sha256 = hash_binding(binding);
    let hardware_snapshot_sha256 = hash_hardware(hardware);
    let admission_sha256 =
        hash_admission(&route_binding_sha256, &hardware_snapshot_sha256, request);
    Ok(AdmittedRuntimePath {
        path_id: binding.path_id.clone(),
        module_id: binding.module_id.clone(),
        readiness: binding.readiness,
        model_id: request.model_id.clone(),
        architecture_id: request.architecture_id.clone(),
        backend_id: request.backend_id.clone(),
        qtype: request.qtype.clone(),
        phase_path_ids: request.required_phase_path_ids.clone(),
        policy_ids: binding.policy_ids.clone(),
        artifact_sha256: binding.artifact_sha256,
        module_build_sha256: binding.module_build_sha256,
        implemented_capability_flags: binding.implemented_capability_flags,
        route_binding_sha256,
        hardware_snapshot_sha256,
        admission_sha256,
    })
}

pub fn admit_loaded_runtime_module(
    runtime_path: AdmittedRuntimePath,
    loaded_identity: LoadedRuntimeModuleIdentity,
) -> Result<AdmittedRuntimeModule, RuntimeRouteError> {
    validate_identifier(&loaded_identity.module_id, "loaded.module_id")?;
    if loaded_identity.module_id != runtime_path.module_id {
        return Err(RuntimeRouteError::ModuleIdMismatch);
    }
    if loaded_identity.artifact_sha256 != runtime_path.artifact_sha256 {
        return Err(RuntimeRouteError::ModuleArtifactMismatch);
    }
    if loaded_identity.module_build_sha256 != runtime_path.module_build_sha256 {
        return Err(RuntimeRouteError::ModuleBuildMismatch);
    }
    let missing = runtime_path.implemented_capability_flags & !loaded_identity.module_kind_flags;
    if missing != 0 {
        return Err(RuntimeRouteError::ModuleCapabilityMismatch { missing });
    }
    if runtime_path.implemented_capability_flags & LOKAI_MODULE_CAP_LIVE_REPAIR_CONTROL != 0
        && !loaded_identity.cancellation_supported
    {
        return Err(RuntimeRouteError::ModuleCancellationMissing);
    }
    let mut hasher = Sha256::new();
    hasher.update(b"lokai.loaded_runtime_module_admission.v1");
    hasher.update(runtime_path.admission_sha256);
    hash_string(&mut hasher, &loaded_identity.module_id);
    hasher.update(loaded_identity.artifact_sha256);
    hasher.update(loaded_identity.module_build_sha256);
    hasher.update(loaded_identity.module_kind_flags.to_le_bytes());
    hasher.update([u8::from(loaded_identity.cancellation_supported)]);
    let module_admission_sha256 = hasher.finalize().into();
    Ok(AdmittedRuntimeModule {
        runtime_path,
        loaded_identity,
        module_admission_sha256,
    })
}

/// Admit every native component selected by an ASR-visible runtime graph.
/// The graph is declarative; only exact loaded identities can cross this
/// boundary, and every component is required during this first contract.
pub fn admit_runtime_composition(
    runtime_path: AdmittedRuntimePath,
    binding: &RuntimeCompositionBinding,
    loaded_components: Vec<LoadedRuntimeComponentIdentity>,
    hardware: &HardwareCapabilitySnapshot,
) -> Result<AdmittedRuntimeComposition, RuntimeRouteError> {
    validate_hardware(hardware)?;
    validate_composition_binding(binding)?;
    validate_loaded_components(&loaded_components)?;
    if binding.path_id != runtime_path.path_id {
        return Err(RuntimeRouteError::InvalidComposition("path_id"));
    }
    if runtime_path.hardware_snapshot_sha256 != hash_hardware(hardware) {
        return Err(RuntimeRouteError::InvalidComposition("hardware_snapshot"));
    }
    for component in &binding.components {
        if !loaded_components
            .iter()
            .any(|loaded| loaded.component_id == component.component_id)
        {
            return Err(RuntimeRouteError::MissingRuntimeComponent(
                component.component_id.clone(),
            ));
        }
    }
    for loaded in &loaded_components {
        if !binding
            .components
            .iter()
            .any(|component| component.component_id == loaded.component_id)
        {
            return Err(RuntimeRouteError::UnexpectedRuntimeComponent(
                loaded.component_id.clone(),
            ));
        }
    }

    let mut provided_capability_flags = 0_u64;
    for (component, loaded) in binding.components.iter().zip(&loaded_components) {
        if loaded.component_id != component.component_id {
            if binding
                .components
                .iter()
                .any(|declared| declared.component_id == loaded.component_id)
            {
                return Err(RuntimeRouteError::InvalidComposition(
                    "loaded_component_order",
                ));
            }
            return Err(RuntimeRouteError::UnexpectedRuntimeComponent(
                loaded.component_id.clone(),
            ));
        }
        if loaded.module_id != component.module_id {
            return Err(RuntimeRouteError::ComponentModuleMismatch(
                component.component_id.clone(),
            ));
        }
        if loaded.artifact_sha256 != component.artifact_sha256 {
            return Err(RuntimeRouteError::ComponentArtifactMismatch(
                component.component_id.clone(),
            ));
        }
        if loaded.module_build_sha256 != component.module_build_sha256 {
            return Err(RuntimeRouteError::ComponentBuildMismatch(
                component.component_id.clone(),
            ));
        }
        let missing = component.provided_capability_flags & !loaded.module_kind_flags;
        if missing != 0 {
            return Err(RuntimeRouteError::ComponentCapabilityMismatch {
                component_id: component.component_id.clone(),
                missing,
            });
        }
        if component.cancellation_required && !loaded.cancellation_supported {
            return Err(RuntimeRouteError::ComponentCancellationMissing(
                component.component_id.clone(),
            ));
        }
        if !component.backend_ids.is_empty()
            && !component.backend_ids.contains(&hardware.backend_id)
        {
            return Err(RuntimeRouteError::ComponentBackendMismatch(
                component.component_id.clone(),
            ));
        }
        for feature_id in &component.required_hardware_features {
            if !hardware.feature_ids.contains(feature_id) {
                return Err(RuntimeRouteError::ComponentHardwareFeatureMissing {
                    component_id: component.component_id.clone(),
                    feature_id: feature_id.clone(),
                });
            }
        }
        provided_capability_flags |= component.provided_capability_flags;
    }

    let missing = runtime_path.implemented_capability_flags & !provided_capability_flags;
    if missing != 0 {
        return Err(RuntimeRouteError::CompositionCapabilityMismatch { missing });
    }
    let coordinator_index = binding
        .components
        .iter()
        .position(|component| component.component_id == binding.coordinator_component_id)
        .ok_or(RuntimeRouteError::InvalidComposition("coordinator_missing"))?;
    let coordinator = &binding.components[coordinator_index];
    if coordinator.module_id != runtime_path.module_id
        || coordinator.artifact_sha256 != runtime_path.artifact_sha256
        || coordinator.module_build_sha256 != runtime_path.module_build_sha256
    {
        return Err(RuntimeRouteError::InvalidComposition(
            "coordinator_route_identity",
        ));
    }

    let composition_binding_sha256 = hash_composition_binding(binding);
    let mut hasher = Sha256::new();
    hasher.update(b"lokai.runtime_composition_admission.v1");
    hasher.update(runtime_path.admission_sha256);
    hasher.update(composition_binding_sha256);
    for loaded in &loaded_components {
        hash_string(&mut hasher, &loaded.component_id);
        hash_string(&mut hasher, &loaded.module_id);
        hasher.update(loaded.artifact_sha256);
        hasher.update(loaded.module_build_sha256);
        hasher.update(loaded.module_kind_flags.to_le_bytes());
        hasher.update([u8::from(loaded.cancellation_supported)]);
    }
    let composition_admission_sha256 = hasher.finalize().into();
    Ok(AdmittedRuntimeComposition {
        runtime_path,
        coordinator_component_id: binding.coordinator_component_id.clone(),
        loaded_components,
        composition_binding_sha256,
        composition_admission_sha256,
    })
}

/// Bind a fully admitted production session to the exact ASR-selected path.
/// Canary and qualified paths remain inspectable but cannot enter this surface.
fn compose_runtime_session_inner(
    session: AdmittedSession,
    runtime_module: AdmittedRuntimeModule,
    schema: &[u8],
) -> Result<ComposedRuntimeSession, RuntimeRouteError> {
    let runtime_path = &runtime_module.runtime_path;
    if session.model_id != runtime_path.model_id {
        return Err(RuntimeRouteError::ModelMismatch);
    }
    if session.backend_id != runtime_path.backend_id {
        return Err(RuntimeRouteError::BackendMismatch);
    }
    let missing = session.module_capability_flags & !runtime_path.implemented_capability_flags;
    if missing != 0 {
        return Err(RuntimeRouteError::SessionCapabilityMismatch);
    }
    let mut hasher = Sha256::new();
    hasher.update(schema);
    hasher.update(runtime_module.module_admission_sha256);
    hasher.update(session.phase_a_contract_sha256);
    hash_string(&mut hasher, &session.request_id);
    hasher.update(session.phase_a_epoch.to_le_bytes());
    let composition_sha256 = hasher.finalize().into();
    Ok(ComposedRuntimeSession {
        session,
        runtime_module,
        composition_sha256,
    })
}

pub fn compose_runtime_session(
    session: AdmittedSession,
    runtime_module: AdmittedRuntimeModule,
) -> Result<ComposedRuntimeSession, RuntimeRouteError> {
    if runtime_module.runtime_path.readiness != RuntimePathReadiness::Promoted {
        return Err(RuntimeRouteError::ProductionRouteNotPromoted);
    }
    compose_runtime_session_inner(
        session,
        runtime_module,
        b"lokai.composed_runtime_session.v1",
    )
}

/// Compose an explicitly admitted canary or qualified session without
/// granting it production authority.
pub fn compose_runtime_candidate_session(
    session: AdmittedSession,
    runtime_module: AdmittedRuntimeModule,
) -> Result<ComposedRuntimeSession, RuntimeRouteError> {
    if runtime_module.runtime_path.readiness == RuntimePathReadiness::Promoted {
        return Err(RuntimeRouteError::CandidateRouteAlreadyPromoted);
    }
    compose_runtime_session_inner(
        session,
        runtime_module,
        b"lokai.composed_runtime_candidate_session.v1",
    )
}

/// Bind a production session to a complete component graph. This is the
/// migration target for model-shaped engine modules; the one-module function
/// above remains only as a compatibility admission path.
pub fn compose_runtime_graph_session(
    session: AdmittedSession,
    runtime_composition: AdmittedRuntimeComposition,
) -> Result<ComposedRuntimeGraphSession, RuntimeRouteError> {
    let runtime_path = &runtime_composition.runtime_path;
    if runtime_path.readiness != RuntimePathReadiness::Promoted {
        return Err(RuntimeRouteError::ProductionRouteNotPromoted);
    }
    if session.model_id != runtime_path.model_id {
        return Err(RuntimeRouteError::ModelMismatch);
    }
    if session.backend_id != runtime_path.backend_id {
        return Err(RuntimeRouteError::BackendMismatch);
    }
    let missing = session.module_capability_flags & !runtime_path.implemented_capability_flags;
    if missing != 0 {
        return Err(RuntimeRouteError::SessionCapabilityMismatch);
    }
    let mut hasher = Sha256::new();
    hasher.update(b"lokai.composed_runtime_graph_session.v1");
    hasher.update(runtime_composition.composition_admission_sha256);
    hasher.update(session.phase_a_contract_sha256);
    hash_string(&mut hasher, &session.request_id);
    hasher.update(session.phase_a_epoch.to_le_bytes());
    let composition_sha256 = hasher.finalize().into();
    Ok(ComposedRuntimeGraphSession {
        session,
        runtime_composition,
        composition_sha256,
    })
}

fn validate_composition_binding(
    binding: &RuntimeCompositionBinding,
) -> Result<(), RuntimeRouteError> {
    validate_identifier(&binding.path_id, "composition.path_id")?;
    validate_identifier(
        &binding.coordinator_component_id,
        "composition.coordinator_component_id",
    )?;
    if binding.components.is_empty() || binding.components.len() > MAX_LIST_ITEMS {
        return Err(RuntimeRouteError::InvalidComposition("components"));
    }
    let mut previous_component_id: Option<&str> = None;
    let mut module_ids = BTreeSet::new();
    let mut coordinator_count = 0_usize;
    for component in &binding.components {
        validate_identifier(&component.component_id, "component.component_id")?;
        validate_identifier(&component.module_id, "component.module_id")?;
        if previous_component_id.is_some_and(|previous| previous >= component.component_id.as_str())
        {
            return Err(RuntimeRouteError::InvalidComposition("component_order"));
        }
        previous_component_id = Some(&component.component_id);
        if !module_ids.insert(component.module_id.as_str()) {
            return Err(RuntimeRouteError::InvalidComposition("duplicate_module_id"));
        }
        if !component.required {
            return Err(RuntimeRouteError::InvalidComposition(
                "optional_component_unsupported",
            ));
        }
        if component.artifact_sha256 == [0; 32] {
            return Err(RuntimeRouteError::MissingArtifactIdentity(
                "component.artifact_sha256",
            ));
        }
        if component.module_build_sha256 == [0; 32] {
            return Err(RuntimeRouteError::MissingArtifactIdentity(
                "component.module_build_sha256",
            ));
        }
        if component.provided_capability_flags & !LOKAI_MODULE_KNOWN_CAPABILITY_MASK != 0 {
            return Err(RuntimeRouteError::InvalidCapabilityMask);
        }
        validate_canonical_list(&component.backend_ids, "component.backend_ids", true)?;
        validate_canonical_list(
            &component.required_hardware_features,
            "component.required_hardware_features",
            true,
        )?;
        if component.role == RuntimeComponentRole::Coordinator {
            coordinator_count += 1;
            if component.component_id != binding.coordinator_component_id {
                return Err(RuntimeRouteError::InvalidComposition(
                    "coordinator_identity",
                ));
            }
        }
    }
    if coordinator_count != 1 {
        return Err(RuntimeRouteError::InvalidComposition("coordinator_count"));
    }
    let coordinator_index = binding
        .components
        .iter()
        .position(|component| component.component_id == binding.coordinator_component_id)
        .ok_or(RuntimeRouteError::InvalidComposition("coordinator_missing"))?;

    if binding.edges.len() > MAX_LIST_ITEMS {
        return Err(RuntimeRouteError::InvalidComposition("edges"));
    }
    let mut previous_edge: Option<(&str, &str, &str)> = None;
    let mut adjacency = vec![Vec::<usize>::new(); binding.components.len()];
    for edge in &binding.edges {
        validate_identifier(&edge.from_component_id, "edge.from_component_id")?;
        validate_identifier(&edge.to_component_id, "edge.to_component_id")?;
        validate_identifier(&edge.contract_id, "edge.contract_id")?;
        let edge_key = (
            edge.from_component_id.as_str(),
            edge.to_component_id.as_str(),
            edge.contract_id.as_str(),
        );
        if previous_edge.is_some_and(|previous| previous >= edge_key) {
            return Err(RuntimeRouteError::InvalidComposition("edge_order"));
        }
        previous_edge = Some(edge_key);
        let from_index = binding
            .components
            .iter()
            .position(|component| component.component_id == edge.from_component_id)
            .ok_or(RuntimeRouteError::InvalidComposition("edge_source"))?;
        let to_index = binding
            .components
            .iter()
            .position(|component| component.component_id == edge.to_component_id)
            .ok_or(RuntimeRouteError::InvalidComposition("edge_target"))?;
        if from_index == to_index {
            return Err(RuntimeRouteError::InvalidComposition("self_edge"));
        }
        adjacency[from_index].push(to_index);
    }

    fn visit(
        index: usize,
        adjacency: &[Vec<usize>],
        state: &mut [u8],
    ) -> Result<(), RuntimeRouteError> {
        match state[index] {
            1 => return Err(RuntimeRouteError::InvalidComposition("cycle")),
            2 => return Ok(()),
            _ => {}
        }
        state[index] = 1;
        for &target in &adjacency[index] {
            visit(target, adjacency, state)?;
        }
        state[index] = 2;
        Ok(())
    }

    let mut visit_state = vec![0_u8; binding.components.len()];
    visit(coordinator_index, &adjacency, &mut visit_state)?;
    if visit_state.iter().any(|state| *state != 2) {
        return Err(RuntimeRouteError::InvalidComposition(
            "unreachable_component",
        ));
    }
    Ok(())
}

fn validate_loaded_components(
    loaded_components: &[LoadedRuntimeComponentIdentity],
) -> Result<(), RuntimeRouteError> {
    if loaded_components.is_empty() || loaded_components.len() > MAX_LIST_ITEMS {
        return Err(RuntimeRouteError::InvalidComposition("loaded_components"));
    }
    let mut previous_component_id: Option<&str> = None;
    for loaded in loaded_components {
        validate_identifier(&loaded.component_id, "loaded.component_id")?;
        validate_identifier(&loaded.module_id, "loaded.module_id")?;
        if previous_component_id.is_some_and(|previous| previous >= loaded.component_id.as_str()) {
            return Err(RuntimeRouteError::InvalidComposition(
                "loaded_component_order",
            ));
        }
        previous_component_id = Some(&loaded.component_id);
        if loaded.artifact_sha256 == [0; 32] {
            return Err(RuntimeRouteError::MissingArtifactIdentity(
                "loaded.component.artifact_sha256",
            ));
        }
        if loaded.module_build_sha256 == [0; 32] {
            return Err(RuntimeRouteError::MissingArtifactIdentity(
                "loaded.component.module_build_sha256",
            ));
        }
        if loaded.module_kind_flags & !LOKAI_MODULE_KNOWN_CAPABILITY_MASK != 0 {
            return Err(RuntimeRouteError::InvalidCapabilityMask);
        }
    }
    Ok(())
}

fn validate_binding(binding: &RuntimePathBinding) -> Result<(), RuntimeRouteError> {
    if !binding.enabled {
        return Err(RuntimeRouteError::DisabledPath);
    }
    validate_identifier(&binding.path_id, "path_id")?;
    validate_identifier(&binding.module_id, "module_id")?;
    validate_canonical_list(&binding.model_ids, "model_ids", false)?;
    validate_canonical_list(&binding.architecture_ids, "architecture_ids", false)?;
    validate_canonical_list(&binding.backend_ids, "backend_ids", false)?;
    validate_canonical_list(&binding.qtypes, "qtypes", false)?;
    validate_canonical_list(&binding.phase_path_ids, "phase_path_ids", false)?;
    validate_canonical_list(&binding.policy_ids, "policy_ids", false)?;
    validate_canonical_list(
        &binding.required_hardware_features,
        "required_hardware_features",
        true,
    )?;
    if binding.artifact_sha256 == [0; 32] {
        return Err(RuntimeRouteError::MissingArtifactIdentity(
            "artifact_sha256",
        ));
    }
    if binding.module_build_sha256 == [0; 32] {
        return Err(RuntimeRouteError::MissingArtifactIdentity(
            "module_build_sha256",
        ));
    }
    if binding.implemented_capability_flags & !LOKAI_MODULE_KNOWN_CAPABILITY_MASK != 0
        || binding.required_capability_flags & !LOKAI_MODULE_KNOWN_CAPABILITY_MASK != 0
        || binding.required_capability_flags & !binding.implemented_capability_flags != 0
    {
        return Err(RuntimeRouteError::InvalidCapabilityMask);
    }
    if binding.readiness == RuntimePathReadiness::Promoted
        && (binding.required_capability_flags != LOKAI_MODULE_FULL_GLASS_BOX_CAPABILITY_MASK
            || binding.implemented_capability_flags != LOKAI_MODULE_FULL_GLASS_BOX_CAPABILITY_MASK)
    {
        return Err(RuntimeRouteError::PromotedPathMissingFullAssurance);
    }
    Ok(())
}

fn validate_request(request: &RuntimePathRequest) -> Result<(), RuntimeRouteError> {
    validate_identifier(&request.model_id, "request.model_id")?;
    validate_identifier(&request.architecture_id, "request.architecture_id")?;
    validate_identifier(&request.backend_id, "request.backend_id")?;
    validate_identifier(&request.qtype, "request.qtype")?;
    validate_canonical_list(
        &request.required_phase_path_ids,
        "request.required_phase_path_ids",
        false,
    )
}

fn validate_hardware(hardware: &HardwareCapabilitySnapshot) -> Result<(), RuntimeRouteError> {
    validate_identifier(&hardware.backend_id, "hardware.backend_id")?;
    validate_canonical_list(&hardware.feature_ids, "hardware.feature_ids", true)?;
    if hardware.device_identity_sha256 == [0; 32] {
        return Err(RuntimeRouteError::HardwareIdentityMissing);
    }
    Ok(())
}

fn validate_identifier(value: &str, field: &'static str) -> Result<(), RuntimeRouteError> {
    if value.is_empty()
        || value.len() > MAX_IDENTIFIER_BYTES
        || !value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"._:-".contains(&byte))
    {
        return Err(RuntimeRouteError::InvalidIdentifier(field));
    }
    Ok(())
}

fn validate_canonical_list(
    values: &[String],
    field: &'static str,
    allow_empty: bool,
) -> Result<(), RuntimeRouteError> {
    if values.len() > MAX_LIST_ITEMS || (!allow_empty && values.is_empty()) {
        return Err(RuntimeRouteError::InvalidCanonicalList(field));
    }
    let mut previous: Option<&str> = None;
    for value in values {
        validate_identifier(value, field)?;
        if previous.is_some_and(|item| item >= value.as_str()) {
            return Err(RuntimeRouteError::InvalidCanonicalList(field));
        }
        previous = Some(value);
    }
    Ok(())
}

fn hash_binding(binding: &RuntimePathBinding) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(ROUTE_SCHEMA);
    hasher.update([u8::from(binding.enabled)]);
    hash_string(&mut hasher, &binding.path_id);
    hash_string(&mut hasher, &binding.module_id);
    hash_string(&mut hasher, binding.readiness.as_str());
    for values in [
        &binding.model_ids,
        &binding.architecture_ids,
        &binding.backend_ids,
        &binding.qtypes,
        &binding.phase_path_ids,
        &binding.policy_ids,
        &binding.required_hardware_features,
    ] {
        hash_strings(&mut hasher, values);
    }
    hasher.update(binding.artifact_sha256);
    hasher.update(binding.module_build_sha256);
    hasher.update(binding.implemented_capability_flags.to_le_bytes());
    hasher.update(binding.required_capability_flags.to_le_bytes());
    hasher.update(binding.min_device_bytes.to_le_bytes());
    hasher.update(binding.min_host_bytes.to_le_bytes());
    hasher.finalize().into()
}

fn hash_composition_binding(binding: &RuntimeCompositionBinding) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(COMPOSITION_SCHEMA);
    hash_string(&mut hasher, &binding.path_id);
    hash_string(&mut hasher, &binding.coordinator_component_id);
    hasher.update((binding.components.len() as u64).to_le_bytes());
    for component in &binding.components {
        hash_string(&mut hasher, &component.component_id);
        hash_string(&mut hasher, component.role.as_str());
        hash_string(&mut hasher, &component.module_id);
        hasher.update([u8::from(component.required)]);
        hasher.update(component.artifact_sha256);
        hasher.update(component.module_build_sha256);
        hasher.update(component.provided_capability_flags.to_le_bytes());
        hasher.update([u8::from(component.cancellation_required)]);
        hash_strings(&mut hasher, &component.backend_ids);
        hash_strings(&mut hasher, &component.required_hardware_features);
    }
    hasher.update((binding.edges.len() as u64).to_le_bytes());
    for edge in &binding.edges {
        hash_string(&mut hasher, &edge.from_component_id);
        hash_string(&mut hasher, &edge.to_component_id);
        hash_string(&mut hasher, &edge.contract_id);
    }
    hasher.finalize().into()
}

fn hash_hardware(hardware: &HardwareCapabilitySnapshot) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(b"lokai.hardware_capability_snapshot.v1");
    hash_string(&mut hasher, &hardware.backend_id);
    hasher.update(hardware.device_identity_sha256);
    hasher.update(hardware.available_device_bytes.to_le_bytes());
    hasher.update(hardware.available_host_bytes.to_le_bytes());
    hash_strings(&mut hasher, &hardware.feature_ids);
    hasher.finalize().into()
}

fn hash_admission(
    route_binding_sha256: &[u8; 32],
    hardware_snapshot_sha256: &[u8; 32],
    request: &RuntimePathRequest,
) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(b"lokai.runtime_path_admission.v1");
    hasher.update(route_binding_sha256);
    hasher.update(hardware_snapshot_sha256);
    hash_string(&mut hasher, &request.model_id);
    hash_string(&mut hasher, &request.architecture_id);
    hash_string(&mut hasher, &request.backend_id);
    hash_string(&mut hasher, &request.qtype);
    hash_strings(&mut hasher, &request.required_phase_path_ids);
    hasher.update(request.required_capability_flags.to_le_bytes());
    hasher.update([u8::from(request.allow_unpromoted)]);
    hasher.finalize().into()
}

fn hash_strings(hasher: &mut Sha256, values: &[String]) {
    hasher.update((values.len() as u64).to_le_bytes());
    for value in values {
        hash_string(hasher, value);
    }
}

fn hash_string(hasher: &mut Sha256, value: &str) {
    hasher.update((value.len() as u64).to_le_bytes());
    hasher.update(value.as_bytes());
}

fn hex_digest(digest: &[u8; 32]) -> String {
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{admit_session, SessionAdmission};
    use sha2::{Digest, Sha256};

    fn sorted(values: &[&str]) -> Vec<String> {
        let mut values = values
            .iter()
            .map(|value| (*value).to_string())
            .collect::<Vec<_>>();
        values.sort();
        values
    }

    fn binding(readiness: RuntimePathReadiness) -> RuntimePathBinding {
        let full = LOKAI_MODULE_FULL_GLASS_BOX_CAPABILITY_MASK;
        RuntimePathBinding {
            enabled: true,
            path_id: "qwen3_5_hybrid.q1.cuda".into(),
            module_id: "lokai.model.qwen35_bonsai.cuda".into(),
            readiness,
            model_ids: sorted(&["prism_bonsai_27b_q1_0_g128"]),
            architecture_ids: sorted(&["qwen3_5_hybrid"]),
            backend_ids: sorted(&["cuda"]),
            qtypes: sorted(&["Q1_0"]),
            phase_path_ids: sorted(&[
                "cuda.qwen35_q1.cached_decode_block_chain.v1",
                "cuda.qwen35_q1.cold_prefill_seed_resident_chunks.v1",
            ]),
            policy_ids: sorted(&[
                "throughput_portable_stream_gas_pedal_cuda_canary",
                "throughput_qwen35_bonsai_q1_resident_composite_canary",
            ]),
            artifact_sha256: [7; 32],
            module_build_sha256: [8; 32],
            implemented_capability_flags: full,
            required_capability_flags: full,
            min_device_bytes: 2 * 1024 * 1024 * 1024,
            min_host_bytes: 4 * 1024 * 1024 * 1024,
            required_hardware_features: sorted(&["cuda.compute_61", "cuda.native_events"]),
        }
    }

    fn request(allow_unpromoted: bool) -> RuntimePathRequest {
        RuntimePathRequest {
            model_id: "prism_bonsai_27b_q1_0_g128".into(),
            architecture_id: "qwen3_5_hybrid".into(),
            backend_id: "cuda".into(),
            qtype: "Q1_0".into(),
            required_phase_path_ids: sorted(&[
                "cuda.qwen35_q1.cached_decode_block_chain.v1",
                "cuda.qwen35_q1.cold_prefill_seed_resident_chunks.v1",
            ]),
            required_capability_flags: LOKAI_MODULE_FULL_GLASS_BOX_CAPABILITY_MASK,
            allow_unpromoted,
        }
    }

    fn hardware() -> HardwareCapabilitySnapshot {
        HardwareCapabilitySnapshot {
            backend_id: "cuda".into(),
            device_identity_sha256: [9; 32],
            available_device_bytes: 24 * 1024 * 1024 * 1024,
            available_host_bytes: 64 * 1024 * 1024 * 1024,
            feature_ids: sorted(&["cuda.compute_61", "cuda.native_events"]),
        }
    }

    fn loaded_identity() -> LoadedRuntimeModuleIdentity {
        LoadedRuntimeModuleIdentity {
            module_id: "lokai.model.qwen35_bonsai.cuda".into(),
            artifact_sha256: [7; 32],
            module_build_sha256: [8; 32],
            module_kind_flags: LOKAI_MODULE_FULL_GLASS_BOX_CAPABILITY_MASK,
            cancellation_supported: true,
        }
    }

    fn composition_binding() -> RuntimeCompositionBinding {
        let live_repair = LOKAI_MODULE_CAP_LIVE_REPAIR_CONTROL;
        let coordinator_flags = LOKAI_MODULE_FULL_GLASS_BOX_CAPABILITY_MASK & !live_repair;
        RuntimeCompositionBinding {
            path_id: "qwen3_5_hybrid.q1.cuda".into(),
            coordinator_component_id: "session.qwen3_5_hybrid.q1.cuda".into(),
            components: vec![
                RuntimeComponentBinding {
                    component_id: "backend.cuda.v1".into(),
                    role: RuntimeComponentRole::Backend,
                    module_id: "lokai.backend.cuda.v1".into(),
                    required: true,
                    artifact_sha256: [1; 32],
                    module_build_sha256: [2; 32],
                    provided_capability_flags: 0,
                    cancellation_required: false,
                    backend_ids: sorted(&["cuda"]),
                    required_hardware_features: sorted(&["cuda.compute_61"]),
                },
                RuntimeComponentBinding {
                    component_id: "runtime.governed_services.v1".into(),
                    role: RuntimeComponentRole::RuntimeService,
                    module_id: "lokai.runtime.core.v1".into(),
                    required: true,
                    artifact_sha256: [3; 32],
                    module_build_sha256: [4; 32],
                    provided_capability_flags: live_repair,
                    cancellation_required: true,
                    backend_ids: Vec::new(),
                    required_hardware_features: Vec::new(),
                },
                RuntimeComponentBinding {
                    component_id: "session.qwen3_5_hybrid.q1.cuda".into(),
                    role: RuntimeComponentRole::Coordinator,
                    module_id: "lokai.model.qwen35_bonsai.cuda".into(),
                    required: true,
                    artifact_sha256: [7; 32],
                    module_build_sha256: [8; 32],
                    provided_capability_flags: coordinator_flags,
                    cancellation_required: false,
                    backend_ids: sorted(&["cuda"]),
                    required_hardware_features: sorted(&["cuda.native_events"]),
                },
            ],
            edges: vec![
                RuntimeComponentEdge {
                    from_component_id: "session.qwen3_5_hybrid.q1.cuda".into(),
                    to_component_id: "backend.cuda.v1".into(),
                    contract_id: "device_execution.v1".into(),
                },
                RuntimeComponentEdge {
                    from_component_id: "session.qwen3_5_hybrid.q1.cuda".into(),
                    to_component_id: "runtime.governed_services.v1".into(),
                    contract_id: "governed_session.v1".into(),
                },
            ],
        }
    }

    fn loaded_components() -> Vec<LoadedRuntimeComponentIdentity> {
        let binding = composition_binding();
        binding
            .components
            .into_iter()
            .map(|component| LoadedRuntimeComponentIdentity {
                component_id: component.component_id,
                module_id: component.module_id,
                artifact_sha256: component.artifact_sha256,
                module_build_sha256: component.module_build_sha256,
                module_kind_flags: component.provided_capability_flags,
                cancellation_supported: component.cancellation_required,
            })
            .collect()
    }

    #[test]
    fn admits_exact_hash_bound_hardware_qualified_path_deterministically() {
        let route = admit_runtime_path(
            &binding(RuntimePathReadiness::Promoted),
            &request(false),
            &hardware(),
        )
        .unwrap();
        let replay = admit_runtime_path(
            &binding(RuntimePathReadiness::Promoted),
            &request(false),
            &hardware(),
        )
        .unwrap();
        assert_eq!(route, replay);
        assert_ne!(route.admission_sha256, [0; 32]);
        assert_eq!(route.receipt()["readiness"], "promoted");
    }

    #[test]
    fn canary_requires_explicit_unpromoted_authority() {
        assert_eq!(
            admit_runtime_path(
                &binding(RuntimePathReadiness::Canary),
                &request(false),
                &hardware(),
            ),
            Err(RuntimeRouteError::UnpromotedPath)
        );
        assert!(admit_runtime_path(
            &binding(RuntimePathReadiness::Canary),
            &request(true),
            &hardware(),
        )
        .is_ok());
    }

    #[test]
    fn candidate_can_require_a_proven_subset_without_claiming_promotion() {
        let mut candidate = binding(RuntimePathReadiness::Qualified);
        candidate.implemented_capability_flags =
            LOKAI_MODULE_FULL_GLASS_BOX_CAPABILITY_MASK & !LOKAI_MODULE_CAP_LIVE_REPAIR_CONTROL;
        candidate.required_capability_flags = candidate.implemented_capability_flags;
        let mut bounded_request = request(true);
        bounded_request.required_capability_flags = candidate.required_capability_flags;
        let admitted = admit_runtime_path(&candidate, &bounded_request, &hardware()).unwrap();
        assert_eq!(admitted.readiness, RuntimePathReadiness::Qualified);
        assert_ne!(admitted.implemented_capability_flags, 0);
    }

    #[test]
    fn candidate_can_require_known_optional_multimodal_capability() {
        let mut candidate = binding(RuntimePathReadiness::Canary);
        candidate.implemented_capability_flags =
            lokai_runtime_abi::LOKAI_MODULE_CAP_NATIVE_WARDEN_TOKEN_CONTROL
                | lokai_runtime_abi::LOKAI_MODULE_CAP_MLF_SOURCE_OWNERSHIP
                | lokai_runtime_abi::LOKAI_MODULE_CAP_EXACT_LIFECYCLE_RECEIPTS
                | lokai_runtime_abi::LOKAI_MODULE_CAP_NATIVE_DEVICE_TOKEN_STATE
                | lokai_runtime_abi::LOKAI_MODULE_CAP_MULTIMODAL_WORK_UNIT;
        candidate.required_capability_flags = candidate.implemented_capability_flags;
        let mut bounded_request = request(true);
        bounded_request.required_capability_flags = candidate.required_capability_flags;

        let admitted = admit_runtime_path(&candidate, &bounded_request, &hardware()).unwrap();

        assert_ne!(
            admitted.implemented_capability_flags
                & lokai_runtime_abi::LOKAI_MODULE_CAP_MULTIMODAL_WORK_UNIT,
            0
        );
    }

    #[test]
    fn candidate_rejects_unknown_optional_capability_bits() {
        let unknown = 1_u64 << 63;
        let mut candidate = binding(RuntimePathReadiness::Canary);
        candidate.implemented_capability_flags = unknown;
        candidate.required_capability_flags = unknown;
        let mut bounded_request = request(true);
        bounded_request.required_capability_flags = unknown;

        assert_eq!(
            admit_runtime_path(&candidate, &bounded_request, &hardware()),
            Err(RuntimeRouteError::InvalidCapabilityMask)
        );
    }

    #[test]
    fn rejects_wrong_backend_missing_feature_and_insufficient_memory() {
        let promoted = binding(RuntimePathReadiness::Promoted);
        let mut wrong_backend = hardware();
        wrong_backend.backend_id = "vulkan".into();
        assert_eq!(
            admit_runtime_path(&promoted, &request(false), &wrong_backend),
            Err(RuntimeRouteError::BackendMismatch)
        );

        let mut missing_feature = hardware();
        missing_feature.feature_ids = sorted(&["cuda.compute_61"]);
        assert_eq!(
            admit_runtime_path(&promoted, &request(false), &missing_feature),
            Err(RuntimeRouteError::MissingHardwareFeature(
                "cuda.native_events".into()
            ))
        );

        let mut constrained = hardware();
        constrained.available_device_bytes = 1024;
        assert!(matches!(
            admit_runtime_path(&promoted, &request(false), &constrained),
            Err(RuntimeRouteError::InsufficientDeviceMemory { .. })
        ));
    }

    #[test]
    fn rejects_noncanonical_lists_and_missing_module_identity() {
        let mut invalid = binding(RuntimePathReadiness::Promoted);
        invalid.policy_ids.reverse();
        assert_eq!(
            admit_runtime_path(&invalid, &request(false), &hardware()),
            Err(RuntimeRouteError::InvalidCanonicalList("policy_ids"))
        );

        let mut missing_hash = binding(RuntimePathReadiness::Promoted);
        missing_hash.artifact_sha256 = [0; 32];
        assert_eq!(
            admit_runtime_path(&missing_hash, &request(false), &hardware()),
            Err(RuntimeRouteError::MissingArtifactIdentity(
                "artifact_sha256"
            ))
        );
    }

    #[test]
    fn loaded_module_must_match_every_hash_bound_route_identity() {
        let route = admit_runtime_path(
            &binding(RuntimePathReadiness::Promoted),
            &request(false),
            &hardware(),
        )
        .unwrap();
        let admitted = admit_loaded_runtime_module(route.clone(), loaded_identity()).unwrap();
        assert_ne!(admitted.module_admission_sha256, [0; 32]);

        let mut wrong_artifact = loaded_identity();
        wrong_artifact.artifact_sha256 = [3; 32];
        assert_eq!(
            admit_loaded_runtime_module(route.clone(), wrong_artifact),
            Err(RuntimeRouteError::ModuleArtifactMismatch)
        );

        let mut no_cancel = loaded_identity();
        no_cancel.cancellation_supported = false;
        assert_eq!(
            admit_loaded_runtime_module(route, no_cancel),
            Err(RuntimeRouteError::ModuleCancellationMissing)
        );
    }

    #[test]
    fn admits_complete_hash_bound_runtime_graph_deterministically() {
        let runtime_path = admit_runtime_path(
            &binding(RuntimePathReadiness::Promoted),
            &request(false),
            &hardware(),
        )
        .unwrap();
        let admitted = admit_runtime_composition(
            runtime_path.clone(),
            &composition_binding(),
            loaded_components(),
            &hardware(),
        )
        .unwrap();
        let replay = admit_runtime_composition(
            runtime_path,
            &composition_binding(),
            loaded_components(),
            &hardware(),
        )
        .unwrap();
        assert_eq!(admitted, replay);
        assert_eq!(admitted.loaded_components.len(), 3);
        assert_ne!(admitted.composition_admission_sha256, [0; 32]);
        assert_eq!(
            admitted.receipt()["coordinator_component_id"],
            "session.qwen3_5_hybrid.q1.cuda"
        );
    }

    #[test]
    fn runtime_graph_rejects_missing_wrong_and_cyclic_components() {
        let runtime_path = admit_runtime_path(
            &binding(RuntimePathReadiness::Promoted),
            &request(false),
            &hardware(),
        )
        .unwrap();
        let mut missing = loaded_components();
        missing.remove(0);
        assert_eq!(
            admit_runtime_composition(
                runtime_path.clone(),
                &composition_binding(),
                missing,
                &hardware(),
            ),
            Err(RuntimeRouteError::MissingRuntimeComponent(
                "backend.cuda.v1".into()
            ))
        );

        let mut wrong_hash = loaded_components();
        wrong_hash[0].artifact_sha256 = [5; 32];
        assert_eq!(
            admit_runtime_composition(
                runtime_path.clone(),
                &composition_binding(),
                wrong_hash,
                &hardware(),
            ),
            Err(RuntimeRouteError::ComponentArtifactMismatch(
                "backend.cuda.v1".into()
            ))
        );

        let mut cyclic = composition_binding();
        cyclic.edges.insert(
            0,
            RuntimeComponentEdge {
                from_component_id: "backend.cuda.v1".into(),
                to_component_id: "session.qwen3_5_hybrid.q1.cuda".into(),
                contract_id: "callback.v1".into(),
            },
        );
        assert_eq!(
            admit_runtime_composition(runtime_path, &cyclic, loaded_components(), &hardware(),),
            Err(RuntimeRouteError::InvalidComposition("cycle"))
        );
    }

    #[test]
    fn production_session_binds_to_complete_runtime_graph() {
        let contract = b"sealed-phase-a".to_vec();
        let session = admit_session(SessionAdmission {
            request_id: "request-graph-1".into(),
            model_id: "prism_bonsai_27b_q1_0_g128".into(),
            backend_id: "cuda".into(),
            runtime_payload_handle: b"mlf:payload".to_vec(),
            sealed_phase_a_contract_sha256: Sha256::digest(&contract).into(),
            sealed_phase_a_contract: contract,
            phase_a_epoch: 4,
            module_policy_flags: 0,
            module_capability_flags: LOKAI_MODULE_FULL_GLASS_BOX_CAPABILITY_MASK,
        })
        .unwrap();
        let runtime_path = admit_runtime_path(
            &binding(RuntimePathReadiness::Promoted),
            &request(false),
            &hardware(),
        )
        .unwrap();
        let composition = admit_runtime_composition(
            runtime_path,
            &composition_binding(),
            loaded_components(),
            &hardware(),
        )
        .unwrap();
        let composed = compose_runtime_graph_session(session, composition).unwrap();
        assert_ne!(composed.composition_sha256, [0; 32]);
    }

    #[test]
    fn production_composition_rejects_canary_and_binds_promoted_session() {
        let contract = b"sealed-phase-a".to_vec();
        let session = admit_session(SessionAdmission {
            request_id: "request-1".into(),
            model_id: "prism_bonsai_27b_q1_0_g128".into(),
            backend_id: "cuda".into(),
            runtime_payload_handle: b"mlf:payload".to_vec(),
            sealed_phase_a_contract_sha256: Sha256::digest(&contract).into(),
            sealed_phase_a_contract: contract,
            phase_a_epoch: 3,
            module_policy_flags: 0,
            module_capability_flags: LOKAI_MODULE_FULL_GLASS_BOX_CAPABILITY_MASK,
        })
        .unwrap();
        let canary_path = admit_runtime_path(
            &binding(RuntimePathReadiness::Canary),
            &request(true),
            &hardware(),
        )
        .unwrap();
        let canary = admit_loaded_runtime_module(canary_path, loaded_identity()).unwrap();
        let candidate = compose_runtime_candidate_session(session.clone(), canary.clone()).unwrap();
        assert_eq!(
            candidate.runtime_module.runtime_path.readiness,
            RuntimePathReadiness::Canary
        );
        assert_eq!(
            compose_runtime_session(session.clone(), canary),
            Err(RuntimeRouteError::ProductionRouteNotPromoted)
        );

        let promoted_path = admit_runtime_path(
            &binding(RuntimePathReadiness::Promoted),
            &request(false),
            &hardware(),
        )
        .unwrap();
        let promoted = admit_loaded_runtime_module(promoted_path, loaded_identity()).unwrap();
        assert_eq!(
            compose_runtime_candidate_session(session.clone(), promoted.clone()),
            Err(RuntimeRouteError::CandidateRouteAlreadyPromoted)
        );
        let composed = compose_runtime_session(session, promoted).unwrap();
        assert_ne!(composed.composition_sha256, [0; 32]);
    }
}
