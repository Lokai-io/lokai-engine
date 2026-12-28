//! One admitted Phase A to native whole-session module boundary.
//!
//! The host owns identity, policy, and session lifetime. The loaded module
//! owns model math, backend scheduling, Warden behavior, and token execution.

use lokai_runtime_abi::{
    LokaiAbiHeaderV1, LokaiBytesV1, LokaiExecuteRequestV1, LokaiSessionCancelV1,
    LokaiSessionOpenV1, LokaiTokenRowsV1, LOKAI_MODULE_KNOWN_CAPABILITY_MASK,
};
use lokai_runtime_core::{
    admit_candidate_session, admit_execution, admit_loaded_runtime_module, admit_runtime_path,
    admit_session, compose_runtime_candidate_session, compose_runtime_session, AdmissionError,
    AdmittedExecution, ComposedRuntimeSession, ExecutionAdmission, HardwareCapabilitySnapshot,
    LoadedRuntimeModuleIdentity, RuntimePathBinding, RuntimePathReadiness, RuntimePathRequest,
    RuntimeRouteError, SessionAdmission,
};
use lokai_runtime_loader::{
    load_runtime_module, LoaderError, OwnedExecutionResult, OwnedRuntimeSession,
    RuntimeCancellationHandle,
};
use serde::Deserialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::fmt;
use std::fs;
use std::path::Path;

const CANDIDATE_EXECUTION_PACKET_SCHEMA_V1: &str = "lokai.runtime_candidate_execution.v1";
const RELEASE_EXECUTION_PACKET_SCHEMA_V1: &str = "lokai.runtime_release_execution.v1";
const PHASE_A_MODULE_BINDING_SCHEMA_V1: &str = "lokai.phase_a.runtime_module_binding.v1";
const MAX_CANDIDATE_PACKET_BYTES: usize = 1024 * 1024;

#[derive(Debug)]
pub enum HostError {
    ArtifactPathNotAbsolute,
    InvalidModuleBuildIdentity,
    InvalidTokenRows,
    CandidatePacketTooLarge(usize),
    CandidatePacketParse(String),
    CandidatePacketSchema(String),
    CandidatePacketField(&'static str),
    CandidatePacketDigest(&'static str),
    ReleaseContractMismatch,
    PhaseARouteContractParse(String),
    PhaseARouteContractField(&'static str),
    PhaseARouteContractUnexpectedField(String),
    PhaseARouteContractMismatch(&'static str),
    Route(RuntimeRouteError),
    Admission(AdmissionError),
    Loader(LoaderError),
}

impl fmt::Display for HostError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for HostError {}

impl From<RuntimeRouteError> for HostError {
    fn from(value: RuntimeRouteError) -> Self {
        Self::Route(value)
    }
}

impl From<AdmissionError> for HostError {
    fn from(value: AdmissionError) -> Self {
        Self::Admission(value)
    }
}

impl From<LoaderError> for HostError {
    fn from(value: LoaderError) -> Self {
        Self::Loader(value)
    }
}

pub struct GovernedRuntimeSession {
    composition: ComposedRuntimeSession,
    native: OwnedRuntimeSession,
}

pub struct GovernedExecution {
    pub admission: AdmittedExecution,
    pub result: OwnedExecutionResult,
}

pub struct CandidateExecutionOutput {
    pub runtime_path_receipt: Value,
    pub execution: GovernedExecution,
}

pub struct CandidateRuntimeSession {
    runtime_path_receipt: Value,
    session: GovernedRuntimeSession,
}

impl CandidateRuntimeSession {
    pub fn runtime_path_receipt(&self) -> &Value {
        &self.runtime_path_receipt
    }

    pub fn execute(
        &mut self,
        input: ExecutionAdmission,
        token_ids: &[u32],
        row_offsets: &[u64],
    ) -> Result<GovernedExecution, HostError> {
        self.session.execute(input, token_ids, row_offsets)
    }

    pub fn execute_work(
        &mut self,
        requested_steps: u32,
        maximum_steps: u32,
        topk_trace_width: u32,
        execution_flags: u64,
        work_unit_contract: &[u8],
        token_ids: &[u32],
        row_offsets: &[u64],
    ) -> Result<GovernedExecution, HostError> {
        self.execute(
            ExecutionAdmission {
                requested_steps,
                maximum_steps,
                topk_trace_width,
                execution_flags,
                work_unit_contract: work_unit_contract.to_vec(),
                work_unit_contract_sha256: Sha256::digest(work_unit_contract).into(),
            },
            token_ids,
            row_offsets,
        )
    }

    pub fn cancel(&self, request: &LokaiSessionCancelV1) -> Result<(), HostError> {
        self.session.cancel(request)
    }

    pub fn cancellation_handle(&self) -> Result<RuntimeCancellationHandle, HostError> {
        self.session.cancellation_handle()
    }
}

pub struct HostModuleInspection {
    pub artifact_path: String,
    pub artifact_sha256: String,
    pub module_id: String,
    pub module_build_sha256: String,
    pub module_kind_flags: u64,
    pub claims_full_glass_box_capabilities: bool,
    pub external_opaque_executor: bool,
    pub live_repair_claimed: bool,
    pub cancellation_supported: bool,
    pub manifest: Vec<u8>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RuntimeExecutionPacketV1 {
    schema_version: String,
    artifact_path: String,
    route_binding: RuntimePathBindingPacketV1,
    route_request: RuntimePathRequestPacketV1,
    hardware: HardwareCapabilityPacketV1,
    session: SessionPacketV1,
    execution: ExecutionPacketV1,
    #[serde(default)]
    release_contract_sha256: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RuntimePathBindingPacketV1 {
    enabled: bool,
    path_id: String,
    module_id: String,
    readiness: String,
    model_ids: Vec<String>,
    architecture_ids: Vec<String>,
    backend_ids: Vec<String>,
    qtypes: Vec<String>,
    phase_path_ids: Vec<String>,
    policy_ids: Vec<String>,
    artifact_sha256: String,
    module_build_sha256: String,
    implemented_capability_flags: u64,
    required_capability_flags: u64,
    min_device_bytes: u64,
    min_host_bytes: u64,
    required_hardware_features: Vec<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RuntimePathRequestPacketV1 {
    model_id: String,
    architecture_id: String,
    backend_id: String,
    qtype: String,
    required_phase_path_ids: Vec<String>,
    required_capability_flags: u64,
    allow_unpromoted: bool,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct HardwareCapabilityPacketV1 {
    backend_id: String,
    device_identity_sha256: String,
    available_device_bytes: u64,
    available_host_bytes: u64,
    feature_ids: Vec<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct SessionPacketV1 {
    request_id: String,
    model_id: String,
    backend_id: String,
    phase_a_epoch: u64,
    module_policy_flags: u64,
    runtime_payload_sha256: String,
    sealed_phase_a_contract_sha256: String,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ExecutionPacketV1 {
    requested_steps: u32,
    maximum_steps: u32,
    topk_trace_width: u32,
    execution_flags: u64,
    work_unit_contract_sha256: String,
}

impl GovernedRuntimeSession {
    pub fn composition(&self) -> &ComposedRuntimeSession {
        &self.composition
    }

    pub fn cancellation_handle(&self) -> Result<RuntimeCancellationHandle, HostError> {
        Ok(self.native.cancellation_handle()?)
    }

    pub fn cancel(&self, request: &LokaiSessionCancelV1) -> Result<(), HostError> {
        Ok(self.native.cancel(request)?)
    }

    pub fn execute(
        &mut self,
        input: ExecutionAdmission,
        token_ids: &[u32],
        row_offsets: &[u64],
    ) -> Result<GovernedExecution, HostError> {
        validate_token_rows(token_ids.len(), row_offsets)?;
        let admission = admit_execution(input.clone())?;
        let request = LokaiExecuteRequestV1 {
            header: LokaiAbiHeaderV1::new::<LokaiExecuteRequestV1>(),
            input: LokaiTokenRowsV1 {
                token_ids: token_ids.as_ptr(),
                token_count: token_ids.len() as u64,
                row_offsets: row_offsets.as_ptr(),
                row_count: row_offsets.len() as u32,
                reserved: 0,
            },
            requested_steps: admission.requested_steps,
            maximum_steps: admission.maximum_steps,
            topk_trace_width: admission.topk_trace_width,
            reserved_u32: 0,
            execution_flags: admission.execution_flags,
            work_unit_contract: bytes(&input.work_unit_contract),
            work_unit_contract_sha256: admission.work_unit_contract_sha256,
            reserved: [0; 8],
        };
        let result = self.native.execute(&request)?;
        Ok(GovernedExecution { admission, result })
    }
}

pub fn inspect_runtime_module_artifact(
    artifact_path: &Path,
) -> Result<HostModuleInspection, HostError> {
    if !artifact_path.is_absolute() {
        return Err(HostError::ArtifactPathNotAbsolute);
    }
    let artifact_sha256 = <[u8; 32]>::from(Sha256::digest(
        fs::read(artifact_path)
            .map_err(|error| HostError::CandidatePacketParse(format!("artifact_read:{error}")))?,
    ));
    let module = load_runtime_module(artifact_path, &hex_digest(&artifact_sha256))?;
    let inspection = module.inspection();
    Ok(HostModuleInspection {
        artifact_path: inspection.artifact_path.display().to_string(),
        artifact_sha256: inspection.artifact_sha256.clone(),
        module_id: inspection.module_id.clone(),
        module_build_sha256: inspection.module_build_sha256.clone(),
        module_kind_flags: inspection.module_kind_flags,
        claims_full_glass_box_capabilities: inspection.claims_full_glass_box_capabilities,
        external_opaque_executor: inspection.external_opaque_executor,
        live_repair_claimed: inspection.live_repair_claimed,
        cancellation_supported: inspection.cancellation_supported,
        manifest: inspection.manifest.clone(),
    })
}

/// Resolve the canonical protected route and hardware identities before Phase
/// A seals its module handoff. Dynamic session and execution fields are parsed
/// but do not grant authority at this stage.
pub fn admit_candidate_packet_route(packet_json: &[u8]) -> Result<Value, HostError> {
    let packet = parse_packet(packet_json, GovernedRouteClass::Candidate)?;
    Ok(admit_packet(packet, GovernedRouteClass::Candidate, &[])?.path.receipt())
}

pub fn admit_release_packet_route(packet_json: &[u8]) -> Result<Value, HostError> {
    let packet = parse_packet(packet_json, GovernedRouteClass::Production)?;
    let admitted = admit_packet(packet, GovernedRouteClass::Production, APPROVED_RELEASES)?;
    Ok(admitted.receipt())
}

/// Execute one explicitly unpromoted runtime packet without transferring any
/// model-specific activation logic into the host. The opaque payload and work
/// contract remain byte contracts owned by the selected module.
pub fn execute_candidate_packet(
    packet_json: &[u8],
    runtime_payload: &[u8],
    sealed_phase_a_contract: &[u8],
    work_unit_contract: &[u8],
    token_ids: &[u32],
    row_offsets: &[u64],
) -> Result<CandidateExecutionOutput, HostError> {
    let packet = parse_packet(packet_json, GovernedRouteClass::Candidate)?;
    let execution_packet = packet.execution.clone();
    validate_payload_digest(
        "execution.work_unit_contract_sha256",
        &execution_packet.work_unit_contract_sha256,
        work_unit_contract,
    )?;
    let admitted = admit_packet(packet, GovernedRouteClass::Candidate, &[])?;
    let mut session = open_packet_session(admitted, runtime_payload, sealed_phase_a_contract)?;
    let execution = session.execute(
        ExecutionAdmission {
            requested_steps: execution_packet.requested_steps,
            maximum_steps: execution_packet.maximum_steps,
            topk_trace_width: execution_packet.topk_trace_width,
            execution_flags: execution_packet.execution_flags,
            work_unit_contract: work_unit_contract.to_vec(),
            work_unit_contract_sha256: parse_required_digest(
                "execution.work_unit_contract_sha256",
                &execution_packet.work_unit_contract_sha256,
            )?,
        },
        token_ids,
        row_offsets,
    )?;
    Ok(CandidateExecutionOutput {
        runtime_path_receipt: session.runtime_path_receipt().clone(),
        execution,
    })
}

pub fn open_candidate_packet_session(
    packet_json: &[u8],
    runtime_payload: &[u8],
    sealed_phase_a_contract: &[u8],
) -> Result<CandidateRuntimeSession, HostError> {
    let packet = parse_packet(packet_json, GovernedRouteClass::Candidate)?;
    let admitted = admit_packet(packet, GovernedRouteClass::Candidate, &[])?;
    open_packet_session(admitted, runtime_payload, sealed_phase_a_contract)
}

pub fn open_release_packet_session(
    packet_json: &[u8],
    runtime_payload: &[u8],
    sealed_phase_a_contract: &[u8],
) -> Result<CandidateRuntimeSession, HostError> {
    let packet = parse_packet(packet_json, GovernedRouteClass::Production)?;
    let admitted = admit_packet(packet, GovernedRouteClass::Production, APPROVED_RELEASES)?;
    open_packet_session(admitted, runtime_payload, sealed_phase_a_contract)
}

/// Reviewed pins belong to the distributed host, never to a caller's packet,
/// the mutable installation or its environment. A development build admits none.
#[derive(Clone, Copy)]
struct ReleasePin {
    contract: [u8; 32],
    route: [u8; 32],
    locator: [u8; 32],
}
// Qwen3 4B CPU product scope reviewed in native_product_proposal_1429.
// The corresponding Python package pin additionally binds the complete export.
const APPROVED_RELEASES: &[ReleasePin] = &[ReleasePin {
    contract: [0x0a, 0xd2, 0xea, 0xda, 0xea, 0x6d, 0xf4, 0x5c, 0x25, 0x71, 0x35, 0x4d, 0x26, 0xbf, 0xef, 0x80, 0x2d, 0x1d, 0x16, 0x50, 0x31, 0xd4, 0xe0, 0xc9, 0x97, 0x60, 0x2b, 0xfe, 0x4c, 0x39, 0x92, 0x2a],
    route: [0x34, 0x3f, 0x3a, 0x52, 0xcb, 0x2b, 0xaa, 0xd8, 0xda, 0x62, 0xa3, 0x0b, 0x8b, 0x6e, 0x12, 0xaa, 0xae, 0x0b, 0x8d, 0x40, 0xe4, 0x83, 0xb9, 0xe2, 0x24, 0xdc, 0xc4, 0xfd, 0x14, 0xb8, 0xbf, 0xaa],
    locator: [0xe1, 0x54, 0x3f, 0xa1, 0xe4, 0x4b, 0x67, 0xcc, 0x15, 0x47, 0x72, 0x58, 0xa8, 0x55, 0x34, 0xed, 0x80, 0x33, 0x27, 0x4e, 0x22, 0xf2, 0x50, 0x07, 0x1a, 0x17, 0x92, 0x65, 0xd5, 0x9f, 0x95, 0x2f],
},
// Additional product scope reviewed in cpu_baseline1488_recovery1491.
ReleasePin {
    contract: [0x28, 0x48, 0xe2, 0xce, 0x31, 0x15, 0xe6, 0x61, 0x6a, 0x99, 0x61, 0xe3, 0x8e, 0x7a, 0xc8, 0xc4, 0x0a, 0x18, 0x47, 0x77, 0x1f, 0x27, 0x4b, 0x22, 0x52, 0xc0, 0xe3, 0xbb, 0x7d, 0xa2, 0x9c, 0xfd],
    route: [0xb1, 0x1b, 0x40, 0xeb, 0x59, 0x35, 0xba, 0x0a, 0x1a, 0x1b, 0x26, 0x87, 0x66, 0x6a, 0x16, 0xea, 0xc8, 0x20, 0x47, 0x85, 0x24, 0xb5, 0x0e, 0x0e, 0x9b, 0x58, 0x6a, 0x9a, 0xac, 0xb3, 0x77, 0x7f],
    locator: [0xe1, 0x54, 0x3f, 0xa1, 0xe4, 0x4b, 0x67, 0xcc, 0x15, 0x47, 0x72, 0x58, 0xa8, 0x55, 0x34, 0xed, 0x80, 0x33, 0x27, 0x4e, 0x22, 0xf2, 0x50, 0x07, 0x1a, 0x17, 0x92, 0x65, 0xd5, 0x9f, 0x95, 0x2f],
},
// Additional product scope reviewed in qwen4_portable_product_review1714.
ReleasePin {
    contract: [0xc7, 0xe1, 0x9a, 0x1e, 0x50, 0x23, 0x57, 0xae, 0xbf, 0x1b, 0x87, 0x5f, 0x0d, 0x93, 0xb3, 0x8b, 0x36, 0x1d, 0xe6, 0x34, 0x27, 0xaa, 0x13, 0x0a, 0x33, 0x0a, 0xa4, 0xe8, 0xcd, 0xe0, 0x8d, 0xae],
    route: [0xc1, 0x52, 0x7c, 0x88, 0xb7, 0x84, 0x64, 0xb2, 0x3b, 0x7e, 0x34, 0x2a, 0x5d, 0x72, 0x32, 0xba, 0x27, 0x95, 0x7e, 0x5c, 0x55, 0x7e, 0xa4, 0x6e, 0x19, 0xcd, 0x64, 0x21, 0x03, 0x07, 0x67, 0x1c],
    locator: [0xb7, 0x11, 0xc4, 0x6c, 0x75, 0xdb, 0x7a, 0xa6, 0x2f, 0xbf, 0xfc, 0xde, 0x41, 0xa3, 0x1b, 0x95, 0x25, 0xd5, 0xa3, 0xd8, 0x48, 0xc6, 0x5a, 0x1f, 0x4b, 0x91, 0x45, 0xf5, 0xc4, 0x3b, 0x9b, 0xc1],
},
// Additional product scope reviewed in qwen4_binary_trace_update1855.
ReleasePin {
    contract: [0x45, 0x09, 0x66, 0x11, 0x6b, 0x1b, 0x40, 0x9e, 0xf4, 0x35, 0xe0, 0x91, 0x5c, 0xde, 0xfe, 0xb1, 0xe4, 0x79, 0x41, 0x7d, 0x3a, 0xdb, 0xeb, 0xe1, 0xa8, 0xff, 0xfb, 0xa5, 0x09, 0x3f, 0x06, 0x6a],
    route: [0xfe, 0x31, 0xd3, 0x96, 0xf1, 0x85, 0xd0, 0x6d, 0x83, 0x27, 0x73, 0xd4, 0x7b, 0xd9, 0xae, 0xa5, 0xef, 0x4a, 0x4f, 0x29, 0xa1, 0xfe, 0x82, 0x4d, 0xc1, 0x15, 0xde, 0xcb, 0x1b, 0xe6, 0x2c, 0x48],
    locator: [0x58, 0x65, 0xbf, 0x56, 0x38, 0x25, 0xe7, 0xb0, 0xae, 0xb7, 0xb1, 0xf0, 0x39, 0x94, 0xc4, 0x57, 0xb1, 0x84, 0x2d, 0x4f, 0x65, 0xfa, 0xe3, 0x61, 0xcc, 0x14, 0x06, 0x29, 0x6b, 0x38, 0xf6, 0x01],
},
// Additional product scope reviewed in qwen4_context_scope1881.
ReleasePin {
    contract: [0xfc, 0xb3, 0xc7, 0xda, 0x9d, 0xf9, 0x52, 0x87, 0x40, 0x1b, 0x60, 0x84, 0x58, 0xa1, 0x73, 0x98, 0x53, 0xb2, 0x66, 0x2d, 0x50, 0xd0, 0xf9, 0x10, 0xb9, 0xb7, 0x04, 0x9c, 0x58, 0xd0, 0x2e, 0x5d],
    route: [0xfe, 0x31, 0xd3, 0x96, 0xf1, 0x85, 0xd0, 0x6d, 0x83, 0x27, 0x73, 0xd4, 0x7b, 0xd9, 0xae, 0xa5, 0xef, 0x4a, 0x4f, 0x29, 0xa1, 0xfe, 0x82, 0x4d, 0xc1, 0x15, 0xde, 0xcb, 0x1b, 0xe6, 0x2c, 0x48],
    locator: [0x29, 0xb0, 0xf0, 0x1a, 0x72, 0x1e, 0x7b, 0x81, 0xda, 0x9c, 0x28, 0xcd, 0x2b, 0x8a, 0xcd, 0xb9, 0xd2, 0x5e, 0xdd, 0xde, 0x81, 0x4d, 0x57, 0xf3, 0x4a, 0xaf, 0x7a, 0x12, 0xce, 0x79, 0xf1, 0x08],
}];

struct AdmittedPacket {
    path: lokai_runtime_core::AdmittedRuntimePath,
    binding: RuntimePathBinding,
    request: RuntimePathRequest,
    hardware: HardwareCapabilitySnapshot,
    session: SessionPacketV1,
    artifact_path: String,
    pin: Option<ReleasePin>,
}

impl AdmittedPacket {
    fn receipt(&self) -> Value {
        let mut receipt = self.path.receipt();
        if let Some(pin) = self.pin {
            receipt["release_contract_sha256"] = Value::String(hex_digest(&pin.contract));
        }
        receipt
    }
}

fn admit_packet(
    packet: RuntimeExecutionPacketV1,
    class: GovernedRouteClass,
    pins: &[ReleasePin],
) -> Result<AdmittedPacket, HostError> {
    let binding = packet.route_binding.into_runtime_binding(class)?;
    let request = packet.route_request.into_runtime_request();
    if request.allow_unpromoted != matches!(class, GovernedRouteClass::Candidate) {
        return Err(HostError::CandidatePacketField(
            "route_request.allow_unpromoted",
        ));
    }
    let hardware = packet.hardware.into_hardware_snapshot()?;
    let path = admit_runtime_path(&binding, &request, &hardware)?;
    let pin = match class {
        GovernedRouteClass::Candidate => None,
        GovernedRouteClass::Production => {
            let full = lokai_runtime_abi::LOKAI_MODULE_FULL_GLASS_BOX_CAPABILITY_MASK;
            if binding.required_capability_flags != full || request.required_capability_flags != full
                || binding.implemented_capability_flags != full || packet.session.module_policy_flags != 0
                || request.required_phase_path_ids != binding.phase_path_ids
            {
                return Err(HostError::ReleaseContractMismatch);
            }
            let mut matches = pins.iter().filter(|entry| {
                entry.contract != [0; 32] && entry.locator != [0; 32]
                    && entry.route == path.route_binding_sha256
                    && packet.release_contract_sha256 == hex_digest(&entry.contract)
            });
            let entry = matches.next().ok_or(HostError::ReleaseContractMismatch)?;
            if matches.next().is_some() {
                return Err(HostError::ReleaseContractMismatch);
            }
            Some(*entry)
        }
    };
    Ok(AdmittedPacket {
        path, binding, request, hardware, session: packet.session,
        artifact_path: packet.artifact_path, pin,
    })
}

fn check_release_locator(payload: &[u8], pin: ReleasePin) -> Result<(), HostError> {
    let mut locator: Value = serde_json::from_slice(payload)
        .map_err(|_| HostError::ReleaseContractMismatch)?;
    let fields = locator.as_object_mut().ok_or(HostError::ReleaseContractMismatch)?;
    for key in ["pack_root", "identity_manifest_path"] {
        let Some(Value::String(path)) = fields.remove(key) else {
            return Err(HostError::ReleaseContractMismatch);
        };
        if !Path::new(&path).is_absolute() {
            return Err(HostError::ReleaseContractMismatch);
        }
    }
    if fields.contains_key("authoring_receipt_path") || fields.contains_key("expected_authoring_receipt_sha256") {
        let Some(Value::String(path)) = fields.remove("authoring_receipt_path") else {
            return Err(HostError::ReleaseContractMismatch);
        };
        if !Path::new(&path).is_absolute() {
            return Err(HostError::ReleaseContractMismatch);
        }
        // Keep the content digest pinned while allowing the verified receipt to move.
        let digest = fields.get("expected_authoring_receipt_sha256").and_then(Value::as_str)
            .ok_or(HostError::ReleaseContractMismatch)?;
        if !digest.bytes().all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
            || parse_digest(digest).filter(|value| *value != [0; 32]).is_none()
        {
            return Err(HostError::ReleaseContractMismatch);
        }
    }
    let canonical = serde_json::to_vec(&locator).map_err(|_| HostError::ReleaseContractMismatch)?;
    if <[u8; 32]>::from(Sha256::digest(canonical)) != pin.locator {
        return Err(HostError::ReleaseContractMismatch);
    }
    Ok(())
}

fn open_packet_session(
    packet: AdmittedPacket,
    runtime_payload: &[u8],
    sealed_phase_a_contract: &[u8],
) -> Result<CandidateRuntimeSession, HostError> {
    validate_payload_digest(
        "session.runtime_payload_sha256",
        &packet.session.runtime_payload_sha256,
        runtime_payload,
    )?;
    validate_payload_digest(
        "session.sealed_phase_a_contract_sha256",
        &packet.session.sealed_phase_a_contract_sha256,
        sealed_phase_a_contract,
    )?;
    validate_phase_a_route_contract(sealed_phase_a_contract, runtime_payload, &packet.path)?;
    let runtime_path_receipt = packet.receipt();
    let class = if let Some(pin) = packet.pin {
        check_release_locator(runtime_payload, pin)?;
        GovernedRouteClass::Production
    } else {
        GovernedRouteClass::Candidate
    };

    let artifact_path = Path::new(&packet.artifact_path);
    let session = open_governed_runtime_session_inner(
        &packet.binding,
        &packet.request,
        &packet.hardware,
        artifact_path,
        SessionAdmission {
            request_id: packet.session.request_id,
            model_id: packet.session.model_id,
            backend_id: packet.session.backend_id,
            runtime_payload_handle: runtime_payload.to_vec(),
            sealed_phase_a_contract: sealed_phase_a_contract.to_vec(),
            sealed_phase_a_contract_sha256: parse_required_digest(
                "session.sealed_phase_a_contract_sha256",
                &packet.session.sealed_phase_a_contract_sha256,
            )?,
            phase_a_epoch: packet.session.phase_a_epoch,
            module_policy_flags: packet.session.module_policy_flags,
            module_capability_flags: 0,
        },
        class,
    )?;
    Ok(CandidateRuntimeSession {
        runtime_path_receipt,
        session,
    })
}

fn parse_packet(packet_json: &[u8], class: GovernedRouteClass) -> Result<RuntimeExecutionPacketV1, HostError> {
    if packet_json.is_empty() || packet_json.len() > MAX_CANDIDATE_PACKET_BYTES {
        return Err(HostError::CandidatePacketTooLarge(packet_json.len()));
    }
    let packet: RuntimeExecutionPacketV1 = serde_json::from_slice(packet_json)
        .map_err(|error| HostError::CandidatePacketParse(error.to_string()))?;
    let schema = match class {
        GovernedRouteClass::Candidate if packet.release_contract_sha256.is_empty() =>
            CANDIDATE_EXECUTION_PACKET_SCHEMA_V1,
        GovernedRouteClass::Production if !packet.release_contract_sha256.is_empty() =>
            RELEASE_EXECUTION_PACKET_SCHEMA_V1,
        _ => return Err(HostError::ReleaseContractMismatch),
    };
    if packet.schema_version != schema {
        return Err(HostError::CandidatePacketSchema(packet.schema_version));
    }
    Ok(packet)
}

impl RuntimePathBindingPacketV1 {
    fn into_runtime_binding(self, class: GovernedRouteClass) -> Result<RuntimePathBinding, HostError> {
        let readiness = match self.readiness.as_str() {
            "canary" => RuntimePathReadiness::Canary,
            "qualified" => RuntimePathReadiness::Qualified,
            "promoted" => RuntimePathReadiness::Promoted,
            _ => return Err(HostError::CandidatePacketField("route_binding.readiness")),
        };
        if matches!(class, GovernedRouteClass::Candidate) && readiness == RuntimePathReadiness::Promoted {
            return Err(HostError::Route(
                RuntimeRouteError::CandidateRouteAlreadyPromoted,
            ));
        }
        if matches!(class, GovernedRouteClass::Production) && readiness != RuntimePathReadiness::Promoted {
            return Err(HostError::Route(RuntimeRouteError::ProductionRouteNotPromoted));
        }
        Ok(RuntimePathBinding {
            enabled: self.enabled,
            path_id: self.path_id,
            module_id: self.module_id,
            readiness,
            model_ids: self.model_ids,
            architecture_ids: self.architecture_ids,
            backend_ids: self.backend_ids,
            qtypes: self.qtypes,
            phase_path_ids: self.phase_path_ids,
            policy_ids: self.policy_ids,
            artifact_sha256: parse_required_digest(
                "route_binding.artifact_sha256",
                &self.artifact_sha256,
            )?,
            module_build_sha256: parse_required_digest(
                "route_binding.module_build_sha256",
                &self.module_build_sha256,
            )?,
            implemented_capability_flags: self.implemented_capability_flags,
            required_capability_flags: self.required_capability_flags,
            min_device_bytes: self.min_device_bytes,
            min_host_bytes: self.min_host_bytes,
            required_hardware_features: self.required_hardware_features,
        })
    }
}

impl RuntimePathRequestPacketV1 {
    fn into_runtime_request(self) -> RuntimePathRequest {
        RuntimePathRequest {
            model_id: self.model_id,
            architecture_id: self.architecture_id,
            backend_id: self.backend_id,
            qtype: self.qtype,
            required_phase_path_ids: self.required_phase_path_ids,
            required_capability_flags: self.required_capability_flags,
            allow_unpromoted: self.allow_unpromoted,
        }
    }
}

impl HardwareCapabilityPacketV1 {
    fn into_hardware_snapshot(self) -> Result<HardwareCapabilitySnapshot, HostError> {
        Ok(HardwareCapabilitySnapshot {
            backend_id: self.backend_id,
            device_identity_sha256: parse_required_digest(
                "hardware.device_identity_sha256",
                &self.device_identity_sha256,
            )?,
            available_device_bytes: self.available_device_bytes,
            available_host_bytes: self.available_host_bytes,
            feature_ids: self.feature_ids,
        })
    }
}

fn validate_payload_digest(
    field: &'static str,
    expected: &str,
    payload: &[u8],
) -> Result<(), HostError> {
    if parse_required_digest(field, expected)? != <[u8; 32]>::from(Sha256::digest(payload)) {
        return Err(HostError::CandidatePacketDigest(field));
    }
    Ok(())
}

fn parse_required_digest(field: &'static str, value: &str) -> Result<[u8; 32], HostError> {
    parse_digest(value).ok_or(HostError::CandidatePacketDigest(field))
}

fn validate_phase_a_route_contract(
    contract: &[u8],
    runtime_payload: &[u8],
    admitted_path: &lokai_runtime_core::AdmittedRuntimePath,
) -> Result<(), HostError> {
    let value: Value = serde_json::from_slice(contract)
        .map_err(|error| HostError::PhaseARouteContractParse(error.to_string()))?;
    let object = value
        .as_object()
        .ok_or(HostError::PhaseARouteContractField("object"))?;
    const ALLOWED_FIELDS: [&str; 10] = [
        "schema_version",
        "model_id",
        "backend_id",
        "runtime_path_id",
        "runtime_payload_sha256",
        "route_binding_sha256",
        "hardware_snapshot_sha256",
        "hardware_snapshot",
        "runtime_path_admission_sha256",
        "capability_route_receipt_sha256",
    ];
    if let Some(field) = object
        .keys()
        .find(|field| !ALLOWED_FIELDS.contains(&field.as_str()))
    {
        return Err(HostError::PhaseARouteContractUnexpectedField(field.clone()));
    }
    let expected = [
        (
            "schema_version",
            PHASE_A_MODULE_BINDING_SCHEMA_V1.to_string(),
        ),
        ("model_id", admitted_path.model_id.clone()),
        ("backend_id", admitted_path.backend_id.clone()),
        ("runtime_path_id", admitted_path.path_id.clone()),
        (
            "runtime_payload_sha256",
            hex_digest(&<[u8; 32]>::from(Sha256::digest(runtime_payload))),
        ),
        (
            "route_binding_sha256",
            hex_digest(&admitted_path.route_binding_sha256),
        ),
        (
            "hardware_snapshot_sha256",
            hex_digest(&admitted_path.hardware_snapshot_sha256),
        ),
        (
            "runtime_path_admission_sha256",
            hex_digest(&admitted_path.admission_sha256),
        ),
    ];
    for (field, expected_value) in expected {
        let actual = object
            .get(field)
            .and_then(Value::as_str)
            .ok_or(HostError::PhaseARouteContractField(field))?;
        if actual != expected_value {
            return Err(HostError::PhaseARouteContractMismatch(field));
        }
    }
    if let Some(snapshot) = object.get("hardware_snapshot") {
        let hardware = serde_json::from_value::<HardwareCapabilityPacketV1>(snapshot.clone())
            .map_err(|_| HostError::PhaseARouteContractField("hardware_snapshot"))?
            .into_hardware_snapshot()?;
        if hardware.backend_id != admitted_path.backend_id
            || hardware.snapshot_sha256() != admitted_path.hardware_snapshot_sha256
        {
            return Err(HostError::PhaseARouteContractMismatch("hardware_snapshot"));
        }
    }
    Ok(())
}

/// No compatibility fallback is allowed here: an incomplete or canary module
/// cannot become a production session by presenting a matching file hash.
pub fn open_governed_runtime_session(
    binding: &RuntimePathBinding,
    request: &RuntimePathRequest,
    hardware: &HardwareCapabilitySnapshot,
    artifact_path: &Path,
    session: SessionAdmission,
) -> Result<GovernedRuntimeSession, HostError> {
    open_governed_runtime_session_inner(
        binding,
        request,
        hardware,
        artifact_path,
        session,
        GovernedRouteClass::Production,
    )
}

/// Open an explicitly requested canary/qualified route. This surface never
/// accepts a promoted route and never turns partial capability into a
/// production claim.
pub fn open_governed_runtime_candidate_session(
    binding: &RuntimePathBinding,
    request: &RuntimePathRequest,
    hardware: &HardwareCapabilitySnapshot,
    artifact_path: &Path,
    session: SessionAdmission,
) -> Result<GovernedRuntimeSession, HostError> {
    open_governed_runtime_session_inner(
        binding,
        request,
        hardware,
        artifact_path,
        session,
        GovernedRouteClass::Candidate,
    )
}

#[derive(Clone, Copy)]
enum GovernedRouteClass {
    Candidate,
    Production,
}

fn open_governed_runtime_session_inner(
    binding: &RuntimePathBinding,
    request: &RuntimePathRequest,
    hardware: &HardwareCapabilitySnapshot,
    artifact_path: &Path,
    mut session: SessionAdmission,
    route_class: GovernedRouteClass,
) -> Result<GovernedRuntimeSession, HostError> {
    if !artifact_path.is_absolute() {
        return Err(HostError::ArtifactPathNotAbsolute);
    }
    let runtime_path = admit_runtime_path(binding, request, hardware)?;
    match route_class {
        GovernedRouteClass::Production
            if runtime_path.readiness != RuntimePathReadiness::Promoted =>
        {
            return Err(HostError::Route(
                RuntimeRouteError::ProductionRouteNotPromoted,
            ));
        }
        GovernedRouteClass::Candidate
            if runtime_path.readiness == RuntimePathReadiness::Promoted =>
        {
            return Err(HostError::Route(
                RuntimeRouteError::CandidateRouteAlreadyPromoted,
            ));
        }
        _ => {}
    }
    if session.model_id != runtime_path.model_id {
        return Err(HostError::Route(RuntimeRouteError::ModelMismatch));
    }
    if session.backend_id != runtime_path.backend_id {
        return Err(HostError::Route(RuntimeRouteError::BackendMismatch));
    }
    let expected_sha256 = hex_digest(&runtime_path.artifact_sha256);
    let module = load_runtime_module(artifact_path, &expected_sha256)?;
    let inspection = module.inspection();
    let loaded_identity = LoadedRuntimeModuleIdentity {
        module_id: inspection.module_id.clone(),
        artifact_sha256: runtime_path.artifact_sha256,
        module_build_sha256: parse_digest(&inspection.module_build_sha256)
            .ok_or(HostError::InvalidModuleBuildIdentity)?,
        module_kind_flags: inspection.module_kind_flags,
        cancellation_supported: inspection.cancellation_supported,
    };
    let admitted_module = admit_loaded_runtime_module(runtime_path, loaded_identity)?;
    session.module_capability_flags =
        inspection.module_kind_flags & LOKAI_MODULE_KNOWN_CAPABILITY_MASK;
    let admitted_session = match route_class {
        GovernedRouteClass::Production => admit_session(session.clone())?,
        GovernedRouteClass::Candidate => admit_candidate_session(
            session.clone(),
            admitted_module.runtime_path.implemented_capability_flags,
        )?,
    };
    let composition = match route_class {
        GovernedRouteClass::Production => {
            compose_runtime_session(admitted_session, admitted_module)?
        }
        GovernedRouteClass::Candidate => {
            compose_runtime_candidate_session(admitted_session, admitted_module)?
        }
    };
    let open = LokaiSessionOpenV1 {
        header: LokaiAbiHeaderV1::new::<LokaiSessionOpenV1>(),
        request_id: bytes(session.request_id.as_bytes()),
        model_id: bytes(session.model_id.as_bytes()),
        backend_id: bytes(session.backend_id.as_bytes()),
        runtime_payload_handle: bytes(&session.runtime_payload_handle),
        sealed_phase_a_contract: bytes(&session.sealed_phase_a_contract),
        sealed_phase_a_contract_sha256: session.sealed_phase_a_contract_sha256,
        phase_a_epoch: session.phase_a_epoch,
        module_policy_flags: session.module_policy_flags,
        reserved: [0; 8],
    };
    let native = module.into_owned_session(&open)?;
    Ok(GovernedRuntimeSession {
        composition,
        native,
    })
}

fn validate_token_rows(token_count: usize, row_offsets: &[u64]) -> Result<(), HostError> {
    if token_count == 0 || row_offsets.is_empty() || row_offsets.len() > u32::MAX as usize {
        return Err(HostError::InvalidTokenRows);
    }
    if row_offsets[0] != 0
        || row_offsets
            .iter()
            .any(|offset| *offset >= token_count as u64)
        || row_offsets.windows(2).any(|pair| pair[0] >= pair[1])
    {
        return Err(HostError::InvalidTokenRows);
    }
    Ok(())
}

fn bytes(value: &[u8]) -> LokaiBytesV1 {
    LokaiBytesV1 {
        ptr: value.as_ptr(),
        len: value.len() as u64,
    }
}

fn hex_digest(value: &[u8; 32]) -> String {
    let mut result = String::with_capacity(64);
    for byte in value {
        use std::fmt::Write;
        let _ = write!(result, "{byte:02x}");
    }
    result
}

fn parse_digest(value: &str) -> Option<[u8; 32]> {
    if value.len() != 64 {
        return None;
    }
    let mut digest = [0u8; 32];
    for (index, byte) in digest.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&value[index * 2..index * 2 + 2], 16).ok()?;
    }
    Some(digest)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn release_packet() -> Value {
        let full = lokai_runtime_abi::LOKAI_MODULE_FULL_GLASS_BOX_CAPABILITY_MASK;
        serde_json::json!({
            "schema_version": RELEASE_EXECUTION_PACKET_SCHEMA_V1,
            "artifact_path": "must-not-load",
            "release_contract_sha256": "ab".repeat(32),
            "route_binding": {
                "enabled": true, "path_id": "fixture.cpu", "module_id": "fixture",
                "readiness": "promoted", "model_ids": ["fixture"], "architecture_ids": ["dense"],
                "backend_ids": ["cpu"], "qtypes": ["f32"], "phase_path_ids": ["phase.fixture"],
                "policy_ids": ["policy.fixture"], "artifact_sha256": "07".repeat(32),
                "module_build_sha256": "08".repeat(32), "implemented_capability_flags": full,
                "required_capability_flags": full, "min_device_bytes": 0, "min_host_bytes": 1,
                "required_hardware_features": []
            },
            "route_request": {
                "model_id": "fixture", "architecture_id": "dense", "backend_id": "cpu",
                "qtype": "f32", "required_phase_path_ids": ["phase.fixture"],
                "required_capability_flags": full, "allow_unpromoted": false
            },
            "hardware": {
                "backend_id": "cpu", "device_identity_sha256": "09".repeat(32),
                "available_device_bytes": 0, "available_host_bytes": 4096, "feature_ids": []
            },
            "session": {
                "request_id": "request", "model_id": "fixture", "backend_id": "cpu",
                "phase_a_epoch": 1, "module_policy_flags": 0, "runtime_payload_sha256": "12".repeat(32),
                "sealed_phase_a_contract_sha256": "13".repeat(32)
            },
            "execution": {
                "requested_steps": 1, "maximum_steps": 2, "topk_trace_width": 0,
                "execution_flags": 1, "work_unit_contract_sha256": "14".repeat(32)
            }
        })
    }

    #[test]
    fn packet_class_and_exact_reviewed_binary_are_required_before_activation() {
        let mut packet = release_packet();
        let production = GovernedRouteClass::Production;
        let parse = |raw: &Value| parse_packet(raw.to_string().as_bytes(), production).unwrap();
        let original = parse(&packet);
        let path = admit_runtime_path(
            &original.route_binding.into_runtime_binding(production).unwrap(),
            &original.route_request.into_runtime_request(),
            &original.hardware.into_hardware_snapshot().unwrap(),
        ).unwrap();
        let pin = ReleasePin { contract: [0xab; 32], route: path.route_binding_sha256, locator: [1; 32] };
        let admitted = admit_packet(parse(&packet), production, &[pin]).unwrap();
        assert_eq!(admitted.receipt()["release_contract_sha256"], "ab".repeat(32));
        assert!(admit_packet(parse(&packet), production, &[pin, pin]).is_err());
        let bytes = packet.to_string();
        assert!(admit_candidate_packet_route(bytes.as_bytes()).is_err());
        assert!(matches!(admit_release_packet_route(bytes.as_bytes()), Err(HostError::ReleaseContractMismatch)));
        assert!(matches!(
            open_release_packet_session(bytes.as_bytes(), b"", b""),
            Err(HostError::ReleaseContractMismatch)
        ));
        for (field, change) in [
            ("/route_binding/readiness", serde_json::json!("canary")),
            ("/route_binding/readiness", serde_json::json!("qualified")),
            ("/route_binding/artifact_sha256", serde_json::json!("17".repeat(32))),
            ("/route_binding/module_build_sha256", serde_json::json!("18".repeat(32))),
            ("/route_binding/min_host_bytes", serde_json::json!(10)),
            ("/route_request/allow_unpromoted", serde_json::json!(true)),
            ("/route_request/required_capability_flags", serde_json::json!(0)),
            ("/route_binding/implemented_capability_flags", serde_json::json!(0)),
            ("/session/module_policy_flags", serde_json::json!(1)),
            ("/release_contract_sha256", serde_json::json!("ba".repeat(32))),
        ] {
            let mut edited = packet.clone();
            *edited.pointer_mut(field).unwrap() = change;
            assert!(admit_packet(parse(&edited), production, &[pin]).is_err(), "{field}");
        }
        packet.as_object_mut().unwrap().remove("release_contract_sha256");
        packet["schema_version"] = serde_json::json!(CANDIDATE_EXECUTION_PACKET_SCHEMA_V1);
        packet["route_request"]["allow_unpromoted"] = Value::Bool(true);
        assert!(admit_candidate_packet_route(packet.to_string().as_bytes()).is_err());
        packet["route_binding"]["readiness"] = serde_json::json!("canary");
        assert!(admit_candidate_packet_route(packet.to_string().as_bytes()).is_ok());
        assert!(admit_release_packet_route(packet.to_string().as_bytes()).is_err());
    }

    #[test]
    fn reviewed_locator_allows_local_placement_not_another_pack_or_execution_shape() {
        let mut payload = serde_json::json!({
            "identity_manifest_sha256": "23".repeat(32), "admitted_manifest_sha256": "24".repeat(32),
            "model_id": "fixture", "projection_mode": "int8"
        });
        let pin = ReleasePin {
            contract: [1; 32], route: [2; 32], locator: Sha256::digest(payload.to_string()).into(),
        };
        let root = std::env::current_dir().unwrap();
        for folder in ["first", "relocated"] {
            payload["pack_root"] = serde_json::json!(root.join(folder));
            payload["identity_manifest_path"] = serde_json::json!(root.join(folder).join("identity.json"));
            check_release_locator(payload.to_string().as_bytes(), pin).unwrap();
        }
        for field in ["pack_root", "identity_manifest_path", "identity_manifest_sha256",
                      "projection_mode", "model_id", "admitted_manifest_sha256", "unknown"] {
            let mut changed = payload.clone();
            changed[field] = serde_json::json!("different");
            assert!(check_release_locator(changed.to_string().as_bytes(), pin).is_err(), "{field}");
        }
    }

    #[test]
    fn authoring_receipt_placement_preserves_the_python_content_identity() {
        let mut payload = serde_json::json!({
            "model_id": "fixture", "context_capacity_rows": 8192,
            "expected_authoring_receipt_sha256": "4".repeat(64),
        });
        for key in ["identity_manifest", "public_pack_contents", "kernel_module", "source_artifact",
                    "admitted_manifest", "model_config", "tokenizer", "tensor_map", "provenance"] {
            payload[format!("{key}_sha256")] = serde_json::json!("3".repeat(64));
        }
        let pin = ReleasePin {
            contract: [1; 32], route: [2; 32],
            locator: parse_digest("88812a0a0d62bf98444c1a8f7f5993c49d5a5e98e11e1946d0d7d545164356b8").unwrap(),
        };
        let root = std::env::current_dir().unwrap();
        for folder in ["first", "relocated"] {
            payload["pack_root"] = serde_json::json!(root.join(folder));
            payload["identity_manifest_path"] = serde_json::json!(root.join(folder).join("identity.json"));
            payload["authoring_receipt_path"] = serde_json::json!(root.join(folder).join("receipt.json"));
            check_release_locator(payload.to_string().as_bytes(), pin).unwrap();
        }
        for (field, value) in [
            ("authoring_receipt_path", serde_json::json!("relative.json")),
            ("authoring_receipt_path", Value::Null),
            ("expected_authoring_receipt_sha256", Value::Null),
            ("expected_authoring_receipt_sha256", serde_json::json!("0".repeat(64))),
            ("expected_authoring_receipt_sha256", serde_json::json!("4".repeat(63))),
            ("expected_authoring_receipt_sha256", serde_json::json!("G".repeat(64))),
            ("expected_authoring_receipt_sha256", serde_json::json!("5".repeat(64))),
            ("context_capacity_rows", serde_json::json!(4096)),
            ("other_authority_path", serde_json::json!(root.join("other"))),
        ] {
            let mut changed = payload.clone();
            changed[field] = value;
            assert!(check_release_locator(changed.to_string().as_bytes(), pin).is_err(), "{field}");
        }
        for field in ["authoring_receipt_path", "expected_authoring_receipt_sha256"] {
            let mut changed = payload.clone();
            changed.as_object_mut().unwrap().remove(field);
            assert!(check_release_locator(changed.to_string().as_bytes(), pin).is_err(), "{field}");
        }
    }

    #[test]
    fn row_boundaries_reject_empty_overlapping_and_out_of_range_rows() {
        assert!(validate_token_rows(4, &[0, 2]).is_ok());
        for offsets in [&[][..], &[1][..], &[0, 0][..], &[0, 4][..], &[0, 3, 2][..]] {
            assert!(matches!(
                validate_token_rows(4, offsets),
                Err(HostError::InvalidTokenRows)
            ));
        }
        assert!(matches!(
            validate_token_rows(0, &[0]),
            Err(HostError::InvalidTokenRows)
        ));
    }

    #[test]
    fn digest_round_trip_and_malformed_identity_fail_closed() {
        let identity = [0xab; 32];
        assert_eq!(parse_digest(&hex_digest(&identity)), Some(identity));
        assert_eq!(parse_digest("not-a-digest"), None);
    }

    #[test]
    fn phase_a_runtime_binding_rejects_semantic_overlay_fields() {
        let payload = b"runtime-payload";
        let hardware = HardwareCapabilitySnapshot {
            backend_id: "cuda".into(), device_identity_sha256: [6; 32],
            available_device_bytes: 1024, available_host_bytes: 2048,
            feature_ids: vec!["sm86".into()],
        };
        let admitted_path = lokai_runtime_core::AdmittedRuntimePath {
            path_id: "fixture.cuda".into(),
            module_id: "fixture".into(),
            readiness: RuntimePathReadiness::Canary,
            model_id: "fixture".into(),
            architecture_id: "fixture".into(),
            backend_id: "cuda".into(),
            qtype: "q4_k".into(),
            phase_path_ids: vec!["phase.fixture".into()],
            policy_ids: vec!["policy.fixture".into()],
            artifact_sha256: [1; 32],
            module_build_sha256: [2; 32],
            implemented_capability_flags: 0,
            route_binding_sha256: [3; 32],
            hardware_snapshot_sha256: hardware.snapshot_sha256(),
            admission_sha256: [5; 32],
        };
        let mut contract = serde_json::json!({
            "schema_version": PHASE_A_MODULE_BINDING_SCHEMA_V1,
            "model_id": admitted_path.model_id,
            "backend_id": admitted_path.backend_id,
            "runtime_path_id": admitted_path.path_id,
            "runtime_payload_sha256": hex_digest(&Sha256::digest(payload).into()),
            "route_binding_sha256": hex_digest(&admitted_path.route_binding_sha256),
            "hardware_snapshot_sha256": hex_digest(&admitted_path.hardware_snapshot_sha256),
            "runtime_path_admission_sha256": hex_digest(&admitted_path.admission_sha256),
        });
        assert!(validate_phase_a_route_contract(
            &serde_json::to_vec(&contract).unwrap(),
            payload,
            &admitted_path,
        )
        .is_ok());

        contract["hardware_snapshot"] = serde_json::json!({
            "backend_id": hardware.backend_id,
            "device_identity_sha256": hex_digest(&hardware.device_identity_sha256),
            "available_device_bytes": hardware.available_device_bytes,
            "available_host_bytes": hardware.available_host_bytes,
            "feature_ids": hardware.feature_ids,
        });
        assert!(validate_phase_a_route_contract(
            &serde_json::to_vec(&contract).unwrap(), payload, &admitted_path,
        ).is_ok());
        for (field, replacement) in [
            ("available_device_bytes", serde_json::json!(1025)),
            ("available_host_bytes", serde_json::json!(2049)),
            ("device_identity_sha256", serde_json::json!(hex_digest(&[7; 32]))),
            ("backend_id", serde_json::json!("cpu")),
            ("feature_ids", serde_json::json!([])),
            ("unadmitted_extra", serde_json::json!(true)),
        ] {
            let mut changed = contract.clone();
            changed["hardware_snapshot"][field] = replacement;
            assert!(validate_phase_a_route_contract(
                &serde_json::to_vec(&changed).unwrap(), payload, &admitted_path,
            ).is_err(), "unbound hardware field accepted: {field}");
        }

        contract["charm_overlay"] = serde_json::json!({"applied": true});
        assert!(matches!(
            validate_phase_a_route_contract(
                &serde_json::to_vec(&contract).unwrap(),
                payload,
                &admitted_path,
            ),
            Err(HostError::PhaseARouteContractUnexpectedField(field))
                if field == "charm_overlay"
        ));
    }

    #[test]
    fn canary_and_mismatched_session_are_rejected_before_module_load() {
        let mut binding = RuntimePathBinding {
            enabled: true,
            path_id: "fixture.cpu".into(),
            module_id: "fixture".into(),
            readiness: RuntimePathReadiness::Canary,
            model_ids: vec!["fixture".into()],
            architecture_ids: vec!["fixture".into()],
            backend_ids: vec!["cpu".into()],
            qtypes: vec!["f32".into()],
            phase_path_ids: vec!["phase.fixture".into()],
            policy_ids: vec!["policy.fixture".into()],
            artifact_sha256: [7; 32],
            module_build_sha256: [8; 32],
            implemented_capability_flags: 0,
            required_capability_flags: 0,
            min_device_bytes: 0,
            min_host_bytes: 0,
            required_hardware_features: Vec::new(),
        };
        let request = RuntimePathRequest {
            model_id: "fixture".into(),
            architecture_id: "fixture".into(),
            backend_id: "cpu".into(),
            qtype: "f32".into(),
            required_phase_path_ids: vec!["phase.fixture".into()],
            required_capability_flags: 0,
            allow_unpromoted: true,
        };
        let hardware = HardwareCapabilitySnapshot {
            backend_id: "cpu".into(),
            device_identity_sha256: [9; 32],
            available_device_bytes: 0,
            available_host_bytes: 1,
            feature_ids: Vec::new(),
        };
        let mut session = SessionAdmission {
            request_id: "request".into(),
            model_id: "fixture".into(),
            backend_id: "cpu".into(),
            runtime_payload_handle: b"payload".to_vec(),
            sealed_phase_a_contract: b"sealed".to_vec(),
            sealed_phase_a_contract_sha256: [0; 32],
            phase_a_epoch: 1,
            module_policy_flags: 0,
            module_capability_flags: 0,
        };
        let artifact = std::env::current_exe().unwrap();
        assert!(matches!(
            open_governed_runtime_session(
                &binding,
                &request,
                &hardware,
                &artifact,
                session.clone()
            ),
            Err(HostError::Route(
                RuntimeRouteError::ProductionRouteNotPromoted
            ))
        ));

        binding.readiness = RuntimePathReadiness::Promoted;
        binding.implemented_capability_flags =
            lokai_runtime_abi::LOKAI_MODULE_FULL_GLASS_BOX_CAPABILITY_MASK;
        binding.required_capability_flags = binding.implemented_capability_flags;
        session.model_id = "wrong-model".into();
        assert!(matches!(
            open_governed_runtime_session(&binding, &request, &hardware, &artifact, session),
            Err(HostError::Route(RuntimeRouteError::ModelMismatch))
        ));
    }
}
