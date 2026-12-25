//! Hash-first loader for the private Flux CUDA joint-body session component.

use crate::flux_joint_body_contract::*;
use libloading::Library;
use sha2::{Digest, Sha256};
use std::fmt;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::slice;
use std::sync::Arc;

pub const FLUX_JOINT_BODY_COMPONENT_MODULE_ID: &str = "lokai.model.flux.joint_body.cuda.v1";
const ENTRYPOINT: &[u8] = b"lokai_flux_joint_body_component_v1\0";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FluxJointBodyComponentInspection {
    pub artifact_path: PathBuf,
    pub artifact_sha256: String,
    pub module_id: String,
    pub abi_version: u32,
    pub capability_flags: u64,
}

#[derive(Debug)]
pub enum FluxJointBodyComponentLoadError {
    InvalidExpectedSha256,
    ArtifactPathNotAbsolute,
    ArtifactNotFile(PathBuf),
    ArtifactRead(std::io::Error),
    ArtifactSha256Mismatch { expected: String, actual: String },
    DynamicLoad(String),
    EntrypointMissing(String),
    EntrypointRejectedAbi,
    InvalidComponentContract,
    InvalidModuleId,
    SessionCreateFailed(i32),
    SessionCreateReturnedNull,
    ExecutionStatusMismatch { returned: i32, receipted: i32 },
    ExecutionFailed(i32),
    InvalidExecutionResult,
}

impl fmt::Display for FluxJointBodyComponentLoadError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ArtifactRead(error) => write!(formatter, "artifact read failed: {error}"),
            Self::ArtifactSha256Mismatch { expected, actual } => {
                write!(formatter, "artifact sha256 mismatch: {actual}!={expected}")
            }
            Self::DynamicLoad(error) => write!(formatter, "dynamic load failed: {error}"),
            Self::EntrypointMissing(error) => write!(formatter, "entrypoint missing: {error}"),
            other => write!(formatter, "{other:?}"),
        }
    }
}

impl std::error::Error for FluxJointBodyComponentLoadError {}

pub struct LoadedFluxJointBodyComponent {
    create: FluxJointBodyCreateSessionV1,
    execute_residual: FluxJointBodyExecuteResidualCommitV1,
    execute_projection: FluxJointBodyExecuteBf16ProjectionV1,
    execute_ffn: FluxJointBodyExecuteFfnGatedResidualV1,
    execute_borrowed_f32_ffn: FluxJointBodyExecuteBorrowedF32FfnV1,
    execute_borrowed_f32_norm_ffn: FluxJointBodyExecuteBorrowedF32NormFfnV1,
    execute_borrowed_f32_post_attention_body: FluxJointBodyExecuteBorrowedF32PostAttentionBodyV1,
    execute_borrowed_f32_joint_attention: FluxJointBodyExecuteBorrowedF32JointAttentionV1,
    execute_resident_joint_attention: FluxJointBodyExecuteResidentJointAttentionV1,
    release_resident_joint_attention: FluxJointBodyReleaseResidentJointAttentionV1,
    register_ffn_source: FluxJointBodyRegisterFfnSourceV1,
    execute_resident_ffn: FluxJointBodyExecuteResidentFfnV1,
    destroy: FluxJointBodyDestroySessionV1,
    execute_resident_projected_attention: FluxJointBodyExecuteResidentProjectedAttentionV1,
    execute_streamed_bf16_projected_attention: FluxJointBodyExecuteStreamedBf16ProjectedAttentionV1,
    bind_projected_attention_source: FluxJointBodyBindProjectedAttentionSourceV1,
    execute_managed_bf16_projected_attention: FluxJointBodyExecuteManagedBf16ProjectedAttentionV1,
    inspection: FluxJointBodyComponentInspection,
    library: Arc<Library>,
}

impl LoadedFluxJointBodyComponent {
    pub fn inspection(&self) -> &FluxJointBodyComponentInspection {
        &self.inspection
    }

    pub unsafe fn create_session(
        &self,
        request: &FluxJointBodySessionOpenV1,
    ) -> Result<OwnedFluxJointBodySession, FluxJointBodyComponentLoadError> {
        let mut handle = std::ptr::null_mut();
        let status = unsafe { (self.create)(request, &mut handle) };
        if status != FLUX_JOINT_BODY_COMPONENT_STATUS_OK {
            return Err(FluxJointBodyComponentLoadError::SessionCreateFailed(status));
        }
        if handle.is_null() {
            return Err(FluxJointBodyComponentLoadError::SessionCreateReturnedNull);
        }
        Ok(OwnedFluxJointBodySession {
            handle,
            execute_residual: self.execute_residual,
            execute_projection: self.execute_projection,
            execute_ffn: self.execute_ffn,
            execute_borrowed_f32_ffn: self.execute_borrowed_f32_ffn,
            execute_borrowed_f32_norm_ffn: self.execute_borrowed_f32_norm_ffn,
            execute_borrowed_f32_post_attention_body: self.execute_borrowed_f32_post_attention_body,
            execute_borrowed_f32_joint_attention: self.execute_borrowed_f32_joint_attention,
            execute_resident_joint_attention: self.execute_resident_joint_attention,
            release_resident_joint_attention: self.release_resident_joint_attention,
            register_ffn_source: self.register_ffn_source,
            execute_resident_ffn: self.execute_resident_ffn,
            destroy: self.destroy,
            execute_resident_projected_attention: self.execute_resident_projected_attention,
            execute_streamed_bf16_projected_attention: self
                .execute_streamed_bf16_projected_attention,
            bind_projected_attention_source: self.bind_projected_attention_source,
            execute_managed_bf16_projected_attention: self.execute_managed_bf16_projected_attention,
            _library: Arc::clone(&self.library),
        })
    }
}

pub struct OwnedFluxJointBodySession {
    handle: FluxJointBodySessionHandleV1,
    execute_residual: FluxJointBodyExecuteResidualCommitV1,
    execute_projection: FluxJointBodyExecuteBf16ProjectionV1,
    execute_ffn: FluxJointBodyExecuteFfnGatedResidualV1,
    execute_borrowed_f32_ffn: FluxJointBodyExecuteBorrowedF32FfnV1,
    execute_borrowed_f32_norm_ffn: FluxJointBodyExecuteBorrowedF32NormFfnV1,
    execute_borrowed_f32_post_attention_body: FluxJointBodyExecuteBorrowedF32PostAttentionBodyV1,
    execute_borrowed_f32_joint_attention: FluxJointBodyExecuteBorrowedF32JointAttentionV1,
    execute_resident_joint_attention: FluxJointBodyExecuteResidentJointAttentionV1,
    release_resident_joint_attention: FluxJointBodyReleaseResidentJointAttentionV1,
    register_ffn_source: FluxJointBodyRegisterFfnSourceV1,
    execute_resident_ffn: FluxJointBodyExecuteResidentFfnV1,
    destroy: FluxJointBodyDestroySessionV1,
    execute_resident_projected_attention: FluxJointBodyExecuteResidentProjectedAttentionV1,
    execute_streamed_bf16_projected_attention: FluxJointBodyExecuteStreamedBf16ProjectedAttentionV1,
    bind_projected_attention_source: FluxJointBodyBindProjectedAttentionSourceV1,
    execute_managed_bf16_projected_attention: FluxJointBodyExecuteManagedBf16ProjectedAttentionV1,
    _library: Arc<Library>,
}

unsafe impl Send for OwnedFluxJointBodySession {}

impl OwnedFluxJointBodySession {
    pub fn raw_handle_address(&self) -> u64 {
        self.handle as usize as u64
    }

    /// Every device address must belong to the active CUDA context and remain
    /// live until the component reports or externally proves completion.
    pub unsafe fn execute_residual_commit(
        &mut self,
        request: &FluxJointResidualCommitCallV1,
    ) -> Result<FluxJointBodyComponentResultV1, FluxJointBodyComponentLoadError> {
        let mut result = FluxJointBodyComponentResultV1::empty(1);
        let status = unsafe { (self.execute_residual)(self.handle, request, &mut result) };
        if status != result.status {
            return Err(FluxJointBodyComponentLoadError::ExecutionStatusMismatch {
                returned: status,
                receipted: result.status,
            });
        }
        if !result.is_well_formed() {
            return Err(FluxJointBodyComponentLoadError::InvalidExecutionResult);
        }
        if status != FLUX_JOINT_BODY_COMPONENT_STATUS_OK {
            return Err(FluxJointBodyComponentLoadError::ExecutionFailed(status));
        }
        Ok(result)
    }

    /// Input, weight, and output addresses are borrowed device leases. Their
    /// owners must retain them through completion when synchronization is
    /// deferred to a later operation on the same session stream.
    pub unsafe fn execute_bf16_projection(
        &mut self,
        request: &FluxJointBf16ProjectionCallV1,
    ) -> Result<FluxJointBodyComponentResultV1, FluxJointBodyComponentLoadError> {
        let mut result = FluxJointBodyComponentResultV1::empty(2);
        let status = unsafe { (self.execute_projection)(self.handle, request, &mut result) };
        if status != result.status {
            return Err(FluxJointBodyComponentLoadError::ExecutionStatusMismatch {
                returned: status,
                receipted: result.status,
            });
        }
        if !result.is_well_formed() || result.operation != 2 {
            return Err(FluxJointBodyComponentLoadError::InvalidExecutionResult);
        }
        if status != FLUX_JOINT_BODY_COMPONENT_STATUS_OK {
            return Err(FluxJointBodyComponentLoadError::ExecutionFailed(status));
        }
        Ok(result)
    }

    /// Executes one complete Flux FFN body on the session stream. Every input
    /// and scratch address is a borrowed process-local device lease retained
    /// by the caller until synchronized completion is proven.
    pub unsafe fn execute_ffn_gated_residual(
        &mut self,
        request: &FluxJointFfnGatedResidualCallV1,
    ) -> Result<FluxJointBodyComponentResultV1, FluxJointBodyComponentLoadError> {
        let mut result = FluxJointBodyComponentResultV1::empty(3);
        let status = unsafe { (self.execute_ffn)(self.handle, request, &mut result) };
        if status != result.status {
            return Err(FluxJointBodyComponentLoadError::ExecutionStatusMismatch {
                returned: status,
                receipted: result.status,
            });
        }
        if !result.is_well_formed() || result.operation != 3 {
            return Err(FluxJointBodyComponentLoadError::InvalidExecutionResult);
        }
        if status != FLUX_JOINT_BODY_COMPONENT_STATUS_OK {
            return Err(FluxJointBodyComponentLoadError::ExecutionFailed(status));
        }
        Ok(result)
    }

    /// Executes the established F32 Flux FFN math while borrowing immutable
    /// source leases owned by the host cache. The caller retains every source
    /// and scratch allocation until same-stream completion is proven.
    pub unsafe fn execute_borrowed_f32_ffn(
        &mut self,
        request: &FluxJointBorrowedF32FfnCallV1,
    ) -> Result<FluxJointBodyComponentResultV1, FluxJointBodyComponentLoadError> {
        let mut result = FluxJointBodyComponentResultV1::empty(6);
        let status = unsafe { (self.execute_borrowed_f32_ffn)(self.handle, request, &mut result) };
        if status != result.status {
            return Err(FluxJointBodyComponentLoadError::ExecutionStatusMismatch {
                returned: status,
                receipted: result.status,
            });
        }
        if !result.is_well_formed() || result.operation != 6 {
            return Err(FluxJointBodyComponentLoadError::InvalidExecutionResult);
        }
        if status != FLUX_JOINT_BODY_COMPONENT_STATUS_OK {
            return Err(FluxJointBodyComponentLoadError::ExecutionFailed(status));
        }
        Ok(result)
    }

    /// Owns normalization, AdaLN affine, and the established F32 FFN as one
    /// deferred same-stream sequence over caller-retained device leases.
    pub unsafe fn execute_borrowed_f32_norm_ffn(
        &mut self,
        request: &FluxJointBorrowedF32NormFfnCallV1,
    ) -> Result<FluxJointBodyComponentResultV1, FluxJointBodyComponentLoadError> {
        let mut result = FluxJointBodyComponentResultV1::empty(7);
        let status =
            unsafe { (self.execute_borrowed_f32_norm_ffn)(self.handle, request, &mut result) };
        if status != result.status {
            return Err(FluxJointBodyComponentLoadError::ExecutionStatusMismatch {
                returned: status,
                receipted: result.status,
            });
        }
        if !result.is_well_formed() || result.operation != 7 {
            return Err(FluxJointBodyComponentLoadError::InvalidExecutionResult);
        }
        if status != FLUX_JOINT_BODY_COMPONENT_STATUS_OK {
            return Err(FluxJointBodyComponentLoadError::ExecutionFailed(status));
        }
        Ok(result)
    }

    /// Owns the complete post-attention scope body on the borrowed stream,
    /// retaining every intermediate in caller-provided event-fenced scratch.
    pub unsafe fn execute_borrowed_f32_post_attention_body(
        &mut self,
        request: &FluxJointBorrowedF32PostAttentionBodyCallV1,
    ) -> Result<FluxJointBodyComponentResultV1, FluxJointBodyComponentLoadError> {
        let mut result = FluxJointBodyComponentResultV1::empty(8);
        let status = unsafe {
            (self.execute_borrowed_f32_post_attention_body)(self.handle, request, &mut result)
        };
        if status != result.status {
            return Err(FluxJointBodyComponentLoadError::ExecutionStatusMismatch {
                returned: status,
                receipted: result.status,
            });
        }
        if !result.is_well_formed() || result.operation != 8 {
            return Err(FluxJointBodyComponentLoadError::InvalidExecutionResult);
        }
        if status != FLUX_JOINT_BODY_COMPONENT_STATUS_OK {
            return Err(FluxJointBodyComponentLoadError::ExecutionFailed(status));
        }
        Ok(result)
    }

    /// Owns exact Q/K normalization and RoPE, V joining, and contiguous
    /// shared-KV attention on the same borrowed stream as the body session.
    pub unsafe fn execute_borrowed_f32_joint_attention(
        &mut self,
        request: &FluxJointBorrowedF32JointAttentionCallV1,
    ) -> Result<FluxJointBodyComponentResultV1, FluxJointBodyComponentLoadError> {
        let mut result = FluxJointBodyComponentResultV1::empty(9);
        let status = unsafe {
            (self.execute_borrowed_f32_joint_attention)(self.handle, request, &mut result)
        };
        if status != result.status {
            return Err(FluxJointBodyComponentLoadError::ExecutionStatusMismatch {
                returned: status,
                receipted: result.status,
            });
        }
        if !result.is_well_formed() || result.operation != 9 {
            return Err(FluxJointBodyComponentLoadError::InvalidExecutionResult);
        }
        if status != FLUX_JOINT_BODY_COMPONENT_STATUS_OK {
            return Err(FluxJointBodyComponentLoadError::ExecutionFailed(status));
        }
        Ok(result)
    }

    /// Owns the complete joint-attention scratch and output lifetime until the
    /// caller releases the returned lease after downstream stream work is queued.
    pub unsafe fn execute_resident_joint_attention(
        &mut self,
        request: &FluxJointResidentAttentionCallV1,
    ) -> Result<FluxJointResidentAttentionResultV1, FluxJointBodyComponentLoadError> {
        let mut result = FluxJointResidentAttentionResultV1::empty();
        let status =
            unsafe { (self.execute_resident_joint_attention)(self.handle, request, &mut result) };
        if status != result.status {
            return Err(FluxJointBodyComponentLoadError::ExecutionStatusMismatch {
                returned: status,
                receipted: result.status,
            });
        }
        if !result.is_well_formed() || result.operation != 10 {
            return Err(FluxJointBodyComponentLoadError::InvalidExecutionResult);
        }
        if status != FLUX_JOINT_BODY_COMPONENT_STATUS_OK {
            return Err(FluxJointBodyComponentLoadError::ExecutionFailed(status));
        }
        if result.lease_id == 0
            || result.output_f32_device_address == 0
            || result.output_rows == 0
            || result.output_cols == 0
            || result.output_bytes == 0
            || result.workspace_bytes < result.output_bytes
            || result.kernel_launch_count == 0
        {
            return Err(FluxJointBodyComponentLoadError::InvalidExecutionResult);
        }
        Ok(result)
    }

    /// Releases a module-owned attention workspace only after all consumers
    /// have been enqueued on the same CUDA stream.
    pub unsafe fn release_resident_joint_attention(
        &mut self,
        request: &FluxJointResidentAttentionReleaseCallV1,
    ) -> Result<FluxJointBodyComponentResultV1, FluxJointBodyComponentLoadError> {
        let mut result = FluxJointBodyComponentResultV1::empty(11);
        let status =
            unsafe { (self.release_resident_joint_attention)(self.handle, request, &mut result) };
        if status != result.status {
            return Err(FluxJointBodyComponentLoadError::ExecutionStatusMismatch {
                returned: status,
                receipted: result.status,
            });
        }
        if !result.is_well_formed() || result.operation != 11 {
            return Err(FluxJointBodyComponentLoadError::InvalidExecutionResult);
        }
        if status != FLUX_JOINT_BODY_COMPONENT_STATUS_OK {
            return Err(FluxJointBodyComponentLoadError::ExecutionFailed(status));
        }
        Ok(result)
    }

    /// Owns six F32 QKV projections, their bias launches, and resident joint
    /// attention under one module session and one same-stream completion lease.
    pub unsafe fn execute_resident_projected_attention(
        &mut self,
        request: &FluxJointResidentProjectedAttentionCallV1,
    ) -> Result<FluxJointResidentAttentionResultV1, FluxJointBodyComponentLoadError> {
        let mut result = FluxJointResidentAttentionResultV1::empty_for(12);
        let status = unsafe {
            (self.execute_resident_projected_attention)(self.handle, request, &mut result)
        };
        if status != result.status {
            return Err(FluxJointBodyComponentLoadError::ExecutionStatusMismatch {
                returned: status,
                receipted: result.status,
            });
        }
        if !result.is_well_formed() || result.operation != 12 {
            return Err(FluxJointBodyComponentLoadError::InvalidExecutionResult);
        }
        if status != FLUX_JOINT_BODY_COMPONENT_STATUS_OK {
            return Err(FluxJointBodyComponentLoadError::ExecutionFailed(status));
        }
        if result.lease_id == 0
            || result.output_f32_device_address == 0
            || result.output_rows == 0
            || result.output_cols == 0
            || result.output_bytes == 0
            || result.workspace_bytes < result.output_bytes
            || result.kernel_launch_count < 15
        {
            return Err(FluxJointBodyComponentLoadError::InvalidExecutionResult);
        }
        Ok(result)
    }

    /// Consumes one exact BF16 device-source stage, expands it on-device, and
    /// executes the same resident projected-attention body before the caller
    /// records source-stage completion on the shared stream.
    pub unsafe fn execute_streamed_bf16_projected_attention(
        &mut self,
        request: &FluxJointStreamedBf16ProjectedAttentionCallV1,
    ) -> Result<FluxJointResidentAttentionResultV1, FluxJointBodyComponentLoadError> {
        let mut result = FluxJointResidentAttentionResultV1::empty_for(13);
        let status = unsafe {
            (self.execute_streamed_bf16_projected_attention)(self.handle, request, &mut result)
        };
        if status != result.status {
            return Err(FluxJointBodyComponentLoadError::ExecutionStatusMismatch {
                returned: status,
                receipted: result.status,
            });
        }
        if !result.is_well_formed() || result.operation != 13 {
            return Err(FluxJointBodyComponentLoadError::InvalidExecutionResult);
        }
        if status != FLUX_JOINT_BODY_COMPONENT_STATUS_OK {
            return Err(FluxJointBodyComponentLoadError::ExecutionFailed(status));
        }
        if result.lease_id == 0
            || result.output_f32_device_address == 0
            || result.output_rows == 0
            || result.output_cols == 0
            || result.output_bytes == 0
            || result.workspace_bytes < result.output_bytes
            || result.kernel_launch_count < 27
        {
            return Err(FluxJointBodyComponentLoadError::InvalidExecutionResult);
        }
        Ok(result)
    }

    /// Binds one provenance-qualified canonical MLF source pack to this module
    /// session. Source planning and subsequent device-stage lifetime remain
    /// below the host boundary.
    pub unsafe fn bind_projected_attention_source(
        &mut self,
        request: &FluxJointProjectedAttentionSourceBindCallV1,
    ) -> Result<FluxJointBodyComponentResultV1, FluxJointBodyComponentLoadError> {
        let mut result = FluxJointBodyComponentResultV1::empty(14);
        let status =
            unsafe { (self.bind_projected_attention_source)(self.handle, request, &mut result) };
        if status != result.status {
            return Err(FluxJointBodyComponentLoadError::ExecutionStatusMismatch {
                returned: status,
                receipted: result.status,
            });
        }
        if !result.is_well_formed() || result.operation != 14 {
            return Err(FluxJointBodyComponentLoadError::InvalidExecutionResult);
        }
        if status != FLUX_JOINT_BODY_COMPONENT_STATUS_OK {
            return Err(FluxJointBodyComponentLoadError::ExecutionFailed(status));
        }
        Ok(result)
    }

    /// Executes one exact token/block source stage from the module-bound MLF
    /// source owner. The host supplies no source pointer or source-loop policy.
    pub unsafe fn execute_managed_bf16_projected_attention(
        &mut self,
        request: &FluxJointManagedBf16ProjectedAttentionCallV1,
    ) -> Result<FluxJointResidentAttentionResultV1, FluxJointBodyComponentLoadError> {
        let mut result = FluxJointResidentAttentionResultV1::empty_for(15);
        let status = unsafe {
            (self.execute_managed_bf16_projected_attention)(self.handle, request, &mut result)
        };
        if status != result.status {
            return Err(FluxJointBodyComponentLoadError::ExecutionStatusMismatch {
                returned: status,
                receipted: result.status,
            });
        }
        if !result.is_well_formed() || result.operation != 15 {
            return Err(FluxJointBodyComponentLoadError::InvalidExecutionResult);
        }
        if status != FLUX_JOINT_BODY_COMPONENT_STATUS_OK {
            return Err(FluxJointBodyComponentLoadError::ExecutionFailed(status));
        }
        if result.lease_id == 0
            || result.output_f32_device_address == 0
            || result.output_rows == 0
            || result.output_cols == 0
            || result.output_bytes == 0
            || result.workspace_bytes < result.output_bytes
            || result.kernel_launch_count < 27
        {
            return Err(FluxJointBodyComponentLoadError::InvalidExecutionResult);
        }
        Ok(result)
    }

    /// Hashes and uploads one immutable FFN source pack into a bounded session
    /// slot. Host payload pointers are consumed during this call and never
    /// retained by the component.
    pub unsafe fn register_ffn_source(
        &mut self,
        request: &FluxJointFfnSourceRegisterCallV1,
    ) -> Result<FluxJointFfnSourceRegisterResultV1, FluxJointBodyComponentLoadError> {
        let mut result = FluxJointFfnSourceRegisterResultV1::empty(request.source_slot);
        let status = unsafe { (self.register_ffn_source)(self.handle, request, &mut result) };
        if status != result.status {
            return Err(FluxJointBodyComponentLoadError::ExecutionStatusMismatch {
                returned: status,
                receipted: result.status,
            });
        }
        if !result.is_well_formed() {
            return Err(FluxJointBodyComponentLoadError::InvalidExecutionResult);
        }
        if status != FLUX_JOINT_BODY_COMPONENT_STATUS_OK {
            return Err(FluxJointBodyComponentLoadError::ExecutionFailed(status));
        }
        Ok(result)
    }

    pub unsafe fn execute_resident_ffn(
        &mut self,
        request: &FluxJointResidentFfnCallV1,
    ) -> Result<FluxJointBodyComponentResultV1, FluxJointBodyComponentLoadError> {
        let mut result = FluxJointBodyComponentResultV1::empty(5);
        let status = unsafe { (self.execute_resident_ffn)(self.handle, request, &mut result) };
        if status != result.status {
            return Err(FluxJointBodyComponentLoadError::ExecutionStatusMismatch {
                returned: status,
                receipted: result.status,
            });
        }
        if !result.is_well_formed() || result.operation != 5 {
            return Err(FluxJointBodyComponentLoadError::InvalidExecutionResult);
        }
        if status != FLUX_JOINT_BODY_COMPONENT_STATUS_OK {
            return Err(FluxJointBodyComponentLoadError::ExecutionFailed(status));
        }
        Ok(result)
    }
}

impl Drop for OwnedFluxJointBodySession {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { (self.destroy)(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

pub fn load_flux_joint_body_component(
    artifact_path: impl AsRef<Path>,
    expected_sha256: &str,
) -> Result<LoadedFluxJointBodyComponent, FluxJointBodyComponentLoadError> {
    let expected = expected_sha256.trim().to_ascii_lowercase();
    if expected.len() != 64 || !expected.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(FluxJointBodyComponentLoadError::InvalidExpectedSha256);
    }
    let artifact_path = artifact_path.as_ref();
    if !artifact_path.is_absolute() {
        return Err(FluxJointBodyComponentLoadError::ArtifactPathNotAbsolute);
    }
    if !artifact_path.is_file() {
        return Err(FluxJointBodyComponentLoadError::ArtifactNotFile(
            artifact_path.to_path_buf(),
        ));
    }
    let actual = sha256_file(artifact_path)?;
    if actual != expected {
        return Err(FluxJointBodyComponentLoadError::ArtifactSha256Mismatch { expected, actual });
    }
    let library = Arc::new(
        unsafe { Library::new(artifact_path) }
            .map_err(|error| FluxJointBodyComponentLoadError::DynamicLoad(error.to_string()))?,
    );
    let entrypoint = unsafe {
        library
            .get::<FluxJointBodyComponentEntrypointV1>(ENTRYPOINT)
            .map_err(|error| {
                FluxJointBodyComponentLoadError::EntrypointMissing(error.to_string())
            })?
    };
    let component = unsafe { entrypoint(FLUX_JOINT_BODY_COMPONENT_ABI_V1).as_ref() }
        .ok_or(FluxJointBodyComponentLoadError::EntrypointRejectedAbi)?;
    if !component.is_well_formed() {
        return Err(FluxJointBodyComponentLoadError::InvalidComponentContract);
    }
    let module_id = unsafe {
        slice::from_raw_parts(
            component.module_id_ptr,
            usize::try_from(component.module_id_len)
                .map_err(|_| FluxJointBodyComponentLoadError::InvalidModuleId)?,
        )
    };
    let module_id = std::str::from_utf8(module_id)
        .map_err(|_| FluxJointBodyComponentLoadError::InvalidModuleId)?
        .to_owned();
    if module_id != FLUX_JOINT_BODY_COMPONENT_MODULE_ID {
        return Err(FluxJointBodyComponentLoadError::InvalidModuleId);
    }
    let create = component
        .create_session
        .ok_or(FluxJointBodyComponentLoadError::InvalidComponentContract)?;
    let execute_residual = component
        .execute_residual_commit
        .ok_or(FluxJointBodyComponentLoadError::InvalidComponentContract)?;
    let execute_projection = component
        .execute_bf16_projection
        .ok_or(FluxJointBodyComponentLoadError::InvalidComponentContract)?;
    let execute_ffn = component
        .execute_ffn_gated_residual
        .ok_or(FluxJointBodyComponentLoadError::InvalidComponentContract)?;
    let execute_borrowed_f32_ffn = component
        .execute_borrowed_f32_ffn
        .ok_or(FluxJointBodyComponentLoadError::InvalidComponentContract)?;
    let execute_borrowed_f32_norm_ffn = component
        .execute_borrowed_f32_norm_ffn
        .ok_or(FluxJointBodyComponentLoadError::InvalidComponentContract)?;
    let execute_borrowed_f32_post_attention_body = component
        .execute_borrowed_f32_post_attention_body
        .ok_or(FluxJointBodyComponentLoadError::InvalidComponentContract)?;
    let execute_borrowed_f32_joint_attention = component
        .execute_borrowed_f32_joint_attention
        .ok_or(FluxJointBodyComponentLoadError::InvalidComponentContract)?;
    let execute_resident_joint_attention = component
        .execute_resident_joint_attention
        .ok_or(FluxJointBodyComponentLoadError::InvalidComponentContract)?;
    let release_resident_joint_attention = component
        .release_resident_joint_attention
        .ok_or(FluxJointBodyComponentLoadError::InvalidComponentContract)?;
    let register_ffn_source = component
        .register_ffn_source
        .ok_or(FluxJointBodyComponentLoadError::InvalidComponentContract)?;
    let execute_resident_ffn = component
        .execute_resident_ffn
        .ok_or(FluxJointBodyComponentLoadError::InvalidComponentContract)?;
    let destroy = component
        .destroy_session
        .ok_or(FluxJointBodyComponentLoadError::InvalidComponentContract)?;
    let execute_resident_projected_attention = component
        .execute_resident_projected_attention
        .ok_or(FluxJointBodyComponentLoadError::InvalidComponentContract)?;
    let execute_streamed_bf16_projected_attention = component
        .execute_streamed_bf16_projected_attention
        .ok_or(FluxJointBodyComponentLoadError::InvalidComponentContract)?;
    let bind_projected_attention_source = component
        .bind_projected_attention_source
        .ok_or(FluxJointBodyComponentLoadError::InvalidComponentContract)?;
    let execute_managed_bf16_projected_attention = component
        .execute_managed_bf16_projected_attention
        .ok_or(FluxJointBodyComponentLoadError::InvalidComponentContract)?;
    Ok(LoadedFluxJointBodyComponent {
        create,
        execute_residual,
        execute_projection,
        execute_ffn,
        execute_borrowed_f32_ffn,
        execute_borrowed_f32_norm_ffn,
        execute_borrowed_f32_post_attention_body,
        execute_borrowed_f32_joint_attention,
        execute_resident_joint_attention,
        release_resident_joint_attention,
        register_ffn_source,
        execute_resident_ffn,
        destroy,
        execute_resident_projected_attention,
        execute_streamed_bf16_projected_attention,
        bind_projected_attention_source,
        execute_managed_bf16_projected_attention,
        inspection: FluxJointBodyComponentInspection {
            artifact_path: artifact_path.to_path_buf(),
            artifact_sha256: actual,
            module_id,
            abi_version: component.abi_version,
            capability_flags: component.capability_flags,
        },
        library,
    })
}

fn sha256_file(path: &Path) -> Result<String, FluxJointBodyComponentLoadError> {
    let mut file = File::open(path).map_err(FluxJointBodyComponentLoadError::ArtifactRead)?;
    let mut digest = Sha256::new();
    let mut buffer = [0u8; 64 * 1024];
    loop {
        let read = file
            .read(&mut buffer)
            .map_err(FluxJointBodyComponentLoadError::ArtifactRead)?;
        if read == 0 {
            break;
        }
        digest.update(&buffer[..read]);
    }
    Ok(format!("{:x}", digest.finalize()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hash_and_absolute_path_are_required_before_dynamic_loading() {
        assert!(matches!(
            load_flux_joint_body_component("relative.so", "invalid"),
            Err(FluxJointBodyComponentLoadError::InvalidExpectedSha256)
        ));
        assert!(matches!(
            load_flux_joint_body_component("relative.so", &"0".repeat(64)),
            Err(FluxJointBodyComponentLoadError::ArtifactPathNotAbsolute)
        ));
    }
}
