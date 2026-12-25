//! Hash-first loader for the persistent direct-BF16 projection component.

use crate::bf16_linear_attention_component_contract::{
    Bf16LinearAttentionStepCallV1, Bf16LinearAttentionStepComponentEntrypointV1,
    Bf16LinearAttentionStepExecuteFnV1, Bf16LinearAttentionStepResultV1,
    BF16_LINEAR_ATTENTION_STEP_ABI_V1, BF16_LINEAR_ATTENTION_STEP_STATUS_OK,
};
use crate::bf16_linear_attention_prefill_batch_component_contract::{
    Bf16LinearAttentionPrefillBatchCallV1, Bf16LinearAttentionPrefillBatchComponentEntrypointV1,
    Bf16LinearAttentionPrefillBatchExecuteFnV1, Bf16LinearAttentionPrefillBatchResultV1,
    BF16_LINEAR_ATTENTION_PREFILL_BATCH_ABI_V1, BF16_LINEAR_ATTENTION_PREFILL_BATCH_STATUS_OK,
};
use crate::bf16_projection_component_contract::*;
use libloading::Library;
use sha2::{Digest, Sha256};
use std::fmt;
use std::fs::File;
use std::io::Read;
use std::mem::ManuallyDrop;
use std::path::{Path, PathBuf};
use std::slice;

pub const BF16_PROJECTION_SESSION_MODULE_ID: &str = "lokai.backend.cuda.bf16_projection_session.v1";
pub const BF16_PROJECTION_WORKSPACE_MODULE_ID: &str =
    "lokai.backend.cuda.bf16_projection_workspace.v1";
pub const BF16_LINEAR_ATTENTION_STEP_MODULE_ID: &str =
    "lokai.backend.cuda.bf16_linear_attention_step.v1";
pub const BF16_LINEAR_ATTENTION_PREFILL_BATCH_MODULE_ID: &str =
    "lokai.backend.cuda.bf16_linear_attention_prefill_batch.v1";
const ENTRYPOINT: &[u8] = b"lokai_cuda_bf16_projection_session_component_v1\0";
const WORKSPACE_ENTRYPOINT: &[u8] = b"lokai_cuda_bf16_projection_workspace_component_v1\0";
const LINEAR_ATTENTION_ENTRYPOINT: &[u8] = b"lokai_cuda_bf16_linear_attention_step_component_v1\0";
const LINEAR_ATTENTION_PREFILL_BATCH_ENTRYPOINT: &[u8] =
    b"lokai_cuda_bf16_linear_attention_prefill_batch_component_v1\0";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Bf16ProjectionSessionComponentInspection {
    pub artifact_path: PathBuf,
    pub artifact_sha256: String,
    pub module_id: String,
    pub abi_version: u32,
    pub capability_flags: u64,
}

#[derive(Debug)]
pub enum Bf16ProjectionSessionLoadError {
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

impl fmt::Display for Bf16ProjectionSessionLoadError {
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

impl std::error::Error for Bf16ProjectionSessionLoadError {}

pub struct LoadedBf16ProjectionSessionComponent {
    create: Bf16ProjectionSessionCreateFnV1,
    execute: Bf16ProjectionSessionExecuteFnV1,
    destroy: Bf16ProjectionSessionDestroyFnV1,
    inspection: Bf16ProjectionSessionComponentInspection,
    _library: ManuallyDrop<Library>,
}

pub struct LoadedBf16ProjectionWorkspaceComponent {
    create: Bf16ProjectionWorkspaceCreateFnV1,
    execute: Bf16ProjectionWorkspaceExecuteFnV1,
    destroy: Bf16ProjectionWorkspaceDestroyFnV1,
    inspection: Bf16ProjectionSessionComponentInspection,
    _library: ManuallyDrop<Library>,
}

pub struct LoadedBf16LinearAttentionStepComponent {
    execute: Bf16LinearAttentionStepExecuteFnV1,
    inspection: Bf16ProjectionSessionComponentInspection,
    _library: ManuallyDrop<Library>,
}

pub struct LoadedBf16LinearAttentionPrefillBatchComponent {
    execute: Bf16LinearAttentionPrefillBatchExecuteFnV1,
    inspection: Bf16ProjectionSessionComponentInspection,
    _library: ManuallyDrop<Library>,
}

impl LoadedBf16LinearAttentionPrefillBatchComponent {
    pub fn inspection(&self) -> &Bf16ProjectionSessionComponentInspection {
        &self.inspection
    }

    pub unsafe fn execute(
        &self,
        call: &Bf16LinearAttentionPrefillBatchCallV1,
    ) -> Result<Bf16LinearAttentionPrefillBatchResultV1, Bf16ProjectionSessionLoadError> {
        let mut result = Bf16LinearAttentionPrefillBatchResultV1::empty();
        let status = unsafe { (self.execute)(call, &mut result) };
        if status != result.status {
            return Err(Bf16ProjectionSessionLoadError::ExecutionStatusMismatch {
                returned: status,
                receipted: result.status,
            });
        }
        if !result.is_well_formed() {
            return Err(Bf16ProjectionSessionLoadError::InvalidExecutionResult);
        }
        if status != BF16_LINEAR_ATTENTION_PREFILL_BATCH_STATUS_OK {
            return Err(Bf16ProjectionSessionLoadError::ExecutionFailed(status));
        }
        Ok(result)
    }
}

impl LoadedBf16LinearAttentionStepComponent {
    pub fn inspection(&self) -> &Bf16ProjectionSessionComponentInspection {
        &self.inspection
    }

    pub unsafe fn execute(
        &self,
        call: &Bf16LinearAttentionStepCallV1,
    ) -> Result<Bf16LinearAttentionStepResultV1, Bf16ProjectionSessionLoadError> {
        let mut result = Bf16LinearAttentionStepResultV1::empty();
        let status = unsafe { (self.execute)(call, &mut result) };
        if status != result.status {
            return Err(Bf16ProjectionSessionLoadError::ExecutionStatusMismatch {
                returned: status,
                receipted: result.status,
            });
        }
        if !result.is_well_formed() {
            return Err(Bf16ProjectionSessionLoadError::InvalidExecutionResult);
        }
        if status != BF16_LINEAR_ATTENTION_STEP_STATUS_OK {
            return Err(Bf16ProjectionSessionLoadError::ExecutionFailed(status));
        }
        Ok(result)
    }
}

impl LoadedBf16ProjectionWorkspaceComponent {
    pub fn inspection(&self) -> &Bf16ProjectionSessionComponentInspection {
        &self.inspection
    }

    pub unsafe fn create_session(
        &'static self,
        request: &Bf16ProjectionSessionCreateV1,
    ) -> Result<OwnedBf16ProjectionWorkspace, Bf16ProjectionSessionLoadError> {
        let mut handle = std::ptr::null_mut();
        let status = unsafe { (self.create)(request, &mut handle) };
        if status != BF16_PROJECTION_SESSION_STATUS_OK {
            return Err(Bf16ProjectionSessionLoadError::SessionCreateFailed(status));
        }
        if handle.is_null() {
            return Err(Bf16ProjectionSessionLoadError::SessionCreateReturnedNull);
        }
        Ok(OwnedBf16ProjectionWorkspace {
            handle,
            execute: self.execute,
            destroy: self.destroy,
        })
    }
}

impl LoadedBf16ProjectionSessionComponent {
    pub fn inspection(&self) -> &Bf16ProjectionSessionComponentInspection {
        &self.inspection
    }

    /// The returned session is valid while this process-pinned component remains loaded.
    pub unsafe fn create_session(
        &'static self,
        request: &Bf16ProjectionSessionCreateV1,
    ) -> Result<OwnedBf16ProjectionSession, Bf16ProjectionSessionLoadError> {
        let mut handle = std::ptr::null_mut();
        let status = unsafe { (self.create)(request, &mut handle) };
        if status != BF16_PROJECTION_SESSION_STATUS_OK {
            return Err(Bf16ProjectionSessionLoadError::SessionCreateFailed(status));
        }
        if handle.is_null() {
            return Err(Bf16ProjectionSessionLoadError::SessionCreateReturnedNull);
        }
        Ok(OwnedBf16ProjectionSession {
            handle,
            execute: self.execute,
            destroy: self.destroy,
        })
    }
}

pub struct OwnedBf16ProjectionSession {
    handle: Bf16ProjectionSessionHandleV1,
    execute: Bf16ProjectionSessionExecuteFnV1,
    destroy: Bf16ProjectionSessionDestroyFnV1,
}

// A session moves only with the worker lane that owns its stream.
unsafe impl Send for OwnedBf16ProjectionSession {}

impl OwnedBf16ProjectionSession {
    pub unsafe fn execute(
        &mut self,
        request: &Bf16ProjectionSessionExecuteV1,
    ) -> Result<Bf16ProjectionSessionResultV1, Bf16ProjectionSessionLoadError> {
        let mut result = Bf16ProjectionSessionResultV1::empty();
        let status = unsafe { (self.execute)(self.handle, request, &mut result) };
        if status != result.status {
            return Err(Bf16ProjectionSessionLoadError::ExecutionStatusMismatch {
                returned: status,
                receipted: result.status,
            });
        }
        if !result.is_well_formed() {
            return Err(Bf16ProjectionSessionLoadError::InvalidExecutionResult);
        }
        if status != BF16_PROJECTION_SESSION_STATUS_OK {
            return Err(Bf16ProjectionSessionLoadError::ExecutionFailed(status));
        }
        Ok(result)
    }
}

impl Drop for OwnedBf16ProjectionSession {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { (self.destroy)(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

pub struct OwnedBf16ProjectionWorkspace {
    handle: Bf16ProjectionWorkspaceHandleV1,
    execute: Bf16ProjectionWorkspaceExecuteFnV1,
    destroy: Bf16ProjectionWorkspaceDestroyFnV1,
}

unsafe impl Send for OwnedBf16ProjectionWorkspace {}

impl OwnedBf16ProjectionWorkspace {
    pub unsafe fn execute(
        &mut self,
        request: &Bf16ProjectionWorkspaceExecuteV1,
    ) -> Result<Bf16ProjectionWorkspaceResultV1, Bf16ProjectionSessionLoadError> {
        let mut result = Bf16ProjectionWorkspaceResultV1::empty();
        let status = unsafe { (self.execute)(self.handle, request, &mut result) };
        if status != result.status {
            return Err(Bf16ProjectionSessionLoadError::ExecutionStatusMismatch {
                returned: status,
                receipted: result.status,
            });
        }
        if !result.is_well_formed() {
            return Err(Bf16ProjectionSessionLoadError::InvalidExecutionResult);
        }
        if status != BF16_PROJECTION_SESSION_STATUS_OK {
            return Err(Bf16ProjectionSessionLoadError::ExecutionFailed(status));
        }
        Ok(result)
    }
}

impl Drop for OwnedBf16ProjectionWorkspace {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { (self.destroy)(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

pub fn load_bf16_projection_session_component(
    artifact_path: impl AsRef<Path>,
    expected_sha256: &str,
) -> Result<LoadedBf16ProjectionSessionComponent, Bf16ProjectionSessionLoadError> {
    let expected = expected_sha256.trim().to_ascii_lowercase();
    if expected.len() != 64 || !expected.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(Bf16ProjectionSessionLoadError::InvalidExpectedSha256);
    }
    let artifact_path = artifact_path.as_ref();
    if !artifact_path.is_absolute() {
        return Err(Bf16ProjectionSessionLoadError::ArtifactPathNotAbsolute);
    }
    if !artifact_path.is_file() {
        return Err(Bf16ProjectionSessionLoadError::ArtifactNotFile(
            artifact_path.to_path_buf(),
        ));
    }
    let actual = sha256_file(artifact_path)?;
    if actual != expected {
        return Err(Bf16ProjectionSessionLoadError::ArtifactSha256Mismatch { expected, actual });
    }
    let library = unsafe { Library::new(artifact_path) }
        .map_err(|error| Bf16ProjectionSessionLoadError::DynamicLoad(error.to_string()))?;
    let entrypoint = unsafe {
        library
            .get::<Bf16ProjectionSessionComponentEntrypointV1>(ENTRYPOINT)
            .map_err(|error| Bf16ProjectionSessionLoadError::EntrypointMissing(error.to_string()))?
    };
    let component_pointer = unsafe { entrypoint(BF16_PROJECTION_SESSION_ABI_V1) };
    let component = unsafe { component_pointer.as_ref() }
        .ok_or(Bf16ProjectionSessionLoadError::EntrypointRejectedAbi)?;
    if !component.is_well_formed() {
        return Err(Bf16ProjectionSessionLoadError::InvalidComponentContract);
    }
    let module_id = unsafe {
        slice::from_raw_parts(
            component.module_id_ptr,
            usize::try_from(component.module_id_len)
                .map_err(|_| Bf16ProjectionSessionLoadError::InvalidModuleId)?,
        )
    };
    let module_id = std::str::from_utf8(module_id)
        .map_err(|_| Bf16ProjectionSessionLoadError::InvalidModuleId)?
        .to_owned();
    if module_id != BF16_PROJECTION_SESSION_MODULE_ID {
        return Err(Bf16ProjectionSessionLoadError::InvalidModuleId);
    }
    Ok(LoadedBf16ProjectionSessionComponent {
        create: component
            .create_session
            .ok_or(Bf16ProjectionSessionLoadError::InvalidComponentContract)?,
        execute: component
            .execute_session
            .ok_or(Bf16ProjectionSessionLoadError::InvalidComponentContract)?,
        destroy: component
            .destroy_session
            .ok_or(Bf16ProjectionSessionLoadError::InvalidComponentContract)?,
        inspection: Bf16ProjectionSessionComponentInspection {
            artifact_path: artifact_path.to_path_buf(),
            artifact_sha256: actual,
            module_id,
            abi_version: component.abi_version,
            capability_flags: component.capability_flags,
        },
        _library: ManuallyDrop::new(library),
    })
}

pub fn load_bf16_projection_workspace_component(
    artifact_path: impl AsRef<Path>,
    expected_sha256: &str,
) -> Result<LoadedBf16ProjectionWorkspaceComponent, Bf16ProjectionSessionLoadError> {
    let expected = expected_sha256.trim().to_ascii_lowercase();
    if expected.len() != 64 || !expected.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(Bf16ProjectionSessionLoadError::InvalidExpectedSha256);
    }
    let artifact_path = artifact_path.as_ref();
    if !artifact_path.is_absolute() {
        return Err(Bf16ProjectionSessionLoadError::ArtifactPathNotAbsolute);
    }
    if !artifact_path.is_file() {
        return Err(Bf16ProjectionSessionLoadError::ArtifactNotFile(
            artifact_path.to_path_buf(),
        ));
    }
    let actual = sha256_file(artifact_path)?;
    if actual != expected {
        return Err(Bf16ProjectionSessionLoadError::ArtifactSha256Mismatch { expected, actual });
    }
    let library = unsafe { Library::new(artifact_path) }
        .map_err(|error| Bf16ProjectionSessionLoadError::DynamicLoad(error.to_string()))?;
    let entrypoint = unsafe {
        library
            .get::<Bf16ProjectionWorkspaceComponentEntrypointV1>(WORKSPACE_ENTRYPOINT)
            .map_err(|error| Bf16ProjectionSessionLoadError::EntrypointMissing(error.to_string()))?
    };
    let component_pointer = unsafe { entrypoint(BF16_PROJECTION_SESSION_ABI_V1) };
    let component = unsafe { component_pointer.as_ref() }
        .ok_or(Bf16ProjectionSessionLoadError::EntrypointRejectedAbi)?;
    if !component.is_well_formed() {
        return Err(Bf16ProjectionSessionLoadError::InvalidComponentContract);
    }
    let module_id = unsafe {
        slice::from_raw_parts(
            component.module_id_ptr,
            usize::try_from(component.module_id_len)
                .map_err(|_| Bf16ProjectionSessionLoadError::InvalidModuleId)?,
        )
    };
    let module_id = std::str::from_utf8(module_id)
        .map_err(|_| Bf16ProjectionSessionLoadError::InvalidModuleId)?
        .to_owned();
    if module_id != BF16_PROJECTION_WORKSPACE_MODULE_ID {
        return Err(Bf16ProjectionSessionLoadError::InvalidModuleId);
    }
    Ok(LoadedBf16ProjectionWorkspaceComponent {
        create: component
            .create_session
            .ok_or(Bf16ProjectionSessionLoadError::InvalidComponentContract)?,
        execute: component
            .execute_workspace
            .ok_or(Bf16ProjectionSessionLoadError::InvalidComponentContract)?,
        destroy: component
            .destroy_session
            .ok_or(Bf16ProjectionSessionLoadError::InvalidComponentContract)?,
        inspection: Bf16ProjectionSessionComponentInspection {
            artifact_path: artifact_path.to_path_buf(),
            artifact_sha256: actual,
            module_id,
            abi_version: component.abi_version,
            capability_flags: component.capability_flags,
        },
        _library: ManuallyDrop::new(library),
    })
}

pub fn load_bf16_linear_attention_step_component(
    artifact_path: impl AsRef<Path>,
    expected_sha256: &str,
) -> Result<LoadedBf16LinearAttentionStepComponent, Bf16ProjectionSessionLoadError> {
    let expected = expected_sha256.trim().to_ascii_lowercase();
    if expected.len() != 64 || !expected.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(Bf16ProjectionSessionLoadError::InvalidExpectedSha256);
    }
    let artifact_path = artifact_path.as_ref();
    if !artifact_path.is_absolute() {
        return Err(Bf16ProjectionSessionLoadError::ArtifactPathNotAbsolute);
    }
    if !artifact_path.is_file() {
        return Err(Bf16ProjectionSessionLoadError::ArtifactNotFile(
            artifact_path.to_path_buf(),
        ));
    }
    let actual = sha256_file(artifact_path)?;
    if actual != expected {
        return Err(Bf16ProjectionSessionLoadError::ArtifactSha256Mismatch { expected, actual });
    }
    let library = unsafe { Library::new(artifact_path) }
        .map_err(|error| Bf16ProjectionSessionLoadError::DynamicLoad(error.to_string()))?;
    let entrypoint = unsafe {
        library
            .get::<Bf16LinearAttentionStepComponentEntrypointV1>(LINEAR_ATTENTION_ENTRYPOINT)
            .map_err(|error| Bf16ProjectionSessionLoadError::EntrypointMissing(error.to_string()))?
    };
    let component_pointer = unsafe { entrypoint(BF16_LINEAR_ATTENTION_STEP_ABI_V1) };
    let component = unsafe { component_pointer.as_ref() }
        .ok_or(Bf16ProjectionSessionLoadError::EntrypointRejectedAbi)?;
    if !component.is_well_formed() {
        return Err(Bf16ProjectionSessionLoadError::InvalidComponentContract);
    }
    let module_id = unsafe {
        slice::from_raw_parts(
            component.module_id_ptr,
            usize::try_from(component.module_id_len)
                .map_err(|_| Bf16ProjectionSessionLoadError::InvalidModuleId)?,
        )
    };
    let module_id = std::str::from_utf8(module_id)
        .map_err(|_| Bf16ProjectionSessionLoadError::InvalidModuleId)?
        .to_owned();
    if module_id != BF16_LINEAR_ATTENTION_STEP_MODULE_ID {
        return Err(Bf16ProjectionSessionLoadError::InvalidModuleId);
    }
    Ok(LoadedBf16LinearAttentionStepComponent {
        execute: component
            .execute
            .ok_or(Bf16ProjectionSessionLoadError::InvalidComponentContract)?,
        inspection: Bf16ProjectionSessionComponentInspection {
            artifact_path: artifact_path.to_path_buf(),
            artifact_sha256: actual,
            module_id,
            abi_version: component.abi_version,
            capability_flags: component.capability_flags,
        },
        _library: ManuallyDrop::new(library),
    })
}

pub fn load_bf16_linear_attention_prefill_batch_component(
    artifact_path: impl AsRef<Path>,
    expected_sha256: &str,
) -> Result<LoadedBf16LinearAttentionPrefillBatchComponent, Bf16ProjectionSessionLoadError> {
    let expected = expected_sha256.trim().to_ascii_lowercase();
    if expected.len() != 64 || !expected.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(Bf16ProjectionSessionLoadError::InvalidExpectedSha256);
    }
    let artifact_path = artifact_path.as_ref();
    if !artifact_path.is_absolute() {
        return Err(Bf16ProjectionSessionLoadError::ArtifactPathNotAbsolute);
    }
    if !artifact_path.is_file() {
        return Err(Bf16ProjectionSessionLoadError::ArtifactNotFile(
            artifact_path.to_path_buf(),
        ));
    }
    let actual = sha256_file(artifact_path)?;
    if actual != expected {
        return Err(Bf16ProjectionSessionLoadError::ArtifactSha256Mismatch { expected, actual });
    }
    let library = unsafe { Library::new(artifact_path) }
        .map_err(|error| Bf16ProjectionSessionLoadError::DynamicLoad(error.to_string()))?;
    let entrypoint = unsafe {
        library
            .get::<Bf16LinearAttentionPrefillBatchComponentEntrypointV1>(
                LINEAR_ATTENTION_PREFILL_BATCH_ENTRYPOINT,
            )
            .map_err(|error| Bf16ProjectionSessionLoadError::EntrypointMissing(error.to_string()))?
    };
    let component_pointer = unsafe { entrypoint(BF16_LINEAR_ATTENTION_PREFILL_BATCH_ABI_V1) };
    let component = unsafe { component_pointer.as_ref() }
        .ok_or(Bf16ProjectionSessionLoadError::EntrypointRejectedAbi)?;
    if !component.is_well_formed() {
        return Err(Bf16ProjectionSessionLoadError::InvalidComponentContract);
    }
    let module_id = unsafe {
        slice::from_raw_parts(
            component.module_id_ptr,
            usize::try_from(component.module_id_len)
                .map_err(|_| Bf16ProjectionSessionLoadError::InvalidModuleId)?,
        )
    };
    let module_id = std::str::from_utf8(module_id)
        .map_err(|_| Bf16ProjectionSessionLoadError::InvalidModuleId)?
        .to_owned();
    if module_id != BF16_LINEAR_ATTENTION_PREFILL_BATCH_MODULE_ID {
        return Err(Bf16ProjectionSessionLoadError::InvalidModuleId);
    }
    Ok(LoadedBf16LinearAttentionPrefillBatchComponent {
        execute: component
            .execute
            .ok_or(Bf16ProjectionSessionLoadError::InvalidComponentContract)?,
        inspection: Bf16ProjectionSessionComponentInspection {
            artifact_path: artifact_path.to_path_buf(),
            artifact_sha256: actual,
            module_id,
            abi_version: component.abi_version,
            capability_flags: component.capability_flags,
        },
        _library: ManuallyDrop::new(library),
    })
}

fn sha256_file(path: &Path) -> Result<String, Bf16ProjectionSessionLoadError> {
    let mut file = File::open(path).map_err(Bf16ProjectionSessionLoadError::ArtifactRead)?;
    let mut digest = Sha256::new();
    let mut buffer = [0u8; 1024 * 1024];
    loop {
        let count = file
            .read(&mut buffer)
            .map_err(Bf16ProjectionSessionLoadError::ArtifactRead)?;
        if count == 0 {
            break;
        }
        digest.update(&buffer[..count]);
    }
    Ok(format!("{:x}", digest.finalize()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hash_and_absolute_path_are_required_before_loading() {
        assert!(matches!(
            load_bf16_projection_session_component("relative.so", "invalid"),
            Err(Bf16ProjectionSessionLoadError::InvalidExpectedSha256)
        ));
        assert!(matches!(
            load_bf16_projection_session_component("relative.so", &"0".repeat(64)),
            Err(Bf16ProjectionSessionLoadError::ArtifactPathNotAbsolute)
        ));
        assert!(matches!(
            load_bf16_projection_workspace_component("relative.so", "invalid"),
            Err(Bf16ProjectionSessionLoadError::InvalidExpectedSha256)
        ));
        assert!(matches!(
            load_bf16_linear_attention_step_component("relative.so", "invalid"),
            Err(Bf16ProjectionSessionLoadError::InvalidExpectedSha256)
        ));
        assert!(matches!(
            load_bf16_linear_attention_prefill_batch_component("relative.so", "invalid"),
            Err(Bf16ProjectionSessionLoadError::InvalidExpectedSha256)
        ));
    }
}
