//! Hash-first loader for the persistent private Q4 linear-block session.

use crate::q4_linear_block_session_contract::*;
use libloading::Library;
use sha2::{Digest, Sha256};
use std::fmt;
use std::fs::File;
use std::io::Read;
use std::mem::ManuallyDrop;
use std::path::{Path, PathBuf};
use std::slice;

pub const Q4_LINEAR_BLOCK_SESSION_MODULE_ID: &str = "lokai.backend.cuda.q4_linear_block_session.v1";
const ENTRYPOINT: &[u8] = b"lokai_cuda_q4_linear_block_session_component_v1\0";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Q4LinearBlockSessionComponentInspection {
    pub artifact_path: PathBuf,
    pub artifact_sha256: String,
    pub module_id: String,
    pub abi_version: u32,
    pub capability_flags: u64,
}

#[derive(Debug)]
pub enum Q4LinearBlockSessionLoadError {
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

impl fmt::Display for Q4LinearBlockSessionLoadError {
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

impl std::error::Error for Q4LinearBlockSessionLoadError {}

pub struct LoadedQ4LinearBlockSessionComponent {
    create: Q4LinearBlockSessionCreateFnV1,
    execute: Q4LinearBlockSessionExecuteFnV1,
    destroy: Q4LinearBlockSessionDestroyFnV1,
    inspection: Q4LinearBlockSessionComponentInspection,
    _library: ManuallyDrop<Library>,
}

impl LoadedQ4LinearBlockSessionComponent {
    pub fn inspection(&self) -> &Q4LinearBlockSessionComponentInspection {
        &self.inspection
    }

    /// The returned session is valid while this process-pinned component is loaded.
    pub unsafe fn create_session(
        &'static self,
        request: &Q4LinearBlockSessionCreateV1,
    ) -> Result<OwnedQ4LinearBlockSession, Q4LinearBlockSessionLoadError> {
        let mut handle = std::ptr::null_mut();
        let status = unsafe { (self.create)(request, &mut handle) };
        if status != Q4_LINEAR_BLOCK_SESSION_STATUS_OK {
            return Err(Q4LinearBlockSessionLoadError::SessionCreateFailed(status));
        }
        if handle.is_null() {
            return Err(Q4LinearBlockSessionLoadError::SessionCreateReturnedNull);
        }
        Ok(OwnedQ4LinearBlockSession {
            handle,
            execute: self.execute,
            destroy: self.destroy,
        })
    }
}

pub struct OwnedQ4LinearBlockSession {
    handle: Q4LinearBlockSessionHandleV1,
    execute: Q4LinearBlockSessionExecuteFnV1,
    destroy: Q4LinearBlockSessionDestroyFnV1,
}

// The model worker moves this handle only after its CUDA/session leases are fenced.
unsafe impl Send for OwnedQ4LinearBlockSession {}

impl OwnedQ4LinearBlockSession {
    pub fn raw_handle_address(&self) -> u64 {
        self.handle as usize as u64
    }

    pub unsafe fn execute(
        &mut self,
        request: &Q4LinearBlockSessionExecuteV1,
    ) -> Result<Q4LinearBlockSessionResultV1, Q4LinearBlockSessionLoadError> {
        let mut result = Q4LinearBlockSessionResultV1::empty();
        let status = unsafe { (self.execute)(self.handle, request, &mut result) };
        if status != result.status {
            return Err(Q4LinearBlockSessionLoadError::ExecutionStatusMismatch {
                returned: status,
                receipted: result.status,
            });
        }
        if !result.is_well_formed() {
            return Err(Q4LinearBlockSessionLoadError::InvalidExecutionResult);
        }
        if status != Q4_LINEAR_BLOCK_SESSION_STATUS_OK {
            return Err(Q4LinearBlockSessionLoadError::ExecutionFailed(status));
        }
        Ok(result)
    }
}

impl Drop for OwnedQ4LinearBlockSession {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { (self.destroy)(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

pub fn load_q4_linear_block_session_component(
    artifact_path: impl AsRef<Path>,
    expected_sha256: &str,
) -> Result<LoadedQ4LinearBlockSessionComponent, Q4LinearBlockSessionLoadError> {
    let expected = expected_sha256.trim().to_ascii_lowercase();
    if expected.len() != 64 || !expected.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(Q4LinearBlockSessionLoadError::InvalidExpectedSha256);
    }
    let artifact_path = artifact_path.as_ref();
    if !artifact_path.is_absolute() {
        return Err(Q4LinearBlockSessionLoadError::ArtifactPathNotAbsolute);
    }
    if !artifact_path.is_file() {
        return Err(Q4LinearBlockSessionLoadError::ArtifactNotFile(
            artifact_path.to_path_buf(),
        ));
    }
    let actual = sha256_file(artifact_path)?;
    if actual != expected {
        return Err(Q4LinearBlockSessionLoadError::ArtifactSha256Mismatch { expected, actual });
    }
    let library = unsafe { Library::new(artifact_path) }
        .map_err(|error| Q4LinearBlockSessionLoadError::DynamicLoad(error.to_string()))?;
    let entrypoint = unsafe {
        library
            .get::<Q4LinearBlockSessionComponentEntrypointV1>(ENTRYPOINT)
            .map_err(|error| Q4LinearBlockSessionLoadError::EntrypointMissing(error.to_string()))?
    };
    let component_pointer = unsafe { entrypoint(Q4_LINEAR_BLOCK_SESSION_ABI_V1) };
    let component = unsafe { component_pointer.as_ref() }
        .ok_or(Q4LinearBlockSessionLoadError::EntrypointRejectedAbi)?;
    if !component.is_well_formed() {
        return Err(Q4LinearBlockSessionLoadError::InvalidComponentContract);
    }
    let module_id = unsafe {
        slice::from_raw_parts(
            component.module_id_ptr,
            usize::try_from(component.module_id_len)
                .map_err(|_| Q4LinearBlockSessionLoadError::InvalidModuleId)?,
        )
    };
    let module_id = std::str::from_utf8(module_id)
        .map_err(|_| Q4LinearBlockSessionLoadError::InvalidModuleId)?
        .to_owned();
    if module_id != Q4_LINEAR_BLOCK_SESSION_MODULE_ID {
        return Err(Q4LinearBlockSessionLoadError::InvalidModuleId);
    }
    Ok(LoadedQ4LinearBlockSessionComponent {
        create: component
            .create_session
            .ok_or(Q4LinearBlockSessionLoadError::InvalidComponentContract)?,
        execute: component
            .execute_session
            .ok_or(Q4LinearBlockSessionLoadError::InvalidComponentContract)?,
        destroy: component
            .destroy_session
            .ok_or(Q4LinearBlockSessionLoadError::InvalidComponentContract)?,
        inspection: Q4LinearBlockSessionComponentInspection {
            artifact_path: artifact_path.to_path_buf(),
            artifact_sha256: actual,
            module_id,
            abi_version: component.abi_version,
            capability_flags: component.capability_flags,
        },
        _library: ManuallyDrop::new(library),
    })
}

fn sha256_file(path: &Path) -> Result<String, Q4LinearBlockSessionLoadError> {
    let mut file = File::open(path).map_err(Q4LinearBlockSessionLoadError::ArtifactRead)?;
    let mut digest = Sha256::new();
    let mut buffer = [0u8; 1024 * 1024];
    loop {
        let count = file
            .read(&mut buffer)
            .map_err(Q4LinearBlockSessionLoadError::ArtifactRead)?;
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
            load_q4_linear_block_session_component("relative.so", "invalid"),
            Err(Q4LinearBlockSessionLoadError::InvalidExpectedSha256)
        ));
        assert!(matches!(
            load_q4_linear_block_session_component("relative.so", &"0".repeat(64)),
            Err(Q4LinearBlockSessionLoadError::ArtifactPathNotAbsolute)
        ));
    }
}
