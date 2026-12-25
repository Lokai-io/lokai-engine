//! Hash-first loader for the persistent private Q4 full-attention block session.

use crate::q4_full_block_session_contract::*;
use libloading::Library;
use sha2::{Digest, Sha256};
use std::fmt;
use std::fs::File;
use std::io::Read;
use std::mem::ManuallyDrop;
use std::path::{Path, PathBuf};
use std::slice;

pub const Q4_FULL_BLOCK_SESSION_MODULE_ID: &str = "lokai.backend.cuda.q4_full_block_session.v1";
const ENTRYPOINT: &[u8] = b"lokai_cuda_q4_full_block_session_component_v1\0";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Q4FullBlockSessionComponentInspection {
    pub artifact_path: PathBuf,
    pub artifact_sha256: String,
    pub module_id: String,
    pub abi_version: u32,
    pub capability_flags: u64,
}

#[derive(Debug)]
pub enum Q4FullBlockSessionLoadError {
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

impl fmt::Display for Q4FullBlockSessionLoadError {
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

impl std::error::Error for Q4FullBlockSessionLoadError {}

pub struct LoadedQ4FullBlockSessionComponent {
    create: Q4FullBlockSessionCreateFnV1,
    execute: Q4FullBlockSessionExecuteFnV1,
    destroy: Q4FullBlockSessionDestroyFnV1,
    inspection: Q4FullBlockSessionComponentInspection,
    _library: ManuallyDrop<Library>,
}

impl LoadedQ4FullBlockSessionComponent {
    pub fn inspection(&self) -> &Q4FullBlockSessionComponentInspection {
        &self.inspection
    }

    pub unsafe fn create_session(
        &'static self,
        request: &Q4FullBlockSessionCreateV1,
    ) -> Result<OwnedQ4FullBlockSession, Q4FullBlockSessionLoadError> {
        if request.kv_dtype() == crate::kv_cache_dtype::KvCacheDtype::Bf16
            && self.inspection.capability_flags & Q4_FULL_BLOCK_SESSION_CAP_PRIMARY_BF16_KV == 0
        {
            return Err(Q4FullBlockSessionLoadError::SessionCreateFailed(
                Q4_FULL_BLOCK_SESSION_STATUS_NOT_APPLICABLE,
            ));
        }
        let mut handle = std::ptr::null_mut();
        let status = unsafe { (self.create)(request, &mut handle) };
        if status != Q4_FULL_BLOCK_SESSION_STATUS_OK {
            return Err(Q4FullBlockSessionLoadError::SessionCreateFailed(status));
        }
        if handle.is_null() {
            return Err(Q4FullBlockSessionLoadError::SessionCreateReturnedNull);
        }
        Ok(OwnedQ4FullBlockSession {
            handle,
            execute: self.execute,
            destroy: self.destroy,
        })
    }
}

pub struct OwnedQ4FullBlockSession {
    handle: Q4FullBlockSessionHandleV1,
    execute: Q4FullBlockSessionExecuteFnV1,
    destroy: Q4FullBlockSessionDestroyFnV1,
}

unsafe impl Send for OwnedQ4FullBlockSession {}

impl OwnedQ4FullBlockSession {
    pub fn raw_handle_address(&self) -> u64 {
        self.handle as usize as u64
    }

    pub unsafe fn execute(
        &mut self,
        request: &Q4FullBlockSessionExecuteV1,
    ) -> Result<Q4FullBlockSessionResultV1, Q4FullBlockSessionLoadError> {
        let mut result = Q4FullBlockSessionResultV1::empty();
        let status = unsafe { (self.execute)(self.handle, request, &mut result) };
        if status != result.status {
            return Err(Q4FullBlockSessionLoadError::ExecutionStatusMismatch {
                returned: status,
                receipted: result.status,
            });
        }
        if !result.is_well_formed() {
            return Err(Q4FullBlockSessionLoadError::InvalidExecutionResult);
        }
        if status != Q4_FULL_BLOCK_SESSION_STATUS_OK {
            return Err(Q4FullBlockSessionLoadError::ExecutionFailed(status));
        }
        Ok(result)
    }
}

impl Drop for OwnedQ4FullBlockSession {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { (self.destroy)(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

pub fn load_q4_full_block_session_component(
    artifact_path: impl AsRef<Path>,
    expected_sha256: &str,
) -> Result<LoadedQ4FullBlockSessionComponent, Q4FullBlockSessionLoadError> {
    let expected = expected_sha256.trim().to_ascii_lowercase();
    if expected.len() != 64 || !expected.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(Q4FullBlockSessionLoadError::InvalidExpectedSha256);
    }
    let artifact_path = artifact_path.as_ref();
    if !artifact_path.is_absolute() {
        return Err(Q4FullBlockSessionLoadError::ArtifactPathNotAbsolute);
    }
    if !artifact_path.is_file() {
        return Err(Q4FullBlockSessionLoadError::ArtifactNotFile(
            artifact_path.to_path_buf(),
        ));
    }
    let actual = sha256_file(artifact_path)?;
    if actual != expected {
        return Err(Q4FullBlockSessionLoadError::ArtifactSha256Mismatch { expected, actual });
    }
    let library = unsafe { Library::new(artifact_path) }
        .map_err(|error| Q4FullBlockSessionLoadError::DynamicLoad(error.to_string()))?;
    let entrypoint = unsafe {
        library
            .get::<Q4FullBlockSessionComponentEntrypointV1>(ENTRYPOINT)
            .map_err(|error| Q4FullBlockSessionLoadError::EntrypointMissing(error.to_string()))?
    };
    let component = unsafe { entrypoint(Q4_FULL_BLOCK_SESSION_ABI_V1).as_ref() }
        .ok_or(Q4FullBlockSessionLoadError::EntrypointRejectedAbi)?;
    if !component.is_well_formed() {
        return Err(Q4FullBlockSessionLoadError::InvalidComponentContract);
    }
    let module_id =
        unsafe { slice::from_raw_parts(component.module_id_ptr, component.module_id_len as usize) };
    let module_id =
        std::str::from_utf8(module_id).map_err(|_| Q4FullBlockSessionLoadError::InvalidModuleId)?;
    if module_id != Q4_FULL_BLOCK_SESSION_MODULE_ID {
        return Err(Q4FullBlockSessionLoadError::InvalidModuleId);
    }
    let create = component
        .create_session
        .ok_or(Q4FullBlockSessionLoadError::InvalidComponentContract)?;
    let execute = component
        .execute_session
        .ok_or(Q4FullBlockSessionLoadError::InvalidComponentContract)?;
    let destroy = component
        .destroy_session
        .ok_or(Q4FullBlockSessionLoadError::InvalidComponentContract)?;
    Ok(LoadedQ4FullBlockSessionComponent {
        create,
        execute,
        destroy,
        inspection: Q4FullBlockSessionComponentInspection {
            artifact_path: artifact_path.to_path_buf(),
            artifact_sha256: actual,
            module_id: module_id.to_string(),
            abi_version: component.abi_version,
            capability_flags: component.capability_flags,
        },
        _library: ManuallyDrop::new(library),
    })
}

fn sha256_file(path: &Path) -> Result<String, Q4FullBlockSessionLoadError> {
    let mut file = File::open(path).map_err(Q4FullBlockSessionLoadError::ArtifactRead)?;
    let mut digest = Sha256::new();
    let mut buffer = [0u8; 64 * 1024];
    loop {
        let read = file
            .read(&mut buffer)
            .map_err(Q4FullBlockSessionLoadError::ArtifactRead)?;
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
    fn relative_paths_and_invalid_digests_fail_before_loading() {
        assert!(matches!(
            load_q4_full_block_session_component("relative.so", "invalid"),
            Err(Q4FullBlockSessionLoadError::InvalidExpectedSha256)
        ));
        assert!(matches!(
            load_q4_full_block_session_component("relative.so", &"0".repeat(64)),
            Err(Q4FullBlockSessionLoadError::ArtifactPathNotAbsolute)
        ));
    }
}
