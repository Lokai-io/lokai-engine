//! Hash-first loader for the persistent private Q4 block-tail session.

use crate::q4_block_tail_session_contract::*;
use libloading::Library;
use sha2::{Digest, Sha256};
use std::fmt;
use std::fs::File;
use std::io::Read;
use std::mem::ManuallyDrop;
use std::path::{Path, PathBuf};
use std::slice;

pub const Q4_BLOCK_TAIL_SESSION_MODULE_ID: &str = "lokai.backend.cuda.q4_block_tail_session.v1";
const ENTRYPOINT: &[u8] = b"lokai_cuda_q4_block_tail_session_component_v1\0";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Q4BlockTailSessionComponentInspection {
    pub artifact_path: PathBuf,
    pub artifact_sha256: String,
    pub module_id: String,
    pub abi_version: u32,
    pub capability_flags: u64,
}

#[derive(Debug)]
pub enum Q4BlockTailSessionLoadError {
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

impl fmt::Display for Q4BlockTailSessionLoadError {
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

impl std::error::Error for Q4BlockTailSessionLoadError {}

pub struct LoadedQ4BlockTailSessionComponent {
    create: Q4BlockTailSessionCreateFnV1,
    execute: Q4BlockTailSessionExecuteFnV1,
    destroy: Q4BlockTailSessionDestroyFnV1,
    inspection: Q4BlockTailSessionComponentInspection,
    _library: ManuallyDrop<Library>,
}

impl LoadedQ4BlockTailSessionComponent {
    pub fn inspection(&self) -> &Q4BlockTailSessionComponentInspection {
        &self.inspection
    }

    /// The returned session is valid while this process-pinned component is loaded.
    pub unsafe fn create_session(
        &'static self,
        request: &Q4BlockTailSessionCreateV1,
    ) -> Result<OwnedQ4BlockTailSession, Q4BlockTailSessionLoadError> {
        let mut handle = std::ptr::null_mut();
        let status = unsafe { (self.create)(request, &mut handle) };
        if status != Q4_BLOCK_TAIL_SESSION_STATUS_OK {
            return Err(Q4BlockTailSessionLoadError::SessionCreateFailed(status));
        }
        if handle.is_null() {
            return Err(Q4BlockTailSessionLoadError::SessionCreateReturnedNull);
        }
        Ok(OwnedQ4BlockTailSession {
            handle,
            execute: self.execute,
            destroy: self.destroy,
        })
    }
}

pub struct OwnedQ4BlockTailSession {
    handle: Q4BlockTailSessionHandleV1,
    execute: Q4BlockTailSessionExecuteFnV1,
    destroy: Q4BlockTailSessionDestroyFnV1,
}

// The model worker moves this handle only after its CUDA/session leases are fenced.
unsafe impl Send for OwnedQ4BlockTailSession {}

impl OwnedQ4BlockTailSession {
    pub unsafe fn execute(
        &mut self,
        request: &Q4BlockTailSessionExecuteV1,
    ) -> Result<Q4BlockTailSessionResultV1, Q4BlockTailSessionLoadError> {
        let mut result = Q4BlockTailSessionResultV1::empty();
        let status = unsafe { (self.execute)(self.handle, request, &mut result) };
        if status != result.status {
            return Err(Q4BlockTailSessionLoadError::ExecutionStatusMismatch {
                returned: status,
                receipted: result.status,
            });
        }
        if !result.is_well_formed() {
            return Err(Q4BlockTailSessionLoadError::InvalidExecutionResult);
        }
        if status != Q4_BLOCK_TAIL_SESSION_STATUS_OK {
            return Err(Q4BlockTailSessionLoadError::ExecutionFailed(status));
        }
        Ok(result)
    }
}

impl Drop for OwnedQ4BlockTailSession {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { (self.destroy)(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

pub fn load_q4_block_tail_session_component(
    artifact_path: impl AsRef<Path>,
    expected_sha256: &str,
) -> Result<LoadedQ4BlockTailSessionComponent, Q4BlockTailSessionLoadError> {
    let expected = expected_sha256.trim().to_ascii_lowercase();
    if expected.len() != 64 || !expected.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(Q4BlockTailSessionLoadError::InvalidExpectedSha256);
    }
    let artifact_path = artifact_path.as_ref();
    if !artifact_path.is_absolute() {
        return Err(Q4BlockTailSessionLoadError::ArtifactPathNotAbsolute);
    }
    if !artifact_path.is_file() {
        return Err(Q4BlockTailSessionLoadError::ArtifactNotFile(
            artifact_path.to_path_buf(),
        ));
    }
    let actual = sha256_file(artifact_path)?;
    if actual != expected {
        return Err(Q4BlockTailSessionLoadError::ArtifactSha256Mismatch { expected, actual });
    }
    let library = unsafe { Library::new(artifact_path) }
        .map_err(|error| Q4BlockTailSessionLoadError::DynamicLoad(error.to_string()))?;
    let entrypoint = unsafe {
        library
            .get::<Q4BlockTailSessionComponentEntrypointV1>(ENTRYPOINT)
            .map_err(|error| Q4BlockTailSessionLoadError::EntrypointMissing(error.to_string()))?
    };
    let component_pointer = unsafe { entrypoint(Q4_BLOCK_TAIL_SESSION_ABI_V1) };
    let component = unsafe { component_pointer.as_ref() }
        .ok_or(Q4BlockTailSessionLoadError::EntrypointRejectedAbi)?;
    if !component.is_well_formed() {
        return Err(Q4BlockTailSessionLoadError::InvalidComponentContract);
    }
    let module_id = unsafe {
        slice::from_raw_parts(
            component.module_id_ptr,
            usize::try_from(component.module_id_len)
                .map_err(|_| Q4BlockTailSessionLoadError::InvalidModuleId)?,
        )
    };
    let module_id = std::str::from_utf8(module_id)
        .map_err(|_| Q4BlockTailSessionLoadError::InvalidModuleId)?
        .to_owned();
    if module_id != Q4_BLOCK_TAIL_SESSION_MODULE_ID {
        return Err(Q4BlockTailSessionLoadError::InvalidModuleId);
    }
    Ok(LoadedQ4BlockTailSessionComponent {
        create: component
            .create_session
            .ok_or(Q4BlockTailSessionLoadError::InvalidComponentContract)?,
        execute: component
            .execute_session
            .ok_or(Q4BlockTailSessionLoadError::InvalidComponentContract)?,
        destroy: component
            .destroy_session
            .ok_or(Q4BlockTailSessionLoadError::InvalidComponentContract)?,
        inspection: Q4BlockTailSessionComponentInspection {
            artifact_path: artifact_path.to_path_buf(),
            artifact_sha256: actual,
            module_id,
            abi_version: component.abi_version,
            capability_flags: component.capability_flags,
        },
        _library: ManuallyDrop::new(library),
    })
}

fn sha256_file(path: &Path) -> Result<String, Q4BlockTailSessionLoadError> {
    let mut file = File::open(path).map_err(Q4BlockTailSessionLoadError::ArtifactRead)?;
    let mut digest = Sha256::new();
    let mut buffer = [0u8; 1024 * 1024];
    loop {
        let count = file
            .read(&mut buffer)
            .map_err(Q4BlockTailSessionLoadError::ArtifactRead)?;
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
            load_q4_block_tail_session_component("relative.so", "invalid"),
            Err(Q4BlockTailSessionLoadError::InvalidExpectedSha256)
        ));
        assert!(matches!(
            load_q4_block_tail_session_component("relative.so", &"0".repeat(64)),
            Err(Q4BlockTailSessionLoadError::ArtifactPathNotAbsolute)
        ));
    }
}
