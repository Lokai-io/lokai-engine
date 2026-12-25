//! Hash-first loader for the packed-QKV noncausal attention component.

use crate::noncausal_attention_component_contract::*;
use libloading::Library;
use sha2::{Digest, Sha256};
use std::fmt;
use std::fs::File;
use std::io::Read;
use std::mem::ManuallyDrop;
use std::path::{Path, PathBuf};
use std::slice;

pub const NONCAUSAL_ATTENTION_MODULE_ID: &str = "lokai.backend.cuda.noncausal_attention.v1";
const ENTRYPOINT: &[u8] = b"lokai_cuda_noncausal_attention_component_v1\0";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NoncausalAttentionComponentInspection {
    pub artifact_path: PathBuf,
    pub artifact_sha256: String,
    pub module_id: String,
    pub abi_version: u32,
    pub capability_flags: u64,
}

#[derive(Debug)]
pub enum NoncausalAttentionLoadError {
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

impl fmt::Display for NoncausalAttentionLoadError {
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

impl std::error::Error for NoncausalAttentionLoadError {}

pub struct LoadedNoncausalAttentionComponent {
    create: NoncausalAttentionCreateFnV1,
    execute: NoncausalAttentionExecuteFnV1,
    destroy: NoncausalAttentionDestroyFnV1,
    inspection: NoncausalAttentionComponentInspection,
    _library: ManuallyDrop<Library>,
}

impl LoadedNoncausalAttentionComponent {
    pub fn inspection(&self) -> &NoncausalAttentionComponentInspection {
        &self.inspection
    }

    /// The returned session is valid while this process-pinned component remains loaded.
    pub unsafe fn create_session(
        &'static self,
        request: &NoncausalAttentionSessionCreateV1,
    ) -> Result<OwnedNoncausalAttentionSession, NoncausalAttentionLoadError> {
        let mut handle = std::ptr::null_mut();
        let status = unsafe { (self.create)(request, &mut handle) };
        if status != NONCAUSAL_ATTENTION_STATUS_OK {
            return Err(NoncausalAttentionLoadError::SessionCreateFailed(status));
        }
        if handle.is_null() {
            return Err(NoncausalAttentionLoadError::SessionCreateReturnedNull);
        }
        Ok(OwnedNoncausalAttentionSession {
            handle,
            execute: self.execute,
            destroy: self.destroy,
        })
    }
}

pub struct OwnedNoncausalAttentionSession {
    handle: NoncausalAttentionSessionHandleV1,
    execute: NoncausalAttentionExecuteFnV1,
    destroy: NoncausalAttentionDestroyFnV1,
}

unsafe impl Send for OwnedNoncausalAttentionSession {}

impl OwnedNoncausalAttentionSession {
    pub unsafe fn execute(
        &mut self,
        request: &NoncausalAttentionExecuteV1,
    ) -> Result<NoncausalAttentionResultV1, NoncausalAttentionLoadError> {
        let mut result = NoncausalAttentionResultV1::empty();
        let status = unsafe { (self.execute)(self.handle, request, &mut result) };
        if status != result.status {
            return Err(NoncausalAttentionLoadError::ExecutionStatusMismatch {
                returned: status,
                receipted: result.status,
            });
        }
        if !result.is_well_formed() {
            return Err(NoncausalAttentionLoadError::InvalidExecutionResult);
        }
        if status != NONCAUSAL_ATTENTION_STATUS_OK {
            return Err(NoncausalAttentionLoadError::ExecutionFailed(status));
        }
        Ok(result)
    }
}

impl Drop for OwnedNoncausalAttentionSession {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { (self.destroy)(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

pub fn load_noncausal_attention_component(
    artifact_path: impl AsRef<Path>,
    expected_sha256: &str,
) -> Result<LoadedNoncausalAttentionComponent, NoncausalAttentionLoadError> {
    let expected = expected_sha256.trim().to_ascii_lowercase();
    if expected.len() != 64 || !expected.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(NoncausalAttentionLoadError::InvalidExpectedSha256);
    }
    let artifact_path = artifact_path.as_ref();
    if !artifact_path.is_absolute() {
        return Err(NoncausalAttentionLoadError::ArtifactPathNotAbsolute);
    }
    if !artifact_path.is_file() {
        return Err(NoncausalAttentionLoadError::ArtifactNotFile(
            artifact_path.to_path_buf(),
        ));
    }
    let actual = sha256_file(artifact_path)?;
    if actual != expected {
        return Err(NoncausalAttentionLoadError::ArtifactSha256Mismatch { expected, actual });
    }
    let library = unsafe { Library::new(artifact_path) }
        .map_err(|error| NoncausalAttentionLoadError::DynamicLoad(error.to_string()))?;
    let entrypoint = unsafe {
        library
            .get::<NoncausalAttentionComponentEntrypointV1>(ENTRYPOINT)
            .map_err(|error| NoncausalAttentionLoadError::EntrypointMissing(error.to_string()))?
    };
    let component_pointer = unsafe { entrypoint(NONCAUSAL_ATTENTION_ABI_V1) };
    let component = unsafe { component_pointer.as_ref() }
        .ok_or(NoncausalAttentionLoadError::EntrypointRejectedAbi)?;
    if !component.is_well_formed() {
        return Err(NoncausalAttentionLoadError::InvalidComponentContract);
    }
    let module_id = unsafe {
        slice::from_raw_parts(
            component.module_id_ptr,
            usize::try_from(component.module_id_len)
                .map_err(|_| NoncausalAttentionLoadError::InvalidModuleId)?,
        )
    };
    let module_id = std::str::from_utf8(module_id)
        .map_err(|_| NoncausalAttentionLoadError::InvalidModuleId)?
        .to_owned();
    if module_id != NONCAUSAL_ATTENTION_MODULE_ID {
        return Err(NoncausalAttentionLoadError::InvalidModuleId);
    }
    Ok(LoadedNoncausalAttentionComponent {
        create: component
            .create_session
            .ok_or(NoncausalAttentionLoadError::InvalidComponentContract)?,
        execute: component
            .execute
            .ok_or(NoncausalAttentionLoadError::InvalidComponentContract)?,
        destroy: component
            .destroy_session
            .ok_or(NoncausalAttentionLoadError::InvalidComponentContract)?,
        inspection: NoncausalAttentionComponentInspection {
            artifact_path: artifact_path.to_path_buf(),
            artifact_sha256: actual,
            module_id,
            abi_version: component.abi_version,
            capability_flags: component.capability_flags,
        },
        _library: ManuallyDrop::new(library),
    })
}

fn sha256_file(path: &Path) -> Result<String, NoncausalAttentionLoadError> {
    let mut file = File::open(path).map_err(NoncausalAttentionLoadError::ArtifactRead)?;
    let mut digest = Sha256::new();
    let mut buffer = [0u8; 1024 * 1024];
    loop {
        let count = file
            .read(&mut buffer)
            .map_err(NoncausalAttentionLoadError::ArtifactRead)?;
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
    fn rejects_malformed_sha_before_io() {
        assert!(matches!(
            load_noncausal_attention_component("relative.so", "no"),
            Err(NoncausalAttentionLoadError::InvalidExpectedSha256)
        ));
    }
}
