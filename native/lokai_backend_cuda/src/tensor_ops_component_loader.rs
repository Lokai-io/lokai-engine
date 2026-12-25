//! Hash-first loader for the same-stream CUDA tensor-ops component.

use crate::tensor_ops_component_contract::*;
use libloading::Library;
use sha2::{Digest, Sha256};
use std::fmt;
use std::fs::File;
use std::io::Read;
use std::mem::ManuallyDrop;
use std::path::{Path, PathBuf};
use std::slice;

pub const TENSOR_OPS_MODULE_ID: &str = "lokai.backend.cuda.tensor_ops.v1";
const ENTRYPOINT: &[u8] = b"lokai_cuda_tensor_ops_component_v1\0";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorOpsComponentInspection {
    pub artifact_path: PathBuf,
    pub artifact_sha256: String,
    pub module_id: String,
    pub abi_version: u32,
    pub capability_flags: u64,
}

#[derive(Debug)]
pub enum TensorOpsLoadError {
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

impl fmt::Display for TensorOpsLoadError {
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

impl std::error::Error for TensorOpsLoadError {}

pub struct LoadedTensorOpsComponent {
    create: TensorOpsCreateFnV1,
    execute: TensorOpsExecuteFnV1,
    destroy: TensorOpsDestroyFnV1,
    inspection: TensorOpsComponentInspection,
    _library: ManuallyDrop<Library>,
}

impl LoadedTensorOpsComponent {
    pub fn inspection(&self) -> &TensorOpsComponentInspection {
        &self.inspection
    }

    /// The returned session is valid while this process-pinned component remains loaded.
    pub unsafe fn create_session(
        &'static self,
        request: &TensorOpsSessionCreateV1,
    ) -> Result<OwnedTensorOpsSession, TensorOpsLoadError> {
        let mut handle = std::ptr::null_mut();
        let status = unsafe { (self.create)(request, &mut handle) };
        if status != TENSOR_OPS_STATUS_OK {
            return Err(TensorOpsLoadError::SessionCreateFailed(status));
        }
        if handle.is_null() {
            return Err(TensorOpsLoadError::SessionCreateReturnedNull);
        }
        Ok(OwnedTensorOpsSession {
            handle,
            execute: self.execute,
            destroy: self.destroy,
        })
    }
}

pub struct OwnedTensorOpsSession {
    handle: TensorOpsSessionHandleV1,
    execute: TensorOpsExecuteFnV1,
    destroy: TensorOpsDestroyFnV1,
}

unsafe impl Send for OwnedTensorOpsSession {}

impl OwnedTensorOpsSession {
    pub unsafe fn execute(
        &mut self,
        request: &TensorOpsExecuteV1,
    ) -> Result<TensorOpsResultV1, TensorOpsLoadError> {
        let mut result = TensorOpsResultV1::empty();
        let status = unsafe { (self.execute)(self.handle, request, &mut result) };
        if status != result.status {
            return Err(TensorOpsLoadError::ExecutionStatusMismatch {
                returned: status,
                receipted: result.status,
            });
        }
        if !result.is_well_formed() {
            return Err(TensorOpsLoadError::InvalidExecutionResult);
        }
        if status != TENSOR_OPS_STATUS_OK {
            return Err(TensorOpsLoadError::ExecutionFailed(status));
        }
        Ok(result)
    }
}

impl Drop for OwnedTensorOpsSession {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { (self.destroy)(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

pub fn load_tensor_ops_component(
    artifact_path: impl AsRef<Path>,
    expected_sha256: &str,
) -> Result<LoadedTensorOpsComponent, TensorOpsLoadError> {
    let expected = expected_sha256.trim().to_ascii_lowercase();
    if expected.len() != 64 || !expected.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(TensorOpsLoadError::InvalidExpectedSha256);
    }
    let artifact_path = artifact_path.as_ref();
    if !artifact_path.is_absolute() {
        return Err(TensorOpsLoadError::ArtifactPathNotAbsolute);
    }
    if !artifact_path.is_file() {
        return Err(TensorOpsLoadError::ArtifactNotFile(
            artifact_path.to_path_buf(),
        ));
    }
    let actual = sha256_file(artifact_path)?;
    if actual != expected {
        return Err(TensorOpsLoadError::ArtifactSha256Mismatch { expected, actual });
    }
    let library = unsafe { Library::new(artifact_path) }
        .map_err(|error| TensorOpsLoadError::DynamicLoad(error.to_string()))?;
    let entrypoint = unsafe {
        library
            .get::<TensorOpsComponentEntrypointV1>(ENTRYPOINT)
            .map_err(|error| TensorOpsLoadError::EntrypointMissing(error.to_string()))?
    };
    let component_pointer = unsafe { entrypoint(TENSOR_OPS_ABI_V1) };
    let component =
        unsafe { component_pointer.as_ref() }.ok_or(TensorOpsLoadError::EntrypointRejectedAbi)?;
    if !component.is_well_formed() {
        return Err(TensorOpsLoadError::InvalidComponentContract);
    }
    let module_id = unsafe {
        slice::from_raw_parts(
            component.module_id_ptr,
            usize::try_from(component.module_id_len)
                .map_err(|_| TensorOpsLoadError::InvalidModuleId)?,
        )
    };
    let module_id = std::str::from_utf8(module_id)
        .map_err(|_| TensorOpsLoadError::InvalidModuleId)?
        .to_owned();
    if module_id != TENSOR_OPS_MODULE_ID {
        return Err(TensorOpsLoadError::InvalidModuleId);
    }
    Ok(LoadedTensorOpsComponent {
        create: component
            .create_session
            .ok_or(TensorOpsLoadError::InvalidComponentContract)?,
        execute: component
            .execute
            .ok_or(TensorOpsLoadError::InvalidComponentContract)?,
        destroy: component
            .destroy_session
            .ok_or(TensorOpsLoadError::InvalidComponentContract)?,
        inspection: TensorOpsComponentInspection {
            artifact_path: artifact_path.to_path_buf(),
            artifact_sha256: actual,
            module_id,
            abi_version: component.abi_version,
            capability_flags: component.capability_flags,
        },
        _library: ManuallyDrop::new(library),
    })
}

fn sha256_file(path: &Path) -> Result<String, TensorOpsLoadError> {
    let mut file = File::open(path).map_err(TensorOpsLoadError::ArtifactRead)?;
    let mut digest = Sha256::new();
    let mut buffer = [0u8; 1024 * 1024];
    loop {
        let count = file
            .read(&mut buffer)
            .map_err(TensorOpsLoadError::ArtifactRead)?;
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
            load_tensor_ops_component("relative.so", "no"),
            Err(TensorOpsLoadError::InvalidExpectedSha256)
        ));
    }
}
