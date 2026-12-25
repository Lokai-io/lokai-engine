//! Hash-first loader for the private Q4 whole-token body component.

use crate::q4_token_body_contract::*;
use libloading::Library;
use sha2::{Digest, Sha256};
use std::fmt;
use std::fs::File;
use std::io::Read;
use std::mem::ManuallyDrop;
use std::path::{Path, PathBuf};
use std::slice;

pub const Q4_TOKEN_BODY_MODULE_ID: &str = "lokai.backend.cuda.q4_token_body.v1";
const ENTRYPOINT: &[u8] = b"lokai_cuda_q4_token_body_component_v1\0";
const MULTIMODAL_ENTRYPOINT: &[u8] = b"lokai_cuda_q4_token_body_execute_v2\0";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Q4TokenBodyComponentInspection {
    pub artifact_path: PathBuf,
    pub artifact_sha256: String,
    pub module_id: String,
    pub abi_version: u32,
    pub capability_flags: u64,
}

#[derive(Debug)]
pub enum Q4TokenBodyLoadError {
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
    ExecutionStatusMismatch { returned: i32, receipted: i32 },
    ExecutionFailed(i32),
    InvalidExecutionResult,
}

impl fmt::Display for Q4TokenBodyLoadError {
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

impl std::error::Error for Q4TokenBodyLoadError {}

pub struct LoadedQ4TokenBodyComponent {
    execute: Q4TokenBodyExecuteV1,
    execute_multimodal: Option<Q4TokenBodyExecuteV2>,
    inspection: Q4TokenBodyComponentInspection,
    _library: ManuallyDrop<Library>,
}

impl LoadedQ4TokenBodyComponent {
    pub fn inspection(&self) -> &Q4TokenBodyComponentInspection {
        &self.inspection
    }

    pub unsafe fn execute(
        &self,
        call: &Q4TokenBodyExecuteCallV1,
    ) -> Result<Q4TokenBodyComponentResultV1, Q4TokenBodyLoadError> {
        let mut result = Q4TokenBodyComponentResultV1::empty(1);
        let status = unsafe { (self.execute)(call, &mut result) };
        if status != result.status {
            return Err(Q4TokenBodyLoadError::ExecutionStatusMismatch {
                returned: status,
                receipted: result.status,
            });
        }
        if !result.is_well_formed(1) {
            return Err(Q4TokenBodyLoadError::InvalidExecutionResult);
        }
        if status != Q4_TOKEN_BODY_COMPONENT_STATUS_OK {
            return Err(Q4TokenBodyLoadError::ExecutionFailed(status));
        }
        Ok(result)
    }

    pub fn supports_multimodal(&self) -> bool {
        self.execute_multimodal.is_some()
    }

    pub unsafe fn execute_multimodal(
        &self,
        call: &Q4TokenBodyExecuteCallV2,
    ) -> Result<Q4TokenBodyComponentResultV1, Q4TokenBodyLoadError> {
        let execute = self.execute_multimodal.ok_or_else(|| {
            Q4TokenBodyLoadError::EntrypointMissing("lokai_cuda_q4_token_body_execute_v2".into())
        })?;
        let mut result = Q4TokenBodyComponentResultV1::empty(1);
        let status = unsafe { execute(call, &mut result) };
        if status != result.status {
            return Err(Q4TokenBodyLoadError::ExecutionStatusMismatch {
                returned: status,
                receipted: result.status,
            });
        }
        if !result.is_well_formed(1) {
            return Err(Q4TokenBodyLoadError::InvalidExecutionResult);
        }
        if status != Q4_TOKEN_BODY_COMPONENT_STATUS_OK {
            return Err(Q4TokenBodyLoadError::ExecutionFailed(status));
        }
        Ok(result)
    }
}

pub fn load_q4_token_body_component(
    artifact_path: impl AsRef<Path>,
    expected_sha256: &str,
) -> Result<LoadedQ4TokenBodyComponent, Q4TokenBodyLoadError> {
    let expected = expected_sha256.trim().to_ascii_lowercase();
    if expected.len() != 64 || !expected.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(Q4TokenBodyLoadError::InvalidExpectedSha256);
    }
    let artifact_path = artifact_path.as_ref();
    if !artifact_path.is_absolute() {
        return Err(Q4TokenBodyLoadError::ArtifactPathNotAbsolute);
    }
    if !artifact_path.is_file() {
        return Err(Q4TokenBodyLoadError::ArtifactNotFile(
            artifact_path.to_path_buf(),
        ));
    }
    let actual = sha256_file(artifact_path)?;
    if actual != expected {
        return Err(Q4TokenBodyLoadError::ArtifactSha256Mismatch { expected, actual });
    }
    let library = unsafe { Library::new(artifact_path) }
        .map_err(|error| Q4TokenBodyLoadError::DynamicLoad(error.to_string()))?;
    let entrypoint = unsafe {
        library
            .get::<Q4TokenBodyComponentEntrypointV1>(ENTRYPOINT)
            .map_err(|error| Q4TokenBodyLoadError::EntrypointMissing(error.to_string()))?
    };
    let component = unsafe { entrypoint(Q4_TOKEN_BODY_COMPONENT_ABI_V1).as_ref() }
        .ok_or(Q4TokenBodyLoadError::EntrypointRejectedAbi)?;
    if !component.is_well_formed() {
        return Err(Q4TokenBodyLoadError::InvalidComponentContract);
    }
    let execute_multimodal = unsafe {
        library
            .get::<Q4TokenBodyExecuteV2>(MULTIMODAL_ENTRYPOINT)
            .ok()
            .map(|symbol| *symbol)
    };
    let module_id = unsafe {
        slice::from_raw_parts(
            component.module_id_ptr,
            usize::try_from(component.module_id_len)
                .map_err(|_| Q4TokenBodyLoadError::InvalidModuleId)?,
        )
    };
    let module_id = std::str::from_utf8(module_id)
        .map_err(|_| Q4TokenBodyLoadError::InvalidModuleId)?
        .to_owned();
    if module_id != Q4_TOKEN_BODY_MODULE_ID {
        return Err(Q4TokenBodyLoadError::InvalidModuleId);
    }
    Ok(LoadedQ4TokenBodyComponent {
        execute: component
            .execute
            .ok_or(Q4TokenBodyLoadError::InvalidComponentContract)?,
        execute_multimodal,
        inspection: Q4TokenBodyComponentInspection {
            artifact_path: artifact_path.to_path_buf(),
            artifact_sha256: actual,
            module_id,
            abi_version: component.abi_version,
            capability_flags: component.capability_flags,
        },
        _library: ManuallyDrop::new(library),
    })
}

fn sha256_file(path: &Path) -> Result<String, Q4TokenBodyLoadError> {
    let mut file = File::open(path).map_err(Q4TokenBodyLoadError::ArtifactRead)?;
    let mut digest = Sha256::new();
    let mut buffer = [0u8; 1024 * 1024];
    loop {
        let count = file
            .read(&mut buffer)
            .map_err(Q4TokenBodyLoadError::ArtifactRead)?;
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
            load_q4_token_body_component("relative.so", "invalid"),
            Err(Q4TokenBodyLoadError::InvalidExpectedSha256)
        ));
        assert!(matches!(
            load_q4_token_body_component("relative.so", &"0".repeat(64)),
            Err(Q4TokenBodyLoadError::ArtifactPathNotAbsolute)
        ));
    }
}
