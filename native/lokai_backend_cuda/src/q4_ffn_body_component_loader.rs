//! Hash-first loader for the private Q4/Q8 CUDA FFN body component.

use crate::q4_ffn_body_contract::{
    Q4FfnBodyCallV1, Q4FfnBodyComponentEntrypointV1, Q4FfnBodyComponentResultV1,
    Q4FfnBodyExecuteV1, Q4_FFN_BODY_COMPONENT_ABI_V1, Q4_FFN_BODY_COMPONENT_STATUS_OK,
};
use libloading::Library;
use sha2::{Digest, Sha256};
use std::fmt;
use std::fs::File;
use std::io::Read;
use std::mem::ManuallyDrop;
use std::path::{Path, PathBuf};
use std::slice;

pub const Q4_FFN_BODY_COMPONENT_MODULE_ID: &str = "lokai.backend.cuda.q4_ffn_body.v1";
const ENTRYPOINT: &[u8] = b"lokai_cuda_q4_ffn_body_component_v1\0";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Q4FfnBodyComponentInspection {
    pub artifact_path: PathBuf,
    pub artifact_sha256: String,
    pub module_id: String,
    pub abi_version: u32,
    pub capability_flags: u64,
}

#[derive(Debug)]
pub enum Q4FfnBodyComponentLoadError {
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

impl fmt::Display for Q4FfnBodyComponentLoadError {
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

impl std::error::Error for Q4FfnBodyComponentLoadError {}

pub struct LoadedQ4FfnBodyComponent {
    execute: Q4FfnBodyExecuteV1,
    inspection: Q4FfnBodyComponentInspection,
    _library: ManuallyDrop<Library>,
}

impl LoadedQ4FfnBodyComponent {
    pub fn inspection(&self) -> &Q4FfnBodyComponentInspection {
        &self.inspection
    }

    /// The caller must prove that every opaque address belongs to the current
    /// CUDA context and remains live through the component completion boundary.
    pub unsafe fn execute(
        &self,
        call: &Q4FfnBodyCallV1,
    ) -> Result<Q4FfnBodyComponentResultV1, Q4FfnBodyComponentLoadError> {
        let mut result = Q4FfnBodyComponentResultV1::empty();
        let status = unsafe { (self.execute)(call, &mut result) };
        if status != result.status {
            return Err(Q4FfnBodyComponentLoadError::ExecutionStatusMismatch {
                returned: status,
                receipted: result.status,
            });
        }
        if !result.is_well_formed() {
            return Err(Q4FfnBodyComponentLoadError::InvalidExecutionResult);
        }
        if status != Q4_FFN_BODY_COMPONENT_STATUS_OK {
            return Err(Q4FfnBodyComponentLoadError::ExecutionFailed(status));
        }
        Ok(result)
    }
}

pub fn load_q4_ffn_body_component(
    artifact_path: impl AsRef<Path>,
    expected_sha256: &str,
) -> Result<LoadedQ4FfnBodyComponent, Q4FfnBodyComponentLoadError> {
    let expected = expected_sha256.trim().to_ascii_lowercase();
    if expected.len() != 64 || !expected.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(Q4FfnBodyComponentLoadError::InvalidExpectedSha256);
    }
    let artifact_path = artifact_path.as_ref();
    if !artifact_path.is_absolute() {
        return Err(Q4FfnBodyComponentLoadError::ArtifactPathNotAbsolute);
    }
    if !artifact_path.is_file() {
        return Err(Q4FfnBodyComponentLoadError::ArtifactNotFile(
            artifact_path.to_path_buf(),
        ));
    }
    let actual = sha256_file(artifact_path)?;
    if actual != expected {
        return Err(Q4FfnBodyComponentLoadError::ArtifactSha256Mismatch { expected, actual });
    }
    let library = unsafe { Library::new(artifact_path) }
        .map_err(|error| Q4FfnBodyComponentLoadError::DynamicLoad(error.to_string()))?;
    let entrypoint = unsafe {
        library
            .get::<Q4FfnBodyComponentEntrypointV1>(ENTRYPOINT)
            .map_err(|error| Q4FfnBodyComponentLoadError::EntrypointMissing(error.to_string()))?
    };
    let component_pointer = unsafe { entrypoint(Q4_FFN_BODY_COMPONENT_ABI_V1) };
    let component = unsafe { component_pointer.as_ref() }
        .ok_or(Q4FfnBodyComponentLoadError::EntrypointRejectedAbi)?;
    if !component.is_well_formed() {
        return Err(Q4FfnBodyComponentLoadError::InvalidComponentContract);
    }
    let module_id = unsafe {
        slice::from_raw_parts(
            component.module_id_ptr,
            usize::try_from(component.module_id_len)
                .map_err(|_| Q4FfnBodyComponentLoadError::InvalidModuleId)?,
        )
    };
    let module_id = std::str::from_utf8(module_id)
        .map_err(|_| Q4FfnBodyComponentLoadError::InvalidModuleId)?
        .to_owned();
    if module_id != Q4_FFN_BODY_COMPONENT_MODULE_ID {
        return Err(Q4FfnBodyComponentLoadError::InvalidModuleId);
    }
    let inspection = Q4FfnBodyComponentInspection {
        artifact_path: artifact_path.to_path_buf(),
        artifact_sha256: actual,
        module_id,
        abi_version: component.abi_version,
        capability_flags: component.capability_flags,
    };
    Ok(LoadedQ4FfnBodyComponent {
        execute: component
            .execute
            .ok_or(Q4FfnBodyComponentLoadError::InvalidComponentContract)?,
        inspection,
        _library: ManuallyDrop::new(library),
    })
}

fn sha256_file(path: &Path) -> Result<String, Q4FfnBodyComponentLoadError> {
    let mut file = File::open(path).map_err(Q4FfnBodyComponentLoadError::ArtifactRead)?;
    let mut digest = Sha256::new();
    let mut buffer = [0u8; 1024 * 1024];
    loop {
        let count = file
            .read(&mut buffer)
            .map_err(Q4FfnBodyComponentLoadError::ArtifactRead)?;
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
            load_q4_ffn_body_component("relative.so", "invalid"),
            Err(Q4FfnBodyComponentLoadError::InvalidExpectedSha256)
        ));
        assert!(matches!(
            load_q4_ffn_body_component("relative.so", &"0".repeat(64)),
            Err(Q4FfnBodyComponentLoadError::ArtifactPathNotAbsolute)
        ));
    }
}
