//! Hash-first loader for the protected exact Q1 CUDA projection component.

use crate::q1_projection_contract::{
    Q1ProjectionComponentEntrypointV1, Q1ProjectionComponentResultV1,
    Q1ProjectionExecuteGroupedF32V1, Q1ProjectionGroupedF32CallV1, Q1_PROJECTION_COMPONENT_ABI_V1,
    Q1_PROJECTION_COMPONENT_STATUS_OK,
};
use libloading::Library;
use sha2::{Digest, Sha256};
use std::fmt;
use std::fs::File;
use std::io::Read;
use std::mem::ManuallyDrop;
use std::path::{Path, PathBuf};
use std::slice;

pub const Q1_PROJECTION_COMPONENT_MODULE_ID: &str = "lokai.backend.cuda.q1_projection.v1";
const ENTRYPOINT: &[u8] = b"lokai_cuda_q1_projection_component_v1\0";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Q1ProjectionComponentInspection {
    pub artifact_path: PathBuf,
    pub artifact_sha256: String,
    pub module_id: String,
    pub abi_version: u32,
    pub capability_flags: u64,
}

#[derive(Debug)]
pub enum Q1ProjectionComponentLoadError {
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

impl fmt::Display for Q1ProjectionComponentLoadError {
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

impl std::error::Error for Q1ProjectionComponentLoadError {}

pub struct LoadedQ1ProjectionComponent {
    execute_grouped_f32: Q1ProjectionExecuteGroupedF32V1,
    inspection: Q1ProjectionComponentInspection,
    _library: ManuallyDrop<Library>,
}

impl LoadedQ1ProjectionComponent {
    pub fn inspection(&self) -> &Q1ProjectionComponentInspection {
        &self.inspection
    }

    /// The caller must keep all process-local CUDA addresses live through the
    /// component's completion boundary.
    pub unsafe fn execute_grouped_f32(
        &self,
        call: &Q1ProjectionGroupedF32CallV1,
    ) -> Result<Q1ProjectionComponentResultV1, Q1ProjectionComponentLoadError> {
        let mut result = Q1ProjectionComponentResultV1::empty();
        let status = unsafe { (self.execute_grouped_f32)(call, &mut result) };
        if status != result.status {
            return Err(Q1ProjectionComponentLoadError::ExecutionStatusMismatch {
                returned: status,
                receipted: result.status,
            });
        }
        if !result.is_well_formed() {
            return Err(Q1ProjectionComponentLoadError::InvalidExecutionResult);
        }
        if status != Q1_PROJECTION_COMPONENT_STATUS_OK {
            return Err(Q1ProjectionComponentLoadError::ExecutionFailed(status));
        }
        Ok(result)
    }
}

pub fn load_q1_projection_component(
    artifact_path: impl AsRef<Path>,
    expected_sha256: &str,
) -> Result<LoadedQ1ProjectionComponent, Q1ProjectionComponentLoadError> {
    let expected = expected_sha256.trim().to_ascii_lowercase();
    if expected.len() != 64 || !expected.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(Q1ProjectionComponentLoadError::InvalidExpectedSha256);
    }
    let artifact_path = artifact_path.as_ref();
    if !artifact_path.is_absolute() {
        return Err(Q1ProjectionComponentLoadError::ArtifactPathNotAbsolute);
    }
    if !artifact_path.is_file() {
        return Err(Q1ProjectionComponentLoadError::ArtifactNotFile(
            artifact_path.to_path_buf(),
        ));
    }
    let actual = sha256_file(artifact_path)?;
    if actual != expected {
        return Err(Q1ProjectionComponentLoadError::ArtifactSha256Mismatch { expected, actual });
    }
    let library = unsafe { Library::new(artifact_path) }
        .map_err(|error| Q1ProjectionComponentLoadError::DynamicLoad(error.to_string()))?;
    let entrypoint = unsafe {
        library
            .get::<Q1ProjectionComponentEntrypointV1>(ENTRYPOINT)
            .map_err(|error| Q1ProjectionComponentLoadError::EntrypointMissing(error.to_string()))?
    };
    let component_pointer = unsafe { entrypoint(Q1_PROJECTION_COMPONENT_ABI_V1) };
    let component = unsafe { component_pointer.as_ref() }
        .ok_or(Q1ProjectionComponentLoadError::EntrypointRejectedAbi)?;
    if !component.is_well_formed() {
        return Err(Q1ProjectionComponentLoadError::InvalidComponentContract);
    }
    let module_id = unsafe {
        slice::from_raw_parts(
            component.module_id_ptr,
            usize::try_from(component.module_id_len)
                .map_err(|_| Q1ProjectionComponentLoadError::InvalidModuleId)?,
        )
    };
    let module_id = std::str::from_utf8(module_id)
        .map_err(|_| Q1ProjectionComponentLoadError::InvalidModuleId)?
        .to_owned();
    if module_id != Q1_PROJECTION_COMPONENT_MODULE_ID {
        return Err(Q1ProjectionComponentLoadError::InvalidModuleId);
    }
    Ok(LoadedQ1ProjectionComponent {
        execute_grouped_f32: component
            .execute_grouped_f32
            .ok_or(Q1ProjectionComponentLoadError::InvalidComponentContract)?,
        inspection: Q1ProjectionComponentInspection {
            artifact_path: artifact_path.to_path_buf(),
            artifact_sha256: actual,
            module_id,
            abi_version: component.abi_version,
            capability_flags: component.capability_flags,
        },
        _library: ManuallyDrop::new(library),
    })
}

fn sha256_file(path: &Path) -> Result<String, Q1ProjectionComponentLoadError> {
    let mut file = File::open(path).map_err(Q1ProjectionComponentLoadError::ArtifactRead)?;
    let mut digest = Sha256::new();
    let mut buffer = [0u8; 1024 * 1024];
    loop {
        let count = file
            .read(&mut buffer)
            .map_err(Q1ProjectionComponentLoadError::ArtifactRead)?;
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
    fn hash_and_absolute_path_are_required_before_dynamic_loading() {
        assert!(matches!(
            load_q1_projection_component("relative.so", "not-a-digest"),
            Err(Q1ProjectionComponentLoadError::InvalidExpectedSha256)
        ));
        assert!(matches!(
            load_q1_projection_component("relative.so", &"0".repeat(64)),
            Err(Q1ProjectionComponentLoadError::ArtifactPathNotAbsolute)
        ));
    }
}
