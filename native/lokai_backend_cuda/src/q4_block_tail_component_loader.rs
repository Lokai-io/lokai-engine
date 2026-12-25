//! Hash-first loader for the private Q4 device-resident block-tail component.

use crate::q4_block_tail_contract::{
    Q4BlockTailCallV1, Q4BlockTailComponentEntrypointV1, Q4BlockTailExecuteV1, Q4BlockTailResultV1,
    Q4_BLOCK_TAIL_COMPONENT_ABI_V1, Q4_BLOCK_TAIL_COMPONENT_STATUS_OK,
};
use libloading::Library;
use sha2::{Digest, Sha256};
use std::fmt;
use std::fs::File;
use std::io::Read;
use std::mem::ManuallyDrop;
use std::path::{Path, PathBuf};
use std::slice;

pub const Q4_BLOCK_TAIL_COMPONENT_MODULE_ID: &str = "lokai.backend.cuda.q4_block_tail.v1";
const ENTRYPOINT: &[u8] = b"lokai_cuda_q4_block_tail_component_v1\0";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Q4BlockTailComponentInspection {
    pub artifact_path: PathBuf,
    pub artifact_sha256: String,
    pub module_id: String,
    pub abi_version: u32,
    pub capability_flags: u64,
}

#[derive(Debug)]
pub enum Q4BlockTailComponentLoadError {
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

impl fmt::Display for Q4BlockTailComponentLoadError {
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

impl std::error::Error for Q4BlockTailComponentLoadError {}

pub struct LoadedQ4BlockTailComponent {
    execute: Q4BlockTailExecuteV1,
    inspection: Q4BlockTailComponentInspection,
    _library: ManuallyDrop<Library>,
}

impl LoadedQ4BlockTailComponent {
    pub fn inspection(&self) -> &Q4BlockTailComponentInspection {
        &self.inspection
    }

    /// The caller must keep every opaque handle/address live through the
    /// component's stream completion boundary.
    pub unsafe fn execute(
        &self,
        call: &Q4BlockTailCallV1,
    ) -> Result<Q4BlockTailResultV1, Q4BlockTailComponentLoadError> {
        let mut result = Q4BlockTailResultV1::empty();
        let status = unsafe { (self.execute)(call, &mut result) };
        if status != result.status {
            return Err(Q4BlockTailComponentLoadError::ExecutionStatusMismatch {
                returned: status,
                receipted: result.status,
            });
        }
        if !result.is_well_formed() {
            return Err(Q4BlockTailComponentLoadError::InvalidExecutionResult);
        }
        if status != Q4_BLOCK_TAIL_COMPONENT_STATUS_OK {
            return Err(Q4BlockTailComponentLoadError::ExecutionFailed(status));
        }
        Ok(result)
    }
}

pub fn load_q4_block_tail_component(
    artifact_path: impl AsRef<Path>,
    expected_sha256: &str,
) -> Result<LoadedQ4BlockTailComponent, Q4BlockTailComponentLoadError> {
    let expected = expected_sha256.trim().to_ascii_lowercase();
    if expected.len() != 64 || !expected.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(Q4BlockTailComponentLoadError::InvalidExpectedSha256);
    }
    let artifact_path = artifact_path.as_ref();
    if !artifact_path.is_absolute() {
        return Err(Q4BlockTailComponentLoadError::ArtifactPathNotAbsolute);
    }
    if !artifact_path.is_file() {
        return Err(Q4BlockTailComponentLoadError::ArtifactNotFile(
            artifact_path.to_path_buf(),
        ));
    }
    let actual = sha256_file(artifact_path)?;
    if actual != expected {
        return Err(Q4BlockTailComponentLoadError::ArtifactSha256Mismatch { expected, actual });
    }
    let library = unsafe { Library::new(artifact_path) }
        .map_err(|error| Q4BlockTailComponentLoadError::DynamicLoad(error.to_string()))?;
    let entrypoint = unsafe {
        library
            .get::<Q4BlockTailComponentEntrypointV1>(ENTRYPOINT)
            .map_err(|error| Q4BlockTailComponentLoadError::EntrypointMissing(error.to_string()))?
    };
    let component_pointer = unsafe { entrypoint(Q4_BLOCK_TAIL_COMPONENT_ABI_V1) };
    let component = unsafe { component_pointer.as_ref() }
        .ok_or(Q4BlockTailComponentLoadError::EntrypointRejectedAbi)?;
    if !component.is_well_formed() {
        return Err(Q4BlockTailComponentLoadError::InvalidComponentContract);
    }
    let module_id = unsafe {
        slice::from_raw_parts(
            component.module_id_ptr,
            usize::try_from(component.module_id_len)
                .map_err(|_| Q4BlockTailComponentLoadError::InvalidModuleId)?,
        )
    };
    let module_id = std::str::from_utf8(module_id)
        .map_err(|_| Q4BlockTailComponentLoadError::InvalidModuleId)?
        .to_owned();
    if module_id != Q4_BLOCK_TAIL_COMPONENT_MODULE_ID {
        return Err(Q4BlockTailComponentLoadError::InvalidModuleId);
    }
    let inspection = Q4BlockTailComponentInspection {
        artifact_path: artifact_path.to_path_buf(),
        artifact_sha256: actual,
        module_id,
        abi_version: component.abi_version,
        capability_flags: component.capability_flags,
    };
    Ok(LoadedQ4BlockTailComponent {
        execute: component
            .execute
            .ok_or(Q4BlockTailComponentLoadError::InvalidComponentContract)?,
        inspection,
        _library: ManuallyDrop::new(library),
    })
}

fn sha256_file(path: &Path) -> Result<String, Q4BlockTailComponentLoadError> {
    let mut file = File::open(path).map_err(Q4BlockTailComponentLoadError::ArtifactRead)?;
    let mut digest = Sha256::new();
    let mut buffer = [0u8; 1024 * 1024];
    loop {
        let count = file
            .read(&mut buffer)
            .map_err(Q4BlockTailComponentLoadError::ArtifactRead)?;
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
            load_q4_block_tail_component("relative.so", "invalid"),
            Err(Q4BlockTailComponentLoadError::InvalidExpectedSha256)
        ));
        assert!(matches!(
            load_q4_block_tail_component("relative.so", &"0".repeat(64)),
            Err(Q4BlockTailComponentLoadError::ArtifactPathNotAbsolute)
        ));
    }
}
