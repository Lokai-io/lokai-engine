//! Hash-first loader for the bounded private Q4 row-set body component.

use crate::q4_row_set_body_contract::*;
use crate::q4_token_body_contract::Q4TokenBodyComponentResultV1;
use libloading::Library;
use sha2::{Digest, Sha256};
use std::fmt;
use std::fs::File;
use std::io::Read;
use std::mem::ManuallyDrop;
use std::path::{Path, PathBuf};
use std::slice;

pub const Q4_ROW_SET_BODY_MODULE_ID: &str = "lokai.backend.cuda.q4_row_set_body.v1";
const ENTRYPOINT: &[u8] = b"lokai_cuda_q4_row_set_body_component_v1\0";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Q4RowSetBodyComponentInspection {
    pub artifact_path: PathBuf,
    pub artifact_sha256: String,
    pub module_id: String,
    pub abi_version: u32,
    pub capability_flags: u64,
}

#[derive(Debug)]
pub enum Q4RowSetBodyLoadError {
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
    InvalidRowCount,
    ExecutionStatusMismatch { returned: i32, receipted: i32 },
    ExecutionFailed(i32),
    InvalidExecutionResult,
}

impl fmt::Display for Q4RowSetBodyLoadError {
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

impl std::error::Error for Q4RowSetBodyLoadError {}

pub struct LoadedQ4RowSetBodyComponent {
    execute: Q4RowSetBodyExecuteV1,
    inspection: Q4RowSetBodyComponentInspection,
    _library: ManuallyDrop<Library>,
}

impl LoadedQ4RowSetBodyComponent {
    pub fn inspection(&self) -> &Q4RowSetBodyComponentInspection {
        &self.inspection
    }

    pub unsafe fn execute(
        &self,
        call: &Q4RowSetBodyExecuteCallV1,
    ) -> Result<
        (
            Q4RowSetBodyComponentResultV1,
            Vec<Q4TokenBodyComponentResultV1>,
        ),
        Q4RowSetBodyLoadError,
    > {
        let row_count =
            usize::try_from(call.row_count).map_err(|_| Q4RowSetBodyLoadError::InvalidRowCount)?;
        if !(Q4_ROW_SET_BODY_MIN_ROWS as usize..=Q4_ROW_SET_BODY_MAX_ROWS as usize)
            .contains(&row_count)
        {
            return Err(Q4RowSetBodyLoadError::InvalidRowCount);
        }
        let mut row_results = vec![Q4TokenBodyComponentResultV1::empty(1); row_count];
        let mut result = Q4RowSetBodyComponentResultV1::empty();
        let status = unsafe { (self.execute)(call, row_results.as_mut_ptr(), &mut result) };
        if status != result.status {
            return Err(Q4RowSetBodyLoadError::ExecutionStatusMismatch {
                returned: status,
                receipted: result.status,
            });
        }
        if !result.is_well_formed(call.row_count)
            || row_results.iter().any(|row| !row.is_well_formed(1))
        {
            return Err(Q4RowSetBodyLoadError::InvalidExecutionResult);
        }
        if status != Q4_ROW_SET_BODY_STATUS_OK {
            return Err(Q4RowSetBodyLoadError::ExecutionFailed(status));
        }
        Ok((result, row_results))
    }
}

pub fn load_q4_row_set_body_component(
    artifact_path: impl AsRef<Path>,
    expected_sha256: &str,
) -> Result<LoadedQ4RowSetBodyComponent, Q4RowSetBodyLoadError> {
    let expected = expected_sha256.trim().to_ascii_lowercase();
    if expected.len() != 64 || !expected.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(Q4RowSetBodyLoadError::InvalidExpectedSha256);
    }
    let artifact_path = artifact_path.as_ref();
    if !artifact_path.is_absolute() {
        return Err(Q4RowSetBodyLoadError::ArtifactPathNotAbsolute);
    }
    if !artifact_path.is_file() {
        return Err(Q4RowSetBodyLoadError::ArtifactNotFile(
            artifact_path.to_path_buf(),
        ));
    }
    let actual = sha256_file(artifact_path)?;
    if actual != expected {
        return Err(Q4RowSetBodyLoadError::ArtifactSha256Mismatch { expected, actual });
    }
    let library = unsafe { Library::new(artifact_path) }
        .map_err(|error| Q4RowSetBodyLoadError::DynamicLoad(error.to_string()))?;
    let entrypoint = unsafe {
        library
            .get::<Q4RowSetBodyComponentEntrypointV1>(ENTRYPOINT)
            .map_err(|error| Q4RowSetBodyLoadError::EntrypointMissing(error.to_string()))?
    };
    let component = unsafe { entrypoint(Q4_ROW_SET_BODY_COMPONENT_ABI_V1).as_ref() }
        .ok_or(Q4RowSetBodyLoadError::EntrypointRejectedAbi)?;
    if !component.is_well_formed() {
        return Err(Q4RowSetBodyLoadError::InvalidComponentContract);
    }
    let module_id = unsafe {
        slice::from_raw_parts(
            component.module_id_ptr,
            usize::try_from(component.module_id_len)
                .map_err(|_| Q4RowSetBodyLoadError::InvalidModuleId)?,
        )
    };
    let module_id = std::str::from_utf8(module_id)
        .map_err(|_| Q4RowSetBodyLoadError::InvalidModuleId)?
        .to_owned();
    if module_id != Q4_ROW_SET_BODY_MODULE_ID {
        return Err(Q4RowSetBodyLoadError::InvalidModuleId);
    }
    Ok(LoadedQ4RowSetBodyComponent {
        execute: component
            .execute
            .ok_or(Q4RowSetBodyLoadError::InvalidComponentContract)?,
        inspection: Q4RowSetBodyComponentInspection {
            artifact_path: artifact_path.to_path_buf(),
            artifact_sha256: actual,
            module_id,
            abi_version: component.abi_version,
            capability_flags: component.capability_flags,
        },
        _library: ManuallyDrop::new(library),
    })
}

fn sha256_file(path: &Path) -> Result<String, Q4RowSetBodyLoadError> {
    let mut file = File::open(path).map_err(Q4RowSetBodyLoadError::ArtifactRead)?;
    let mut digest = Sha256::new();
    let mut buffer = [0u8; 1024 * 1024];
    loop {
        let count = file
            .read(&mut buffer)
            .map_err(Q4RowSetBodyLoadError::ArtifactRead)?;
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
            load_q4_row_set_body_component("relative.so", "invalid"),
            Err(Q4RowSetBodyLoadError::InvalidExpectedSha256)
        ));
        assert!(matches!(
            load_q4_row_set_body_component("relative.so", &"0".repeat(64)),
            Err(Q4RowSetBodyLoadError::ArtifactPathNotAbsolute)
        ));
    }
}
