//! Hash-first loader for the protected Q1/Q8 CUDA FFN component.
//!
//! This loader is private runtime infrastructure. The component ABI carries
//! process-local CUDA addresses and must not be exposed as a public extension
//! contract or persisted in ASR plans and receipts.

use crate::q1_q8_ffn_contract::{
    Q1Q8FfnBodyCallV1, Q1Q8FfnComponentEntrypointV1, Q1Q8FfnComponentResultV1, Q1Q8FfnDownCallV1,
    Q1Q8FfnExecuteBodyV1, Q1Q8FfnExecuteDownV1, Q1Q8FfnExecutePairV1, Q1Q8FfnPairCallV1,
    Q1_Q8_FFN_COMPONENT_ABI_V1, Q1_Q8_FFN_COMPONENT_STATUS_OK,
};
use libloading::Library;
use sha2::{Digest, Sha256};
use std::fmt;
use std::fs::File;
use std::io::Read;
use std::mem::ManuallyDrop;
use std::path::{Path, PathBuf};
use std::slice;

pub const Q1_Q8_FFN_COMPONENT_MODULE_ID: &str = "lokai.backend.cuda.q1_q8_ffn.v1";
const ENTRYPOINT: &[u8] = b"lokai_cuda_q1_q8_ffn_component_v1\0";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Q1Q8FfnComponentInspection {
    pub artifact_path: PathBuf,
    pub artifact_sha256: String,
    pub module_id: String,
    pub abi_version: u32,
    pub capability_flags: u64,
}

#[derive(Debug)]
pub enum Q1Q8FfnComponentLoadError {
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

impl fmt::Display for Q1Q8FfnComponentLoadError {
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

impl std::error::Error for Q1Q8FfnComponentLoadError {}

pub struct LoadedQ1Q8FfnComponent {
    execute_pair: Q1Q8FfnExecutePairV1,
    execute_down: Q1Q8FfnExecuteDownV1,
    execute_body: Q1Q8FfnExecuteBodyV1,
    inspection: Q1Q8FfnComponentInspection,
    _library: ManuallyDrop<Library>,
}

impl LoadedQ1Q8FfnComponent {
    pub fn inspection(&self) -> &Q1Q8FfnComponentInspection {
        &self.inspection
    }

    /// The caller must prove that every opaque address belongs to the current
    /// CUDA context and remains live through the component completion event.
    pub unsafe fn execute_pair(
        &self,
        call: &Q1Q8FfnPairCallV1,
    ) -> Result<Q1Q8FfnComponentResultV1, Q1Q8FfnComponentLoadError> {
        let mut result = Q1Q8FfnComponentResultV1::empty();
        let status = unsafe { (self.execute_pair)(call, &mut result) };
        validate_result(status, result, 1)
    }

    /// The caller must prove that every opaque address belongs to the current
    /// CUDA context and remains live through the component completion event.
    pub unsafe fn execute_down(
        &self,
        call: &Q1Q8FfnDownCallV1,
    ) -> Result<Q1Q8FfnComponentResultV1, Q1Q8FfnComponentLoadError> {
        let mut result = Q1Q8FfnComponentResultV1::empty();
        let status = unsafe { (self.execute_down)(call, &mut result) };
        validate_result(status, result, 2)
    }

    /// The caller must prove all process-local addresses share the admitted
    /// CUDA context and remain live through the body completion boundary.
    pub unsafe fn execute_body(
        &self,
        call: &Q1Q8FfnBodyCallV1,
    ) -> Result<Q1Q8FfnComponentResultV1, Q1Q8FfnComponentLoadError> {
        let mut result = Q1Q8FfnComponentResultV1::empty();
        let status = unsafe { (self.execute_body)(call, &mut result) };
        validate_result(status, result, 3)
    }
}

pub fn load_q1_q8_ffn_component(
    artifact_path: impl AsRef<Path>,
    expected_sha256: &str,
) -> Result<LoadedQ1Q8FfnComponent, Q1Q8FfnComponentLoadError> {
    let expected = expected_sha256.trim().to_ascii_lowercase();
    if expected.len() != 64 || !expected.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(Q1Q8FfnComponentLoadError::InvalidExpectedSha256);
    }
    let artifact_path = artifact_path.as_ref();
    if !artifact_path.is_absolute() {
        return Err(Q1Q8FfnComponentLoadError::ArtifactPathNotAbsolute);
    }
    if !artifact_path.is_file() {
        return Err(Q1Q8FfnComponentLoadError::ArtifactNotFile(
            artifact_path.to_path_buf(),
        ));
    }
    let actual = sha256_file(artifact_path)?;
    if actual != expected {
        return Err(Q1Q8FfnComponentLoadError::ArtifactSha256Mismatch { expected, actual });
    }

    let library = unsafe { Library::new(artifact_path) }
        .map_err(|error| Q1Q8FfnComponentLoadError::DynamicLoad(error.to_string()))?;
    let entrypoint = unsafe {
        library
            .get::<Q1Q8FfnComponentEntrypointV1>(ENTRYPOINT)
            .map_err(|error| Q1Q8FfnComponentLoadError::EntrypointMissing(error.to_string()))?
    };
    let component_pointer = unsafe { entrypoint(Q1_Q8_FFN_COMPONENT_ABI_V1) };
    let component = unsafe { component_pointer.as_ref() }
        .ok_or(Q1Q8FfnComponentLoadError::EntrypointRejectedAbi)?;
    if !component.is_well_formed() {
        return Err(Q1Q8FfnComponentLoadError::InvalidComponentContract);
    }
    let module_id = unsafe {
        slice::from_raw_parts(
            component.module_id_ptr,
            usize::try_from(component.module_id_len)
                .map_err(|_| Q1Q8FfnComponentLoadError::InvalidModuleId)?,
        )
    };
    let module_id = std::str::from_utf8(module_id)
        .map_err(|_| Q1Q8FfnComponentLoadError::InvalidModuleId)?
        .to_owned();
    if module_id != Q1_Q8_FFN_COMPONENT_MODULE_ID {
        return Err(Q1Q8FfnComponentLoadError::InvalidModuleId);
    }
    let inspection = Q1Q8FfnComponentInspection {
        artifact_path: artifact_path.to_path_buf(),
        artifact_sha256: actual,
        module_id,
        abi_version: component.abi_version,
        capability_flags: component.capability_flags,
    };
    Ok(LoadedQ1Q8FfnComponent {
        execute_pair: component
            .execute_pair
            .ok_or(Q1Q8FfnComponentLoadError::InvalidComponentContract)?,
        execute_down: component
            .execute_down
            .ok_or(Q1Q8FfnComponentLoadError::InvalidComponentContract)?,
        execute_body: component
            .execute_body
            .ok_or(Q1Q8FfnComponentLoadError::InvalidComponentContract)?,
        inspection,
        _library: ManuallyDrop::new(library),
    })
}

fn validate_result(
    status: i32,
    result: Q1Q8FfnComponentResultV1,
    operation: u32,
) -> Result<Q1Q8FfnComponentResultV1, Q1Q8FfnComponentLoadError> {
    if status != result.status {
        return Err(Q1Q8FfnComponentLoadError::ExecutionStatusMismatch {
            returned: status,
            receipted: result.status,
        });
    }
    if !result.is_well_formed() || result.operation != operation {
        return Err(Q1Q8FfnComponentLoadError::InvalidExecutionResult);
    }
    if status != Q1_Q8_FFN_COMPONENT_STATUS_OK {
        return Err(Q1Q8FfnComponentLoadError::ExecutionFailed(status));
    }
    Ok(result)
}

fn sha256_file(path: &Path) -> Result<String, Q1Q8FfnComponentLoadError> {
    let mut file = File::open(path).map_err(Q1Q8FfnComponentLoadError::ArtifactRead)?;
    let mut digest = Sha256::new();
    let mut buffer = [0u8; 1024 * 1024];
    loop {
        let count = file
            .read(&mut buffer)
            .map_err(Q1Q8FfnComponentLoadError::ArtifactRead)?;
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
            load_q1_q8_ffn_component("relative.so", "not-a-digest"),
            Err(Q1Q8FfnComponentLoadError::InvalidExpectedSha256)
        ));
        assert!(matches!(
            load_q1_q8_ffn_component("relative.so", &"0".repeat(64)),
            Err(Q1Q8FfnComponentLoadError::ArtifactPathNotAbsolute)
        ));
    }
}
