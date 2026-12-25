//! Hash-first loader for the private Q4 block-major prompt component.

use crate::q4_prompt_batch_contract::*;
use crate::q4_prompt_body_contract::*;
use libloading::Library;
use sha2::{Digest, Sha256};
use std::fmt;
use std::fs::File;
use std::io::Read;
use std::mem::ManuallyDrop;
use std::path::{Path, PathBuf};
use std::slice;

pub const Q4_PROMPT_BODY_MODULE_ID: &str = "lokai.backend.cuda.q4_prompt_body.v1";
const ENTRYPOINT: &[u8] = b"lokai_cuda_q4_prompt_body_component_v1\0";
const REWIND_ENTRYPOINT: &[u8] = b"lokai_cuda_q4_prompt_body_rewind_v1\0";
const ADOPT_ROWS_ENTRYPOINT: &[u8] = b"lokai_cuda_q4_prompt_body_adopt_rows_v1\0";
const MULTIMODAL_ENTRYPOINT: &[u8] = b"lokai_cuda_q4_prompt_body_execute_v2\0";
const PROMPT_BATCH_ENTRYPOINT: &[u8] = b"lokai_cuda_q4_prompt_batch_execute_v1\0";
const BLOCK_PREFILL_ENTRYPOINT: &[u8] = b"lokai_cuda_q4_prompt_block_prefill_v1\0";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Q4PromptBodyComponentInspection {
    pub artifact_path: PathBuf,
    pub artifact_sha256: String,
    pub module_id: String,
    pub abi_version: u32,
    pub capability_flags: u64,
}

#[derive(Debug)]
pub enum Q4PromptBodyLoadError {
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

impl fmt::Display for Q4PromptBodyLoadError {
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

impl std::error::Error for Q4PromptBodyLoadError {}

pub struct LoadedQ4PromptBodyComponent {
    execute: Q4PromptBodyExecuteV1,
    execute_multimodal: Option<Q4PromptBodyExecuteV2>,
    rewind: Option<Q4PromptBodyRewindV1>,
    adopt_rows: Option<Q4PromptBodyAdoptRowsV1>,
    prompt_batch: Option<Q4PromptBatchExecuteV1>,
    block_prefill: Option<Q4PromptBlockPrefillV1>,
    inspection: Q4PromptBodyComponentInspection,
    _library: ManuallyDrop<Library>,
}

impl LoadedQ4PromptBodyComponent {
    pub fn inspection(&self) -> &Q4PromptBodyComponentInspection {
        &self.inspection
    }

    pub unsafe fn execute(
        &self,
        call: &Q4PromptBodyExecuteCallV1,
    ) -> Result<Q4PromptBodyComponentResultV1, Q4PromptBodyLoadError> {
        let mut result = Q4PromptBodyComponentResultV1::empty(1);
        let status = unsafe { (self.execute)(call, &mut result) };
        if status != result.status {
            return Err(Q4PromptBodyLoadError::ExecutionStatusMismatch {
                returned: status,
                receipted: result.status,
            });
        }
        if !result.is_well_formed(1) {
            return Err(Q4PromptBodyLoadError::InvalidExecutionResult);
        }
        if status != Q4_PROMPT_BODY_COMPONENT_STATUS_OK {
            return Err(Q4PromptBodyLoadError::ExecutionFailed(status));
        }
        Ok(result)
    }

    pub fn supports_rewind(&self) -> bool {
        self.rewind.is_some()
    }

    pub fn supports_multimodal(&self) -> bool {
        self.execute_multimodal.is_some()
    }

    pub fn supports_adopt_rows(&self) -> bool {
        self.adopt_rows.is_some()
    }

    pub fn supports_prompt_batch(&self) -> bool {
        self.prompt_batch.is_some()
    }

    pub fn supports_block_prefill(&self) -> bool {
        self.block_prefill.is_some()
    }

    pub unsafe fn execute_block_prefill(
        &self,
        call: &Q4PromptBlockPrefillCallV1,
    ) -> Result<Q4PromptBodyComponentResultV1, Q4PromptBodyLoadError> {
        let execute = self.block_prefill.ok_or_else(|| {
            Q4PromptBodyLoadError::EntrypointMissing("lokai_cuda_q4_prompt_block_prefill_v1".into())
        })?;
        let mut result = Q4PromptBodyComponentResultV1::empty(Q4_PROMPT_BLOCK_PREFILL_OPERATION);
        let status = unsafe { execute(call, &mut result) };
        if status != result.status {
            return Err(Q4PromptBodyLoadError::ExecutionStatusMismatch {
                returned: status,
                receipted: result.status,
            });
        }
        if !result.is_well_formed(Q4_PROMPT_BLOCK_PREFILL_OPERATION) {
            return Err(Q4PromptBodyLoadError::InvalidExecutionResult);
        }
        if status != Q4_PROMPT_BODY_COMPONENT_STATUS_OK {
            return Err(Q4PromptBodyLoadError::ExecutionFailed(status));
        }
        Ok(result)
    }

    pub unsafe fn execute_prompt_batch(
        &self,
        call: &Q4PromptBatchExecuteCallV1,
    ) -> Result<(Q4PromptBatchResultV1, Vec<Q4PromptBatchSequenceResultV1>), Q4PromptBodyLoadError>
    {
        let execute = self.prompt_batch.ok_or_else(|| {
            Q4PromptBodyLoadError::EntrypointMissing("lokai_cuda_q4_prompt_batch_execute_v1".into())
        })?;
        let sequence_count = usize::try_from(call.sequence_count)
            .map_err(|_| Q4PromptBodyLoadError::InvalidExecutionResult)?;
        let mut sequence_results = (0..sequence_count)
            .map(|ordinal| Q4PromptBatchSequenceResultV1::empty(ordinal as u32))
            .collect::<Vec<_>>();
        let mut result = Q4PromptBatchResultV1::empty();
        let status = unsafe { execute(call, sequence_results.as_mut_ptr(), &mut result) };
        if status != result.status {
            return Err(Q4PromptBodyLoadError::ExecutionStatusMismatch {
                returned: status,
                receipted: result.status,
            });
        }
        if status != Q4_PROMPT_BATCH_STATUS_OK {
            return Err(Q4PromptBodyLoadError::ExecutionFailed(status));
        }
        if !result.is_well_formed(call.sequence_count, call.base_call.prompt_rows)
            || sequence_results
                .iter()
                .enumerate()
                .any(|(ordinal, value)| !value.is_well_formed(ordinal))
        {
            return Err(Q4PromptBodyLoadError::InvalidExecutionResult);
        }
        Ok((result, sequence_results))
    }

    pub unsafe fn execute_multimodal(
        &self,
        call: &Q4PromptBodyExecuteCallV2,
    ) -> Result<Q4PromptBodyComponentResultV1, Q4PromptBodyLoadError> {
        let execute = self.execute_multimodal.ok_or_else(|| {
            Q4PromptBodyLoadError::EntrypointMissing("lokai_cuda_q4_prompt_body_execute_v2".into())
        })?;
        let mut result = Q4PromptBodyComponentResultV1::empty(1);
        let status = unsafe { execute(call, &mut result) };
        if status != result.status {
            return Err(Q4PromptBodyLoadError::ExecutionStatusMismatch {
                returned: status,
                receipted: result.status,
            });
        }
        if !result.is_well_formed(1) {
            return Err(Q4PromptBodyLoadError::InvalidExecutionResult);
        }
        if status != Q4_PROMPT_BODY_COMPONENT_STATUS_OK {
            return Err(Q4PromptBodyLoadError::ExecutionFailed(status));
        }
        Ok(result)
    }

    pub unsafe fn rewind_sessions(
        &self,
        call: &Q4PromptBodyRewindCallV1,
    ) -> Result<Q4PromptBodyRewindResultV1, Q4PromptBodyLoadError> {
        let rewind = self.rewind.ok_or_else(|| {
            Q4PromptBodyLoadError::EntrypointMissing("lokai_cuda_q4_prompt_body_rewind_v1".into())
        })?;
        let mut result = Q4PromptBodyRewindResultV1::empty();
        let status = unsafe { rewind(call, &mut result) };
        if status != result.status {
            return Err(Q4PromptBodyLoadError::ExecutionStatusMismatch {
                returned: status,
                receipted: result.status,
            });
        }
        if !result.is_well_formed() {
            return Err(Q4PromptBodyLoadError::InvalidExecutionResult);
        }
        if status != Q4_PROMPT_BODY_COMPONENT_STATUS_OK {
            return Err(Q4PromptBodyLoadError::ExecutionFailed(status));
        }
        Ok(result)
    }

    pub unsafe fn adopt_session_rows(
        &self,
        call: &Q4PromptBodyAdoptRowsCallV1,
    ) -> Result<Q4PromptBodyAdoptRowsResultV1, Q4PromptBodyLoadError> {
        let adopt_rows = self.adopt_rows.ok_or_else(|| {
            Q4PromptBodyLoadError::EntrypointMissing(
                "lokai_cuda_q4_prompt_body_adopt_rows_v1".into(),
            )
        })?;
        let mut result = Q4PromptBodyAdoptRowsResultV1::empty();
        let status = unsafe { adopt_rows(call, &mut result) };
        if status != result.status {
            return Err(Q4PromptBodyLoadError::ExecutionStatusMismatch {
                returned: status,
                receipted: result.status,
            });
        }
        if !result.is_well_formed() {
            return Err(Q4PromptBodyLoadError::InvalidExecutionResult);
        }
        if status != Q4_PROMPT_BODY_COMPONENT_STATUS_OK {
            return Err(Q4PromptBodyLoadError::ExecutionFailed(status));
        }
        Ok(result)
    }
}

pub fn load_q4_prompt_body_component(
    artifact_path: impl AsRef<Path>,
    expected_sha256: &str,
) -> Result<LoadedQ4PromptBodyComponent, Q4PromptBodyLoadError> {
    let expected = expected_sha256.trim().to_ascii_lowercase();
    if expected.len() != 64 || !expected.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(Q4PromptBodyLoadError::InvalidExpectedSha256);
    }
    let artifact_path = artifact_path.as_ref();
    if !artifact_path.is_absolute() {
        return Err(Q4PromptBodyLoadError::ArtifactPathNotAbsolute);
    }
    if !artifact_path.is_file() {
        return Err(Q4PromptBodyLoadError::ArtifactNotFile(
            artifact_path.to_path_buf(),
        ));
    }
    let actual = sha256_file(artifact_path)?;
    if actual != expected {
        return Err(Q4PromptBodyLoadError::ArtifactSha256Mismatch { expected, actual });
    }
    let library = unsafe { Library::new(artifact_path) }
        .map_err(|error| Q4PromptBodyLoadError::DynamicLoad(error.to_string()))?;
    let entrypoint = unsafe {
        library
            .get::<Q4PromptBodyComponentEntrypointV1>(ENTRYPOINT)
            .map_err(|error| Q4PromptBodyLoadError::EntrypointMissing(error.to_string()))?
    };
    let component = unsafe { entrypoint(Q4_PROMPT_BODY_COMPONENT_ABI_V1).as_ref() }
        .ok_or(Q4PromptBodyLoadError::EntrypointRejectedAbi)?;
    if !component.is_well_formed() {
        return Err(Q4PromptBodyLoadError::InvalidComponentContract);
    }
    let rewind = unsafe {
        library
            .get::<Q4PromptBodyRewindV1>(REWIND_ENTRYPOINT)
            .ok()
            .map(|symbol| *symbol)
    };
    let adopt_rows = unsafe {
        library
            .get::<Q4PromptBodyAdoptRowsV1>(ADOPT_ROWS_ENTRYPOINT)
            .ok()
            .map(|symbol| *symbol)
    };
    let execute_multimodal = unsafe {
        library
            .get::<Q4PromptBodyExecuteV2>(MULTIMODAL_ENTRYPOINT)
            .ok()
            .map(|symbol| *symbol)
    };
    let prompt_batch = unsafe {
        library
            .get::<Q4PromptBatchExecuteV1>(PROMPT_BATCH_ENTRYPOINT)
            .ok()
            .map(|symbol| *symbol)
    };
    let block_prefill = unsafe {
        library
            .get::<Q4PromptBlockPrefillV1>(BLOCK_PREFILL_ENTRYPOINT)
            .ok()
            .map(|symbol| *symbol)
    };
    let module_id = unsafe {
        slice::from_raw_parts(
            component.module_id_ptr,
            usize::try_from(component.module_id_len)
                .map_err(|_| Q4PromptBodyLoadError::InvalidModuleId)?,
        )
    };
    let module_id = std::str::from_utf8(module_id)
        .map_err(|_| Q4PromptBodyLoadError::InvalidModuleId)?
        .to_owned();
    if module_id != Q4_PROMPT_BODY_MODULE_ID {
        return Err(Q4PromptBodyLoadError::InvalidModuleId);
    }
    Ok(LoadedQ4PromptBodyComponent {
        execute: component
            .execute
            .ok_or(Q4PromptBodyLoadError::InvalidComponentContract)?,
        execute_multimodal,
        rewind,
        adopt_rows,
        prompt_batch,
        block_prefill,
        inspection: Q4PromptBodyComponentInspection {
            artifact_path: artifact_path.to_path_buf(),
            artifact_sha256: actual,
            module_id,
            abi_version: component.abi_version,
            capability_flags: component.capability_flags,
        },
        _library: ManuallyDrop::new(library),
    })
}

fn sha256_file(path: &Path) -> Result<String, Q4PromptBodyLoadError> {
    let mut file = File::open(path).map_err(Q4PromptBodyLoadError::ArtifactRead)?;
    let mut digest = Sha256::new();
    let mut buffer = [0u8; 1024 * 1024];
    loop {
        let count = file
            .read(&mut buffer)
            .map_err(Q4PromptBodyLoadError::ArtifactRead)?;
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
            load_q4_prompt_body_component("relative.so", "invalid"),
            Err(Q4PromptBodyLoadError::InvalidExpectedSha256)
        ));
        assert!(matches!(
            load_q4_prompt_body_component("relative.so", &"0".repeat(64)),
            Err(Q4PromptBodyLoadError::ArtifactPathNotAbsolute)
        ));
    }
}
