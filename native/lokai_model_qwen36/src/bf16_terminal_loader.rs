//! Hash-first loader for the private Qwen dense BF16 terminal component.

use crate::bf16_terminal_contract::*;
use libloading::Library;
use sha2::{Digest, Sha256};
use std::fmt;
use std::fs::File;
use std::io::Read;
use std::mem::ManuallyDrop;
use std::path::{Path, PathBuf};
use std::slice;

pub const QWEN36_BF16_TERMINAL_MODULE_ID: &str = "lokai.model.qwen36.bf16.terminal.cuda.v1";
const ENTRYPOINT: &[u8] = b"lokai_qwen36_bf16_terminal_component_v1\0";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen36Bf16TerminalInspection {
    pub artifact_path: PathBuf,
    pub artifact_sha256: String,
    pub module_id: String,
    pub abi_version: u32,
    pub capability_flags: u64,
}

#[derive(Debug)]
pub enum Qwen36Bf16TerminalLoadError {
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

impl fmt::Display for Qwen36Bf16TerminalLoadError {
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

impl std::error::Error for Qwen36Bf16TerminalLoadError {}

pub struct LoadedQwen36Bf16TerminalComponent {
    create: Qwen36Bf16TerminalCreateSessionV1,
    publish_embedding: Qwen36Bf16TerminalPublishEmbeddingV1,
    select_token: Qwen36Bf16TerminalSelectTokenV1,
    destroy: Qwen36Bf16TerminalDestroySessionV1,
    inspection: Qwen36Bf16TerminalInspection,
    _library: ManuallyDrop<Library>,
}

impl LoadedQwen36Bf16TerminalComponent {
    pub fn inspection(&self) -> &Qwen36Bf16TerminalInspection {
        &self.inspection
    }

    pub unsafe fn create_session(
        &'static self,
        request: &Qwen36Bf16TerminalSessionOpenV1,
    ) -> Result<OwnedQwen36Bf16TerminalSession, Qwen36Bf16TerminalLoadError> {
        let mut handle = std::ptr::null_mut();
        let status = unsafe { (self.create)(request, &mut handle) };
        if status != QWEN36_BF16_TERMINAL_STATUS_OK {
            return Err(Qwen36Bf16TerminalLoadError::SessionCreateFailed(status));
        }
        if handle.is_null() {
            return Err(Qwen36Bf16TerminalLoadError::SessionCreateReturnedNull);
        }
        Ok(OwnedQwen36Bf16TerminalSession {
            handle,
            publish_embedding: self.publish_embedding,
            select_token: self.select_token,
            destroy: self.destroy,
        })
    }
}

pub struct OwnedQwen36Bf16TerminalSession {
    handle: Qwen36Bf16TerminalSessionHandleV1,
    publish_embedding: Qwen36Bf16TerminalPublishEmbeddingV1,
    select_token: Qwen36Bf16TerminalSelectTokenV1,
    destroy: Qwen36Bf16TerminalDestroySessionV1,
}

unsafe impl Send for OwnedQwen36Bf16TerminalSession {}

impl OwnedQwen36Bf16TerminalSession {
    pub unsafe fn publish_embedding(
        &mut self,
        request: &Qwen36Bf16TerminalEmbeddingCallV1,
    ) -> Result<Qwen36Bf16TerminalEmbeddingResultV1, Qwen36Bf16TerminalLoadError> {
        let mut result = Qwen36Bf16TerminalEmbeddingResultV1::empty();
        let status = unsafe { (self.publish_embedding)(self.handle, request, &mut result) };
        validate_status(status, result.status)?;
        if status != QWEN36_BF16_TERMINAL_STATUS_OK {
            return Err(Qwen36Bf16TerminalLoadError::ExecutionFailed(status));
        }
        if !result.is_success() {
            return Err(Qwen36Bf16TerminalLoadError::InvalidExecutionResult);
        }
        Ok(result)
    }

    pub unsafe fn select_token(
        &mut self,
        request: &Qwen36Bf16TerminalOutputCallV1,
    ) -> Result<Qwen36Bf16TerminalOutputResultV1, Qwen36Bf16TerminalLoadError> {
        let mut result = Qwen36Bf16TerminalOutputResultV1::empty();
        let status = unsafe { (self.select_token)(self.handle, request, &mut result) };
        validate_status(status, result.status)?;
        if status != QWEN36_BF16_TERMINAL_STATUS_OK {
            return Err(Qwen36Bf16TerminalLoadError::ExecutionFailed(status));
        }
        if !result.is_success() {
            return Err(Qwen36Bf16TerminalLoadError::InvalidExecutionResult);
        }
        Ok(result)
    }
}

impl Drop for OwnedQwen36Bf16TerminalSession {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { (self.destroy)(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

fn validate_status(returned: i32, receipted: i32) -> Result<(), Qwen36Bf16TerminalLoadError> {
    if returned != receipted {
        return Err(Qwen36Bf16TerminalLoadError::ExecutionStatusMismatch {
            returned,
            receipted,
        });
    }
    Ok(())
}

pub fn load_qwen36_bf16_terminal_component(
    artifact_path: impl AsRef<Path>,
    expected_sha256: &str,
) -> Result<LoadedQwen36Bf16TerminalComponent, Qwen36Bf16TerminalLoadError> {
    let expected = expected_sha256.trim().to_ascii_lowercase();
    if expected.len() != 64 || !expected.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(Qwen36Bf16TerminalLoadError::InvalidExpectedSha256);
    }
    let artifact_path = artifact_path.as_ref();
    if !artifact_path.is_absolute() {
        return Err(Qwen36Bf16TerminalLoadError::ArtifactPathNotAbsolute);
    }
    if !artifact_path.is_file() {
        return Err(Qwen36Bf16TerminalLoadError::ArtifactNotFile(
            artifact_path.to_path_buf(),
        ));
    }
    let actual = sha256_file(artifact_path)?;
    if actual != expected {
        return Err(Qwen36Bf16TerminalLoadError::ArtifactSha256Mismatch { expected, actual });
    }
    let library = unsafe { Library::new(artifact_path) }
        .map_err(|error| Qwen36Bf16TerminalLoadError::DynamicLoad(error.to_string()))?;
    let entrypoint = unsafe {
        library
            .get::<Qwen36Bf16TerminalComponentEntrypointV1>(ENTRYPOINT)
            .map_err(|error| Qwen36Bf16TerminalLoadError::EntrypointMissing(error.to_string()))?
    };
    let component = unsafe { entrypoint(QWEN36_BF16_TERMINAL_ABI_V1).as_ref() }
        .ok_or(Qwen36Bf16TerminalLoadError::EntrypointRejectedAbi)?;
    if !component.is_well_formed() {
        return Err(Qwen36Bf16TerminalLoadError::InvalidComponentContract);
    }
    let module_id = unsafe {
        slice::from_raw_parts(
            component.module_id_ptr,
            usize::try_from(component.module_id_len)
                .map_err(|_| Qwen36Bf16TerminalLoadError::InvalidModuleId)?,
        )
    };
    let module_id = std::str::from_utf8(module_id)
        .map_err(|_| Qwen36Bf16TerminalLoadError::InvalidModuleId)?
        .to_owned();
    if module_id != QWEN36_BF16_TERMINAL_MODULE_ID {
        return Err(Qwen36Bf16TerminalLoadError::InvalidModuleId);
    }
    Ok(LoadedQwen36Bf16TerminalComponent {
        create: component
            .create_session
            .ok_or(Qwen36Bf16TerminalLoadError::InvalidComponentContract)?,
        publish_embedding: component
            .publish_embedding
            .ok_or(Qwen36Bf16TerminalLoadError::InvalidComponentContract)?,
        select_token: component
            .select_token
            .ok_or(Qwen36Bf16TerminalLoadError::InvalidComponentContract)?,
        destroy: component
            .destroy_session
            .ok_or(Qwen36Bf16TerminalLoadError::InvalidComponentContract)?,
        inspection: Qwen36Bf16TerminalInspection {
            artifact_path: artifact_path.to_path_buf(),
            artifact_sha256: actual,
            module_id,
            abi_version: component.abi_version,
            capability_flags: component.capability_flags,
        },
        _library: ManuallyDrop::new(library),
    })
}

fn sha256_file(path: &Path) -> Result<String, Qwen36Bf16TerminalLoadError> {
    let mut file = File::open(path).map_err(Qwen36Bf16TerminalLoadError::ArtifactRead)?;
    let mut digest = Sha256::new();
    let mut buffer = [0u8; 1024 * 1024];
    loop {
        let count = file
            .read(&mut buffer)
            .map_err(Qwen36Bf16TerminalLoadError::ArtifactRead)?;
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
            load_qwen36_bf16_terminal_component("relative.so", "invalid"),
            Err(Qwen36Bf16TerminalLoadError::InvalidExpectedSha256)
        ));
        assert!(matches!(
            load_qwen36_bf16_terminal_component("relative.so", &"0".repeat(64)),
            Err(Qwen36Bf16TerminalLoadError::ArtifactPathNotAbsolute)
        ));
    }
}
