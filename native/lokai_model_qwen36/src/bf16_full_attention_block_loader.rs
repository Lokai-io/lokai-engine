//! Hash-first owner for the private Qwen dense BF16 full-attention component.

use crate::bf16_full_attention_block_contract::*;
use libloading::Library;
use sha2::{Digest, Sha256};
use std::fmt;
use std::fs::File;
use std::io::Read;
use std::mem::ManuallyDrop;
use std::path::{Path, PathBuf};
use std::slice;

pub const QWEN36_BF16_FULL_ATTENTION_BLOCK_MODULE_ID: &str =
    "lokai.model.qwen36.bf16.full_attention_block.cuda.v1";
const ENTRYPOINT: &[u8] = b"lokai_qwen36_bf16_full_attention_block_component_v1\0";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen36Bf16FullAttentionBlockInspection {
    pub artifact_path: PathBuf,
    pub artifact_sha256: String,
    pub module_id: String,
    pub abi_version: u32,
    pub capability_flags: u64,
}

#[derive(Debug)]
pub enum Qwen36Bf16FullAttentionBlockLoadError {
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

impl fmt::Display for Qwen36Bf16FullAttentionBlockLoadError {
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

impl std::error::Error for Qwen36Bf16FullAttentionBlockLoadError {}

pub struct LoadedQwen36Bf16FullAttentionBlockComponent {
    create: Qwen36Bf16FullAttentionBlockCreateFnV1,
    execute: Qwen36Bf16FullAttentionBlockExecuteFnV1,
    destroy: Qwen36Bf16FullAttentionBlockDestroyFnV1,
    inspection: Qwen36Bf16FullAttentionBlockInspection,
    _library: ManuallyDrop<Library>,
}

impl LoadedQwen36Bf16FullAttentionBlockComponent {
    pub fn inspection(&self) -> &Qwen36Bf16FullAttentionBlockInspection {
        &self.inspection
    }

    /// The process pins the component for at least as long as the returned session.
    pub unsafe fn create_session(
        &'static self,
        request: &Qwen36Bf16FullAttentionBlockSessionOpenV1,
    ) -> Result<OwnedQwen36Bf16FullAttentionBlockSession, Qwen36Bf16FullAttentionBlockLoadError>
    {
        let mut handle = std::ptr::null_mut();
        let status = unsafe { (self.create)(request, &mut handle) };
        if status != QWEN36_BF16_FULL_ATTENTION_BLOCK_STATUS_OK {
            return Err(Qwen36Bf16FullAttentionBlockLoadError::SessionCreateFailed(
                status,
            ));
        }
        if handle.is_null() {
            return Err(Qwen36Bf16FullAttentionBlockLoadError::SessionCreateReturnedNull);
        }
        Ok(OwnedQwen36Bf16FullAttentionBlockSession {
            handle,
            execute: self.execute,
            destroy: self.destroy,
        })
    }
}

pub struct OwnedQwen36Bf16FullAttentionBlockSession {
    handle: Qwen36Bf16FullAttentionBlockSessionHandleV1,
    execute: Qwen36Bf16FullAttentionBlockExecuteFnV1,
    destroy: Qwen36Bf16FullAttentionBlockDestroyFnV1,
}

unsafe impl Send for OwnedQwen36Bf16FullAttentionBlockSession {}

impl OwnedQwen36Bf16FullAttentionBlockSession {
    pub unsafe fn execute(
        &mut self,
        request: &Qwen36Bf16FullAttentionBlockCallV1,
    ) -> Result<Qwen36Bf16FullAttentionBlockResultV1, Qwen36Bf16FullAttentionBlockLoadError> {
        let mut result = Qwen36Bf16FullAttentionBlockResultV1::empty();
        let status = unsafe { (self.execute)(self.handle, request, &mut result) };
        if status != result.status {
            return Err(
                Qwen36Bf16FullAttentionBlockLoadError::ExecutionStatusMismatch {
                    returned: status,
                    receipted: result.status,
                },
            );
        }
        if !result.is_well_formed() {
            return Err(Qwen36Bf16FullAttentionBlockLoadError::InvalidExecutionResult);
        }
        if status != QWEN36_BF16_FULL_ATTENTION_BLOCK_STATUS_OK {
            return Err(Qwen36Bf16FullAttentionBlockLoadError::ExecutionFailed(
                status,
            ));
        }
        Ok(result)
    }
}

impl Drop for OwnedQwen36Bf16FullAttentionBlockSession {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { (self.destroy)(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

pub fn load_qwen36_bf16_full_attention_block_component(
    artifact_path: impl AsRef<Path>,
    expected_sha256: &str,
) -> Result<LoadedQwen36Bf16FullAttentionBlockComponent, Qwen36Bf16FullAttentionBlockLoadError> {
    let expected = expected_sha256.trim().to_ascii_lowercase();
    if expected.len() != 64 || !expected.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(Qwen36Bf16FullAttentionBlockLoadError::InvalidExpectedSha256);
    }
    let artifact_path = artifact_path.as_ref();
    if !artifact_path.is_absolute() {
        return Err(Qwen36Bf16FullAttentionBlockLoadError::ArtifactPathNotAbsolute);
    }
    if !artifact_path.is_file() {
        return Err(Qwen36Bf16FullAttentionBlockLoadError::ArtifactNotFile(
            artifact_path.to_path_buf(),
        ));
    }
    let actual = sha256_file(artifact_path)?;
    if actual != expected {
        return Err(
            Qwen36Bf16FullAttentionBlockLoadError::ArtifactSha256Mismatch { expected, actual },
        );
    }
    let library = unsafe { Library::new(artifact_path) }
        .map_err(|error| Qwen36Bf16FullAttentionBlockLoadError::DynamicLoad(error.to_string()))?;
    let entrypoint = unsafe {
        library
            .get::<Qwen36Bf16FullAttentionBlockComponentEntrypointV1>(ENTRYPOINT)
            .map_err(|error| {
                Qwen36Bf16FullAttentionBlockLoadError::EntrypointMissing(error.to_string())
            })?
    };
    let component = unsafe { entrypoint(QWEN36_BF16_FULL_ATTENTION_BLOCK_ABI_V1).as_ref() }
        .ok_or(Qwen36Bf16FullAttentionBlockLoadError::EntrypointRejectedAbi)?;
    if !component.is_well_formed() {
        return Err(Qwen36Bf16FullAttentionBlockLoadError::InvalidComponentContract);
    }
    let module_id = unsafe {
        slice::from_raw_parts(
            component.module_id_ptr,
            usize::try_from(component.module_id_len)
                .map_err(|_| Qwen36Bf16FullAttentionBlockLoadError::InvalidModuleId)?,
        )
    };
    let module_id = std::str::from_utf8(module_id)
        .map_err(|_| Qwen36Bf16FullAttentionBlockLoadError::InvalidModuleId)?
        .to_owned();
    if module_id != QWEN36_BF16_FULL_ATTENTION_BLOCK_MODULE_ID {
        return Err(Qwen36Bf16FullAttentionBlockLoadError::InvalidModuleId);
    }
    Ok(LoadedQwen36Bf16FullAttentionBlockComponent {
        create: component
            .create_session
            .ok_or(Qwen36Bf16FullAttentionBlockLoadError::InvalidComponentContract)?,
        execute: component
            .execute_block
            .ok_or(Qwen36Bf16FullAttentionBlockLoadError::InvalidComponentContract)?,
        destroy: component
            .destroy_session
            .ok_or(Qwen36Bf16FullAttentionBlockLoadError::InvalidComponentContract)?,
        inspection: Qwen36Bf16FullAttentionBlockInspection {
            artifact_path: artifact_path.to_path_buf(),
            artifact_sha256: actual,
            module_id,
            abi_version: component.abi_version,
            capability_flags: component.capability_flags,
        },
        _library: ManuallyDrop::new(library),
    })
}

fn sha256_file(path: &Path) -> Result<String, Qwen36Bf16FullAttentionBlockLoadError> {
    let mut file = File::open(path).map_err(Qwen36Bf16FullAttentionBlockLoadError::ArtifactRead)?;
    let mut digest = Sha256::new();
    let mut buffer = [0u8; 1024 * 1024];
    loop {
        let count = file
            .read(&mut buffer)
            .map_err(Qwen36Bf16FullAttentionBlockLoadError::ArtifactRead)?;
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
            load_qwen36_bf16_full_attention_block_component("relative.so", "invalid"),
            Err(Qwen36Bf16FullAttentionBlockLoadError::InvalidExpectedSha256)
        ));
        assert!(matches!(
            load_qwen36_bf16_full_attention_block_component("relative.so", &"0".repeat(64)),
            Err(Qwen36Bf16FullAttentionBlockLoadError::ArtifactPathNotAbsolute)
        ));
    }
}
