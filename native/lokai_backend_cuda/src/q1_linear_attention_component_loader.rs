//! Hash-first loader for the protected PB1 Q1 linear-attention component.

use crate::q1_full_block_contract::{
    Q1FullBlockComponentEntrypointV1, Q1FullBlockComponentResultV1, Q1FullBlockExecuteCallV1,
    Q1FullBlockExecuteV1, Q1_FULL_BLOCK_COMPONENT_ABI_V1, Q1_FULL_BLOCK_COMPONENT_STATUS_OK,
};
use crate::q1_linear_attention_contract::{
    Q1LinearAttentionComponentEntrypointV1, Q1LinearAttentionComponentResultV1,
    Q1LinearAttentionCreateCallV1, Q1LinearAttentionCreateStateV1, Q1LinearAttentionDestroyCallV1,
    Q1LinearAttentionDestroyStateV1, Q1LinearAttentionExecuteCallV1, Q1LinearAttentionExecuteV1,
    Q1_LINEAR_ATTENTION_COMPONENT_ABI_V1, Q1_LINEAR_ATTENTION_COMPONENT_STATUS_OK,
};
use crate::q1_linear_block_contract::{
    Q1LinearBlockComponentEntrypointV1, Q1LinearBlockComponentResultV1, Q1LinearBlockExecuteCallV1,
    Q1LinearBlockExecuteV1, Q1_LINEAR_BLOCK_COMPONENT_ABI_V1, Q1_LINEAR_BLOCK_COMPONENT_STATUS_OK,
};
use crate::q1_token_body_contract::{
    Q1TokenBodyComponentEntrypointV1, Q1TokenBodyComponentResultV1, Q1TokenBodyExecuteCallV1,
    Q1TokenBodyExecuteV1, Q1_TOKEN_BODY_BLOCK_COUNT, Q1_TOKEN_BODY_COMPONENT_ABI_V1,
    Q1_TOKEN_BODY_COMPONENT_STATUS_OK, Q1_TOKEN_BODY_FULL_BLOCK_COUNT,
    Q1_TOKEN_BODY_LINEAR_BLOCK_COUNT,
};
use crate::q1_token_chain_contract::{
    Q1TokenChainCallV1, Q1TokenChainComponentEntrypointV1, Q1TokenChainComponentResultV1,
    Q1TokenChainExecuteV1, Q1_TOKEN_CHAIN_COMPONENT_ABI_V1, Q1_TOKEN_CHAIN_COMPONENT_STATUS_OK,
};
use crate::q1_token_chain_profile_contract::{
    Q1TokenChainProfileCallV1, Q1TokenChainProfileComponentEntrypointV1,
    Q1TokenChainProfileExecuteV1, Q1TokenChainProfileResultV1,
    Q1_TOKEN_CHAIN_PROFILE_COMPONENT_ABI_V1, Q1_TOKEN_CHAIN_PROFILE_STATUS_OK,
};
use crate::q1_token_execution_contract::{
    Q1TokenExecutionCallV1, Q1TokenExecutionComponentEntrypointV1,
    Q1TokenExecutionComponentResultV1, Q1TokenExecutionExecuteV1,
    Q1_TOKEN_EXECUTION_COMPONENT_ABI_V1, Q1_TOKEN_EXECUTION_COMPONENT_STATUS_OK,
};
use libloading::Library;
use sha2::{Digest, Sha256};
use std::fmt;
use std::fs::File;
use std::io::Read;
use std::mem::ManuallyDrop;
use std::path::{Path, PathBuf};
use std::slice;

pub const Q1_LINEAR_ATTENTION_COMPONENT_MODULE_ID: &str =
    "lokai.backend.cuda.q1_linear_attention.v1";
const ENTRYPOINT: &[u8] = b"lokai_cuda_q1_linear_attention_component_v1\0";
const BLOCK_ENTRYPOINT: &[u8] = b"lokai_cuda_q1_linear_block_component_v1\0";
const BLOCK_MODULE_ID: &str = "lokai.backend.cuda.q1_linear_block.v1";
const FULL_BLOCK_ENTRYPOINT: &[u8] = b"lokai_cuda_q1_full_block_component_v1\0";
const FULL_BLOCK_MODULE_ID: &str = "lokai.backend.cuda.q1_full_block.v1";
const TOKEN_BODY_ENTRYPOINT: &[u8] = b"lokai_cuda_q1_token_body_component_v1\0";
const TOKEN_BODY_MODULE_ID: &str = "lokai.backend.cuda.q1_token_body.v1";
const TOKEN_EXECUTION_ENTRYPOINT: &[u8] = b"lokai_cuda_q1_token_execution_component_v1\0";
const TOKEN_EXECUTION_MODULE_ID: &str = "lokai.backend.cuda.q1_token_execution.v1";
const TOKEN_CHAIN_ENTRYPOINT: &[u8] = b"lokai_cuda_q1_token_chain_component_v1\0";
const TOKEN_CHAIN_MODULE_ID: &str = "lokai.backend.cuda.q1_token_chain.v1";
const TOKEN_CHAIN_PROFILE_ENTRYPOINT: &[u8] = b"lokai_cuda_q1_token_chain_profile_component_v1\0";
const TOKEN_CHAIN_PROFILE_MODULE_ID: &str = "lokai.backend.cuda.q1_token_chain_profile.v1";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Q1LinearAttentionComponentInspection {
    pub artifact_path: PathBuf,
    pub artifact_sha256: String,
    pub module_id: String,
    pub abi_version: u32,
    pub capability_flags: u64,
    pub linear_block_available: bool,
    pub full_block_available: bool,
    pub token_body_available: bool,
    pub token_body_supported_policy_flags: u64,
    pub token_execution_available: bool,
    pub token_chain_available: bool,
    pub token_chain_profile_available: bool,
}

#[derive(Debug)]
pub enum Q1LinearAttentionComponentLoadError {
    InvalidExpectedSha256,
    ArtifactPathNotAbsolute,
    ArtifactNotFile(PathBuf),
    ArtifactRead(std::io::Error),
    ArtifactSha256Mismatch {
        expected: String,
        actual: String,
    },
    DynamicLoad(String),
    EntrypointMissing(String),
    EntrypointRejectedAbi,
    InvalidComponentContract,
    InvalidModuleId,
    OperationStatusMismatch {
        operation: u32,
        returned: i32,
        receipted: i32,
    },
    OperationFailed {
        operation: u32,
        status: i32,
    },
    InvalidOperationResult(u32),
    StateIdentityMismatch {
        operation: u32,
        expected: u64,
        actual: u64,
    },
    LinearBlockUnavailable,
    InvalidLinearBlockContract,
    InvalidLinearBlockResult,
    FullBlockUnavailable,
    InvalidFullBlockContract,
    InvalidFullBlockResult,
    TokenBodyUnavailable,
    InvalidTokenBodyContract,
    InvalidTokenBodyResult,
    TokenExecutionUnavailable,
    InvalidTokenExecutionContract,
    InvalidTokenExecutionResult,
    TokenChainUnavailable,
    InvalidTokenChainContract,
    InvalidTokenChainResult,
    TokenChainProfileUnavailable,
    InvalidTokenChainProfileContract,
    InvalidTokenChainProfileResult,
}

impl fmt::Display for Q1LinearAttentionComponentLoadError {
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

impl std::error::Error for Q1LinearAttentionComponentLoadError {}

pub struct LoadedQ1LinearAttentionComponent {
    create_state: Q1LinearAttentionCreateStateV1,
    execute: Q1LinearAttentionExecuteV1,
    destroy_state: Q1LinearAttentionDestroyStateV1,
    execute_linear_block: Option<Q1LinearBlockExecuteV1>,
    execute_full_block: Option<Q1FullBlockExecuteV1>,
    execute_token_body: Option<Q1TokenBodyExecuteV1>,
    execute_token: Option<Q1TokenExecutionExecuteV1>,
    execute_token_chain: Option<Q1TokenChainExecuteV1>,
    execute_token_chain_profile: Option<Q1TokenChainProfileExecuteV1>,
    inspection: Q1LinearAttentionComponentInspection,
    _library: ManuallyDrop<Library>,
}

impl LoadedQ1LinearAttentionComponent {
    pub fn inspection(&self) -> &Q1LinearAttentionComponentInspection {
        &self.inspection
    }

    /// Host and CUDA addresses remain caller-owned until state creation returns.
    pub unsafe fn create_state(
        &self,
        call: &Q1LinearAttentionCreateCallV1,
    ) -> Result<Q1LinearAttentionComponentResultV1, Q1LinearAttentionComponentLoadError> {
        let result = unsafe { invoke(1, self.create_state, call) }?;
        if result.state_handle == 0 || result.state_bytes == 0 {
            return Err(Q1LinearAttentionComponentLoadError::InvalidOperationResult(
                1,
            ));
        }
        Ok(result)
    }

    /// Payload, input, output, and stream addresses must remain live through the
    /// component completion boundary returned by this call.
    pub unsafe fn execute(
        &self,
        call: &Q1LinearAttentionExecuteCallV1,
    ) -> Result<Q1LinearAttentionComponentResultV1, Q1LinearAttentionComponentLoadError> {
        let result = unsafe { invoke(2, self.execute, call) }?;
        require_state_identity(2, call.state_handle, result.state_handle)?;
        if result.state_bytes == 0 {
            return Err(Q1LinearAttentionComponentLoadError::InvalidOperationResult(
                2,
            ));
        }
        Ok(result)
    }

    pub unsafe fn destroy_state(
        &self,
        call: &Q1LinearAttentionDestroyCallV1,
    ) -> Result<Q1LinearAttentionComponentResultV1, Q1LinearAttentionComponentLoadError> {
        let result = unsafe { invoke(3, self.destroy_state, call) }?;
        require_state_identity(3, call.state_handle, result.state_handle)?;
        if result.state_bytes == 0 {
            return Err(Q1LinearAttentionComponentLoadError::InvalidOperationResult(
                3,
            ));
        }
        Ok(result)
    }

    pub unsafe fn execute_linear_block(
        &self,
        call: &Q1LinearBlockExecuteCallV1,
    ) -> Result<Q1LinearBlockComponentResultV1, Q1LinearAttentionComponentLoadError> {
        let execute = self
            .execute_linear_block
            .ok_or(Q1LinearAttentionComponentLoadError::LinearBlockUnavailable)?;
        let mut result = Q1LinearBlockComponentResultV1::empty(1);
        let status = unsafe { execute(call, &mut result) };
        if status != result.status {
            return Err(
                Q1LinearAttentionComponentLoadError::OperationStatusMismatch {
                    operation: 4,
                    returned: status,
                    receipted: result.status,
                },
            );
        }
        if !result.is_well_formed(1) {
            return Err(Q1LinearAttentionComponentLoadError::InvalidLinearBlockResult);
        }
        if status != Q1_LINEAR_BLOCK_COMPONENT_STATUS_OK {
            return Err(Q1LinearAttentionComponentLoadError::OperationFailed {
                operation: 4,
                status,
            });
        }
        require_state_identity(4, call.state_handle, result.state_handle)?;
        if result.state_bytes == 0 {
            return Err(Q1LinearAttentionComponentLoadError::InvalidLinearBlockResult);
        }
        Ok(result)
    }

    pub unsafe fn execute_full_block(
        &self,
        call: &Q1FullBlockExecuteCallV1,
    ) -> Result<Q1FullBlockComponentResultV1, Q1LinearAttentionComponentLoadError> {
        let execute = self
            .execute_full_block
            .ok_or(Q1LinearAttentionComponentLoadError::FullBlockUnavailable)?;
        let mut result = Q1FullBlockComponentResultV1::empty(1);
        let status = unsafe { execute(call, &mut result) };
        if status != result.status {
            return Err(
                Q1LinearAttentionComponentLoadError::OperationStatusMismatch {
                    operation: 5,
                    returned: status,
                    receipted: result.status,
                },
            );
        }
        if !result.is_well_formed(1) {
            return Err(Q1LinearAttentionComponentLoadError::InvalidFullBlockResult);
        }
        if status != Q1_FULL_BLOCK_COMPONENT_STATUS_OK {
            return Err(Q1LinearAttentionComponentLoadError::OperationFailed {
                operation: 5,
                status,
            });
        }
        if result.cache_rows_after != call.cache_rows_before.saturating_add(1) {
            return Err(Q1LinearAttentionComponentLoadError::InvalidFullBlockResult);
        }
        Ok(result)
    }

    pub unsafe fn execute_token_body(
        &self,
        call: &Q1TokenBodyExecuteCallV1,
    ) -> Result<Q1TokenBodyComponentResultV1, Q1LinearAttentionComponentLoadError> {
        let execute = self
            .execute_token_body
            .ok_or(Q1LinearAttentionComponentLoadError::TokenBodyUnavailable)?;
        let mut result = Q1TokenBodyComponentResultV1::empty(1);
        let status = unsafe { execute(call, &mut result) };
        if status != result.status {
            return Err(
                Q1LinearAttentionComponentLoadError::OperationStatusMismatch {
                    operation: 6,
                    returned: status,
                    receipted: result.status,
                },
            );
        }
        if !result.is_well_formed(1) {
            return Err(Q1LinearAttentionComponentLoadError::InvalidTokenBodyResult);
        }
        if status != Q1_TOKEN_BODY_COMPONENT_STATUS_OK {
            return Err(Q1LinearAttentionComponentLoadError::OperationFailed {
                operation: 6,
                status,
            });
        }
        if result.blocks_executed != Q1_TOKEN_BODY_BLOCK_COUNT
            || result.linear_blocks_executed != Q1_TOKEN_BODY_LINEAR_BLOCK_COUNT
            || result.full_blocks_executed != Q1_TOKEN_BODY_FULL_BLOCK_COUNT
            || result.cache_rows_after != call.cache_rows_before.saturating_add(1)
        {
            return Err(Q1LinearAttentionComponentLoadError::InvalidTokenBodyResult);
        }
        Ok(result)
    }

    pub unsafe fn execute_token(
        &self,
        call: &Q1TokenExecutionCallV1,
    ) -> Result<Q1TokenExecutionComponentResultV1, Q1LinearAttentionComponentLoadError> {
        let execute = self
            .execute_token
            .ok_or(Q1LinearAttentionComponentLoadError::TokenExecutionUnavailable)?;
        let mut result = Q1TokenExecutionComponentResultV1::empty(1);
        let status = unsafe { execute(call, &mut result) };
        if status != result.status {
            return Err(
                Q1LinearAttentionComponentLoadError::OperationStatusMismatch {
                    operation: 7,
                    returned: status,
                    receipted: result.status,
                },
            );
        }
        if !result.is_well_formed(1) {
            return Err(Q1LinearAttentionComponentLoadError::InvalidTokenExecutionResult);
        }
        if status != Q1_TOKEN_EXECUTION_COMPONENT_STATUS_OK {
            return Err(Q1LinearAttentionComponentLoadError::OperationFailed {
                operation: 7,
                status,
            });
        }
        let body_call = unsafe { call.token_body_call() }
            .ok_or(Q1LinearAttentionComponentLoadError::InvalidTokenExecutionResult)?;
        if result.body.cache_rows_after != body_call.cache_rows_before.saturating_add(1)
            || result.selected_token_device_address != call.output_indices_device_address
            || result.stage_candidate_count != call.required_stage_candidates().unwrap_or(0)
        {
            return Err(Q1LinearAttentionComponentLoadError::InvalidTokenExecutionResult);
        }
        Ok(result)
    }

    pub unsafe fn execute_token_chain(
        &self,
        call: &Q1TokenChainCallV1,
    ) -> Result<Q1TokenChainComponentResultV1, Q1LinearAttentionComponentLoadError> {
        let execute = self
            .execute_token_chain
            .ok_or(Q1LinearAttentionComponentLoadError::TokenChainUnavailable)?;
        let mut result = Q1TokenChainComponentResultV1::empty(1);
        let status = unsafe { execute(call, &mut result) };
        if status != result.status {
            return Err(
                Q1LinearAttentionComponentLoadError::OperationStatusMismatch {
                    operation: 8,
                    returned: status,
                    receipted: result.status,
                },
            );
        }
        if !result.is_well_formed(1) {
            return Err(Q1LinearAttentionComponentLoadError::InvalidTokenChainResult);
        }
        if status != Q1_TOKEN_CHAIN_COMPONENT_STATUS_OK {
            return Err(Q1LinearAttentionComponentLoadError::OperationFailed {
                operation: 8,
                status,
            });
        }
        if result.physical_steps != call.requested_steps
            || result.cache_rows_after
                != call.cache_rows_before.saturating_add(call.requested_steps)
            || result.selected_token_history_count != call.requested_steps
            || result.selected_token_history_capacity < call.requested_steps
        {
            return Err(Q1LinearAttentionComponentLoadError::InvalidTokenChainResult);
        }
        Ok(result)
    }

    pub unsafe fn execute_token_chain_profile(
        &self,
        call: &Q1TokenChainProfileCallV1,
    ) -> Result<Q1TokenChainProfileResultV1, Q1LinearAttentionComponentLoadError> {
        let execute = self
            .execute_token_chain_profile
            .ok_or(Q1LinearAttentionComponentLoadError::TokenChainProfileUnavailable)?;
        let mut result = Q1TokenChainProfileResultV1::empty(call.operation);
        let status = unsafe { execute(call, &mut result) };
        if status != result.status {
            return Err(
                Q1LinearAttentionComponentLoadError::OperationStatusMismatch {
                    operation: 9,
                    returned: status,
                    receipted: result.status,
                },
            );
        }
        if !result.is_well_formed(call.operation) {
            return Err(Q1LinearAttentionComponentLoadError::InvalidTokenChainProfileResult);
        }
        if status != Q1_TOKEN_CHAIN_PROFILE_STATUS_OK {
            return Err(Q1LinearAttentionComponentLoadError::OperationFailed {
                operation: 9,
                status,
            });
        }
        Ok(result)
    }
}

unsafe fn invoke<C>(
    operation: u32,
    function: unsafe extern "C" fn(*const C, *mut Q1LinearAttentionComponentResultV1) -> i32,
    call: &C,
) -> Result<Q1LinearAttentionComponentResultV1, Q1LinearAttentionComponentLoadError> {
    let mut result = Q1LinearAttentionComponentResultV1::empty(operation);
    let status = unsafe { function(call, &mut result) };
    if status != result.status {
        return Err(
            Q1LinearAttentionComponentLoadError::OperationStatusMismatch {
                operation,
                returned: status,
                receipted: result.status,
            },
        );
    }
    if !result.is_well_formed(operation) {
        return Err(Q1LinearAttentionComponentLoadError::InvalidOperationResult(
            operation,
        ));
    }
    if status != Q1_LINEAR_ATTENTION_COMPONENT_STATUS_OK {
        return Err(Q1LinearAttentionComponentLoadError::OperationFailed { operation, status });
    }
    Ok(result)
}

fn require_state_identity(
    operation: u32,
    expected: u64,
    actual: u64,
) -> Result<(), Q1LinearAttentionComponentLoadError> {
    if expected != actual {
        return Err(Q1LinearAttentionComponentLoadError::StateIdentityMismatch {
            operation,
            expected,
            actual,
        });
    }
    Ok(())
}

pub fn load_q1_linear_attention_component(
    artifact_path: impl AsRef<Path>,
    expected_sha256: &str,
) -> Result<LoadedQ1LinearAttentionComponent, Q1LinearAttentionComponentLoadError> {
    let expected = expected_sha256.trim().to_ascii_lowercase();
    if expected.len() != 64 || !expected.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(Q1LinearAttentionComponentLoadError::InvalidExpectedSha256);
    }
    let artifact_path = artifact_path.as_ref();
    if !artifact_path.is_absolute() {
        return Err(Q1LinearAttentionComponentLoadError::ArtifactPathNotAbsolute);
    }
    if !artifact_path.is_file() {
        return Err(Q1LinearAttentionComponentLoadError::ArtifactNotFile(
            artifact_path.to_path_buf(),
        ));
    }
    let actual = sha256_file(artifact_path)?;
    if actual != expected {
        return Err(
            Q1LinearAttentionComponentLoadError::ArtifactSha256Mismatch { expected, actual },
        );
    }
    let library = unsafe { Library::new(artifact_path) }
        .map_err(|error| Q1LinearAttentionComponentLoadError::DynamicLoad(error.to_string()))?;
    let entrypoint = unsafe {
        library
            .get::<Q1LinearAttentionComponentEntrypointV1>(ENTRYPOINT)
            .map_err(|error| {
                Q1LinearAttentionComponentLoadError::EntrypointMissing(error.to_string())
            })?
    };
    let component_pointer = unsafe { entrypoint(Q1_LINEAR_ATTENTION_COMPONENT_ABI_V1) };
    let component = unsafe { component_pointer.as_ref() }
        .ok_or(Q1LinearAttentionComponentLoadError::EntrypointRejectedAbi)?;
    if !component.is_well_formed() {
        return Err(Q1LinearAttentionComponentLoadError::InvalidComponentContract);
    }
    let module_id = unsafe {
        slice::from_raw_parts(
            component.module_id_ptr,
            usize::try_from(component.module_id_len)
                .map_err(|_| Q1LinearAttentionComponentLoadError::InvalidModuleId)?,
        )
    };
    let module_id = std::str::from_utf8(module_id)
        .map_err(|_| Q1LinearAttentionComponentLoadError::InvalidModuleId)?
        .to_owned();
    if module_id != Q1_LINEAR_ATTENTION_COMPONENT_MODULE_ID {
        return Err(Q1LinearAttentionComponentLoadError::InvalidModuleId);
    }
    let execute_linear_block = unsafe {
        match library.get::<Q1LinearBlockComponentEntrypointV1>(BLOCK_ENTRYPOINT) {
            Ok(entrypoint) => {
                let pointer = entrypoint(Q1_LINEAR_BLOCK_COMPONENT_ABI_V1);
                let block = pointer
                    .as_ref()
                    .ok_or(Q1LinearAttentionComponentLoadError::InvalidLinearBlockContract)?;
                if !block.is_well_formed() {
                    return Err(Q1LinearAttentionComponentLoadError::InvalidLinearBlockContract);
                }
                let block_module_id = slice::from_raw_parts(
                    block.module_id_ptr,
                    usize::try_from(block.module_id_len).map_err(|_| {
                        Q1LinearAttentionComponentLoadError::InvalidLinearBlockContract
                    })?,
                );
                if std::str::from_utf8(block_module_id).ok() != Some(BLOCK_MODULE_ID) {
                    return Err(Q1LinearAttentionComponentLoadError::InvalidLinearBlockContract);
                }
                Some(
                    block
                        .execute
                        .ok_or(Q1LinearAttentionComponentLoadError::InvalidLinearBlockContract)?,
                )
            }
            Err(_) => None,
        }
    };
    let execute_full_block = unsafe {
        match library.get::<Q1FullBlockComponentEntrypointV1>(FULL_BLOCK_ENTRYPOINT) {
            Ok(entrypoint) => {
                let pointer = entrypoint(Q1_FULL_BLOCK_COMPONENT_ABI_V1);
                let block = pointer
                    .as_ref()
                    .ok_or(Q1LinearAttentionComponentLoadError::InvalidFullBlockContract)?;
                if !block.is_well_formed() {
                    return Err(Q1LinearAttentionComponentLoadError::InvalidFullBlockContract);
                }
                let module_id = slice::from_raw_parts(
                    block.module_id_ptr,
                    usize::try_from(block.module_id_len).map_err(|_| {
                        Q1LinearAttentionComponentLoadError::InvalidFullBlockContract
                    })?,
                );
                if std::str::from_utf8(module_id).ok() != Some(FULL_BLOCK_MODULE_ID) {
                    return Err(Q1LinearAttentionComponentLoadError::InvalidFullBlockContract);
                }
                Some(
                    block
                        .execute
                        .ok_or(Q1LinearAttentionComponentLoadError::InvalidFullBlockContract)?,
                )
            }
            Err(_) => None,
        }
    };
    let (execute_token_body, token_body_supported_policy_flags) =
        unsafe {
            match library.get::<Q1TokenBodyComponentEntrypointV1>(TOKEN_BODY_ENTRYPOINT) {
                Ok(entrypoint) => {
                    let pointer = entrypoint(Q1_TOKEN_BODY_COMPONENT_ABI_V1);
                    let component = pointer
                        .as_ref()
                        .ok_or(Q1LinearAttentionComponentLoadError::InvalidTokenBodyContract)?;
                    if !component.is_well_formed() {
                        return Err(Q1LinearAttentionComponentLoadError::InvalidTokenBodyContract);
                    }
                    let module_id = slice::from_raw_parts(
                        component.module_id_ptr,
                        usize::try_from(component.module_id_len).map_err(|_| {
                            Q1LinearAttentionComponentLoadError::InvalidTokenBodyContract
                        })?,
                    );
                    if std::str::from_utf8(module_id).ok() != Some(TOKEN_BODY_MODULE_ID) {
                        return Err(Q1LinearAttentionComponentLoadError::InvalidTokenBodyContract);
                    }
                    (
                        Some(component.execute.ok_or(
                            Q1LinearAttentionComponentLoadError::InvalidTokenBodyContract,
                        )?),
                        component.reserved[0],
                    )
                }
                Err(_) => (None, 0),
            }
        };
    let execute_token = unsafe {
        match library.get::<Q1TokenExecutionComponentEntrypointV1>(TOKEN_EXECUTION_ENTRYPOINT) {
            Ok(entrypoint) => {
                let pointer = entrypoint(Q1_TOKEN_EXECUTION_COMPONENT_ABI_V1);
                let component = pointer
                    .as_ref()
                    .ok_or(Q1LinearAttentionComponentLoadError::InvalidTokenExecutionContract)?;
                if !component.is_well_formed() {
                    return Err(Q1LinearAttentionComponentLoadError::InvalidTokenExecutionContract);
                }
                let module_id = slice::from_raw_parts(
                    component.module_id_ptr,
                    usize::try_from(component.module_id_len).map_err(|_| {
                        Q1LinearAttentionComponentLoadError::InvalidTokenExecutionContract
                    })?,
                );
                if std::str::from_utf8(module_id).ok() != Some(TOKEN_EXECUTION_MODULE_ID) {
                    return Err(Q1LinearAttentionComponentLoadError::InvalidTokenExecutionContract);
                }
                Some(
                    component.execute.ok_or(
                        Q1LinearAttentionComponentLoadError::InvalidTokenExecutionContract,
                    )?,
                )
            }
            Err(_) => None,
        }
    };
    let execute_token_chain = unsafe {
        match library.get::<Q1TokenChainComponentEntrypointV1>(TOKEN_CHAIN_ENTRYPOINT) {
            Ok(entrypoint) => {
                let pointer = entrypoint(Q1_TOKEN_CHAIN_COMPONENT_ABI_V1);
                let component = pointer
                    .as_ref()
                    .ok_or(Q1LinearAttentionComponentLoadError::InvalidTokenChainContract)?;
                if !component.is_well_formed() {
                    return Err(Q1LinearAttentionComponentLoadError::InvalidTokenChainContract);
                }
                let module_id = slice::from_raw_parts(
                    component.module_id_ptr,
                    usize::try_from(component.module_id_len).map_err(|_| {
                        Q1LinearAttentionComponentLoadError::InvalidTokenChainContract
                    })?,
                );
                if std::str::from_utf8(module_id).ok() != Some(TOKEN_CHAIN_MODULE_ID) {
                    return Err(Q1LinearAttentionComponentLoadError::InvalidTokenChainContract);
                }
                Some(
                    component
                        .execute
                        .ok_or(Q1LinearAttentionComponentLoadError::InvalidTokenChainContract)?,
                )
            }
            Err(_) => None,
        }
    };
    let execute_token_chain_profile =
        unsafe {
            match library
                .get::<Q1TokenChainProfileComponentEntrypointV1>(TOKEN_CHAIN_PROFILE_ENTRYPOINT)
            {
                Ok(entrypoint) => {
                    let pointer = entrypoint(Q1_TOKEN_CHAIN_PROFILE_COMPONENT_ABI_V1);
                    let component = pointer.as_ref().ok_or(
                        Q1LinearAttentionComponentLoadError::InvalidTokenChainProfileContract,
                    )?;
                    if !component.is_well_formed() {
                        return Err(
                            Q1LinearAttentionComponentLoadError::InvalidTokenChainProfileContract,
                        );
                    }
                    let module_id = slice::from_raw_parts(
                        component.module_id_ptr,
                        usize::try_from(component.module_id_len).map_err(|_| {
                            Q1LinearAttentionComponentLoadError::InvalidTokenChainProfileContract
                        })?,
                    );
                    if std::str::from_utf8(module_id).ok() != Some(TOKEN_CHAIN_PROFILE_MODULE_ID) {
                        return Err(
                            Q1LinearAttentionComponentLoadError::InvalidTokenChainProfileContract,
                        );
                    }
                    Some(component.execute.ok_or(
                        Q1LinearAttentionComponentLoadError::InvalidTokenChainProfileContract,
                    )?)
                }
                Err(_) => None,
            }
        };
    Ok(LoadedQ1LinearAttentionComponent {
        create_state: component
            .create_state
            .ok_or(Q1LinearAttentionComponentLoadError::InvalidComponentContract)?,
        execute: component
            .execute
            .ok_or(Q1LinearAttentionComponentLoadError::InvalidComponentContract)?,
        destroy_state: component
            .destroy_state
            .ok_or(Q1LinearAttentionComponentLoadError::InvalidComponentContract)?,
        execute_linear_block,
        execute_full_block,
        execute_token_body,
        execute_token,
        execute_token_chain,
        execute_token_chain_profile,
        inspection: Q1LinearAttentionComponentInspection {
            artifact_path: artifact_path.to_path_buf(),
            artifact_sha256: actual,
            module_id,
            abi_version: component.abi_version,
            capability_flags: component.capability_flags,
            linear_block_available: execute_linear_block.is_some(),
            full_block_available: execute_full_block.is_some(),
            token_body_available: execute_token_body.is_some(),
            token_body_supported_policy_flags,
            token_execution_available: execute_token.is_some(),
            token_chain_available: execute_token_chain.is_some(),
            token_chain_profile_available: execute_token_chain_profile.is_some(),
        },
        _library: ManuallyDrop::new(library),
    })
}

fn sha256_file(path: &Path) -> Result<String, Q1LinearAttentionComponentLoadError> {
    let mut file = File::open(path).map_err(Q1LinearAttentionComponentLoadError::ArtifactRead)?;
    let mut digest = Sha256::new();
    let mut buffer = [0u8; 1024 * 1024];
    loop {
        let count = file
            .read(&mut buffer)
            .map_err(Q1LinearAttentionComponentLoadError::ArtifactRead)?;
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
            load_q1_linear_attention_component("relative.so", "not-a-digest"),
            Err(Q1LinearAttentionComponentLoadError::InvalidExpectedSha256)
        ));
        assert!(matches!(
            load_q1_linear_attention_component("relative.so", &"0".repeat(64)),
            Err(Q1LinearAttentionComponentLoadError::ArtifactPathNotAbsolute)
        ));
    }

    #[test]
    fn state_identity_is_checked_at_the_loader_boundary() {
        assert!(require_state_identity(2, 7, 7).is_ok());
        assert!(matches!(
            require_state_identity(3, 7, 8),
            Err(Q1LinearAttentionComponentLoadError::StateIdentityMismatch {
                operation: 3,
                expected: 7,
                actual: 8,
            })
        ));
    }
}
