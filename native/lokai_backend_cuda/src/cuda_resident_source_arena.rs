//! Verified immutable host payloads packed into one session-owned CUDA arena.

use crate::qwen35_block_tail_runtime::{allocate, open_first, symbol, DeviceAllocation};
use libc::{c_int, c_void};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::sync::OnceLock;
use std::time::Instant;

const CUDA_MEMCPY_HOST_TO_DEVICE: c_int = 1;
const SOURCE_ALIGNMENT: usize = 256;

type CudaMemcpy = unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> c_int;

#[derive(Clone, Copy)]
struct RuntimeApi {
    _handle: usize,
    memcpy: CudaMemcpy,
}

unsafe impl Send for RuntimeApi {}
unsafe impl Sync for RuntimeApi {}

static RUNTIME: OnceLock<Result<RuntimeApi, String>> = OnceLock::new();

fn runtime_api() -> Result<RuntimeApi, String> {
    RUNTIME
        .get_or_init(|| {
            let handle = open_first(&["libcudart.so.12", "libcudart.so"])?;
            unsafe {
                Ok(RuntimeApi {
                    _handle: handle,
                    memcpy: symbol(handle, "cudaMemcpy")?,
                })
            }
        })
        .clone()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaResidentSourceInput<'a> {
    pub role: u32,
    pub expected_payload_sha256: [u8; 32],
    pub payload: &'a [u8],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaResidentSourceView {
    pub role: u32,
    pub payload_sha256: [u8; 32],
    pub payload_bytes: u64,
    arena_offset: usize,
    pointer: *const c_void,
}

unsafe impl Send for CudaResidentSourceView {}
unsafe impl Sync for CudaResidentSourceView {}

impl CudaResidentSourceView {
    pub fn device_address(&self) -> u64 {
        self.pointer as usize as u64
    }

    pub fn arena_offset(&self) -> usize {
        self.arena_offset
    }
}

pub struct CudaResidentSourceArena {
    allocation: DeviceAllocation,
    views: Vec<CudaResidentSourceView>,
    source_bytes: u64,
    packed_device_bytes: u64,
    hash_wall_us: u64,
    upload_wall_us: u64,
}

unsafe impl Send for CudaResidentSourceArena {}

impl CudaResidentSourceArena {
    pub fn upload_verified(
        inputs: &[CudaResidentSourceInput<'_>],
        maximum_source_bytes: u64,
        label: &str,
    ) -> Result<Self, String> {
        if inputs.is_empty() || maximum_source_bytes == 0 || label.trim().is_empty() {
            return Err(format!("cuda_resident_source_invalid_request:{label}"));
        }
        let mut roles = BTreeSet::new();
        let mut source_bytes = 0u64;
        let mut offsets = Vec::with_capacity(inputs.len());
        let mut packed_bytes = 0usize;
        let hash_started = Instant::now();
        for input in inputs {
            if !roles.insert(input.role) {
                return Err(format!(
                    "cuda_resident_source_duplicate_role:{}:{}",
                    label, input.role
                ));
            }
            if input.payload.is_empty() {
                return Err(format!(
                    "cuda_resident_source_empty_payload:{}:{}",
                    label, input.role
                ));
            }
            let actual: [u8; 32] = Sha256::digest(input.payload).into();
            if actual != input.expected_payload_sha256 {
                return Err(format!(
                    "cuda_resident_source_payload_sha256_mismatch:{}:{}",
                    label, input.role
                ));
            }
            source_bytes = source_bytes
                .checked_add(input.payload.len() as u64)
                .ok_or_else(|| format!("cuda_resident_source_bytes_overflow:{label}"))?;
            packed_bytes = align_up(packed_bytes)?;
            offsets.push(packed_bytes);
            packed_bytes = packed_bytes
                .checked_add(input.payload.len())
                .ok_or_else(|| format!("cuda_resident_source_arena_overflow:{label}"))?;
        }
        let hash_wall_us = hash_started.elapsed().as_micros().min(u64::MAX as u128) as u64;
        if source_bytes > maximum_source_bytes {
            return Err(format!(
                "cuda_resident_source_limit_exceeded:{label}:{source_bytes}>{maximum_source_bytes}"
            ));
        }

        let api = runtime_api()?;
        let allocation = allocate(packed_bytes, label)?;
        let upload_started = Instant::now();
        let mut views = Vec::with_capacity(inputs.len());
        for (input, offset) in inputs.iter().zip(offsets) {
            let destination = unsafe { allocation.pointer.cast::<u8>().add(offset).cast() };
            let status = unsafe {
                (api.memcpy)(
                    destination,
                    input.payload.as_ptr().cast(),
                    input.payload.len(),
                    CUDA_MEMCPY_HOST_TO_DEVICE,
                )
            };
            if status != 0 {
                return Err(format!(
                    "cuda_resident_source_upload_failed:{}:{}:{status}",
                    label, input.role
                ));
            }
            views.push(CudaResidentSourceView {
                role: input.role,
                payload_sha256: input.expected_payload_sha256,
                payload_bytes: input.payload.len() as u64,
                arena_offset: offset,
                pointer: destination.cast_const(),
            });
        }
        let upload_wall_us = upload_started.elapsed().as_micros().min(u64::MAX as u128) as u64;
        Ok(Self {
            allocation,
            views,
            source_bytes,
            packed_device_bytes: packed_bytes as u64,
            hash_wall_us,
            upload_wall_us,
        })
    }

    pub fn view(&self, role: u32) -> Result<CudaResidentSourceView, String> {
        self.views
            .iter()
            .copied()
            .find(|view| view.role == role)
            .ok_or_else(|| format!("cuda_resident_source_role_missing:{role}"))
    }

    pub fn source_bytes(&self) -> u64 {
        self.source_bytes
    }

    pub fn packed_device_bytes(&self) -> u64 {
        self.packed_device_bytes
    }

    pub fn hash_wall_us(&self) -> u64 {
        self.hash_wall_us
    }

    pub fn upload_wall_us(&self) -> u64 {
        self.upload_wall_us
    }

    pub fn receipt(&self) -> Value {
        json!({
            "schema_version": "lokai.cuda_resident_source_arena.v1",
            "control_owner": "lokai_backend_cuda::cuda_resident_source_arena",
            "source_count": self.views.len(),
            "source_bytes": self.source_bytes,
            "packed_device_bytes": self.packed_device_bytes,
            "allocation_bytes": self.allocation.bytes,
            "hash_wall_us": self.hash_wall_us,
            "upload_wall_us": self.upload_wall_us,
            "process_local_address_serialized": false,
            "roles": self.views.iter().map(|view| json!({
                "role": view.role,
                "payload_bytes": view.payload_bytes,
                "payload_sha256": hex_sha256(view.payload_sha256),
                "arena_offset": view.arena_offset,
            })).collect::<Vec<_>>(),
        })
    }
}

fn align_up(value: usize) -> Result<usize, String> {
    value
        .checked_add(SOURCE_ALIGNMENT - 1)
        .map(|value| value & !(SOURCE_ALIGNMENT - 1))
        .ok_or_else(|| "cuda_resident_source_alignment_overflow".to_string())
}

fn hex_sha256(value: [u8; 32]) -> String {
    let mut output = String::with_capacity(64);
    for byte in value {
        use std::fmt::Write;
        let _ = write!(output, "{byte:02x}");
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bad_hash_and_duplicate_role_fail_before_cuda_use() {
        let payload = [1u8, 2, 3, 4];
        let bad = CudaResidentSourceInput {
            role: 1,
            expected_payload_sha256: [0; 32],
            payload: &payload,
        };
        assert!(matches!(
            CudaResidentSourceArena::upload_verified(&[bad], 1024, "test"),
            Err(error) if error.contains("payload_sha256_mismatch")
        ));

        let digest: [u8; 32] = Sha256::digest(payload).into();
        let valid = CudaResidentSourceInput {
            role: 1,
            expected_payload_sha256: digest,
            payload: &payload,
        };
        assert!(matches!(
            CudaResidentSourceArena::upload_verified(&[valid, valid], 1024, "test"),
            Err(error) if error.contains("duplicate_role")
        ));
    }
}
