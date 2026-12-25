//! Packed session ownership for the 16 Bonsai Q1 full-attention KV caches.

use crate::cuda_session_stream::CudaSessionStream;
use crate::kv_cache_codec::KvCacheBf16Codec;
use crate::kv_cache_dtype::KvCacheDtype;
use crate::q1_full_block_contract::{Q1_FULL_BLOCK_KV_SIZE, Q1_FULL_BLOCK_MAX_QUALIFIED_ROWS};
use crate::q1_token_body_contract::Q1_TOKEN_BODY_FULL_BLOCK_COUNT;
use crate::qwen35_block_tail_runtime::{
    allocate, copy_device_to_device, copy_device_to_host, copy_host_to_device, DeviceAllocation,
};
use libc::c_void;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::mem::size_of;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

const KV_ALIGNMENT: usize = 256;
const QWEN35_FULL_ATTENTION_KV_MAX_SUPPORTED_ROWS: u64 = 65_536;

fn storage_row_limit(dtype: KvCacheDtype) -> u64 {
    match dtype {
        KvCacheDtype::F32 => QWEN35_FULL_ATTENTION_KV_MAX_SUPPORTED_ROWS,
        KvCacheDtype::Bf16 => crate::q1_full_block_contract::Q1_FULL_BLOCK_MAX_TILED_ROWS,
    }
}
const PORTABLE_FULL_KV_MAGIC: [u8; 8] = *b"LKQ4FKV1";
const PORTABLE_FULL_KV_VERSION: u32 = 1;
const PORTABLE_FULL_KV_HEADER_BYTES: u64 = 8 + 4 + 4 + 8 + 8 + 8 + 32;
const PORTABLE_FULL_KV_TYPED_VERSION: u32 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q1FullAttentionKvAddresses {
    pub block_ordinal: u32,
    pub dtype: KvCacheDtype,
    pub k_cache_device_address: u64,
    pub v_cache_device_address: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct KvLayout {
    block_ordinal: u32,
    k_offset: usize,
    v_offset: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct KvMatrixLayout {
    lineage_ordinal: u32,
    block_ordinal: u32,
    k_offset: usize,
    v_offset: usize,
}

pub struct Q1FullAttentionKvCacheSet {
    arena: DeviceAllocation,
    stream: Arc<CudaSessionStream>,
    layouts: Vec<KvLayout>,
    capacity_rows: u64,
    bytes_per_cache: usize,
    dtype: KvCacheDtype,
    q8_history: bool,
    synchronized: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Q1FullAttentionPrefixForkReceipt {
    pub cache_rows: u64,
    pub block_count: u64,
    pub copied_bytes: u64,
    pub copy_count: u64,
    pub elapsed_us: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Q1FullAttentionPrefixCheckpointReceipt {
    pub operation: &'static str,
    pub cache_rows: u64,
    pub block_count: u64,
    pub copied_bytes: u64,
    pub copy_count: u64,
    pub elapsed_us: u64,
}

/// Device-only reusable snapshot containing only populated K/V prefix rows.
pub struct Q1FullAttentionPrefixCheckpoint {
    arena: DeviceAllocation,
    layouts: Vec<KvLayout>,
    cache_rows: u64,
    capacity_rows: u64,
    bytes_per_cache: usize,
    dtype: KvCacheDtype,
    stream_address: u64,
}

/// Host-owned, address-free full-attention prefix state. The payload is K/V
/// data only, ordered by block ordinal and then K/V role.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Q1FullAttentionPortableCheckpoint {
    block_ordinals: Vec<u32>,
    cache_rows: u64,
    bytes_per_row: u64,
    payload: Vec<u8>,
    payload_sha256: [u8; 32],
    dtype: KvCacheDtype,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Q1FullAttentionPortableCheckpointReceipt {
    pub operation: &'static str,
    pub cache_rows: u64,
    pub block_count: u64,
    pub copied_bytes: u64,
    pub copy_count: u64,
    pub payload_sha256: String,
    pub elapsed_us: u64,
    pub storage_dtype: &'static str,
    pub active_dtype: &'static str,
    pub codec_launch_count: u64,
    pub device_scratch_bytes: u64,
}

unsafe impl Send for Q1FullAttentionPrefixCheckpoint {}

impl Q1FullAttentionPrefixCheckpoint {
    pub fn resident_bytes(&self) -> u64 {
        self.arena.bytes as u64
    }

    pub fn cache_rows(&self) -> u64 {
        self.cache_rows
    }
}

impl Q1FullAttentionPortableCheckpoint {
    pub fn dtype(&self) -> KvCacheDtype {
        self.dtype
    }

    pub fn cache_rows(&self) -> u64 {
        self.cache_rows
    }

    pub fn payload_bytes(&self) -> u64 {
        self.payload.len() as u64
    }

    pub fn payload_sha256_hex(&self) -> String {
        hex_digest(&self.payload_sha256)
    }

    pub fn payload_sha256(&self) -> [u8; 32] {
        self.payload_sha256
    }

    pub fn write_file(&self, path: &Path) -> Result<(), String> {
        self.validate()?;
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .map_err(|error| format!("q1_full_kv_portable_create:{}:{error}", path.display()))?;
        let version = if self.dtype == KvCacheDtype::F32 {
            PORTABLE_FULL_KV_VERSION
        } else {
            PORTABLE_FULL_KV_TYPED_VERSION
        };
        file.write_all(&PORTABLE_FULL_KV_MAGIC)
            .and_then(|_| file.write_all(&version.to_le_bytes()))
            .and_then(|_| file.write_all(&(self.block_ordinals.len() as u32).to_le_bytes()))
            .and_then(|_| file.write_all(&self.cache_rows.to_le_bytes()))
            .and_then(|_| file.write_all(&self.bytes_per_row.to_le_bytes()))
            .and_then(|_| file.write_all(&(self.payload.len() as u64).to_le_bytes()))
            .and_then(|_| file.write_all(&self.payload_sha256))
            .map_err(|error| format!("q1_full_kv_portable_header_write:{error}"))?;
        if version == PORTABLE_FULL_KV_TYPED_VERSION {
            file.write_all(&(self.dtype as u32).to_le_bytes())
                .map_err(|error| format!("q1_full_kv_portable_dtype_write:{error}"))?;
        }
        for block in &self.block_ordinals {
            file.write_all(&block.to_le_bytes())
                .map_err(|error| format!("q1_full_kv_portable_block_write:{error}"))?;
        }
        file.write_all(&self.payload)
            .and_then(|_| file.sync_all())
            .map_err(|error| format!("q1_full_kv_portable_payload_write:{error}"))
    }

    pub fn read_file(path: &Path) -> Result<Self, String> {
        let mut file = File::open(path)
            .map_err(|error| format!("q1_full_kv_portable_open:{}:{error}", path.display()))?;
        let magic = read_array::<8>(&mut file, "full_kv_magic")?;
        let version = u32::from_le_bytes(read_array::<4>(&mut file, "full_kv_version")?);
        let block_count = u32::from_le_bytes(read_array::<4>(&mut file, "full_kv_blocks")?);
        let cache_rows = u64::from_le_bytes(read_array::<8>(&mut file, "full_kv_rows")?);
        let bytes_per_row = u64::from_le_bytes(read_array::<8>(&mut file, "full_kv_row_bytes")?);
        let payload_bytes =
            u64::from_le_bytes(read_array::<8>(&mut file, "full_kv_payload_bytes")?);
        let payload_sha256 = read_array::<32>(&mut file, "full_kv_payload_sha256")?;
        let dtype = match version {
            PORTABLE_FULL_KV_VERSION => KvCacheDtype::F32,
            PORTABLE_FULL_KV_TYPED_VERSION => KvCacheDtype::from_code(u32::from_le_bytes(
                read_array::<4>(&mut file, "full_kv_dtype")?,
            ))?,
            _ => return Err("q1_full_kv_portable_version_unsupported".into()),
        };
        let expected_bytes_per_row = dtype.row_bytes(Q1_FULL_BLOCK_KV_SIZE)?;
        let expected_payload = cache_rows
            .checked_mul(expected_bytes_per_row)
            .and_then(|bytes| bytes.checked_mul(2))
            .and_then(|bytes| bytes.checked_mul(u64::from(block_count)))
            .ok_or_else(|| "q1_full_kv_portable_payload_size_overflow".to_string())?;
        if magic != PORTABLE_FULL_KV_MAGIC
            || block_count != Q1_TOKEN_BODY_FULL_BLOCK_COUNT as u32
            || cache_rows == 0
            || cache_rows > storage_row_limit(dtype)
            || bytes_per_row != expected_bytes_per_row
            || payload_bytes != expected_payload
        {
            return Err("q1_full_kv_portable_header_invalid".into());
        }
        let expected_file_bytes = PORTABLE_FULL_KV_HEADER_BYTES
            .checked_add(if version == PORTABLE_FULL_KV_TYPED_VERSION {
                4
            } else {
                0
            })
            .and_then(|bytes| bytes.checked_add(u64::from(block_count) * size_of::<u32>() as u64))
            .and_then(|bytes| bytes.checked_add(payload_bytes))
            .ok_or_else(|| "q1_full_kv_portable_file_size_overflow".to_string())?;
        let actual_file_bytes = file
            .metadata()
            .map_err(|error| format!("q1_full_kv_portable_metadata:{error}"))?
            .len();
        if actual_file_bytes != expected_file_bytes {
            return Err(format!(
                "q1_full_kv_portable_file_size:{actual_file_bytes}!={expected_file_bytes}"
            ));
        }
        let mut block_ordinals = Vec::with_capacity(block_count as usize);
        for _ in 0..block_count {
            block_ordinals.push(u32::from_le_bytes(read_array::<4>(
                &mut file,
                "full_kv_block",
            )?));
        }
        let payload_len = usize::try_from(payload_bytes)
            .map_err(|_| "q1_full_kv_portable_payload_usize_overflow".to_string())?;
        let mut payload = vec![0u8; payload_len];
        file.read_exact(&mut payload)
            .map_err(|error| format!("q1_full_kv_portable_payload_read:{error}"))?;
        let mut trailing = [0u8; 1];
        if file
            .read(&mut trailing)
            .map_err(|error| format!("q1_full_kv_portable_trailing_read:{error}"))?
            != 0
        {
            return Err("q1_full_kv_portable_trailing_bytes".into());
        }
        let checkpoint = Self {
            block_ordinals,
            cache_rows,
            bytes_per_row,
            payload,
            payload_sha256,
            dtype,
        };
        checkpoint.validate()?;
        if Sha256::digest(&checkpoint.payload).as_slice() != checkpoint.payload_sha256 {
            return Err("q1_full_kv_portable_payload_identity".into());
        }
        Ok(checkpoint)
    }

    fn validate(&self) -> Result<(), String> {
        let expected_bytes_per_row = self.dtype.row_bytes(Q1_FULL_BLOCK_KV_SIZE)?;
        if self.cache_rows == 0
            || self.cache_rows > storage_row_limit(self.dtype)
            || self.bytes_per_row != expected_bytes_per_row
            || self.block_ordinals.len() != Q1_TOKEN_BODY_FULL_BLOCK_COUNT as usize
            || self
                .block_ordinals
                .windows(2)
                .any(|pair| pair[0] >= pair[1])
        {
            return Err("q1_full_kv_portable_contract".into());
        }
        let expected = usize::try_from(self.cache_rows)
            .ok()
            .and_then(|rows| rows.checked_mul(self.bytes_per_row as usize))
            .and_then(|bytes| bytes.checked_mul(2))
            .and_then(|bytes| bytes.checked_mul(self.block_ordinals.len()))
            .ok_or_else(|| "q1_full_kv_portable_size_overflow".to_string())?;
        // Payload bytes and digest are private and immutable. Capture hashes
        // once; the file reader verifies untrusted bytes once. Rehashing here
        // taxed every write and restore with another multi-GiB CPU scan.
        if self.payload.len() != expected {
            return Err("q1_full_kv_portable_payload_identity".into());
        }
        Ok(())
    }
}

unsafe impl Send for Q1FullAttentionKvCacheSet {}

// The sealed prefix stores 128 signed bytes and a float scale per
// channel. A full page is independent of the append window. Round up
// for the final partial page; K and V own distinct planes.
pub(crate) const Q1_RING_ROWS: u32 = 16_384;
pub(crate) const Q1_HISTORY_PAGE: u32 = 128;
pub(crate) const Q1_EXACT_TAIL: u32 = 8_192;

fn q8_plane_bytes(rows: u64) -> Result<usize, String> {
    if !(65_536..=crate::q1_full_block_contract::Q1_FULL_BLOCK_MAX_TILED_ROWS).contains(&rows) {
        return Err("q1_q8_history_capacity".into());
    }
    let ring = Q1_RING_ROWS as usize * size_of::<u16>();
    let page = Q1_HISTORY_PAGE as usize + size_of::<f32>();
    Ok(Q1_FULL_BLOCK_KV_SIZE as usize
        * (ring + page * (rows as usize).div_ceil(Q1_HISTORY_PAGE as usize)))
}

impl Q1FullAttentionKvCacheSet {
    pub fn allocate(
        stream: Arc<CudaSessionStream>,
        block_ordinals: &[u32],
        capacity_rows: u64,
        label: &str,
    ) -> Result<Self, String> {
        Self::allocate_with_maximum(
            stream,
            block_ordinals,
            capacity_rows,
            Q1_FULL_BLOCK_MAX_QUALIFIED_ROWS,
            label,
        )
    }

    pub fn allocate_with_maximum(
        stream: Arc<CudaSessionStream>,
        block_ordinals: &[u32],
        capacity_rows: u64,
        maximum_capacity_rows: u64,
        label: &str,
    ) -> Result<Self, String> {
        Self::allocate_with_dtype(
            stream,
            block_ordinals,
            capacity_rows,
            maximum_capacity_rows,
            KvCacheDtype::F32,
            label,
        )
    }

    pub fn allocate_with_dtype(
        stream: Arc<CudaSessionStream>,
        block_ordinals: &[u32],
        capacity_rows: u64,
        maximum_capacity_rows: u64,
        dtype: KvCacheDtype,
        label: &str,
    ) -> Result<Self, String> {
        Self::allocate_with_layout(
            stream, block_ordinals, capacity_rows, maximum_capacity_rows, dtype, false, label,
        )
    }

    /// The ring is only for the Q1 append-only CUDA execution path. Do
    /// not infer it from the ingress dtype shared with other models.
    pub fn allocate_with_layout(
        stream: Arc<CudaSessionStream>,
        block_ordinals: &[u32],
        capacity_rows: u64,
        maximum_capacity_rows: u64,
        dtype: KvCacheDtype,
        q8_history: bool,
        label: &str,
    ) -> Result<Self, String> {
        if label.is_empty() {
            return Err("q1_full_kv_label_empty".into());
        }
        if block_ordinals.len() != Q1_TOKEN_BODY_FULL_BLOCK_COUNT as usize {
            return Err(format!(
                "q1_full_kv_block_count:{}!={}",
                block_ordinals.len(),
                Q1_TOKEN_BODY_FULL_BLOCK_COUNT
            ));
        }
        if maximum_capacity_rows == 0
            || maximum_capacity_rows > storage_row_limit(dtype)
            || capacity_rows == 0
            || capacity_rows > maximum_capacity_rows
        {
            return Err(format!(
                "q1_full_kv_capacity:{capacity_rows}:max={maximum_capacity_rows}"
            ));
        }
        let unique = block_ordinals.iter().copied().collect::<BTreeSet<_>>();
        if unique.len() != block_ordinals.len() || unique.iter().any(|block| *block >= 64) {
            return Err("q1_full_kv_block_identity_invalid".into());
        }
        if block_ordinals.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err("q1_full_kv_blocks_not_strictly_ordered".into());
        }
        let values_per_cache = capacity_rows
            .checked_mul(Q1_FULL_BLOCK_KV_SIZE)
            .ok_or_else(|| "q1_full_kv_values_overflow".to_string())?;
        let bytes_per_cache = if q8_history {
            if dtype != KvCacheDtype::Bf16 {
                return Err("q1_history_requires_bf16_input".into());
            }
            q8_plane_bytes(capacity_rows)?
        } else {
            usize::try_from(values_per_cache)
                .map_err(|_| "q1_full_kv_values_usize_overflow".to_string())?
                .checked_mul(dtype.element_bytes())
                .ok_or_else(|| "q1_full_kv_cache_bytes_overflow".to_string())?
        };
        let mut cursor = 0usize;
        let mut layouts = Vec::with_capacity(block_ordinals.len());
        for block_ordinal in block_ordinals {
            let k_offset = take_region(&mut cursor, bytes_per_cache)?;
            let v_offset = take_region(&mut cursor, bytes_per_cache)?;
            layouts.push(KvLayout {
                block_ordinal: *block_ordinal,
                k_offset,
                v_offset,
            });
        }
        let arena = allocate(cursor, &format!("{label}.full_attention_kv"))?;
        Ok(Self {
            arena,
            stream,
            layouts,
            capacity_rows,
            bytes_per_cache,
            dtype,
            q8_history,
            synchronized: false,
        })
    }

    pub fn addresses(&self, block_ordinal: u32) -> Result<Q1FullAttentionKvAddresses, String> {
        let index = self
            .layouts
            .binary_search_by_key(&block_ordinal, |layout| layout.block_ordinal)
            .map_err(|_| format!("q1_full_kv_block_missing:b{block_ordinal}"))?;
        let layout = self.layouts[index];
        Ok(Q1FullAttentionKvAddresses {
            block_ordinal,
            dtype: self.dtype,
            k_cache_device_address: pointer_at(&self.arena, layout.k_offset)? as usize as u64,
            v_cache_device_address: pointer_at(&self.arena, layout.v_offset)? as usize as u64,
        })
    }

    pub fn has_q8_history(&self) -> bool {
        self.q8_history
    }

    pub fn require_flat_prefix(&self) -> Result<(), String> {
        if self.q8_history {
            return Err("q1_q8_history_append_only".into());
        }
        Ok(())
    }

    pub fn capacity_rows(&self) -> u64 {
        self.capacity_rows
    }

    pub fn dtype(&self) -> KvCacheDtype {
        self.dtype
    }

    pub fn total_bytes(&self) -> u64 {
        self.arena.bytes as u64
    }

    /// Copy the populated prefix of every full-attention K/V cache from a
    /// sibling lineage. Unused cache capacity remains untouched.
    pub fn fork_prefix_from(
        &self,
        source: &Q1FullAttentionKvCacheSet,
        cache_rows: u64,
    ) -> Result<Q1FullAttentionPrefixForkReceipt, String> {
        self.require_flat_prefix()?;
        source.require_flat_prefix()?;
        if cache_rows == 0
            || cache_rows > self.capacity_rows
            || cache_rows > source.capacity_rows
            || self.layouts.len() != source.layouts.len()
            || self.capacity_rows != source.capacity_rows
            || self.bytes_per_cache != source.bytes_per_cache
            || self.dtype != source.dtype
            || self.stream.address() != source.stream.address()
        {
            return Err("q1_full_kv_prefix_fork_contract".into());
        }
        let bytes_per_row = self
            .bytes_per_cache
            .checked_div(self.capacity_rows as usize)
            .filter(|bytes| *bytes > 0)
            .ok_or_else(|| "q1_full_kv_prefix_fork_row_bytes_invalid".to_string())?;
        let copy_bytes = usize::try_from(cache_rows)
            .ok()
            .and_then(|rows| rows.checked_mul(bytes_per_row))
            .ok_or_else(|| "q1_full_kv_prefix_fork_bytes_overflow".to_string())?;
        let started = Instant::now();
        let mut copied_bytes = 0u64;
        let mut copy_count = 0u64;
        for (target, source_layout) in self.layouts.iter().zip(&source.layouts) {
            if target.block_ordinal != source_layout.block_ordinal {
                return Err(format!(
                    "q1_full_kv_prefix_fork_block_mismatch:{}!={}",
                    target.block_ordinal, source_layout.block_ordinal
                ));
            }
            for (target_offset, source_offset, role) in [
                (target.k_offset, source_layout.k_offset, "k"),
                (target.v_offset, source_layout.v_offset, "v"),
            ] {
                copy_device_to_device(
                    pointer_at(&self.arena, target_offset)?,
                    pointer_at(&source.arena, source_offset)? as *const c_void,
                    copy_bytes,
                    &format!("q1_full_kv_prefix_fork.b{}.{}", target.block_ordinal, role),
                )?;
                copied_bytes = copied_bytes.saturating_add(copy_bytes as u64);
                copy_count = copy_count.saturating_add(1);
            }
        }
        Ok(Q1FullAttentionPrefixForkReceipt {
            cache_rows,
            block_count: self.layouts.len() as u64,
            copied_bytes,
            copy_count,
            elapsed_us: started.elapsed().as_micros().min(u64::MAX as u128) as u64,
        })
    }

    pub fn capture_prefix_checkpoint(
        &self,
        cache_rows: u64,
        label: &str,
    ) -> Result<
        (
            Q1FullAttentionPrefixCheckpoint,
            Q1FullAttentionPrefixCheckpointReceipt,
        ),
        String,
    > {
        self.require_flat_prefix()?;
        if cache_rows == 0 || cache_rows > self.capacity_rows || label.is_empty() {
            return Err("q1_full_kv_prefix_checkpoint_capture_contract".into());
        }
        self.stream
            .synchronize("q1_full_kv_prefix_checkpoint.capture_ready")?;
        let started = Instant::now();
        let bytes_per_row = self
            .bytes_per_cache
            .checked_div(self.capacity_rows as usize)
            .filter(|bytes| *bytes > 0)
            .ok_or_else(|| "q1_full_kv_prefix_checkpoint_row_bytes_invalid".to_string())?;
        let copy_bytes = usize::try_from(cache_rows)
            .ok()
            .and_then(|rows| rows.checked_mul(bytes_per_row))
            .ok_or_else(|| "q1_full_kv_prefix_checkpoint_bytes_overflow".to_string())?;
        let mut cursor = 0usize;
        let mut layouts = Vec::with_capacity(self.layouts.len());
        for layout in &self.layouts {
            layouts.push(KvLayout {
                block_ordinal: layout.block_ordinal,
                k_offset: take_region(&mut cursor, copy_bytes)?,
                v_offset: take_region(&mut cursor, copy_bytes)?,
            });
        }
        let arena = allocate(cursor, &format!("{label}.full_kv_prefix_checkpoint"))?;
        let mut copied_bytes = 0u64;
        let mut copy_count = 0u64;
        for (source, checkpoint_layout) in self.layouts.iter().zip(&layouts) {
            if source.block_ordinal != checkpoint_layout.block_ordinal {
                return Err("q1_full_kv_prefix_checkpoint_capture_identity".into());
            }
            for (source_offset, target_offset, role) in [
                (source.k_offset, checkpoint_layout.k_offset, "k"),
                (source.v_offset, checkpoint_layout.v_offset, "v"),
            ] {
                copy_device_to_device(
                    pointer_at(&arena, target_offset)?,
                    pointer_at(&self.arena, source_offset)? as *const c_void,
                    copy_bytes,
                    &format!(
                        "q1_full_kv_prefix_checkpoint.capture.b{}.{}",
                        source.block_ordinal, role
                    ),
                )?;
                copied_bytes = copied_bytes.saturating_add(copy_bytes as u64);
                copy_count = copy_count.saturating_add(1);
            }
        }
        let checkpoint = Q1FullAttentionPrefixCheckpoint {
            arena,
            layouts,
            cache_rows,
            capacity_rows: self.capacity_rows,
            bytes_per_cache: self.bytes_per_cache,
            dtype: self.dtype,
            stream_address: self.stream.address(),
        };
        let receipt = Q1FullAttentionPrefixCheckpointReceipt {
            operation: "capture",
            cache_rows,
            block_count: self.layouts.len() as u64,
            copied_bytes,
            copy_count,
            elapsed_us: started.elapsed().as_micros().min(u64::MAX as u128) as u64,
        };
        Ok((checkpoint, receipt))
    }

    pub fn restore_prefix_checkpoint(
        &self,
        checkpoint: &Q1FullAttentionPrefixCheckpoint,
    ) -> Result<Q1FullAttentionPrefixCheckpointReceipt, String> {
        self.require_flat_prefix()?;
        if checkpoint.cache_rows == 0
            || checkpoint.cache_rows > self.capacity_rows
            || checkpoint.capacity_rows != self.capacity_rows
            || checkpoint.bytes_per_cache != self.bytes_per_cache
            || checkpoint.dtype != self.dtype
            || checkpoint.stream_address != self.stream.address()
            || checkpoint.layouts.len() != self.layouts.len()
            || checkpoint.arena.bytes == 0
        {
            return Err("q1_full_kv_prefix_checkpoint_restore_contract".into());
        }
        self.stream
            .synchronize("q1_full_kv_prefix_checkpoint.restore_ready")?;
        let started = Instant::now();
        let bytes_per_row = self
            .bytes_per_cache
            .checked_div(self.capacity_rows as usize)
            .filter(|bytes| *bytes > 0)
            .ok_or_else(|| "q1_full_kv_prefix_checkpoint_row_bytes_invalid".to_string())?;
        let copy_bytes = usize::try_from(checkpoint.cache_rows)
            .ok()
            .and_then(|rows| rows.checked_mul(bytes_per_row))
            .ok_or_else(|| "q1_full_kv_prefix_checkpoint_bytes_overflow".to_string())?;
        let mut copied_bytes = 0u64;
        let mut copy_count = 0u64;
        for (target, source) in self.layouts.iter().zip(&checkpoint.layouts) {
            if target.block_ordinal != source.block_ordinal {
                return Err(format!(
                    "q1_full_kv_prefix_checkpoint_restore_identity:{}!={}",
                    target.block_ordinal, source.block_ordinal
                ));
            }
            for (target_offset, source_offset, role) in [
                (target.k_offset, source.k_offset, "k"),
                (target.v_offset, source.v_offset, "v"),
            ] {
                copy_device_to_device(
                    pointer_at(&self.arena, target_offset)?,
                    pointer_at(&checkpoint.arena, source_offset)? as *const c_void,
                    copy_bytes,
                    &format!(
                        "q1_full_kv_prefix_checkpoint.restore.b{}.{}",
                        target.block_ordinal, role
                    ),
                )?;
                copied_bytes = copied_bytes.saturating_add(copy_bytes as u64);
                copy_count = copy_count.saturating_add(1);
            }
        }
        Ok(Q1FullAttentionPrefixCheckpointReceipt {
            operation: "restore",
            cache_rows: checkpoint.cache_rows,
            block_count: self.layouts.len() as u64,
            copied_bytes,
            copy_count,
            elapsed_us: started.elapsed().as_micros().min(u64::MAX as u128) as u64,
        })
    }

    pub fn capture_portable_prefix(
        &self,
        cache_rows: u64,
    ) -> Result<
        (
            Q1FullAttentionPortableCheckpoint,
            Q1FullAttentionPortableCheckpointReceipt,
        ),
        String,
    > {
        self.capture_portable_prefix_with_dtype(cache_rows, self.dtype, "", cache_rows)
    }

    pub fn capture_portable_prefix_with_dtype(
        &self,
        cache_rows: u64,
        dtype: KvCacheDtype,
        architecture: &str,
        page_rows: u64,
    ) -> Result<
        (
            Q1FullAttentionPortableCheckpoint,
            Q1FullAttentionPortableCheckpointReceipt,
        ),
        String,
    > {
        self.require_flat_prefix()?;
        if cache_rows == 0 || cache_rows > self.capacity_rows {
            return Err("q1_full_kv_portable_capture_contract".into());
        }
        if self.dtype == KvCacheDtype::Bf16 && dtype != self.dtype {
            return Err("q1_full_kv_portable_capture_requires_matching_primary_bf16_dtype".into());
        }
        let page_rows = page_rows.min(cache_rows);
        if page_rows == 0 {
            return Err("q1_full_kv_portable_page_rows_zero".into());
        }
        self.stream
            .synchronize("q1_full_kv_portable.capture_ready")?;
        let started = Instant::now();
        let bytes_per_row = usize::try_from(dtype.row_bytes(Q1_FULL_BLOCK_KV_SIZE)?)
            .map_err(|_| "q1_full_kv_portable_row_bytes_usize".to_string())?;
        let copy_bytes = usize::try_from(cache_rows)
            .ok()
            .and_then(|rows| rows.checked_mul(bytes_per_row))
            .ok_or_else(|| "q1_full_kv_portable_copy_bytes_overflow".to_string())?;
        let payload_bytes = copy_bytes
            .checked_mul(2)
            .and_then(|bytes| bytes.checked_mul(self.layouts.len()))
            .ok_or_else(|| "q1_full_kv_portable_payload_bytes_overflow".to_string())?;
        let mut payload = vec![0u8; payload_bytes];
        let page_values = usize::try_from(page_rows * Q1_FULL_BLOCK_KV_SIZE)
            .map_err(|_| "q1_full_kv_portable_page_values_usize".to_string())?;
        let codec = if dtype != self.dtype {
            Some(KvCacheBf16Codec::bind(
                architecture,
                self.stream.clone(),
                page_values,
            )?)
        } else {
            None
        };
        let mut cursor = 0usize;
        let mut copy_count = 0u64;
        for layout in &self.layouts {
            for (offset, role) in [(layout.k_offset, "k"), (layout.v_offset, "v")] {
                if let Some(codec) = &codec {
                    for first in (0..cache_rows).step_by(page_rows as usize) {
                        let rows = page_rows.min(cache_rows - first) as usize;
                        let target_start = cursor + first as usize * bytes_per_row;
                        codec.capture(
                            pointer_at(
                                &self.arena,
                                offset + first as usize * Q1_FULL_BLOCK_KV_SIZE as usize * 4,
                            )? as usize as u64,
                            &mut payload[target_start..target_start + rows * bytes_per_row],
                        )?;
                        copy_count += 1;
                    }
                } else {
                    copy_device_to_host(
                        payload[cursor..cursor + copy_bytes].as_mut_ptr().cast(),
                        pointer_at(&self.arena, offset)? as *const c_void,
                        copy_bytes,
                        &format!(
                            "q1_full_kv_portable.capture.b{}.{}",
                            layout.block_ordinal, role
                        ),
                    )?;
                    copy_count += 1;
                }
                cursor += copy_bytes;
            }
        }
        let payload_sha256: [u8; 32] = Sha256::digest(&payload).into();
        let checkpoint = Q1FullAttentionPortableCheckpoint {
            block_ordinals: self
                .layouts
                .iter()
                .map(|layout| layout.block_ordinal)
                .collect(),
            cache_rows,
            bytes_per_row: bytes_per_row as u64,
            payload,
            payload_sha256,
            dtype,
        };
        checkpoint.validate()?;
        let receipt = Q1FullAttentionPortableCheckpointReceipt {
            operation: "capture_host",
            cache_rows,
            block_count: self.layouts.len() as u64,
            copied_bytes: checkpoint.payload_bytes(),
            copy_count,
            payload_sha256: checkpoint.payload_sha256_hex(),
            elapsed_us: started.elapsed().as_micros().min(u64::MAX as u128) as u64,
            storage_dtype: dtype.name(),
            active_dtype: self.dtype.name(),
            codec_launch_count: if codec.is_some() { copy_count } else { 0 },
            device_scratch_bytes: if codec.is_some() {
                (page_values * 2) as u64
            } else {
                0
            },
        };
        Ok((checkpoint, receipt))
    }

    pub fn restore_portable_prefix(
        &self,
        checkpoint: &Q1FullAttentionPortableCheckpoint,
    ) -> Result<Q1FullAttentionPortableCheckpointReceipt, String> {
        self.restore_portable_prefix_with_codec(checkpoint, "", checkpoint.cache_rows)
    }

    pub fn restore_portable_prefix_with_codec(
        &self,
        checkpoint: &Q1FullAttentionPortableCheckpoint,
        architecture: &str,
        page_rows: u64,
    ) -> Result<Q1FullAttentionPortableCheckpointReceipt, String> {
        self.require_flat_prefix()?;
        checkpoint.validate()?;
        if self.dtype == KvCacheDtype::Bf16 && checkpoint.dtype != self.dtype {
            return Err("q1_full_kv_portable_restore_requires_matching_primary_bf16_dtype".into());
        }
        if checkpoint.cache_rows > self.capacity_rows
            || checkpoint.block_ordinals.len() != self.layouts.len()
            || self
                .layouts
                .iter()
                .map(|layout| layout.block_ordinal)
                .ne(checkpoint.block_ordinals.iter().copied())
            || page_rows == 0
        {
            return Err("q1_full_kv_portable_restore_contract".into());
        }
        let bytes_per_row = checkpoint.bytes_per_row as usize;
        self.stream
            .synchronize("q1_full_kv_portable.restore_ready")?;
        let started = Instant::now();
        let copy_bytes = checkpoint.cache_rows as usize * bytes_per_row;
        let page_rows = page_rows.min(checkpoint.cache_rows) as usize;
        let page_values = page_rows * Q1_FULL_BLOCK_KV_SIZE as usize;
        let codec = if checkpoint.dtype != self.dtype {
            Some(KvCacheBf16Codec::bind(
                architecture,
                self.stream.clone(),
                page_values,
            )?)
        } else {
            None
        };
        let mut cursor = 0usize;
        let mut copy_count = 0u64;
        for (layout, block_ordinal) in self.layouts.iter().zip(&checkpoint.block_ordinals) {
            if layout.block_ordinal != *block_ordinal {
                return Err("q1_full_kv_portable_block_identity".into());
            }
            for (offset, role) in [(layout.k_offset, "k"), (layout.v_offset, "v")] {
                if let Some(codec) = &codec {
                    for first in (0..checkpoint.cache_rows as usize).step_by(page_rows) {
                        let rows = page_rows.min(checkpoint.cache_rows as usize - first);
                        let source_start = cursor + first * bytes_per_row;
                        codec.restore(
                            &checkpoint.payload[source_start..source_start + rows * bytes_per_row],
                            pointer_at(
                                &self.arena,
                                offset + first * Q1_FULL_BLOCK_KV_SIZE as usize * 4,
                            )? as usize as u64,
                        )?;
                        copy_count += 1;
                    }
                } else {
                    copy_host_to_device(
                        pointer_at(&self.arena, offset)?,
                        checkpoint.payload[cursor..cursor + copy_bytes]
                            .as_ptr()
                            .cast(),
                        copy_bytes,
                        &format!(
                            "q1_full_kv_portable.restore.b{}.{}",
                            layout.block_ordinal, role
                        ),
                    )?;
                    copy_count += 1;
                }
                cursor += copy_bytes;
            }
        }
        Ok(Q1FullAttentionPortableCheckpointReceipt {
            operation: "restore_host",
            cache_rows: checkpoint.cache_rows,
            block_count: self.layouts.len() as u64,
            copied_bytes: checkpoint.payload_bytes(),
            copy_count,
            payload_sha256: checkpoint.payload_sha256_hex(),
            elapsed_us: started.elapsed().as_micros().min(u64::MAX as u128) as u64,
            storage_dtype: checkpoint.dtype.name(),
            active_dtype: self.dtype.name(),
            codec_launch_count: if codec.is_some() { copy_count } else { 0 },
            device_scratch_bytes: if codec.is_some() {
                (page_values * 2) as u64
            } else {
                0
            },
        })
    }

    pub fn synchronize_before_release(&mut self) -> Result<(), String> {
        if !self.synchronized {
            self.stream.synchronize("q1_full_kv_release")?;
            self.synchronized = true;
        }
        Ok(())
    }

    pub fn receipt(&self) -> Value {
        json!({
            "schema_version": "lokai.q1_full_attention_kv_set.v1",
            "owner": "lokai_backend_cuda::q1_full_attention_kv_set",
            "block_count": self.layouts.len(),
            "capacity_rows": self.capacity_rows,
            "storage_dtype": if self.q8_history { "q8_page128_bf16_ring" } else { self.dtype.name() },
            "element_bytes": if self.q8_history { None } else { Some(self.dtype.element_bytes()) },
            "bytes_per_cache": self.bytes_per_cache,
            "packed_arena_bytes": self.arena.bytes,
            "process_local_addresses_serialized": false,
        })
    }
}

impl Drop for Q1FullAttentionKvCacheSet {
    fn drop(&mut self) {
        let _ = self.synchronize_before_release();
    }
}

/// One packed arena for a bounded wave of independent attention lineages.
/// Immutable model sources remain shared; only lineage-specific KV state is
/// multiplied by physical width.
pub struct Q1FullAttentionKvCacheMatrix {
    arena: DeviceAllocation,
    stream: Arc<CudaSessionStream>,
    layouts: Vec<KvMatrixLayout>,
    lineage_count: u32,
    capacity_rows_per_lineage: u64,
    bytes_per_cache: usize,
    synchronized: bool,
}

unsafe impl Send for Q1FullAttentionKvCacheMatrix {}

impl Q1FullAttentionKvCacheMatrix {
    pub fn allocate(
        stream: Arc<CudaSessionStream>,
        block_ordinals: &[u32],
        lineage_count: u32,
        capacity_rows_per_lineage: u64,
        label: &str,
    ) -> Result<Self, String> {
        if lineage_count == 0 || label.is_empty() {
            return Err("q1_full_kv_matrix_shape_invalid".into());
        }
        if block_ordinals.len() != Q1_TOKEN_BODY_FULL_BLOCK_COUNT as usize {
            return Err(format!(
                "q1_full_kv_matrix_block_count:{}!={}",
                block_ordinals.len(),
                Q1_TOKEN_BODY_FULL_BLOCK_COUNT
            ));
        }
        if capacity_rows_per_lineage == 0
            || capacity_rows_per_lineage > Q1_FULL_BLOCK_MAX_QUALIFIED_ROWS
        {
            return Err(format!(
                "q1_full_kv_matrix_capacity:{capacity_rows_per_lineage}:max={Q1_FULL_BLOCK_MAX_QUALIFIED_ROWS}"
            ));
        }
        let unique = block_ordinals.iter().copied().collect::<BTreeSet<_>>();
        if unique.len() != block_ordinals.len()
            || unique.iter().any(|block| *block >= 64)
            || block_ordinals.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return Err("q1_full_kv_matrix_block_identity_invalid".into());
        }
        let values_per_cache = capacity_rows_per_lineage
            .checked_mul(Q1_FULL_BLOCK_KV_SIZE)
            .ok_or_else(|| "q1_full_kv_matrix_values_overflow".to_string())?;
        let bytes_per_cache = usize::try_from(values_per_cache)
            .map_err(|_| "q1_full_kv_matrix_values_usize_overflow".to_string())?
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| "q1_full_kv_matrix_cache_bytes_overflow".to_string())?;
        let layout_capacity = usize::try_from(lineage_count)
            .ok()
            .and_then(|lineages| lineages.checked_mul(block_ordinals.len()))
            .ok_or_else(|| "q1_full_kv_matrix_layout_capacity_overflow".to_string())?;
        let mut cursor = 0usize;
        let mut layouts = Vec::with_capacity(layout_capacity);
        for lineage_ordinal in 0..lineage_count {
            for block_ordinal in block_ordinals {
                let k_offset = take_region(&mut cursor, bytes_per_cache)?;
                let v_offset = take_region(&mut cursor, bytes_per_cache)?;
                layouts.push(KvMatrixLayout {
                    lineage_ordinal,
                    block_ordinal: *block_ordinal,
                    k_offset,
                    v_offset,
                });
            }
        }
        let arena = allocate(cursor, &format!("{label}.full_attention_kv_matrix"))?;
        Ok(Self {
            arena,
            stream,
            layouts,
            lineage_count,
            capacity_rows_per_lineage,
            bytes_per_cache,
            synchronized: false,
        })
    }

    pub fn addresses(
        &self,
        lineage_ordinal: u32,
        block_ordinal: u32,
    ) -> Result<Q1FullAttentionKvAddresses, String> {
        if lineage_ordinal >= self.lineage_count {
            return Err(format!(
                "q1_full_kv_matrix_lineage_out_of_range:{lineage_ordinal}>={}",
                self.lineage_count
            ));
        }
        let layout = self
            .layouts
            .iter()
            .find(|layout| {
                layout.lineage_ordinal == lineage_ordinal && layout.block_ordinal == block_ordinal
            })
            .copied()
            .ok_or_else(|| {
                format!("q1_full_kv_matrix_entry_missing:l{lineage_ordinal}:b{block_ordinal}")
            })?;
        Ok(Q1FullAttentionKvAddresses {
            block_ordinal,
            k_cache_device_address: pointer_at(&self.arena, layout.k_offset)? as usize as u64,
            v_cache_device_address: pointer_at(&self.arena, layout.v_offset)? as usize as u64,
            dtype: KvCacheDtype::F32,
        })
    }

    pub fn lineage_count(&self) -> u32 {
        self.lineage_count
    }

    pub fn capacity_rows_per_lineage(&self) -> u64 {
        self.capacity_rows_per_lineage
    }

    pub fn total_bytes(&self) -> u64 {
        self.arena.bytes as u64
    }

    pub fn synchronize_before_release(&mut self) -> Result<(), String> {
        if !self.synchronized {
            self.stream.synchronize("q1_full_kv_matrix_release")?;
            self.synchronized = true;
        }
        Ok(())
    }

    pub fn receipt(&self) -> Value {
        json!({
            "schema_version": "lokai.q1_full_attention_kv_matrix.v1",
            "owner": "lokai_backend_cuda::q1_full_attention_kv_set",
            "lineage_count": self.lineage_count,
            "block_count_per_lineage": Q1_TOKEN_BODY_FULL_BLOCK_COUNT,
            "capacity_rows_per_lineage": self.capacity_rows_per_lineage,
            "bytes_per_cache": self.bytes_per_cache,
            "packed_arena_bytes": self.arena.bytes,
            "process_local_addresses_serialized": false,
        })
    }
}

impl Drop for Q1FullAttentionKvCacheMatrix {
    fn drop(&mut self) {
        let _ = self.synchronize_before_release();
    }
}

fn take_region(cursor: &mut usize, bytes: usize) -> Result<usize, String> {
    let offset = align_up(*cursor)?;
    *cursor = offset
        .checked_add(bytes)
        .ok_or_else(|| "q1_full_kv_arena_overflow".to_string())?;
    Ok(offset)
}

fn align_up(value: usize) -> Result<usize, String> {
    value
        .checked_add(KV_ALIGNMENT - 1)
        .map(|aligned| aligned & !(KV_ALIGNMENT - 1))
        .ok_or_else(|| "q1_full_kv_alignment_overflow".to_string())
}

fn pointer_at(allocation: &DeviceAllocation, offset: usize) -> Result<*mut c_void, String> {
    if offset >= allocation.bytes {
        return Err(format!(
            "q1_full_kv_pointer_out_of_range:{offset}>={}",
            allocation.bytes
        ));
    }
    Ok(unsafe { allocation.pointer.cast::<u8>().add(offset).cast() })
}

fn read_array<const N: usize>(reader: &mut impl Read, label: &str) -> Result<[u8; N], String> {
    let mut bytes = [0u8; N];
    reader
        .read_exact(&mut bytes)
        .map_err(|error| format!("q1_full_kv_portable_{label}_read:{error}"))?;
    Ok(bytes)
}

fn hex_digest(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires a CUDA device"]
    fn primary_bf16_device_cache_is_half_size_and_round_trips_without_codec() {
        let stream = Arc::new(CudaSessionStream::create("primary_bf16_kv_test").unwrap());
        let blocks = (0..16u32).map(|index| index * 4 + 3).collect::<Vec<_>>();
        let f32_cache = Q1FullAttentionKvCacheSet::allocate_with_dtype(
            stream.clone(),
            &blocks,
            256,
            256,
            KvCacheDtype::F32,
            "f32_primary_test",
        )
        .unwrap();
        let bf16_cache = Q1FullAttentionKvCacheSet::allocate_with_dtype(
            stream,
            &blocks,
            256,
            256,
            KvCacheDtype::Bf16,
            "bf16_primary_test",
        )
        .unwrap();
        assert_eq!(f32_cache.total_bytes(), bf16_cache.total_bytes() * 2);
        assert_eq!(bf16_cache.addresses(3).unwrap().dtype, KvCacheDtype::Bf16);
        let rows = 3;
        let bytes_per_row = KvCacheDtype::Bf16.row_bytes(Q1_FULL_BLOCK_KV_SIZE).unwrap();
        let payload = (0..(rows * bytes_per_row * 32))
            .map(|index| (index % 251) as u8)
            .collect::<Vec<_>>();
        let checkpoint = Q1FullAttentionPortableCheckpoint {
            block_ordinals: blocks,
            cache_rows: rows,
            bytes_per_row,
            payload_sha256: Sha256::digest(&payload).into(),
            payload,
            dtype: KvCacheDtype::Bf16,
        };
        let restored = bf16_cache.restore_portable_prefix(&checkpoint).unwrap();
        assert_eq!(restored.codec_launch_count, 0);
        let (captured, receipt) = bf16_cache.capture_portable_prefix(rows).unwrap();
        assert_eq!(receipt.codec_launch_count, 0);
        assert_eq!(receipt.device_scratch_bytes, 0);
        assert_eq!(captured, checkpoint);
        let (device_checkpoint, _) = bf16_cache
            .capture_prefix_checkpoint(rows, "primary_test")
            .unwrap();
        assert!(f32_cache
            .restore_prefix_checkpoint(&device_checkpoint)
            .is_err());
        assert!(f32_cache.fork_prefix_from(&bf16_cache, rows).is_err());
        bf16_cache
            .restore_prefix_checkpoint(&device_checkpoint)
            .unwrap();
        assert!(bf16_cache
            .capture_portable_prefix_with_dtype(rows, KvCacheDtype::F32, "", rows)
            .is_err());
    }
    use std::io::{Seek, SeekFrom};

    fn portable_test_path(label: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!(
            "lokai_q1_full_kv_{label}_{}_{}.bin",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ))
    }

    #[test]
    fn mixed_history_sizes_include_scales_and_one_ring_per_plane() {
        assert_eq!(32 * q8_plane_bytes(262_144).unwrap(), 9_472 * 1024 * 1024);
        let base = q8_plane_bytes(65_536).unwrap();
        assert_eq!(base, 16_384 * 2_048 + 512 * 135_168);
        assert_eq!(q8_plane_bytes(65_537).unwrap(), base + 135_168);
        assert_eq!(q8_plane_bytes(65_664).unwrap(), base + 135_168);
        for n in [0, 65_535, 262_145, u64::MAX] {
            assert!(q8_plane_bytes(n).is_err());
        }
    }

    #[test]
    fn packed_layout_is_bounded_and_non_overlapping() {
        let blocks = (0..16u32).map(|index| index * 4 + 3).collect::<Vec<_>>();
        let capacity_rows = 256u64;
        let bytes_per_cache =
            capacity_rows as usize * Q1_FULL_BLOCK_KV_SIZE as usize * std::mem::size_of::<f32>();
        let mut cursor = 0usize;
        let mut layouts = Vec::new();
        for block in blocks {
            let k_offset = take_region(&mut cursor, bytes_per_cache).unwrap();
            let v_offset = take_region(&mut cursor, bytes_per_cache).unwrap();
            layouts.push((block, k_offset, v_offset));
        }
        assert_eq!(layouts.len(), 16);
        assert!(layouts.windows(2).all(|pair| pair[0].2 < pair[1].1));
        assert_eq!(cursor, 16 * 2 * bytes_per_cache);
    }

    #[test]
    fn maximum_qualified_arena_remains_bounded() {
        let expected_bytes = Q1_TOKEN_BODY_FULL_BLOCK_COUNT as u64
            * 2
            * Q1_FULL_BLOCK_MAX_QUALIFIED_ROWS
            * Q1_FULL_BLOCK_KV_SIZE
            * std::mem::size_of::<f32>() as u64;
        assert_eq!(expected_bytes, 1024 * 1024 * 1024);
    }

    #[test]
    fn q1_and_extended_qwen35_capacity_limits_remain_distinct() {
        assert_eq!(Q1_FULL_BLOCK_MAX_QUALIFIED_ROWS, 8_192);
        assert_eq!(storage_row_limit(KvCacheDtype::F32), 65_536);
        assert_eq!(storage_row_limit(KvCacheDtype::Bf16), 262_144);
    }

    #[test]
    fn alignment_overflow_fails_closed() {
        assert!(align_up(usize::MAX).is_err());
    }

    #[test]
    fn matrix_layout_is_lineage_major_and_non_overlapping() {
        let blocks = (0..16u32).map(|index| index * 4 + 3).collect::<Vec<_>>();
        let bytes_per_cache =
            256usize * Q1_FULL_BLOCK_KV_SIZE as usize * std::mem::size_of::<f32>();
        let mut cursor = 0usize;
        let mut layouts = Vec::new();
        for lineage in 0..8u32 {
            for block in &blocks {
                let k_offset = take_region(&mut cursor, bytes_per_cache).unwrap();
                let v_offset = take_region(&mut cursor, bytes_per_cache).unwrap();
                layouts.push((lineage, *block, k_offset, v_offset));
            }
        }
        assert_eq!(layouts.len(), 8 * 16);
        assert!(layouts.windows(2).all(|pair| pair[0].3 < pair[1].2));
        assert_eq!(cursor, 8 * 16 * 2 * bytes_per_cache);
    }

    #[test]
    fn portable_checkpoint_round_trips_and_rejects_overwrite_or_corruption() {
        for dtype in [KvCacheDtype::F32, KvCacheDtype::Bf16] {
            let path = portable_test_path(dtype.name());
            let block_ordinals = (0..Q1_TOKEN_BODY_FULL_BLOCK_COUNT as u32)
                .map(|index| index * 4 + 3)
                .collect::<Vec<_>>();
            let bytes_per_row = dtype.row_bytes(Q1_FULL_BLOCK_KV_SIZE).unwrap();
            let payload_bytes = block_ordinals.len() * 2 * bytes_per_row as usize;
            let payload = (0..payload_bytes)
                .map(|index| (index.wrapping_mul(31) & 0xff) as u8)
                .collect::<Vec<_>>();
            let checkpoint = Q1FullAttentionPortableCheckpoint {
                block_ordinals,
                cache_rows: 1,
                bytes_per_row,
                payload_sha256: Sha256::digest(&payload).into(),
                payload,
                dtype,
            };

            checkpoint.write_file(&path).unwrap();
            assert_eq!(
                Q1FullAttentionPortableCheckpoint::read_file(&path).unwrap(),
                checkpoint
            );
            assert!(checkpoint.write_file(&path).is_err());

            let mut file = OpenOptions::new().write(true).open(&path).unwrap();
            file.seek(SeekFrom::End(-1)).unwrap();
            file.write_all(&[0xff]).unwrap();
            file.sync_all().unwrap();
            assert!(Q1FullAttentionPortableCheckpoint::read_file(&path).is_err());
            std::fs::remove_file(path).unwrap();
        }
    }

    #[test]
    fn typed_checkpoint_rejects_unknown_dtype_wrong_geometry_and_truncation() {
        let path = portable_test_path("typed_header");
        let payload = vec![0u8; 16 * 2 * 1024 * 2];
        let checkpoint = Q1FullAttentionPortableCheckpoint {
            block_ordinals: (0..16).map(|index| index * 4 + 3).collect(),
            cache_rows: 1,
            bytes_per_row: 2048,
            payload_sha256: Sha256::digest(&payload).into(),
            payload,
            dtype: KvCacheDtype::Bf16,
        };
        checkpoint.write_file(&path).unwrap();
        let original = std::fs::read(&path).unwrap();
        for (offset, bytes) in [
            (
                PORTABLE_FULL_KV_HEADER_BYTES as usize,
                99u32.to_le_bytes().to_vec(),
            ),
            (
                PORTABLE_FULL_KV_HEADER_BYTES as usize,
                1u32.to_le_bytes().to_vec(),
            ),
            (8, 1u32.to_le_bytes().to_vec()),
            (8, 99u32.to_le_bytes().to_vec()),
            (24, 4096u64.to_le_bytes().to_vec()),
        ] {
            let mut corrupt = original.clone();
            corrupt[offset..offset + bytes.len()].copy_from_slice(&bytes);
            std::fs::write(&path, corrupt).unwrap();
            assert!(Q1FullAttentionPortableCheckpoint::read_file(&path).is_err());
        }
        std::fs::write(&path, &original[..original.len() - 1]).unwrap();
        assert!(Q1FullAttentionPortableCheckpoint::read_file(&path).is_err());
        std::fs::remove_file(path).unwrap();
    }
}
