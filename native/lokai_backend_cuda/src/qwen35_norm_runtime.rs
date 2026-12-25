use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::ffi::{c_int, c_void, CStr, CString};
use std::path::PathBuf;
use std::sync::OnceLock;
use std::time::Instant;

type CudaMalloc = unsafe extern "C" fn(*mut *mut c_void, usize) -> c_int;
type CudaFree = unsafe extern "C" fn(*mut c_void) -> c_int;
type CudaMemcpy = unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> c_int;

#[derive(Clone, Copy)]
struct RuntimeApi {
    _handle: usize,
    malloc: CudaMalloc,
    free: CudaFree,
    memcpy: CudaMemcpy,
}

unsafe impl Send for RuntimeApi {}
unsafe impl Sync for RuntimeApi {}

struct DeviceAllocation {
    pointer: *mut c_void,
    bytes: usize,
    free: CudaFree,
}

unsafe impl Send for DeviceAllocation {}

impl Drop for DeviceAllocation {
    fn drop(&mut self) {
        if !self.pointer.is_null() {
            unsafe {
                let _ = (self.free)(self.pointer);
            }
            self.pointer = std::ptr::null_mut();
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Qwen35NormResolution {
    pub pointer: *const c_void,
    pub cache_hit: bool,
    pub h2d_us: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Qwen35NormArenaUpload {
    pub entries: usize,
    pub attention_entries: usize,
    pub post_attention_entries: usize,
    pub output_entries: usize,
    pub values: usize,
    pub bytes: usize,
    pub h2d_us: u64,
}

/// Backend-owned persistent norm weights for one Qwen3.5/Bonsai CUDA session.
/// Model-format decoding stays above this boundary; the backend owns allocation,
/// upload, pointer resolution, accounting, and destruction.
pub struct Qwen35DeviceNormCache {
    attention: HashMap<usize, DeviceAllocation>,
    post_attention: HashMap<usize, DeviceAllocation>,
    output: Option<DeviceAllocation>,
    packed_arena: Option<DeviceAllocation>,
    packed_attention_offsets: HashMap<usize, usize>,
    packed_post_attention_offsets: HashMap<usize, usize>,
    packed_output_offset: Option<usize>,
    packed_entries: usize,
    packed_bytes: u64,
    packed_h2d_us: u64,
    hits: u64,
    attention_resident_source_bypass_hits: u64,
    post_attention_resident_source_bypass_hits: u64,
    output_resident_source_bypass_hits: u64,
    misses: u64,
    stores: u64,
    h2d_bytes: u64,
    h2d_us: u64,
}

unsafe impl Send for Qwen35DeviceNormCache {}

impl Default for Qwen35DeviceNormCache {
    fn default() -> Self {
        Self::new()
    }
}

impl Qwen35DeviceNormCache {
    pub fn new() -> Self {
        Self {
            attention: HashMap::new(),
            post_attention: HashMap::new(),
            output: None,
            packed_arena: None,
            packed_attention_offsets: HashMap::new(),
            packed_post_attention_offsets: HashMap::new(),
            packed_output_offset: None,
            packed_entries: 0,
            packed_bytes: 0,
            packed_h2d_us: 0,
            hits: 0,
            attention_resident_source_bypass_hits: 0,
            post_attention_resident_source_bypass_hits: 0,
            output_resident_source_bypass_hits: 0,
            misses: 0,
            stores: 0,
            h2d_bytes: 0,
            h2d_us: 0,
        }
    }

    pub fn install_packed_arena(
        &mut self,
        block_norms: &[(Vec<f32>, Vec<f32>)],
        output_norm: &[f32],
        hidden: usize,
    ) -> Result<Qwen35NormArenaUpload, String> {
        if block_norms.is_empty() || hidden == 0 {
            return Err(format!(
                "qwen3_5_device_norm_arena_invalid_geometry:blocks={}:hidden={hidden}",
                block_norms.len()
            ));
        }
        if self.packed_arena.is_some()
            || !self.attention.is_empty()
            || !self.post_attention.is_empty()
            || self.output.is_some()
        {
            return Err("qwen3_5_device_norm_arena_requires_empty_cache".to_string());
        }
        if output_norm.len() != hidden {
            return Err(format!(
                "qwen3_5_device_norm_arena_shape_mismatch:output_norm.weight:{}!={hidden}",
                output_norm.len()
            ));
        }

        let expected_entries = block_norms
            .len()
            .checked_mul(2)
            .and_then(|value| value.checked_add(1))
            .ok_or_else(|| "qwen3_5_device_norm_arena_entry_overflow".to_string())?;
        let expected_values = expected_entries
            .checked_mul(hidden)
            .ok_or_else(|| "qwen3_5_device_norm_arena_value_overflow".to_string())?;
        let mut packed = Vec::with_capacity(expected_values);
        let mut attention_offsets = HashMap::with_capacity(block_norms.len());
        let mut post_attention_offsets = HashMap::with_capacity(block_norms.len());
        for (block, (attention, post_attention)) in block_norms.iter().enumerate() {
            if attention.len() != hidden || post_attention.len() != hidden {
                return Err(format!(
                    "qwen3_5_device_norm_arena_shape_mismatch:b{block}:attention={}:post_attention={}:hidden={hidden}",
                    attention.len(),
                    post_attention.len()
                ));
            }
            attention_offsets.insert(block, packed.len());
            packed.extend_from_slice(attention);
            post_attention_offsets.insert(block, packed.len());
            packed.extend_from_slice(post_attention);
        }
        let output_offset = packed.len();
        packed.extend_from_slice(output_norm);
        if packed.len() != expected_values {
            return Err(format!(
                "qwen3_5_device_norm_arena_value_count_mismatch:{}!={expected_values}",
                packed.len()
            ));
        }

        let started = Instant::now();
        let arena = upload_f32(&packed, "qwen35_norm_packed_arena")?;
        let h2d_us = started.elapsed().as_micros() as u64;
        let bytes = arena.bytes;
        self.packed_arena = Some(arena);
        self.packed_attention_offsets = attention_offsets;
        self.packed_post_attention_offsets = post_attention_offsets;
        self.packed_output_offset = Some(output_offset);
        self.packed_entries = expected_entries;
        self.packed_bytes = bytes as u64;
        self.packed_h2d_us = h2d_us;
        self.stores = self.stores.saturating_add(expected_entries as u64);
        self.h2d_bytes = self.h2d_bytes.saturating_add(bytes as u64);
        self.h2d_us = self.h2d_us.saturating_add(h2d_us);
        Ok(Qwen35NormArenaUpload {
            entries: expected_entries,
            attention_entries: block_norms.len(),
            post_attention_entries: block_norms.len(),
            output_entries: 1,
            values: expected_values,
            bytes,
            h2d_us,
        })
    }

    pub fn resolve_attention(
        &mut self,
        block: usize,
        values: &[f32],
        hidden: usize,
    ) -> Result<Qwen35NormResolution, String> {
        if let Some(offset) = self.packed_attention_offsets.get(&block).copied() {
            let pointer = self.packed_ptr(offset, hidden, &format!("attention.b{block}"))?;
            self.hits = self.hits.saturating_add(1);
            if values.is_empty() {
                self.attention_resident_source_bypass_hits =
                    self.attention_resident_source_bypass_hits.saturating_add(1);
            }
            return Ok(Qwen35NormResolution {
                pointer,
                cache_hit: true,
                h2d_us: 0,
            });
        }
        if let Some(entry) = self.attention.get(&block) {
            validate_entry_bytes(entry, hidden, &format!("attention.b{block}"))?;
            self.hits = self.hits.saturating_add(1);
            if values.is_empty() {
                self.attention_resident_source_bypass_hits =
                    self.attention_resident_source_bypass_hits.saturating_add(1);
            }
            return Ok(Qwen35NormResolution {
                pointer: entry.pointer.cast_const(),
                cache_hit: true,
                h2d_us: 0,
            });
        }
        if values.len() != hidden {
            return Err(format!(
                "qwen3_5_attention_norm_cache_shape_mismatch:b{block}:{}!={hidden}",
                values.len()
            ));
        }
        resolve_map_entry(
            &mut self.attention,
            block,
            values,
            &mut self.hits,
            &mut self.misses,
            &mut self.stores,
            &mut self.h2d_bytes,
            &mut self.h2d_us,
            &format!("attention.b{block}"),
        )
    }

    pub fn resolve_post_attention(
        &mut self,
        block: usize,
        values: &[f32],
        hidden: usize,
    ) -> Result<Qwen35NormResolution, String> {
        if let Some(offset) = self.packed_post_attention_offsets.get(&block).copied() {
            let pointer = self.packed_ptr(offset, hidden, &format!("post_attention.b{block}"))?;
            self.hits = self.hits.saturating_add(1);
            if values.is_empty() {
                self.post_attention_resident_source_bypass_hits = self
                    .post_attention_resident_source_bypass_hits
                    .saturating_add(1);
            }
            return Ok(Qwen35NormResolution {
                pointer,
                cache_hit: true,
                h2d_us: 0,
            });
        }
        if let Some(entry) = self.post_attention.get(&block) {
            validate_entry_bytes(entry, hidden, &format!("post_attention.b{block}"))?;
            self.hits = self.hits.saturating_add(1);
            if values.is_empty() {
                self.post_attention_resident_source_bypass_hits = self
                    .post_attention_resident_source_bypass_hits
                    .saturating_add(1);
            }
            return Ok(Qwen35NormResolution {
                pointer: entry.pointer.cast_const(),
                cache_hit: true,
                h2d_us: 0,
            });
        }
        if values.len() != hidden {
            return Err(format!(
                "qwen3_5_device_norm_cache_shape_mismatch:b{block}:{}!={hidden}",
                values.len()
            ));
        }
        resolve_map_entry(
            &mut self.post_attention,
            block,
            values,
            &mut self.hits,
            &mut self.misses,
            &mut self.stores,
            &mut self.h2d_bytes,
            &mut self.h2d_us,
            &format!("post_attention.b{block}"),
        )
    }

    pub fn resolve_output(
        &mut self,
        values: &[f32],
        hidden: usize,
    ) -> Result<Qwen35NormResolution, String> {
        if let Some(offset) = self.packed_output_offset {
            let pointer = self.packed_ptr(offset, hidden, "output")?;
            self.hits = self.hits.saturating_add(1);
            if values.is_empty() {
                self.output_resident_source_bypass_hits =
                    self.output_resident_source_bypass_hits.saturating_add(1);
            }
            return Ok(Qwen35NormResolution {
                pointer,
                cache_hit: true,
                h2d_us: 0,
            });
        }
        if let Some(output) = self.output.as_ref() {
            self.hits = self.hits.saturating_add(1);
            if values.is_empty() {
                self.output_resident_source_bypass_hits =
                    self.output_resident_source_bypass_hits.saturating_add(1);
            }
            return Ok(Qwen35NormResolution {
                pointer: output.pointer.cast_const(),
                cache_hit: true,
                h2d_us: 0,
            });
        }
        if values.len() != hidden {
            return Err(format!(
                "qwen3_5_output_norm_cache_shape_mismatch:{}!={hidden}",
                values.len()
            ));
        }
        self.misses = self.misses.saturating_add(1);
        let started = Instant::now();
        let output = upload_f32(values, "output")?;
        let h2d_us = started.elapsed().as_micros() as u64;
        self.stores = self.stores.saturating_add(1);
        self.h2d_bytes = self.h2d_bytes.saturating_add(output.bytes as u64);
        self.h2d_us = self.h2d_us.saturating_add(h2d_us);
        let pointer = output.pointer.cast_const();
        self.output = Some(output);
        Ok(Qwen35NormResolution {
            pointer,
            cache_hit: false,
            h2d_us,
        })
    }

    pub fn as_json(&self) -> Value {
        json!({
            "owner": "lokai_backend_cuda::qwen35_norm_runtime",
            "entries": self.packed_entries.saturating_add(self.attention.len()).saturating_add(self.post_attention.len()).saturating_add(usize::from(self.output.is_some())),
            "attention_entries": self.packed_attention_offsets.len().saturating_add(self.attention.len()),
            "post_attention_entries": self.packed_post_attention_offsets.len().saturating_add(self.post_attention.len()),
            "output_entries": usize::from(self.packed_output_offset.is_some() || self.output.is_some()),
            "packed_arena_used": self.packed_arena.is_some(),
            "packed_entries": self.packed_entries,
            "packed_bytes": self.packed_bytes,
            "packed_h2d_us": self.packed_h2d_us,
            "hits": self.hits,
            "attention_resident_source_bypass_hits": self.attention_resident_source_bypass_hits,
            "post_attention_resident_source_bypass_hits": self.post_attention_resident_source_bypass_hits,
            "output_resident_source_bypass_hits": self.output_resident_source_bypass_hits,
            "resident_source_bypass_hits": self.attention_resident_source_bypass_hits
                .saturating_add(self.post_attention_resident_source_bypass_hits)
                .saturating_add(self.output_resident_source_bypass_hits),
            "misses": self.misses,
            "stores": self.stores,
            "h2d_bytes": self.h2d_bytes,
            "h2d_us": self.h2d_us,
        })
    }

    pub fn post_attention_entries(&self) -> usize {
        self.packed_post_attention_offsets
            .len()
            .saturating_add(self.post_attention.len())
    }

    pub fn attention_resident(&self, block: usize) -> bool {
        self.packed_attention_offsets.contains_key(&block) || self.attention.contains_key(&block)
    }

    pub fn post_attention_resident(&self, block: usize) -> bool {
        self.packed_post_attention_offsets.contains_key(&block)
            || self.post_attention.contains_key(&block)
    }

    pub fn output_resident(&self) -> bool {
        self.packed_output_offset.is_some() || self.output.is_some()
    }

    fn packed_ptr(
        &self,
        offset: usize,
        hidden: usize,
        label: &str,
    ) -> Result<*const c_void, String> {
        let arena = self
            .packed_arena
            .as_ref()
            .ok_or_else(|| format!("qwen3_5_device_norm_arena_missing:{label}"))?;
        let byte_offset = offset
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| format!("qwen3_5_device_norm_arena_offset_overflow:{label}"))?;
        let end = hidden
            .checked_mul(std::mem::size_of::<f32>())
            .and_then(|bytes| byte_offset.checked_add(bytes))
            .ok_or_else(|| format!("qwen3_5_device_norm_arena_offset_overflow:{label}"))?;
        if end > arena.bytes {
            return Err(format!(
                "qwen3_5_device_norm_arena_offset_out_of_bounds:{label}:{end}>{}",
                arena.bytes
            ));
        }
        Ok(unsafe { (arena.pointer.cast::<u8>()).add(byte_offset).cast() })
    }
}

fn validate_entry_bytes(
    entry: &DeviceAllocation,
    hidden: usize,
    label: &str,
) -> Result<(), String> {
    let expected = hidden
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| format!("qwen3_5_device_norm_cache_byte_overflow:{label}"))?;
    if entry.bytes != expected {
        return Err(format!(
            "qwen3_5_device_norm_cache_byte_mismatch:{label}:{}!={expected}",
            entry.bytes
        ));
    }
    Ok(())
}

fn resolve_map_entry(
    entries: &mut HashMap<usize, DeviceAllocation>,
    block: usize,
    values: &[f32],
    hits: &mut u64,
    misses: &mut u64,
    stores: &mut u64,
    h2d_bytes: &mut u64,
    h2d_us_total: &mut u64,
    label: &str,
) -> Result<Qwen35NormResolution, String> {
    if let Some(entry) = entries.get(&block) {
        *hits = hits.saturating_add(1);
        return Ok(Qwen35NormResolution {
            pointer: entry.pointer.cast_const(),
            cache_hit: true,
            h2d_us: 0,
        });
    }
    *misses = misses.saturating_add(1);
    let started = Instant::now();
    let entry = upload_f32(values, label)?;
    let h2d_us = started.elapsed().as_micros() as u64;
    *stores = stores.saturating_add(1);
    *h2d_bytes = h2d_bytes.saturating_add(entry.bytes as u64);
    *h2d_us_total = h2d_us_total.saturating_add(h2d_us);
    let pointer = entry.pointer.cast_const();
    entries.insert(block, entry);
    Ok(Qwen35NormResolution {
        pointer,
        cache_hit: false,
        h2d_us,
    })
}

fn upload_f32(values: &[f32], label: &str) -> Result<DeviceAllocation, String> {
    if values.is_empty() {
        return Err(format!("qwen35_norm_upload_empty:{label}"));
    }
    let bytes = values
        .len()
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| format!("qwen35_norm_upload_bytes_overflow:{label}"))?;
    let api = runtime_api()?;
    let mut pointer = std::ptr::null_mut();
    let status = unsafe { (api.malloc)(&mut pointer, bytes) };
    if status != 0 || pointer.is_null() {
        return Err(format!(
            "qwen35_norm_cuda_malloc_failed:{label}:status={status}:bytes={bytes}"
        ));
    }
    let allocation = DeviceAllocation {
        pointer,
        bytes,
        free: api.free,
    };
    let status = unsafe { (api.memcpy)(pointer, values.as_ptr().cast(), bytes, 1) };
    if status != 0 {
        return Err(format!(
            "qwen35_norm_cuda_memcpy_h2d_failed:{label}:status={status}:bytes={bytes}"
        ));
    }
    Ok(allocation)
}

static RUNTIME: OnceLock<Result<RuntimeApi, String>> = OnceLock::new();

fn runtime_api() -> Result<RuntimeApi, String> {
    RUNTIME.get_or_init(load_runtime_api).clone()
}

fn load_runtime_api() -> Result<RuntimeApi, String> {
    let handle = open_first(&[
        "libcudart.so.13",
        "libcudart.so.12",
        "libcudart.so.11.0",
        "libcudart.so",
    ])?;
    unsafe {
        Ok(RuntimeApi {
            _handle: handle,
            malloc: symbol(handle, "cudaMalloc")?,
            free: symbol(handle, "cudaFree")?,
            memcpy: symbol(handle, "cudaMemcpy")?,
        })
    }
}

fn open_first(names: &[&str]) -> Result<usize, String> {
    let mut candidates = names
        .iter()
        .map(|name| PathBuf::from(name))
        .collect::<Vec<_>>();
    for directory in crate::qwen35_block_tail_runtime::cuda_library_search_directories() {
        for name in names {
            candidates.push(directory.join(name));
        }
    }
    let mut seen = HashSet::new();
    let mut failures = Vec::new();
    for candidate in candidates {
        let name = candidate.to_string_lossy().into_owned();
        if !seen.insert(name.clone()) {
            continue;
        }
        let c_name = CString::new(name.as_str()).map_err(|error| error.to_string())?;
        let handle = unsafe { libc::dlopen(c_name.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if !handle.is_null() {
            return Ok(handle as usize);
        }
        failures.push(format!("{name}:{}", dlerror_text()));
    }
    Err(format!(
        "qwen35_norm_cuda_library_load_failed:{}",
        failures
            .into_iter()
            .rev()
            .take(8)
            .collect::<Vec<_>>()
            .join("|")
    ))
}

unsafe fn symbol<T: Copy>(handle: usize, name: &str) -> Result<T, String> {
    let name = CString::new(name).map_err(|error| error.to_string())?;
    libc::dlerror();
    let pointer = libc::dlsym(handle as *mut c_void, name.as_ptr());
    if pointer.is_null() {
        return Err(format!(
            "qwen35_norm_cuda_symbol_missing:{}:{}",
            name.to_string_lossy(),
            dlerror_text()
        ));
    }
    Ok(std::mem::transmute_copy::<*mut c_void, T>(&pointer))
}

fn dlerror_text() -> String {
    let pointer = unsafe { libc::dlerror() };
    if pointer.is_null() {
        return "unknown_dlerror".to_string();
    }
    unsafe { CStr::from_ptr(pointer) }
        .to_string_lossy()
        .into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_or_inconsistent_arena_fails_before_cuda_loading() {
        let mut cache = Qwen35DeviceNormCache::new();
        assert!(cache.install_packed_arena(&[], &[], 0).is_err());
        assert!(cache
            .install_packed_arena(&[(vec![1.0], vec![])], &[1.0], 1)
            .is_err());
    }

    #[test]
    fn empty_resolve_fails_before_cuda_loading() {
        let mut cache = Qwen35DeviceNormCache::new();
        assert!(!cache.attention_resident(0));
        assert!(!cache.post_attention_resident(0));
        assert!(cache.resolve_attention(0, &[], 1).is_err());
        assert!(cache.resolve_post_attention(0, &[], 1).is_err());
        assert!(cache.resolve_output(&[], 1).is_err());
    }
}
