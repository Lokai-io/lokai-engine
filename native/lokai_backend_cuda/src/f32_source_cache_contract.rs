//! Shared contract for reusable F32 CUDA sources expanded from BF16 payloads.
//!
//! Allocation, admission, and eviction may be implemented by different runtime
//! owners while the monolith is retired. This module keeps source identity and
//! geometry identical across those owners without serializing device pointers.

use serde::{Deserialize, Serialize};
use std::collections::hash_map::Entry;
use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, LockResult, Mutex, MutexGuard};

/// Shared ownership map for immutable device sources. Removing or replacing a
/// key stops new admissions immediately while existing leases keep the device
/// allocation alive until their governed CUDA work retires.
pub type CudaF32SourceCache<T> = HashMap<String, Arc<T>>;
pub type CudaF32SourceLease<T> = Arc<T>;

/// Backend-owned synchronization boundary for reusable F32 CUDA sources.
/// Compatibility callers may temporarily use `lock()` while modular callers
/// consume the lease APIs without depending on the container implementation.
pub struct CudaF32SourceCacheManager<T> {
    entries: Mutex<CudaF32SourceCache<T>>,
}

pub enum CudaF32SourceAdmission<T> {
    Existing(CudaF32SourceLease<T>),
    Inserted(CudaF32SourceLease<T>),
}

impl<T> CudaF32SourceAdmission<T> {
    pub fn inserted(&self) -> bool {
        matches!(self, Self::Inserted(_))
    }

    pub fn into_lease(self) -> CudaF32SourceLease<T> {
        match self {
            Self::Existing(lease) | Self::Inserted(lease) => lease,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaF32SourceCacheSnapshot {
    pub entries: usize,
    pub resident_bytes: u64,
}

pub struct CudaF32SourceRemoval<T> {
    pub entries_before: usize,
    pub entries_after: usize,
    pub removed: Vec<(String, CudaF32SourceLease<T>)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CudaF32SourceCacheLeaseError {
    Poisoned,
    MissingKey(String),
}

impl fmt::Display for CudaF32SourceCacheLeaseError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Poisoned => formatter.write_str("f32_source_cache_poisoned"),
            Self::MissingKey(cache_key) => {
                write!(formatter, "f32_source_cache_key_missing:{cache_key}")
            }
        }
    }
}

impl std::error::Error for CudaF32SourceCacheLeaseError {}

impl<T> Default for CudaF32SourceCacheManager<T> {
    fn default() -> Self {
        Self {
            entries: Mutex::new(CudaF32SourceCache::new()),
        }
    }
}

impl<T> CudaF32SourceCacheManager<T> {
    pub fn lock(&self) -> LockResult<MutexGuard<'_, CudaF32SourceCache<T>>> {
        self.entries.lock()
    }

    pub fn lease(&self, cache_key: &str) -> Result<Option<CudaF32SourceLease<T>>, &'static str> {
        let entries = self
            .entries
            .lock()
            .map_err(|_| "f32_source_cache_poisoned")?;
        Ok(lease_source(&entries, cache_key))
    }

    pub fn lease_many<const N: usize>(
        &self,
        cache_keys: [&str; N],
    ) -> Result<[CudaF32SourceLease<T>; N], CudaF32SourceCacheLeaseError> {
        let entries = self
            .entries
            .lock()
            .map_err(|_| CudaF32SourceCacheLeaseError::Poisoned)?;
        let leases = cache_keys
            .into_iter()
            .map(|cache_key| {
                lease_source(&entries, cache_key)
                    .ok_or_else(|| CudaF32SourceCacheLeaseError::MissingKey(cache_key.to_string()))
            })
            .collect::<Result<Vec<_>, _>>()?;
        match leases.try_into() {
            Ok(leases) => Ok(leases),
            Err(_) => unreachable!("lease count is fixed by the input array"),
        }
    }

    pub fn insert(
        &self,
        cache_key: String,
        source: T,
    ) -> Result<Option<CudaF32SourceLease<T>>, &'static str> {
        let mut entries = self
            .entries
            .lock()
            .map_err(|_| "f32_source_cache_poisoned")?;
        Ok(insert_source(&mut entries, cache_key, source))
    }

    /// Atomically admits a source without replacing an allocation another
    /// execution already published for the same stable tensor identity.
    pub fn admit_if_absent(
        &self,
        cache_key: String,
        source: T,
    ) -> Result<CudaF32SourceAdmission<T>, &'static str> {
        let mut entries = self
            .entries
            .lock()
            .map_err(|_| "f32_source_cache_poisoned")?;
        Ok(match entries.entry(cache_key) {
            Entry::Occupied(entry) => CudaF32SourceAdmission::Existing(Arc::clone(entry.get())),
            Entry::Vacant(entry) => {
                let lease = Arc::new(source);
                entry.insert(Arc::clone(&lease));
                CudaF32SourceAdmission::Inserted(lease)
            }
        })
    }

    /// Captures bounded cache accounting without exposing the map or mutex to
    /// model runtimes. Callers provide entry sizing because allocations remain
    /// backend-implementation generic during monolith extraction.
    pub fn snapshot_matching<P, B>(
        &self,
        predicate: P,
        resident_bytes: B,
    ) -> Result<CudaF32SourceCacheSnapshot, &'static str>
    where
        P: Fn(&str, &T) -> bool,
        B: Fn(&T) -> u64,
    {
        let entries = self
            .entries
            .lock()
            .map_err(|_| "f32_source_cache_poisoned")?;
        let mut snapshot = CudaF32SourceCacheSnapshot::default();
        for (cache_key, source) in entries.iter() {
            if predicate(cache_key, source.as_ref()) {
                snapshot.entries = snapshot.entries.saturating_add(1);
                snapshot.resident_bytes = snapshot
                    .resident_bytes
                    .saturating_add(resident_bytes(source.as_ref()));
            }
        }
        Ok(snapshot)
    }

    /// Stops new leases for every matching identity under one manager-owned
    /// lock. Returned Arc leases keep allocations alive until callers finish
    /// associated retirement and index cleanup outside the container lock.
    pub fn remove_matching<P>(&self, predicate: P) -> Result<CudaF32SourceRemoval<T>, &'static str>
    where
        P: Fn(&str, &T) -> bool,
    {
        let mut entries = self
            .entries
            .lock()
            .map_err(|_| "f32_source_cache_poisoned")?;
        let keys = entries
            .iter()
            .filter(|(cache_key, source)| predicate(cache_key, source.as_ref()))
            .map(|(cache_key, _)| cache_key.clone())
            .collect::<Vec<_>>();
        let entries_before = keys.len();
        let mut removed = Vec::with_capacity(entries_before);
        for cache_key in keys {
            if let Some(source) = entries.remove(cache_key.as_str()) {
                removed.push((cache_key, source));
            }
        }
        let entries_after = entries
            .iter()
            .filter(|(cache_key, source)| predicate(cache_key, source.as_ref()))
            .count();
        Ok(CudaF32SourceRemoval {
            entries_before,
            entries_after,
            removed,
        })
    }

    pub fn remove(&self, cache_key: &str) -> Result<Option<CudaF32SourceLease<T>>, &'static str> {
        let mut entries = self
            .entries
            .lock()
            .map_err(|_| "f32_source_cache_poisoned")?;
        Ok(remove_source(&mut entries, cache_key))
    }
}

pub fn lease_source<T>(
    cache: &CudaF32SourceCache<T>,
    cache_key: &str,
) -> Option<CudaF32SourceLease<T>> {
    cache.get(cache_key).map(Arc::clone)
}

pub fn insert_source<T>(
    cache: &mut CudaF32SourceCache<T>,
    cache_key: String,
    source: T,
) -> Option<CudaF32SourceLease<T>> {
    cache.insert(cache_key, Arc::new(source))
}

pub fn remove_source<T>(
    cache: &mut CudaF32SourceCache<T>,
    cache_key: &str,
) -> Option<CudaF32SourceLease<T>> {
    cache.remove(cache_key)
}

/// Runtime-owned allocation paired with immutable reusable F32 weight-source
/// metadata. `T` remains opaque so compatibility and modular runtimes can use
/// their own allocation type while sharing one source contract.
pub struct CudaF32WeightCacheEntry<T> {
    pub input_dim: usize,
    pub output_dim: usize,
    pub payload_len: usize,
    pub payload_hash: u64,
    pub weight_dev: T,
}

impl<T> CudaF32WeightCacheEntry<T> {
    pub fn source_view<'a>(
        &'a self,
        cache_key: &'a str,
        device_address: u64,
    ) -> CudaF32WeightSourceView<'a> {
        CudaF32WeightSourceView {
            cache_key,
            input_dim: self.input_dim,
            output_dim: self.output_dim,
            bf16_payload_bytes: self.payload_len,
            device_address,
        }
    }
}

/// Runtime-owned allocation paired with immutable reusable F32 bias-source
/// metadata. Device ownership is never included in serialized receipts.
pub struct CudaF32BiasCacheEntry<T> {
    pub output_dim: usize,
    pub payload_len: usize,
    pub payload_hash: u64,
    pub bias_dev: T,
}

impl<T> CudaF32BiasCacheEntry<T> {
    pub fn source_view<'a>(
        &'a self,
        cache_key: &'a str,
        device_address: u64,
    ) -> CudaF32BiasSourceView<'a> {
        CudaF32BiasSourceView {
            cache_key,
            output_dim: self.output_dim,
            bf16_payload_bytes: self.payload_len,
            device_address,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaF32WeightSourceRequest {
    pub raw_key: String,
    pub layout: String,
    pub input_dim: usize,
    pub output_dim: usize,
}

impl CudaF32WeightSourceRequest {
    pub fn new(
        raw_key: impl Into<String>,
        layout: impl Into<String>,
        input_dim: usize,
        output_dim: usize,
    ) -> Result<Self, CudaF32SourceContractError> {
        let request = Self {
            raw_key: raw_key.into(),
            layout: layout.into(),
            input_dim,
            output_dim,
        };
        request.validate()?;
        Ok(request)
    }

    pub fn validate(&self) -> Result<(), CudaF32SourceContractError> {
        validate_identity(&self.raw_key)?;
        validate_layout(&self.layout)?;
        validate_dims(self.input_dim, self.output_dim)
    }

    pub fn cache_key(&self) -> String {
        f32_weight_cache_key(
            self.raw_key.as_str(),
            self.layout.as_str(),
            self.input_dim,
            self.output_dim,
        )
    }

    pub fn expected_bf16_payload_bytes(&self) -> Result<usize, CudaF32SourceContractError> {
        bf16_weight_payload_bytes(self.input_dim, self.output_dim)
    }

    pub fn resident_f32_bytes(&self) -> Result<u64, CudaF32SourceContractError> {
        f32_weight_resident_bytes(self.input_dim, self.output_dim)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaF32BiasSourceRequest {
    pub raw_key: String,
    pub output_dim: usize,
}

impl CudaF32BiasSourceRequest {
    pub fn new(
        raw_key: impl Into<String>,
        output_dim: usize,
    ) -> Result<Self, CudaF32SourceContractError> {
        let request = Self {
            raw_key: raw_key.into(),
            output_dim,
        };
        request.validate()?;
        Ok(request)
    }

    pub fn validate(&self) -> Result<(), CudaF32SourceContractError> {
        validate_identity(&self.raw_key)?;
        if self.output_dim == 0 {
            return Err(CudaF32SourceContractError::EmptyGeometry);
        }
        Ok(())
    }

    pub fn cache_key(&self) -> String {
        f32_bias_cache_key(self.raw_key.as_str(), self.output_dim)
    }

    pub fn expected_bf16_payload_bytes(&self) -> Result<usize, CudaF32SourceContractError> {
        bf16_bias_payload_bytes(self.output_dim)
    }

    pub fn resident_f32_bytes(&self) -> Result<u64, CudaF32SourceContractError> {
        f32_bias_resident_bytes(self.output_dim)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaF32WeightSourceView<'a> {
    pub cache_key: &'a str,
    pub input_dim: usize,
    pub output_dim: usize,
    pub bf16_payload_bytes: usize,
    pub device_address: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaF32BiasSourceView<'a> {
    pub cache_key: &'a str,
    pub output_dim: usize,
    pub bf16_payload_bytes: usize,
    pub device_address: u64,
}

pub fn validate_weight_source(
    request: &CudaF32WeightSourceRequest,
    source: CudaF32WeightSourceView<'_>,
) -> Result<(), CudaF32SourceContractError> {
    request.validate()?;
    if source.cache_key != request.cache_key() {
        return Err(CudaF32SourceContractError::CacheKeyMismatch);
    }
    if source.input_dim != request.input_dim || source.output_dim != request.output_dim {
        return Err(CudaF32SourceContractError::GeometryMismatch);
    }
    if source.bf16_payload_bytes != request.expected_bf16_payload_bytes()? {
        return Err(CudaF32SourceContractError::PayloadBytesMismatch);
    }
    if source.device_address == 0 {
        return Err(CudaF32SourceContractError::NullDeviceAddress);
    }
    Ok(())
}

pub fn validate_bias_source(
    request: &CudaF32BiasSourceRequest,
    source: CudaF32BiasSourceView<'_>,
) -> Result<(), CudaF32SourceContractError> {
    request.validate()?;
    if source.cache_key != request.cache_key() {
        return Err(CudaF32SourceContractError::CacheKeyMismatch);
    }
    if source.output_dim != request.output_dim {
        return Err(CudaF32SourceContractError::GeometryMismatch);
    }
    if source.bf16_payload_bytes != request.expected_bf16_payload_bytes()? {
        return Err(CudaF32SourceContractError::PayloadBytesMismatch);
    }
    if source.device_address == 0 {
        return Err(CudaF32SourceContractError::NullDeviceAddress);
    }
    Ok(())
}

/// Preserve the established cache key exactly while ownership moves between
/// runtime components. Validation is intentionally separate for compatibility
/// callers that already validated aliases and geometry.
pub fn f32_weight_cache_key(
    raw_key: &str,
    layout: &str,
    input_dim: usize,
    output_dim: usize,
) -> String {
    format!("{raw_key}|{layout}|{input_dim}x{output_dim}")
}

pub fn f32_bias_cache_key(raw_key: &str, output_dim: usize) -> String {
    format!("{raw_key}|bias|{output_dim}")
}

pub fn bf16_weight_payload_bytes(
    input_dim: usize,
    output_dim: usize,
) -> Result<usize, CudaF32SourceContractError> {
    validate_dims(input_dim, output_dim)?;
    input_dim
        .checked_mul(output_dim)
        .and_then(|values| values.checked_mul(2))
        .ok_or(CudaF32SourceContractError::ByteCountOverflow)
}

pub fn bf16_bias_payload_bytes(output_dim: usize) -> Result<usize, CudaF32SourceContractError> {
    if output_dim == 0 {
        return Err(CudaF32SourceContractError::EmptyGeometry);
    }
    output_dim
        .checked_mul(2)
        .ok_or(CudaF32SourceContractError::ByteCountOverflow)
}

pub fn f32_weight_resident_bytes(
    input_dim: usize,
    output_dim: usize,
) -> Result<u64, CudaF32SourceContractError> {
    validate_dims(input_dim, output_dim)?;
    checked_f32_bytes(input_dim.checked_mul(output_dim))
}

pub fn f32_bias_resident_bytes(output_dim: usize) -> Result<u64, CudaF32SourceContractError> {
    if output_dim == 0 {
        return Err(CudaF32SourceContractError::EmptyGeometry);
    }
    checked_f32_bytes(Some(output_dim))
}

fn checked_f32_bytes(values: Option<usize>) -> Result<u64, CudaF32SourceContractError> {
    values
        .and_then(|values| values.checked_mul(std::mem::size_of::<f32>()))
        .and_then(|bytes| u64::try_from(bytes).ok())
        .ok_or(CudaF32SourceContractError::ByteCountOverflow)
}

fn validate_identity(raw_key: &str) -> Result<(), CudaF32SourceContractError> {
    if raw_key.trim().is_empty() {
        return Err(CudaF32SourceContractError::EmptyIdentity);
    }
    Ok(())
}

fn validate_layout(layout: &str) -> Result<(), CudaF32SourceContractError> {
    if matches!(
        layout.trim().to_ascii_lowercase().as_str(),
        "out_in" | "out,input" | "output_input" | "in_out" | "input_output"
    ) {
        Ok(())
    } else {
        Err(CudaF32SourceContractError::UnsupportedLayout)
    }
}

fn validate_dims(input_dim: usize, output_dim: usize) -> Result<(), CudaF32SourceContractError> {
    if input_dim == 0 || output_dim == 0 {
        Err(CudaF32SourceContractError::EmptyGeometry)
    } else {
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CudaF32SourceContractError {
    EmptyIdentity,
    EmptyGeometry,
    UnsupportedLayout,
    ByteCountOverflow,
    CacheKeyMismatch,
    GeometryMismatch,
    PayloadBytesMismatch,
    NullDeviceAddress,
}

impl fmt::Display for CudaF32SourceContractError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::EmptyIdentity => "empty_identity",
            Self::EmptyGeometry => "empty_geometry",
            Self::UnsupportedLayout => "unsupported_layout",
            Self::ByteCountOverflow => "byte_count_overflow",
            Self::CacheKeyMismatch => "cache_key_mismatch",
            Self::GeometryMismatch => "geometry_mismatch",
            Self::PayloadBytesMismatch => "payload_bytes_mismatch",
            Self::NullDeviceAddress => "null_device_address",
        })
    }
}

impl std::error::Error for CudaF32SourceContractError {}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn established_key_identity_is_preserved() {
        let request = CudaF32WeightSourceRequest::new("tensor:7", "out_in", 3072, 3072)
            .expect("valid request");
        assert_eq!(request.cache_key(), "tensor:7|out_in|3072x3072");
        assert_eq!(request.expected_bf16_payload_bytes().unwrap(), 18_874_368);
        assert_eq!(request.resident_f32_bytes().unwrap(), 37_748_736);

        let bias = CudaF32BiasSourceRequest::new("tensor:7", 3072).unwrap();
        assert_eq!(bias.cache_key(), "tensor:7|bias|3072");
        assert_eq!(bias.expected_bf16_payload_bytes().unwrap(), 6144);
        assert_eq!(bias.resident_f32_bytes().unwrap(), 12_288);
    }

    #[test]
    fn valid_source_views_pass_without_exposing_addresses_to_receipts() {
        let request = CudaF32WeightSourceRequest::new("tensor:9", "in_out", 8, 16).unwrap();
        let entry = CudaF32WeightCacheEntry {
            input_dim: 8,
            output_dim: 16,
            payload_len: 256,
            payload_hash: 77,
            weight_dev: (),
        };
        validate_weight_source(&request, entry.source_view("tensor:9|in_out|8x16", 4096)).unwrap();
    }

    #[test]
    fn mismatched_or_null_sources_fail_closed() {
        let request = CudaF32BiasSourceRequest::new("tensor:11", 32).unwrap();
        let null = CudaF32BiasSourceView {
            cache_key: "tensor:11|bias|32",
            output_dim: 32,
            bf16_payload_bytes: 64,
            device_address: 0,
        };
        assert_eq!(
            validate_bias_source(&request, null),
            Err(CudaF32SourceContractError::NullDeviceAddress)
        );

        let wrong = CudaF32BiasSourceView {
            cache_key: "tensor:other|bias|32",
            device_address: 4096,
            ..null
        };
        assert_eq!(
            validate_bias_source(&request, wrong),
            Err(CudaF32SourceContractError::CacheKeyMismatch)
        );
    }

    #[test]
    fn invalid_requests_and_overflow_fail_closed() {
        assert_eq!(
            CudaF32WeightSourceRequest::new("", "out_in", 1, 1),
            Err(CudaF32SourceContractError::EmptyIdentity)
        );
        assert_eq!(
            CudaF32WeightSourceRequest::new("tensor", "diagonal", 1, 1),
            Err(CudaF32SourceContractError::UnsupportedLayout)
        );
        assert_eq!(
            bf16_weight_payload_bytes(usize::MAX, 2),
            Err(CudaF32SourceContractError::ByteCountOverflow)
        );
    }

    #[test]
    fn removal_defers_physical_retirement_until_last_lease_drops() {
        struct DropProbe(Arc<AtomicUsize>);

        impl Drop for DropProbe {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }

        let drops = Arc::new(AtomicUsize::new(0));
        let mut cache = CudaF32SourceCache::new();
        assert!(insert_source(
            &mut cache,
            "tensor:lease".to_string(),
            DropProbe(Arc::clone(&drops)),
        )
        .is_none());
        let lease = lease_source(&cache, "tensor:lease").expect("source lease");
        let removed = remove_source(&mut cache, "tensor:lease").expect("removed source");
        assert!(cache.is_empty());
        assert_eq!(drops.load(Ordering::SeqCst), 0);
        drop(removed);
        assert_eq!(drops.load(Ordering::SeqCst), 0);
        drop(lease);
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn manager_owns_container_and_returns_independent_leases() {
        let manager = CudaF32SourceCacheManager::default();
        assert!(manager
            .insert("tensor:manager".to_string(), 17usize)
            .expect("insert")
            .is_none());

        let first = manager
            .lease("tensor:manager")
            .expect("lease")
            .expect("present");
        let second = manager
            .lease("tensor:manager")
            .expect("lease")
            .expect("present");
        let removed = manager
            .remove("tensor:manager")
            .expect("remove")
            .expect("removed");

        assert_eq!(*first, 17);
        assert!(Arc::ptr_eq(&first, &second));
        assert!(Arc::ptr_eq(&first, &removed));
        assert!(manager.lease("tensor:manager").expect("lease").is_none());
    }

    #[test]
    fn manager_leases_exact_groups_under_one_boundary() {
        let manager = CudaF32SourceCacheManager::default();
        manager
            .insert("tensor:a".to_string(), 11usize)
            .expect("insert a");
        manager
            .insert("tensor:b".to_string(), 23usize)
            .expect("insert b");

        let [a, b] = manager
            .lease_many(["tensor:a", "tensor:b"])
            .expect("lease group");
        assert_eq!((*a, *b), (11, 23));
        assert_eq!(
            manager
                .lease_many(["tensor:a", "tensor:missing"])
                .expect_err("missing key must fail closed"),
            CudaF32SourceCacheLeaseError::MissingKey("tensor:missing".to_string())
        );
    }

    #[test]
    fn manager_admission_is_atomic_and_snapshot_is_bounded() {
        let manager = CudaF32SourceCacheManager::default();
        let first = manager
            .admit_if_absent("qwen:0".to_string(), 11usize)
            .expect("first admission");
        assert!(first.inserted());
        assert_eq!(*first.into_lease(), 11);

        let second = manager
            .admit_if_absent("qwen:0".to_string(), 99usize)
            .expect("existing admission");
        assert!(!second.inserted());
        assert_eq!(*second.into_lease(), 11);
        manager
            .admit_if_absent("flux:0".to_string(), 23usize)
            .expect("other family admission");

        assert_eq!(
            manager
                .snapshot_matching(|key, _| key.starts_with("qwen:"), |value| { *value as u64 })
                .expect("snapshot"),
            CudaF32SourceCacheSnapshot {
                entries: 1,
                resident_bytes: 11,
            }
        );
    }

    #[test]
    fn manager_removes_matching_sources_without_invalidating_active_leases() {
        struct DropProbe(Arc<AtomicUsize>);

        impl Drop for DropProbe {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }

        let drops = Arc::new(AtomicUsize::new(0));
        let manager = CudaF32SourceCacheManager::default();
        manager
            .insert("qwen:0".to_string(), DropProbe(Arc::clone(&drops)))
            .expect("insert qwen 0");
        manager
            .insert("qwen:1".to_string(), DropProbe(Arc::clone(&drops)))
            .expect("insert qwen 1");
        manager
            .insert("flux:0".to_string(), DropProbe(Arc::clone(&drops)))
            .expect("insert flux");
        let active = manager
            .lease("qwen:0")
            .expect("lease")
            .expect("qwen source");

        let removal = manager
            .remove_matching(|key, _| key.starts_with("qwen:"))
            .expect("remove matching");
        assert_eq!(removal.entries_before, 2);
        assert_eq!(removal.entries_after, 0);
        assert_eq!(removal.removed.len(), 2);
        assert!(manager.lease("qwen:0").expect("lease").is_none());
        assert!(manager.lease("qwen:1").expect("lease").is_none());
        assert!(manager.lease("flux:0").expect("lease").is_some());
        assert_eq!(drops.load(Ordering::SeqCst), 0);

        drop(removal);
        assert_eq!(drops.load(Ordering::SeqCst), 1);
        drop(active);
        assert_eq!(drops.load(Ordering::SeqCst), 2);
    }
}
