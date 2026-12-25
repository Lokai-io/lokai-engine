use libloading::{Library, Symbol};
use rayon::prelude::*;
use std::ffi::c_void;
use std::sync::Mutex;
use std::time::Instant;

use crate::cuda_session_stream::{CudaSessionEvent, CudaSessionStream};
use crate::qwen36_dense_ffn_upload::CudaPinnedHostBuffer;

const CUDA_SUCCESS: i32 = 0;
const CU_MEMCPY_SRC_ACCESS_ORDER_DURING_API_CALL: i32 = 2;
const CU_MEMCPY_SRC_ACCESS_ORDER_ANY: i32 = 3;
const CU_MEMCPY_FLAG_PREFER_OVERLAP_WITH_COMPUTE: u32 = 1;

type CuMemcpyBatchAsync = unsafe extern "C" fn(
    *mut u64,
    *mut u64,
    *mut usize,
    usize,
    *mut CuMemcpyAttributes,
    *mut usize,
    usize,
    *mut c_void,
) -> i32;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CuMemLocation {
    location_type: i32,
    id: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CuMemcpyAttributes {
    src_access_order: i32,
    src_location_hint: CuMemLocation,
    dst_location_hint: CuMemLocation,
    flags: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaBatchMemcpyRequest {
    pub destination: usize,
    pub destination_allocation: Option<(usize, usize)>,
    pub source: usize,
    pub bytes: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaBatchMemcpyReceipt {
    pub submissions: u64,
    pub items: usize,
    pub bytes: usize,
    pub submit_us: u64,
}

pub struct CudaBatchMemcpy {
    memcpy_batch_async: CuMemcpyBatchAsync,
    pinned: Option<Mutex<PinnedBatchSource>>,
    pack_pool: Option<rayon::ThreadPool>,
    _driver: Library,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CudaBatchPinnedStats {
    pub calls: u64,
    pub bytes: u64,
    pub segments: u64,
    pub pack_us: u64,
    pub wait_us: u64,
    pub capacity_bytes: usize,
}

#[derive(Default)]
struct PinnedBatchSource {
    buffer: Option<CudaPinnedHostBuffer>,
    ready: Option<CudaSessionEvent>,
    pending: bool,
    poisoned: bool,
    stats: CudaBatchPinnedStats,
}

impl PinnedBatchSource {
    fn retire(&mut self) -> Result<(), String> {
        if self.pending {
            let ready = self
                .ready
                .as_ref()
                .ok_or("cuda_batch_pinned_event_missing")?;
            let started = Instant::now();
            if !ready.query_ready("batch_source_reuse")? {
                ready.synchronize("batch_source_reuse")?;
            }
            self.stats.wait_us = self.stats.wait_us.saturating_add(elapsed_us(started));
            self.pending = false;
        }
        Ok(())
    }
}

impl Drop for PinnedBatchSource {
    fn drop(&mut self) {
        if self.poisoned || self.retire().is_err() {
            // A failed CUDA retirement must not release memory still used by DMA.
            if let Some(buffer) = self.buffer.take() {
                std::mem::forget(buffer);
            }
        }
    }
}

fn elapsed_us(started: Instant) -> u64 {
    started.elapsed().as_micros().min(u128::from(u64::MAX)) as u64
}

impl CudaBatchMemcpy {
    pub fn load() -> Result<Self, String> {
        Self::load_with_pinned_source(false)
    }

    pub fn load_with_pinned_source(pinned: bool) -> Result<Self, String> {
        let workers = if pinned {
            match std::env::var("LOKAI_QWEN4EXP_CUDA_CACHE_BATCH_PACK_THREADS") {
                Ok(value) => value
                    .parse::<usize>()
                    .ok()
                    .filter(|n| *n != 0)
                    .ok_or_else(|| format!("invalid_cuda_cache_batch_pack_threads:{value}"))?,
                Err(std::env::VarError::NotPresent) => 1,
                Err(error) => return Err(format!("invalid_cuda_cache_batch_pack_threads:{error}")),
            }
        } else {
            1
        };
        let pack_pool = if workers > 1 {
            Some(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(workers)
                    .thread_name(|n| format!("cuda-cache-pack-{n}"))
                    .build()
                    .map_err(|error| format!("cuda_cache_pack_pool_failed:{error}"))?,
            )
        } else {
            None
        };
        let driver = unsafe { Library::new("libcuda.so.1") }
            .or_else(|_| unsafe { Library::new("libcuda.so") })
            .map_err(|error| format!("cuda_batch_memcpy_driver_load_failed:{error}"))?;
        let memcpy_batch_async = unsafe {
            let symbol: Symbol<'_, CuMemcpyBatchAsync> = driver
                .get(b"cuMemcpyBatchAsync_v2\0")
                .map_err(|error| format!("cuda_batch_memcpy_symbol_missing:{error}"))?;
            *symbol
        };
        Ok(Self {
            memcpy_batch_async,
            pinned: pinned.then(|| Mutex::new(PinnedBatchSource::default())),
            pack_pool,
            _driver: driver,
        })
    }

    pub fn pinned_stats(&self) -> Result<CudaBatchPinnedStats, String> {
        self.pinned
            .as_ref()
            .map_or(Ok(CudaBatchPinnedStats::default()), |source| {
                source
                    .lock()
                    .map(|source| source.stats)
                    .map_err(|_| "cuda_batch_pinned_source_poisoned".to_string())
            })
    }

    pub fn copy_host_to_device_async(
        &self,
        requests: &[CudaBatchMemcpyRequest],
        stream: usize,
    ) -> Result<CudaBatchMemcpyReceipt, String> {
        if self.pinned.is_some() {
            return self.copy_pinned(requests, stream);
        }
        self.copy_with_source_order(requests, stream, CU_MEMCPY_SRC_ACCESS_ORDER_ANY)
    }

    /// Source slices are borrowed only for this submit; destinations remain
    /// stream-ordered. Used for weight slices without an async host owner.
    pub fn copy_host_to_device_during_call(
        &self,
        requests: &[CudaBatchMemcpyRequest],
        stream: usize,
    ) -> Result<CudaBatchMemcpyReceipt, String> {
        if self.pinned.is_some() {
            return self.copy_pinned(requests, stream);
        }
        self.copy_with_source_order(requests, stream, CU_MEMCPY_SRC_ACCESS_ORDER_DURING_API_CALL)
    }

    fn copy_pinned(
        &self,
        requests: &[CudaBatchMemcpyRequest],
        stream: usize,
    ) -> Result<CudaBatchMemcpyReceipt, String> {
        let bytes = validate_requests(requests, stream)?;
        if bytes > isize::MAX as usize {
            return Err("cuda_batch_pinned_source_size_overflow".into());
        }
        let mut source = self
            .pinned
            .as_ref()
            .ok_or("cuda_batch_pinned_source_missing")?
            .lock()
            .map_err(|_| "cuda_batch_pinned_source_poisoned".to_string())?;
        if source.poisoned {
            return Err("cuda_batch_pinned_source_retirement_failed".into());
        }
        source.retire()?;
        if source.buffer.as_ref().map_or(0, CudaPinnedHostBuffer::len) < bytes {
            source.buffer = Some(CudaPinnedHostBuffer::allocate(bytes)?);
            source.stats.capacity_bytes = bytes;
        }
        if source.ready.is_none() {
            source.ready = Some(CudaSessionEvent::create("batch_pinned_source_ready")?);
        }
        let transfer = CudaSessionStream::borrow_address(stream as u64, "batch_pinned_source")?;
        let started = Instant::now();
        let buffer = source
            .buffer
            .as_mut()
            .ok_or("cuda_batch_pinned_buffer_missing")?;
        let packed =
            pack_requests_with_pool(requests, buffer.as_mut_slice(), self.pack_pool.as_ref())?;
        source.stats.pack_us = source.stats.pack_us.saturating_add(elapsed_us(started));
        let result = self
            .copy_with_source_order(&packed, stream, CU_MEMCPY_SRC_ACCESS_ORDER_ANY)
            .and_then(|receipt| {
                source
                    .ready
                    .as_ref()
                    .ok_or("cuda_batch_pinned_event_missing")?
                    .record(&transfer, "batch_pinned_source_submitted")?;
                Ok(receipt)
            });
        match result {
            Ok(mut receipt) => {
                source.pending = true;
                source.stats.calls = source.stats.calls.saturating_add(receipt.submissions);
                source.stats.bytes = source.stats.bytes.saturating_add(receipt.bytes as u64);
                source.stats.segments = source.stats.segments.saturating_add(packed.len() as u64);
                // Cache accounting describes original weight slots, not the
                // smaller set of physical transfers formed by coalescing.
                receipt.items = requests.len();
                Ok(receipt)
            }
            Err(error) => {
                // A failed batch can have submitted a prefix, including before
                // event-record failure. Retire that stream before reusing source.
                if let Err(retirement) = transfer.synchronize("batch_pinned_failed_submit") {
                    source.poisoned = true;
                    return Err(format!("{error};{retirement}"));
                }
                Err(error)
            }
        }
    }

    fn copy_with_source_order(
        &self,
        requests: &[CudaBatchMemcpyRequest],
        stream: usize,
        source_order: i32,
    ) -> Result<CudaBatchMemcpyReceipt, String> {
        let bytes = validate_requests(requests, stream)?;
        let mut destinations = requests
            .iter()
            .map(|request| request.destination as u64)
            .collect::<Vec<_>>();
        let mut sources = requests
            .iter()
            .map(|request| request.source as u64)
            .collect::<Vec<_>>();
        let mut sizes = requests
            .iter()
            .map(|request| request.bytes)
            .collect::<Vec<_>>();
        let mut attributes = [CuMemcpyAttributes {
            src_access_order: source_order,
            flags: CU_MEMCPY_FLAG_PREFER_OVERLAP_WITH_COMPUTE,
            ..CuMemcpyAttributes::default()
        }];
        let mut attribute_indices = [0usize];
        let started = Instant::now();
        let status = unsafe {
            (self.memcpy_batch_async)(
                destinations.as_mut_ptr(),
                sources.as_mut_ptr(),
                sizes.as_mut_ptr(),
                requests.len(),
                attributes.as_mut_ptr(),
                attribute_indices.as_mut_ptr(),
                attributes.len(),
                stream as *mut c_void,
            )
        };
        if status != CUDA_SUCCESS {
            return Err(format!("cuda_batch_memcpy_submit_failed:{status}"));
        }
        Ok(CudaBatchMemcpyReceipt {
            submissions: 1,
            items: requests.len(),
            bytes,
            submit_us: started.elapsed().as_micros().min(u128::from(u64::MAX)) as u64,
        })
    }
}

#[cfg(test)]
fn pack_requests(
    requests: &[CudaBatchMemcpyRequest],
    buffer: &mut [u8],
) -> Result<Vec<CudaBatchMemcpyRequest>, String> {
    pack_requests_with_pool(requests, buffer, None)
}

fn pack_requests_with_pool(
    requests: &[CudaBatchMemcpyRequest],
    buffer: &mut [u8],
    pool: Option<&rayon::ThreadPool>,
) -> Result<Vec<CudaBatchMemcpyRequest>, String> {
    let bytes = validate_requests(requests, 1)?;
    if buffer.len() < bytes {
        return Err("cuda_batch_pinned_buffer_too_small".into());
    }
    let mut packed: Vec<CudaBatchMemcpyRequest> = Vec::with_capacity(requests.len());
    let mut offset = 0;
    let mut ordered = requests.iter().collect::<Vec<_>>();
    ordered.sort_unstable_by_key(|request| request.destination);
    let mut copies = Vec::with_capacity(requests.len());
    for request in ordered {
        let destination = &mut buffer[offset..offset + request.bytes];
        copies.push((
            request.source,
            destination.as_mut_ptr() as usize,
            request.bytes,
        ));
        if let Some(previous) = packed.last_mut().filter(|previous| {
            previous.destination_allocation.is_some()
                && previous.destination_allocation == request.destination_allocation
                && previous.destination.checked_add(previous.bytes) == Some(request.destination)
        }) {
            previous.bytes += request.bytes;
        } else {
            packed.push(CudaBatchMemcpyRequest {
                destination: request.destination,
                destination_allocation: request.destination_allocation,
                source: destination.as_ptr() as usize,
                bytes: request.bytes,
            });
        }
        offset += request.bytes;
    }
    let copy_one = |&(source, destination, bytes): &(usize, usize, usize)| {
        // Destination spans are disjoint; all source slices remain borrowed
        // until scoped packing has joined, before submitting any CUDA copy.
        unsafe {
            std::ptr::copy_nonoverlapping(source as *const u8, destination as *mut u8, bytes);
        }
    };
    if let Some(pool) = pool {
        pool.install(|| copies.par_iter().for_each(copy_one));
    } else {
        copies.iter().for_each(copy_one);
    }
    Ok(packed)
}

fn validate_requests(requests: &[CudaBatchMemcpyRequest], stream: usize) -> Result<usize, String> {
    if requests.is_empty() {
        return Err("cuda_batch_memcpy_empty".to_string());
    }
    if stream == 0 {
        return Err("cuda_batch_memcpy_requires_non_default_stream".to_string());
    }
    let mut destination_ranges = Vec::with_capacity(requests.len());
    let mut total_bytes = 0usize;
    for (index, request) in requests.iter().enumerate() {
        if request.destination == 0 {
            return Err(format!("cuda_batch_memcpy_destination_missing:{index}"));
        }
        if request.source == 0 {
            return Err(format!("cuda_batch_memcpy_source_missing:{index}"));
        }
        if request.bytes == 0 {
            return Err(format!("cuda_batch_memcpy_size_empty:{index}"));
        }
        request
            .source
            .checked_add(request.bytes)
            .ok_or_else(|| format!("cuda_batch_memcpy_source_overflow:{index}"))?;
        if request.bytes > isize::MAX as usize {
            return Err(format!("cuda_batch_memcpy_source_size_overflow:{index}"));
        }
        let end = request
            .destination
            .checked_add(request.bytes)
            .ok_or_else(|| format!("cuda_batch_memcpy_destination_overflow:{index}"))?;
        if let Some((base, allocation_bytes)) = request.destination_allocation {
            let allocation_end = base.checked_add(allocation_bytes)
                .ok_or_else(|| format!("cuda_batch_memcpy_allocation_overflow:{index}"))?;
            if base == 0 || request.destination < base || end > allocation_end {
                return Err(format!("cuda_batch_memcpy_outside_allocation:{index}"));
            }
        }
        destination_ranges.push((request.destination, end, index));
        total_bytes = total_bytes
            .checked_add(request.bytes)
            .ok_or_else(|| "cuda_batch_memcpy_total_bytes_overflow".to_string())?;
    }
    destination_ranges.sort_unstable_by_key(|range| range.0);
    for pair in destination_ranges.windows(2) {
        if pair[0].1 > pair[1].0 {
            return Err(format!(
                "cuda_batch_memcpy_destination_overlap:{}:{}",
                pair[0].2, pair[1].2
            ));
        }
    }
    Ok(total_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pinned_pack_keeps_destinations_and_owns_source_bytes() {
        let mut first = vec![1u8; 17];
        let second = vec![2u8; 23];
        let requests = [
            CudaBatchMemcpyRequest {
                destination: 0x1000,
                source: first.as_ptr() as usize,
                destination_allocation: None,
                bytes: first.len(),
            },
            CudaBatchMemcpyRequest {
                destination: 0x2000,
                source: second.as_ptr() as usize,
                destination_allocation: None,
                bytes: second.len(),
            },
        ];
        let mut storage = [0u8; 48];
        let packed = pack_requests(&requests, &mut storage).unwrap();
        first.fill(9);
        assert_eq!(&storage[..17], &[1; 17]);
        assert_eq!(&storage[17..40], &[2; 23]);
        assert_eq!(&storage[40..], &[0; 8]);
        for (old, new) in requests.iter().zip(&packed) {
            assert_eq!((old.destination, old.bytes), (new.destination, new.bytes));
        }
        assert_eq!(packed[1].source, packed[0].source + first.len());
    }

    #[test]
    fn pinned_pack_rejects_small_buffer_before_reading_sources() {
        let requests = [CudaBatchMemcpyRequest {
            destination: 0x1000,
            source: 7,
            destination_allocation: None,
            bytes: 65,
        }];
        assert_eq!(
            pack_requests(&requests, &mut [0; 64]),
            Err("cuda_batch_pinned_buffer_too_small".into())
        );
    }

    #[test]
    fn pinned_pack_coalesces_adjacent_destinations_without_changing_payloads() {
        let high = [7u8; 11];
        let low = [3u8; 13];
        let isolated = [9u8; 5];
        let requests = [
            CudaBatchMemcpyRequest {
                destination: 0x100d,
                source: high.as_ptr() as usize,
                destination_allocation: Some((0x1000, 24)),
                bytes: high.len(),
            },
            CudaBatchMemcpyRequest {
                destination: 0x2000,
                source: isolated.as_ptr() as usize,
                destination_allocation: None,
                bytes: isolated.len(),
            },
            CudaBatchMemcpyRequest {
                destination: 0x1000,
                source: low.as_ptr() as usize,
                destination_allocation: Some((0x1000, 24)),
                bytes: low.len(),
            },
        ];
        let mut storage = [0u8; 29];
        let packed = pack_requests(&requests, &mut storage).unwrap();
        assert_eq!(packed.len(), 2);
        assert_eq!((packed[0].destination, packed[0].bytes), (0x1000, 24));
        assert_eq!((packed[1].destination, packed[1].bytes), (0x2000, 5));
        assert_eq!(&storage[..13], &low);
        assert_eq!(&storage[13..24], &high);
        assert_eq!(&storage[24..], &isolated);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        let mut parallel = [0u8; 29];
        pack_requests_with_pool(&requests, &mut parallel, Some(&pool)).unwrap();
        assert_eq!(parallel, storage);
    }

    #[test]
    fn batch_request_rejects_source_overflow() {
        let requests = [CudaBatchMemcpyRequest {
            destination: 0x1000,
            source: usize::MAX - 3,
            destination_allocation: None,
            bytes: 8,
        }];
        assert_eq!(
            validate_requests(&requests, 7),
            Err("cuda_batch_memcpy_source_overflow:0".into())
        );
    }

    #[test]
    fn adjacent_distinct_or_unknown_allocations_are_not_merged() {
        let payload = [3u8; 32];
        for owners in [[None, None], [Some((0x1000, 16)), Some((0x1010, 16))]] {
            let requests = [0, 1].map(|i| CudaBatchMemcpyRequest {
                destination: 0x1000 + i * 16,
                destination_allocation: owners[i],
                source: payload.as_ptr() as usize + i * 16,
                bytes: 16,
            });
            let mut storage = [0u8; 32];
            assert_eq!(pack_requests(&requests, &mut storage).unwrap().len(), 2);
            assert_eq!(storage, payload);
        }
        let invalid = [CudaBatchMemcpyRequest {
            destination: 0x1008, destination_allocation: Some((0x1000, 16)),
            source: payload.as_ptr() as usize, bytes: 16,
        }];
        assert_eq!(validate_requests(&invalid, 1), Err("cuda_batch_memcpy_outside_allocation:0".into()));
    }

    #[test]
    #[ignore = "requires an isolated CUDA device with batched copies"]
    fn pinned_batch_reuse_growth_and_drop_retire_dma() {
        use crate::qwen35_block_tail_runtime::{allocate, copy_device_to_host};
        let copy = CudaBatchMemcpy::load_with_pinned_source(true).unwrap();
        let stream = CudaSessionStream::create("batch_pinned_test").unwrap();
        let first = allocate(8192, "batch_pinned_test_first").unwrap();
        let second = allocate(8192, "batch_pinned_test_second").unwrap();
        for (iteration, bytes) in [1024, 4096, 2048, 8192].into_iter().enumerate() {
            let mut payload = vec![iteration as u8 + 1; bytes * 2];
            let requests = [
                CudaBatchMemcpyRequest {
                    destination: first.pointer as usize,
                    destination_allocation: Some((first.pointer as usize, first.bytes)),
                    source: payload.as_ptr() as usize,
                    bytes,
                },
                CudaBatchMemcpyRequest {
                    destination: second.pointer as usize,
                    destination_allocation: Some((second.pointer as usize, second.bytes)),
                    source: payload[bytes..].as_ptr() as usize,
                    bytes,
                },
            ];
            let receipt = copy
                .copy_host_to_device_during_call(&requests, stream.address() as usize)
                .unwrap();
            assert_eq!(receipt.bytes, bytes * 2);
            payload.fill(99);
        }
        let stats = copy.pinned_stats().unwrap();
        assert_eq!(stats.calls, 4);
        assert_eq!(stats.bytes, (1024 + 4096 + 2048 + 8192) * 2);
        assert_eq!(stats.capacity_bytes, 16384);
        drop(copy);
        for device in [&first, &second] {
            let mut actual = vec![0u8; 8192];
            copy_device_to_host(
                actual.as_mut_ptr().cast(),
                device.pointer,
                actual.len(),
                "batch_pinned_test_readback",
            )
            .unwrap();
            assert_eq!(actual, vec![4; 8192]);
        }
    }

    #[test]
    #[ignore = "requires an isolated CUDA device with batched copies"]
    fn pinned_batch_merges_gpu_slots_but_counts_original_weights() {
        use crate::qwen35_block_tail_runtime::{allocate, copy_device_to_host};
        let copy = CudaBatchMemcpy::load_with_pinned_source(true).unwrap();
        let stream = CudaSessionStream::create("batch_coalesced_gpu_test").unwrap();
        let allocation = allocate(3 * 8192, "batch_coalesced_gpu_test").unwrap();
        let mut payloads = [vec![1u8; 8192], vec![2u8; 8192], vec![3u8; 8192]];
        let requests = [2, 0, 1].map(|index| CudaBatchMemcpyRequest {
            destination: allocation.pointer as usize + index * 8192,
            destination_allocation: Some((allocation.pointer as usize, allocation.bytes)),
            source: payloads[index].as_ptr() as usize,
            bytes: 8192,
        });
        let receipt = copy
            .copy_host_to_device_async(&requests, stream.address() as usize)
            .unwrap();
        assert_eq!(receipt.items, 3);
        assert_eq!(receipt.bytes, 3 * 8192);
        assert_eq!(copy.pinned_stats().unwrap().segments, 1);
        for payload in &mut payloads {
            payload.fill(99);
        }
        drop(copy);
        let mut actual = vec![0u8; 3 * 8192];
        copy_device_to_host(
            actual.as_mut_ptr().cast(),
            allocation.pointer,
            actual.len(),
            "batch_coalesced_gpu_test",
        )
        .unwrap();
        for (index, bytes) in actual.chunks_exact(8192).enumerate() {
            assert!(bytes.iter().all(|value| *value == index as u8 + 1));
        }
    }

    #[test]
    fn batch_request_validation_accepts_discontiguous_destinations() {
        let requests = [
            CudaBatchMemcpyRequest {
                destination: 0x1000,
                source: 0x5000,
                destination_allocation: None,
                bytes: 64,
            },
            CudaBatchMemcpyRequest {
                destination: 0x1100,
                destination_allocation: None,
                source: 0x6000,
                bytes: 128,
            },
        ];
        assert_eq!(validate_requests(&requests, 7), Ok(192));
    }

    #[test]
    fn batch_request_validation_rejects_overlapping_destinations() {
        let requests = [
            CudaBatchMemcpyRequest {
                destination: 0x1000,
                source: 0x5000,
                destination_allocation: None,
                bytes: 128,
            },
            CudaBatchMemcpyRequest {
                destination: 0x1040,
                destination_allocation: None,
                source: 0x6000,
                bytes: 128,
            },
        ];
        assert_eq!(
            validate_requests(&requests, 7),
            Err("cuda_batch_memcpy_destination_overlap:0:1".to_string())
        );
    }

    #[test]
    fn batch_request_validation_requires_non_default_stream() {
        let requests = [CudaBatchMemcpyRequest {
            destination: 0x1000,
            source: 0x5000,
            destination_allocation: None,
            bytes: 64,
        }];
        assert_eq!(
            validate_requests(&requests, 0),
            Err("cuda_batch_memcpy_requires_non_default_stream".to_string())
        );
    }

    #[test]
    fn driver_attribute_layout_matches_cuda_header() {
        assert_eq!(std::mem::size_of::<CuMemLocation>(), 8);
        assert_eq!(std::mem::size_of::<CuMemcpyAttributes>(), 24);
    }
}
