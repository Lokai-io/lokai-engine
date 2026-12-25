// Included in the Linux provider. Immutable payload reads only; GPU/CPU atomic
// mailboxes remain in the existing registered control allocations, not files.
use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::os::unix::fs::FileExt;
use std::path::Path;

const FILE_CATALOG_HEADER_BYTES: usize = 4096;
const FILE_CATALOG_MAGIC: &[u8; 8] = b"LKQ2F001";

fn read_prepared_file_parallel(file: &File, offset: u64, target: &mut [u8], workers: usize) -> Result<(), String> {
    if target.is_empty() { return Ok(()); }
    let workers = workers.max(1).min(target.len().div_ceil(Q2_NATIVE_EXPERT_BLOB_BYTES).max(1));
    let chunk = target.len().div_ceil(workers).div_ceil(4096) * 4096;
    std::thread::scope(|scope| -> Result<(), String> {
        let mut tasks = Vec::new();
        for (index, destination) in target.chunks_mut(chunk).enumerate() {
            let position = offset.checked_add((index * chunk) as u64).ok_or("prepared_file_read_offset_overflow")?;
            tasks.push(std::thread::Builder::new().name("lokai-model-load".into()).spawn_scoped(scope, move || {
                file.read_exact_at(destination, position).map_err(|e| format!("file_catalog_parallel_read:{e}"))
            }).map_err(|e| format!("file_catalog_read_worker:{e}"))?);
        }
        for task in tasks { task.join().map_err(|_| "file_catalog_read_worker_panicked")??; }
        Ok(())
    })
}

enum NativeExpertStorage {
    Pinned(CudaPinnedHostBuffer),
    File(PageableExpertFile),
}

impl From<CudaPinnedHostBuffer> for NativeExpertStorage {
    fn from(buffer: CudaPinnedHostBuffer) -> Self { Self::Pinned(buffer) }
}

impl NativeExpertStorage {
    fn len(&self) -> usize {
        match self { Self::Pinned(b) => b.len(), Self::File(b) => b.payload_bytes }
    }
    fn host_address(&self) -> u64 {
        match self { Self::Pinned(b) => b.host_address(), Self::File(b) => b.payload() as u64 }
    }
    fn mapped_device_address(&self) -> Option<u64> {
        match self { Self::Pinned(b) => b.mapped_device_address(), Self::File(b) =>
            Some(b.registration.as_ref().map_or(b.payload() as u64, |r| r.device_address)) }
    }
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Pinned(b) => b.as_slice(),
            Self::File(b) => unsafe { std::slice::from_raw_parts(b.payload(), b.payload_bytes) },
        }
    }
    fn file_resident_bytes(&self) -> Result<usize, String> {
        match self { Self::Pinned(_) => Ok(0), Self::File(b) => b.resident_bytes() }
    }

    fn read_file_range(&self, offset: usize, target: &mut [u8]) -> Result<(), String> {
        if offset.checked_add(target.len()).is_none_or(|end| end > self.len()) {
            return Err("file_catalog_read_range_oob".into());
        }
        let Self::File(file) = self else { return Err("file_catalog_read_requires_file".into()); };
        file._file.read_exact_at(target, (FILE_CATALOG_HEADER_BYTES + offset) as u64)
            .map_err(|error| format!("file_catalog_range_read:{error}"))
    }
}

struct PageableExpertFile {
    pointer: *mut c_void,
    mapped_bytes: usize,
    payload_bytes: usize,
    _file: File,
    registration: Option<ReadOnlyFileRegistration>,
}

struct ReadOnlyFileRegistration {
    host_address: *mut c_void,
    device_address: u64,
    page_locked: bool,
    unregister: unsafe extern "C" fn(*mut c_void) -> c_int,
}

impl Drop for ReadOnlyFileRegistration {
    fn drop(&mut self) { unsafe { (self.unregister)(self.host_address); } }
}

unsafe impl Send for PageableExpertFile {}

impl PageableExpertFile {
    fn payload(&self) -> *const u8 {
        unsafe { self.pointer.cast::<u8>().add(FILE_CATALOG_HEADER_BYTES) }
    }

    fn register_readonly(&mut self) -> Result<(), String> {
        type GetDevice = unsafe extern "C" fn(*mut c_int) -> c_int;
        type GetAttribute = unsafe extern "C" fn(*mut c_int, c_int, c_int) -> c_int;
        type Register = unsafe extern "C" fn(*mut c_void, usize, u32) -> c_int;
        type DevicePointer = unsafe extern "C" fn(*mut *mut c_void, *mut c_void, u32) -> c_int;
        if self.registration.is_some() { return Ok(()); }
        let handle = open_first(&["libcudart.so.13", "libcudart.so.12", "libcudart.so"])?;
        let get_device: GetDevice = unsafe { symbol(handle, "cudaGetDevice")? };
        let get_attribute: GetAttribute = unsafe { symbol(handle, "cudaDeviceGetAttribute")? };
        let register: Register = unsafe { symbol(handle, "cudaHostRegister")? };
        let device_pointer: DevicePointer = unsafe { symbol(handle, "cudaHostGetDevicePointer")? };
        let unregister = unsafe { symbol(handle, "cudaHostUnregister")? };
        let (mut device, mut readonly, mut host_page_tables) = (0, 0, 0);
        let status = unsafe { get_device(&mut device) };
        if status != 0 { return Err(format!("file_catalog_register_device:{status}")); }
        let status = unsafe { get_attribute(&mut readonly, 113, device) };
        if status != 0 || readonly != 1 { return Err(format!("file_catalog_readonly_register_unsupported:{status}:{readonly}")); }
        let status = unsafe { get_attribute(&mut host_page_tables, 100, device) };
        if status != 0 { return Err(format!("file_catalog_register_page_tables:{status}")); }
        let host_address = self.payload() as *mut c_void;
        // Mapped + read-only: pin the existing file pages, not an anonymous copy.
        // With host page tables CUDA only populates pages; report that distinction.
        let status = unsafe { register(host_address, self.payload_bytes, 0x02 | 0x08) };
        if status != 0 { return Err(format!("file_catalog_register_failed:{status}")); }
        self.registration = Some(ReadOnlyFileRegistration {
            host_address, device_address: 0, page_locked: host_page_tables == 0, unregister,
        });
        let mut address = std::ptr::null_mut();
        let status = unsafe { device_pointer(&mut address, host_address, 0) };
        if status != 0 || address.is_null() { return Err(format!("file_catalog_registered_pointer:{status}")); }
        self.registration.as_mut().ok_or("file_catalog_registration_missing")?.device_address = address as u64;
        Ok(())
    }

    fn resident_bytes(&self) -> Result<usize, String> {
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if page <= 0 { return Err("file_catalog_page_size".into()); }
        let page = page as usize;
        let mut pages = vec![0u8; self.mapped_bytes.div_ceil(page)];
        let status = unsafe { libc::mincore(self.pointer, self.mapped_bytes, pages.as_mut_ptr()) };
        if status != 0 { return Err(format!("file_catalog_mincore:{}", std::io::Error::last_os_error())); }
        Ok(pages.iter().filter(|v| **v & 1 != 0).count().saturating_mul(page).min(self.mapped_bytes))
    }
}

impl Drop for PageableExpertFile {
    fn drop(&mut self) {
        // CUDA must release its page/device mappings before the file VMA goes away.
        self.registration.take();
        unsafe { libc::munmap(self.pointer, self.mapped_bytes); }
    }
}

fn file_catalog_key(source: &str, layer: usize, slots: &[Option<usize>]) -> Result<[u8; 32], String> {
    use sha2::{Digest, Sha256};
    if source.len() != 64 || !source.bytes().all(|c| c.is_ascii_hexdigit()) {
        return Err("file_catalog_source_identity".into());
    }
    let mut hash = Sha256::new();
    hash.update(b"lokai.native-q2-execution-file.v1");
    hash.update(source.as_bytes());
    hash.update((layer as u64).to_le_bytes());
    hash.update((Q2_NATIVE_EXPERT_BLOB_BYTES as u64).to_le_bytes());
    for slot in slots { hash.update(slot.map_or(u64::MAX, |s| s as u64).to_le_bytes()); }
    Ok(hash.finalize().into())
}

fn file_catalog_header(key: [u8; 32], bytes: usize, payload_sha: [u8; 32]) -> [u8; FILE_CATALOG_HEADER_BYTES] {
    let mut header = [0u8; FILE_CATALOG_HEADER_BYTES];
    header[..8].copy_from_slice(FILE_CATALOG_MAGIC);
    header[8..40].copy_from_slice(&key);
    header[40..48].copy_from_slice(&(bytes as u64).to_le_bytes());
    header[48..80].copy_from_slice(&payload_sha);
    header
}

fn require_pageable_cuda_memory() -> Result<(), String> {
    type GetDevice = unsafe extern "C" fn(*mut c_int) -> c_int;
    type GetAttribute = unsafe extern "C" fn(*mut c_int, c_int, c_int) -> c_int;
    let handle = open_first(&["libcudart.so.13", "libcudart.so.12", "libcudart.so"])?;
    let get_device: GetDevice = unsafe { symbol(handle, "cudaGetDevice")? };
    let get_attribute: GetAttribute = unsafe { symbol(handle, "cudaDeviceGetAttribute")? };
    let (mut device, mut supported) = (0, 0);
    let status = unsafe { get_device(&mut device) };
    if status != 0 { return Err(format!("file_catalog_cuda_device:{status}")); }
    let status = unsafe { get_attribute(&mut supported, 88, device) };
    if status != 0 || supported != 1 {
        return Err(format!("file_catalog_requires_pageable_memory_access:{status}:{supported}"));
    }
    Ok(())
}

fn open_pageable_expert_file(
    root: &Path, source: &str, layer: usize, slots: &[Option<usize>], bytes: usize,
    prepare: bool, initialize: impl FnOnce(&mut [u8]) -> Result<(), String>,
) -> Result<NativeExpertStorage, String> {
    use sha2::{Digest, Sha256};
    let registered = match std::env::var("LOKAI_QWEN4EXP_CUDA_FILE_NATIVE_CATALOG_REGISTERED") {
        Err(std::env::VarError::NotPresent) => false,
        Ok(v) if matches!(v.trim(), "" | "0" | "false" | "off") => false,
        Ok(v) if matches!(v.trim(), "1" | "true" | "on") => true,
        _ => return Err("file_catalog_registered_flag_invalid".into()),
    };
    let pinned_load = match std::env::var("LOKAI_QWEN4EXP_CUDA_FILE_NATIVE_CATALOG_PINNED_LOAD") {
        Err(std::env::VarError::NotPresent) => false,
        Ok(v) if matches!(v.trim(), "" | "0" | "false" | "off") => false,
        Ok(v) if matches!(v.trim(), "1" | "true" | "on") => true,
        _ => return Err("file_catalog_pinned_load_flag_invalid".into()),
    };
    if registered && pinned_load { return Err("file_catalog_multiple_load_modes".into()); }
    if !registered && !pinned_load { require_pageable_cuda_memory()?; }
    let key = file_catalog_key(source, layer, slots)?;
    let hex = key.iter().map(|b| format!("{b:02x}")).collect::<String>();
    let path = root.join(format!("layer-{layer:02}-{hex}.lkq2"));
    if !path.exists() && prepare {
        std::fs::create_dir_all(root).map_err(|e| format!("file_catalog_directory:{e}"))?;
        let temporary = path.with_extension(format!("{}.partial", std::process::id()));
        let mut file = OpenOptions::new().write(true).create_new(true).open(&temporary)
            .map_err(|e| format!("file_catalog_create:{e}"))?;
        let result = (|| -> Result<(), String> {
            // Preparation is explicit and layer-bounded, never a whole-model
            // anonymous/pinned copy. Reuse does not touch the source payload.
            let mut payload = vec![0u8; bytes];
            initialize(&mut payload)?;
            let header = file_catalog_header(key, bytes, Sha256::digest(&payload).into());
            file.write_all(&header).and_then(|_| file.write_all(&payload))
                .and_then(|_| file.sync_all()).map_err(|e| format!("file_catalog_write:{e}"))?;
            file.set_permissions(std::fs::Permissions::from_mode(0o444))
                .map_err(|e| format!("file_catalog_readonly:{e}"))?;
            std::fs::hard_link(&temporary, &path).map_err(|e| format!("file_catalog_publish:{e}"))?;
            let _ = unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
            Ok(())
        })();
        let _ = std::fs::remove_file(&temporary);
        result?;
    }
    let mut file = OpenOptions::new().read(true).custom_flags(libc::O_NOFOLLOW).open(&path)
        .map_err(|e| format!("file_catalog_open:{}:{e}", path.display()))?;
    let expected_bytes = bytes.checked_add(FILE_CATALOG_HEADER_BYTES).ok_or("file_catalog_size_overflow")?;
    let metadata = file.metadata().map_err(|e| format!("file_catalog_metadata:{e}"))?;
    if metadata.len() != expected_bytes as u64 || metadata.permissions().mode() & 0o222 != 0 {
        return Err("file_catalog_extent_or_readonly_contract".into());
    }
    let mut header = [0u8; FILE_CATALOG_HEADER_BYTES];
    file.read_exact(&mut header).map_err(|e| format!("file_catalog_header_read:{e}"))?;
    if &header[..8] != FILE_CATALOG_MAGIC || header[8..40] != key
        || header[40..48] != (bytes as u64).to_le_bytes()
    { return Err("file_catalog_identity_or_layout_mismatch".into()); }
    if pinned_load {
        // Prepared execution bytes already have the exact native layout. Fill
        // the ordinary NUMA-local DMA allocation without touching source banks
        // or transposing/repacking the model again on every activation.
        let workers = match std::env::var("LOKAI_ENGINE_CUDA_MAPPED_HOST_PREFAULT_WORKERS") {
            Ok(value) => value.parse::<usize>().map_err(|_| "file_catalog_read_workers_invalid")?.max(1),
            Err(std::env::VarError::NotPresent) => 1,
            Err(_) => return Err("file_catalog_read_workers_invalid".into()),
        };
        let started = Instant::now();
        let mut read_us = 0;
        let buffer = CudaPinnedHostBuffer::allocate_mapped_initialized(bytes, |target| {
            let reading = Instant::now();
            let result = read_prepared_file_parallel(&file, FILE_CATALOG_HEADER_BYTES as u64, target, workers);
            read_us = reading.elapsed().as_micros();
            result
        })?;
        eprintln!("qwen4exp_prepared_native_load:layer={layer}:bytes={bytes}:workers={workers}:read_us={read_us}:allocation_registration_us={}",
            started.elapsed().as_micros().saturating_sub(read_us));
        let _ = unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
        return Ok(buffer.into());
    }
    let pointer = unsafe { libc::mmap(std::ptr::null_mut(), expected_bytes, libc::PROT_READ,
        libc::MAP_PRIVATE, file.as_raw_fd(), 0) };
    if pointer == libc::MAP_FAILED { return Err(format!("file_catalog_mmap:{}", std::io::Error::last_os_error())); }
    let mut file = PageableExpertFile {
        pointer, mapped_bytes: expected_bytes, payload_bytes: bytes, _file: file, registration: None,
    };
    if registered { file.register_readonly()?; }
    Ok(NativeExpertStorage::File(file))
}

#[test]
fn file_catalog_identity_binds_source_layer_layout_and_residency() {
    let source = "1".repeat(64);
    let key = file_catalog_key(&source, 0, &[None, Some(0)]).unwrap();
    assert_ne!(key, file_catalog_key(&"2".repeat(64), 0, &[None, Some(0)]).unwrap());
    assert_ne!(key, file_catalog_key(&source, 1, &[None, Some(0)]).unwrap());
    assert_ne!(key, file_catalog_key(&source, 0, &[Some(0), None]).unwrap());
    assert!(file_catalog_key("../bad", 0, &[]).is_err());
    let header = file_catalog_header(key, 8192, [3; 32]);
    assert_eq!(&header[..8], FILE_CATALOG_MAGIC);
    assert_eq!(&header[48..80], &[3; 32]);
}

#[test]
fn prepared_file_parallel_reads_cover_all_bytes_and_propagate_truncation() {
    let path = std::env::temp_dir().join(format!("lokai-prepared-read-{}", std::process::id()));
    let expected = (0..(3 * Q2_NATIVE_EXPERT_BLOB_BYTES + 17)).map(|i| (i % 251) as u8).collect::<Vec<_>>();
    std::fs::write(&path, &expected).unwrap();
    let file = File::open(&path).unwrap();
    for workers in [1, 3, 17] {
        let mut observed = vec![0u8; expected.len() - 13];
        read_prepared_file_parallel(&file, 13, &mut observed, workers).unwrap();
        assert_eq!(observed, expected[13..]);
    }
    let mut truncated = vec![0u8; expected.len() + 1];
    assert!(read_prepared_file_parallel(&file, 0, &mut truncated, 3).is_err());
    drop(file);
    std::fs::remove_file(path).unwrap();
}

#[test]
#[ignore = "requires exclusive CUDA HMM device ownership"]
fn file_catalog_readonly_payload_supports_cuda_graph_replay() {
    assert_file_catalog_graph_replay(false);
}

#[test]
#[ignore = "requires exclusive CUDA ownership and read-only registration support"]
fn registered_file_catalog_preserves_graph_output_and_readonly_reuse() {
    assert_file_catalog_graph_replay(true);
}

#[test]
#[ignore = "requires exclusive CUDA ownership"]
fn prepared_file_pinned_load_preserves_bytes_and_graphs() {
    std::env::set_var("LOKAI_QWEN4EXP_CUDA_FILE_NATIVE_CATALOG_PINNED_LOAD", "1");
    assert_file_catalog_graph_replay(false);
    std::env::remove_var("LOKAI_QWEN4EXP_CUDA_FILE_NATIVE_CATALOG_PINNED_LOAD");
}

#[cfg(test)]
fn assert_file_catalog_graph_replay(registered: bool) {
    use crate::tensor_ops_component_contract::TENSOR_OP_F32_TO_BF16;
    use crate::tensor_ops_runtime::{CudaTensorOpsRequest, CudaTensorOpsSession};
    let root = std::env::temp_dir().join(format!("lokai-file-catalog-test-{}", std::process::id()));
    let (rows, cols) = (2057, 513);
    let values = rows * cols;
    let source = "1".repeat(64);
    let mut buffer = open_pageable_expert_file(&root, &source, 0, &[Some(0)], values*4, true, |bytes| {
        for (i, row) in bytes.chunks_exact_mut(4).enumerate() {
            row.copy_from_slice(&((i % 997) as f32 * 0.03125 - 10.).to_le_bytes());
        }
        Ok(())
    }).unwrap();
    if registered {
        let NativeExpertStorage::File(file) = &mut buffer else { panic!("expected file owner"); };
        file.register_readonly().unwrap();
        assert!(file.registration.as_ref().unwrap().device_address != 0);
    }
    let output = allocate(values*2, "file_catalog_probe").unwrap();
    let stream = CudaSessionStream::create("file_catalog_probe").unwrap();
    let mut session = CudaTensorOpsSession::create("compute_86", stream.address()).unwrap();
    let request = CudaTensorOpsRequest {
        operation: TENSOR_OP_F32_TO_BF16, block_threads: 256,
        input0_device_address: buffer.mapped_device_address().unwrap(),
        input1_device_address: 0, input2_device_address: 0,
        output_device_address: output.pointer as u64, rows, cols, eps: 0.,
    };
    session.enqueue(request).unwrap();
    stream.synchronize("file_catalog_probe_warmup").unwrap();
    let capture = NativeCudaGraphCapture::begin(stream.address() as usize, "file_catalog_probe").unwrap();
    session.enqueue(request).unwrap();
    let (graph, receipt) = capture.finish("file_catalog_probe").unwrap();
    assert!(receipt.node_count > 0);
    for _ in 0..3 {
        graph.launch(stream.address() as usize, "file_catalog_probe").unwrap();
        stream.synchronize("file_catalog_probe_complete").unwrap();
        let mut observed = vec![0u16; values];
        copy_device_to_host(observed.as_mut_ptr().cast(), output.pointer, values*2, "file_catalog_probe_read").unwrap();
        for (i, actual) in observed.into_iter().enumerate() {
            let bits = ((i % 997) as f32 * 0.03125 - 10.).to_bits();
            assert_eq!(actual, (bits.wrapping_add(0x7fff+((bits>>16)&1))>>16) as u16);
        }
    }
    if matches!(buffer, NativeExpertStorage::File(_)) {
        assert!(buffer.file_resident_bytes().unwrap() > 0);
    }
    drop(graph);
    drop(buffer);
    let reused = open_pageable_expert_file(&root, &source, 0, &[Some(0)], values*4, false,
        |_| panic!("read-only reuse must not initialize source weights")).unwrap();
    drop(reused);
    std::fs::remove_dir_all(&root).unwrap();
}
