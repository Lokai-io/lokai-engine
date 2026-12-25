// Included in the Linux provider. A single stream owns the shuttle until its
// enclosing graphs retire; common/shared projections do not read these bytes.
pub struct FileStageWorkGuard {
    active: Arc<AtomicBool>,
}

impl Drop for FileStageWorkGuard {
    fn drop(&mut self) {
        // Also drain on cancellation/error before parking a worker a graph may
        // still be waiting for. This is one work boundary, not one layer/token.
        let _ = crate::cuda_session_stream::synchronize_cuda_device("file_stage_work_retire");
        self.active.store(false, Ordering::Release);
    }
}

struct FileStagePipeline {
    slots: Arc<Mutex<Vec<FileStageSlot>>>,
    slots_version: Arc<AtomicU64>,
    stop: Arc<AtomicBool>,
    counters: Arc<[AtomicU64; 4]>,
    worker: Option<std::thread::JoinHandle<()>>,
}

struct FileStageSlot {
    top_k: usize,
    stream: u64,
    slot: CudaPinnedHostBuffer,
    shuttle: CudaPinnedHostBuffer,
}

impl FileStageSlot {
    fn create(top_k: usize, stream: u64) -> Result<Self, String> {
        if top_k == 0 {
            return Err("file_stage_empty_geometry".into());
        }
        let slot_bytes = (8usize
            .checked_add(top_k)
            .ok_or("file_stage_ring_overflow")?)
        .checked_mul(8)
        .ok_or("file_stage_ring_overflow")?;
        let payload_bytes = top_k
            .checked_mul(Q2_NATIVE_EXPERT_BLOB_BYTES)
            .ok_or("file_stage_payload_overflow")?;
        let mut slot = CudaPinnedHostBuffer::allocate_mapped(slot_bytes)?;
        slot.as_mut_slice().fill(0);
        let shuttle = CudaPinnedHostBuffer::allocate_mapped(payload_bytes)?;
        if slot.mapped_device_address().is_none() || shuttle.mapped_device_address().is_none() {
            return Err("file_stage_buffers_unmapped".into());
        }
        Ok(Self {
            top_k,
            stream,
            slot,
            shuttle,
        })
    }
}

fn file_stage_offset(address: u64, base: u64, bytes: usize, blob: usize) -> Result<usize, String> {
    let offset = usize::try_from(
        address
            .checked_sub(base)
            .ok_or("file_stage_source_before_mapping")?,
    )
    .map_err(|_| "file_stage_source_overflow")?;
    if blob == 0 || offset % blob != 0 || offset.checked_add(blob).is_none_or(|end| end > bytes) {
        return Err("file_stage_source_extent".into());
    }
    Ok(offset)
}

impl FileStagePipeline {
    fn create(
        active: Arc<AtomicBool>,
        catalog: Arc<Mutex<Option<HostExpertCatalog>>>,
    ) -> Result<Self, String> {
        let slots = Arc::new(Mutex::new(Vec::<FileStageSlot>::new()));
        let slots_version = Arc::new(AtomicU64::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let counters = Arc::new(std::array::from_fn(|_| AtomicU64::new(0)));
        let worker = {
            let stop = Arc::clone(&stop);
            let active = Arc::clone(&active);
            let counters = Arc::clone(&counters);
            let slots = Arc::clone(&slots);
            let slots_version = Arc::clone(&slots_version);
            std::thread::Builder::new()
                .name("lokai-file-stage".into())
                .spawn(move || {
                    // Each captured stream owns its destinations; one dispatcher
                    // services all streams without spawning per-layer workers.
                    let _catalog = catalog;
                    let mut version = 0;
                    let mut buffers = Vec::<(usize, usize, usize)>::new();
                    while !stop.load(Ordering::Acquire) {
                        if !active.load(Ordering::Acquire) {
                            std::thread::park();
                            continue;
                        }
                        let published = slots_version.load(Ordering::Acquire);
                        if published != version {
                            buffers = slots
                                .lock()
                                .expect("file_stage_slot_owner")
                                .iter()
                                .map(|s| {
                                    (
                                        s.top_k,
                                        s.slot.host_address() as usize,
                                        s.shuttle.host_address() as usize,
                                    )
                                })
                                .collect();
                            version = published;
                        }
                        // Owners remain in the registry until this worker joins.
                        // Poll immutable addresses, never hold its mutex while idle
                        // or while CUDA may need the dispatcher to finish a job.
                        for &(top_k, slot_host, shuttle_host) in &buffers {
                            let header = slot_host as *mut u64;
                            let ready =
                                unsafe { (&*header.cast::<AtomicU64>()).load(Ordering::Acquire) };
                            let done = unsafe {
                                (&*header.add(1).cast::<AtomicU64>()).load(Ordering::Acquire)
                            };
                            if ready == done {
                                std::hint::spin_loop();
                                continue;
                            }
                            let started = Instant::now();
                            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(
                                || -> Result<usize, String> {
                                    let layer =
                                        unsafe { std::ptr::read_volatile(header.add(4)) } as usize;
                                    let expected =
                                        unsafe { std::ptr::read_volatile(header.add(3)) } as usize;
                                    let lease = _catalog
                                        .lock()
                                        .map_err(|_| "file_stage_catalog_poisoned")?;
                                    let catalog =
                                        lease.as_ref().ok_or("file_stage_catalog_missing")?;
                                    let native = catalog
                                        .mapped_native_layers
                                        .get(layer)
                                        .and_then(Option::as_ref)
                                        .ok_or("file_stage_layer_missing")?;
                                    if !matches!(native.buffer, NativeExpertStorage::File(_)) {
                                        return Err("file_stage_requires_file_payload".into());
                                    }
                                    let mut copied = 0;
                                    for i in 0..top_k {
                                        let address =
                                            unsafe { std::ptr::read_volatile(header.add(8 + i)) };
                                        if address == 0 {
                                            continue;
                                        }
                                        let offset = file_stage_offset(
                                            address,
                                            native.buffer.host_address(),
                                            native.buffer.len(),
                                            Q2_NATIVE_EXPERT_BLOB_BYTES,
                                        )?;
                                        let destination = unsafe { std::slice::from_raw_parts_mut(
                                            (shuttle_host as *mut u8).add(i * Q2_NATIVE_EXPERT_BLOB_BYTES),
                                            Q2_NATIVE_EXPERT_BLOB_BYTES) };
                                        // One contiguous positional read per routed miss,
                                        // not hundreds of synchronous mmap page faults.
                                        native.buffer.read_file_range(offset, destination)?;
                                        copied += 1;
                                    }
                                    if copied != expected {
                                        return Err("file_stage_job_count".into());
                                    }
                                    Ok(copied)
                                },
                            ));
                            let (failed, copied) = match result {
                                Ok(Ok(count)) => (0, count),
                                error => {
                                    eprintln!(
                                        "file_stage_worker_error:generation={ready}:{error:?}"
                                    );
                                    (1, 0)
                                }
                            };
                            counters[0].fetch_add(1, Ordering::Relaxed);
                            counters[1].fetch_add(
                                (copied * Q2_NATIVE_EXPERT_BLOB_BYTES) as u64,
                                Ordering::Relaxed,
                            );
                            counters[2]
                                .fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
                            counters[3].fetch_add(failed, Ordering::Relaxed);
                            unsafe {
                                std::ptr::write_volatile(header.add(2), failed);
                                publish_mapped_host_writes();
                                (&*header.add(1).cast::<AtomicU64>())
                                    .store(ready, Ordering::Release);
                            }
                        }
                    }
                })
                .map_err(|e| format!("file_stage_worker_start:{e}"))?
        };
        Ok(Self {
            slots,
            slots_version,
            stop,
            counters,
            worker: Some(worker),
        })
    }

    fn register(&self, top_k: usize, stream: u64) -> Result<(u64, u64), String> {
        {
            let slots = self.slots.lock().map_err(|_| "file_stage_slots_poisoned")?;
            if let Some(s) = slots.iter().find(|s| s.stream == stream) {
                if s.top_k != top_k {
                    return Err("file_stage_stream_geometry_changed".into());
                }
                return Ok((
                    s.slot
                        .mapped_device_address()
                        .ok_or("file_stage_slot_unmapped")?,
                    s.shuttle
                        .mapped_device_address()
                        .ok_or("file_stage_payload_unmapped")?,
                ));
            }
        }
        // CUDA allocation may synchronize existing work; no dispatcher lock is
        // held across it. The active work guard admits a single host producer.
        let new_slot = FileStageSlot::create(top_k, stream)?;
        let mut slots = self.slots.lock().map_err(|_| "file_stage_slots_poisoned")?;
        slots.push(new_slot);
        let index = slots.len() - 1;
        self.slots_version.fetch_add(1, Ordering::Release);
        Ok((
            slots[index]
                .slot
                .mapped_device_address()
                .ok_or("file_stage_slot_unmapped")?,
            slots[index]
                .shuttle
                .mapped_device_address()
                .ok_or("file_stage_payload_unmapped")?,
        ))
    }
}

impl Drop for FileStagePipeline {
    fn drop(&mut self) {
        let _ = crate::cuda_session_stream::synchronize_cuda_device("file_stage_owner_retire");
        self.stop.store(true, Ordering::Release);
        if let Some(worker) = self.worker.take() {
            worker.thread().unpark();
            let _ = worker.join();
        }
    }
}

#[test]
fn file_stage_pointer_checks_bind_whole_blobs_to_the_owned_mapping() {
    assert_eq!(file_stage_offset(1024, 1024, 128, 64).unwrap(), 0);
    assert_eq!(file_stage_offset(1088, 1024, 128, 64).unwrap(), 64);
    for address in [1023, 1025, 1152, u64::MAX] {
        assert!(file_stage_offset(address, 1024, 128, 64).is_err());
    }
    assert!(file_stage_offset(0, 0, 0, 0).is_err());
}

#[test]
#[ignore = "requires exclusive CUDA device ownership"]
fn file_stage_graph_copies_every_byte_and_rearms_after_idle() {
    let root = std::env::temp_dir().join(format!("lokai-file-stage-test-{}", std::process::id()));
    let bytes = Q2_NATIVE_EXPERT_BLOB_BYTES;
    let source = open_pageable_expert_file(
        &root,
        &"1".repeat(64),
        0,
        &[Some(0), Some(1), Some(2)],
        bytes * 3,
        true,
        |payload| {
            for (i, value) in payload.iter_mut().enumerate() {
                *value = (i % 251) as u8;
            }
            Ok(())
        },
    )
    .unwrap();
    let base = source.host_address();
    let mut binding = CudaPackedLinearBinding::bind("compute_86").unwrap();
    binding.file_stage_enabled = true;
    binding.expert_cache_warp_plan = false;
    binding.expert_cache_ways = 4;
    *binding.host_expert_catalog.lock().unwrap() = Some(HostExpertCatalog {
        layer_count: 1,
        expert_count: 3,
        layers_registered: vec![true],
        entries: vec![None; 3],
        mapped_native_layers: vec![Some(MappedNativeExpertLayer {
            buffer: source,
            expert_count: 3,
            cold_slots: vec![Some(0), Some(1), Some(2)],
        })],
    });
    let upload = |values: &[u64]| {
        let a = allocate(values.len() * 8, "file_stage_test_upload").unwrap();
        copy_host_to_device(
            a.pointer,
            values.as_ptr().cast(),
            values.len() * 8,
            "file_stage_test_upload",
        )
        .unwrap();
        a
    };
    let catalog = upload(
        &(0..3)
            .flat_map(|i| [base + (i * bytes) as u64; 3])
            .collect::<Vec<_>>(),
    );
    let selected = upload(&[0, 1, 2]);
    let staged = upload(&[0; 9]);
    let metadata = upload(&[0; 12]);
    let plan = upload(&[0; 12]);
    let cache = allocate(bytes * 4, "file_stage_test_cache").unwrap();
    let scratch = allocate(bytes * 3, "file_stage_test_scratch").unwrap();
    let guard = binding.file_stage_work().unwrap();
    let owned_stream = CudaSessionStream::create("file_stage_test").unwrap();
    let stream = owned_stream.address();
    let p = FileStagePipeline::create(
        Arc::clone(&binding.file_stage_active),
        Arc::clone(&binding.host_expert_catalog),
    )
    .unwrap();
    let slot = p.register(3, stream).unwrap();
    *binding.file_stage.lock().unwrap() = Some(p);
    let enqueue = || {
        binding.enqueue_selected_expert_cache(
            catalog.pointer as u64,
            selected.pointer as u64,
            (scratch.pointer as u64, staged.pointer as u64, 0, 0),
            (
                cache.pointer as u64,
                metadata.pointer as u64,
                4,
                plan.pointer as u64,
            ),
            3,
            3,
            0,
            stream,
            None,
            Some(slot),
        )
    };
    enqueue().unwrap();
    owned_stream.synchronize("file_stage_test_initial").unwrap();
    let capture = NativeCudaGraphCapture::begin(stream as usize, "file_stage_test").unwrap();
    enqueue().unwrap();
    let (graph, receipt) = capture.finish("file_stage_test").unwrap();
    assert!(receipt.node_count >= 4);
    drop(guard);
    std::thread::sleep(std::time::Duration::from_millis(10));
    for _ in 0..3 {
        let _guard = binding.file_stage_work().unwrap();
        let zero = [0u64; 12];
        copy_host_to_device(
            metadata.pointer,
            zero.as_ptr().cast(),
            96,
            "file_stage_test_reset",
        )
        .unwrap();
        graph.launch(stream as usize, "file_stage_test").unwrap();
        owned_stream.synchronize("file_stage_test_replay").unwrap();
        let mut pointers = [0u64; 9];
        copy_device_to_host(
            pointers.as_mut_ptr().cast(),
            staged.pointer,
            72,
            "file_stage_test_ptrs",
        )
        .unwrap();
        for i in 0..3 {
            let mut output = vec![0u8; bytes];
            copy_device_to_host(
                output.as_mut_ptr().cast(),
                pointers[i * 3] as usize as *mut c_void,
                bytes,
                "file_stage_test_payload",
            )
            .unwrap();
            assert!(output
                .iter()
                .enumerate()
                .all(|(j, &v)| v == ((i * bytes + j) % 251) as u8));
        }
    }
    let snapshot = binding.file_stage_snapshot().unwrap().unwrap();
    assert_eq!(snapshot["failures"], 0);
    assert!(snapshot["jobs"].as_u64().unwrap() >= 3);
    assert!(snapshot["pinned_bytes"].as_u64().unwrap() < (bytes * 4) as u64);
    drop(graph);
    drop(binding);
    std::fs::remove_dir_all(root).unwrap();
}
