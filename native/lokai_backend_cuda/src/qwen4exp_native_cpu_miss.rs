// Included inside the Linux packed-linear provider to share its source leases.
use crate::qwen4exp_native_cpu_miss_policy::{NativeCpuMissLayout, NativeCpuMissPolicy};

struct NativeCpuMissPipeline {
    layer_count: usize,
    layout: NativeCpuMissLayout,
    device_address: u64,
    policy_device: u64,
    policy: NativeCpuMissPolicy,
    profile_sha256: String,
    stop: Arc<AtomicBool>,
    counters: Arc<[AtomicU64; 4]>,
    worker: Option<std::thread::JoinHandle<()>>,
    _ring: Arc<Mutex<CudaPinnedHostBuffer>>,
    _policy_allocation: DeviceAllocation,
}

impl NativeCpuMissPipeline {
    fn create(
        path: &std::path::Path,
        layer_count: usize,
        top_k: usize,
        hidden: usize,
        catalog: Arc<Mutex<Option<HostExpertCatalog>>>,
    ) -> Result<Self, String> {
        use sha2::{Digest, Sha256};
        let bytes = std::fs::read(path).map_err(|e| format!("native_cpu_miss_profile:{e}"))?;
        let policy: NativeCpuMissPolicy = serde_json::from_slice(&bytes)
            .map_err(|e| format!("native_cpu_miss_profile_json:{e}"))?;
        let splits = policy.split_counts()?;
        if splits.len() != top_k + 1
            || layer_count == 0
            || policy
                .layers
                .as_ref()
                .is_some_and(|layers| layers.iter().any(|&l| l >= layer_count))
        {
            return Err("native_cpu_miss_profile_geometry".into());
        }
        let layout = NativeCpuMissLayout::new(top_k, hidden)?;
        let total_bytes = layer_count
            .checked_mul(layout.bytes)
            .ok_or("native_cpu_miss_ring_overflow")?;
        let mut buffer = CudaPinnedHostBuffer::allocate_mapped(total_bytes)?;
        buffer.as_mut_slice().fill(0);
        let host_address = buffer.host_address();
        let device_address = buffer
            .mapped_device_address()
            .ok_or("native_cpu_miss_unmapped")?;
        let ring = Arc::new(Mutex::new(buffer));
        let allocation = allocate(splits.len() * 8, "native_cpu_miss_split_policy")?;
        copy_host_to_device(
            allocation.pointer,
            splits.as_ptr().cast(),
            splits.len() * 8,
            "native_cpu_miss_policy_upload",
        )?;
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(policy.cpu_threads)
            .thread_name(|i| format!("lokai-native-miss-cpu-{i}"))
            .build()
            .map_err(|e| format!("native_cpu_miss_pool:{e}"))?;
        let stop = Arc::new(AtomicBool::new(false));
        let counters = Arc::new(std::array::from_fn(|_| AtomicU64::new(0)));
        let worker = {
            let stop = Arc::clone(&stop);
            let counters = Arc::clone(&counters);
            let ring = Arc::clone(&ring);
            std::thread::Builder::new().name("lokai-native-miss-dispatch".into()).spawn(move || {
                // Retain the slot allocation until the last published job is retired.
                let _ring_lease = ring.lock().expect("native miss ring owner");
                let mut last_work = Instant::now();
                while !stop.load(Ordering::Acquire) {
                    let mut work = false;
                    for layer in 0..layer_count {
                        let slot = (host_address as usize + layer * layout.bytes) as *mut u8;
                        let header = slot.cast::<u64>();
                        let ready = unsafe { (&*header.cast::<AtomicU64>()).load(Ordering::Acquire) };
                        let done = unsafe { (&*header.add(1).cast::<AtomicU64>()).load(Ordering::Acquire) };
                        if ready == done { continue; }
                        work = true;
                        let started = Instant::now();
                        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            let routes = (0..top_k).filter(|&i| unsafe {
                                std::ptr::read_volatile(slot.add(layout.mask).cast::<u64>().add(i)) != 0
                            }).collect::<Vec<_>>();
                            if routes.len() != unsafe { std::ptr::read_volatile(header.add(3)) } as usize {
                                return Err("native_cpu_miss_count".to_string());
                            }
                            let input = (0..hidden).map(|i| unsafe {
                                std::ptr::read_volatile(slot.add(layout.input).cast::<f32>().add(i))
                            }).collect::<Vec<_>>();
                            if input.iter().any(|v| !v.is_finite()) {
                                return Err("native_cpu_miss_nonfinite_input".into());
                            }
                            // Use the same owned, NUMA-placed native blobs as CUDA,
                            // not an independent mmap/page-cache weight representation.
                            let catalog_lease = catalog.lock().map_err(|_| "native_cpu_miss_catalog_poisoned")?;
                            let catalog = catalog_lease.as_ref().ok_or("native_cpu_miss_catalog_missing")?;
                            let native = catalog.mapped_native_layers.get(layer).and_then(Option::as_ref)
                                .ok_or("native_cpu_miss_owned_layer_missing")?;
                            let mut descriptors = Vec::new();
                            for &route in &routes {
                                let id = unsafe { std::ptr::read_volatile(slot.add(layout.ids).cast::<u64>().add(route)) };
                                let id = usize::try_from(id).map_err(|_| "native_cpu_miss_expert_overflow")?;
                                if id >= catalog.expert_count || layer >= catalog.layer_count
                                    || !catalog.layers_registered[layer] { return Err("native_cpu_miss_expert_oob".into()); }
                                let cold_slot = native.cold_slots.get(id).copied().flatten()
                                    .ok_or("native_cpu_miss_cold_slot_missing")?;
                                let offset = cold_slot.checked_mul(Q2_NATIVE_EXPERT_BLOB_BYTES)
                                    .filter(|offset| offset.checked_add(Q2_NATIVE_EXPERT_BLOB_BYTES)
                                        .is_some_and(|end| end <= native.buffer.len()))
                                    .ok_or("native_cpu_miss_blob_bounds")?;
                                descriptors.push(native.buffer.host_address() as usize + offset);
                            }
                            drop(catalog_lease);
                            // These layers are immutable until provider retirement,
                            // which drains the graphs before stopping the dispatcher.
                            let blobs = descriptors.iter().map(|&address| unsafe {
                                std::slice::from_raw_parts(address as *const u8, Q2_NATIVE_EXPERT_BLOB_BYTES)
                            }).collect::<Vec<_>>();
                            let output = pool.install(|| lokai_quant_q2::project_q2_native_blob_experts_pb1_q8(
                                &blobs, &input, hidden, Q2_NATIVE_GATE_UP_ROWS))
                                .map_err(|e| format!("native_cpu_miss_compute:{e}"))?;
                            if output.iter().any(|v| !v.is_finite()) { return Err("native_cpu_miss_nonfinite_output".into()); }
                            for (&route, values) in routes.iter().zip(output.chunks_exact(hidden)) {
                                for (i, &v) in values.iter().enumerate() { unsafe {
                                    std::ptr::write_volatile(slot.add(layout.output).cast::<f32>().add(route * hidden + i), v);
                                }}
                            }
                            Ok(routes.len())
                        }));
                        let (status, experts) = match result {
                            Ok(Ok(experts)) => (0, experts),
                            error => { eprintln!("native_cpu_miss_worker_error:layer={layer}:generation={ready}:{error:?}"); (1, 0) }
                        };
                        counters[0].fetch_add(1, Ordering::Relaxed);
                        counters[1].fetch_add(experts as u64, Ordering::Relaxed);
                        counters[2].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
                        counters[3].fetch_add(status, Ordering::Relaxed);
                        unsafe {
                            std::ptr::write_volatile(header.add(2), status);
                            publish_mapped_host_writes();
                            (&*header.add(1).cast::<AtomicU64>()).store(ready, Ordering::Release);
                        }
                    }
                    if work { last_work = Instant::now(); }
                    else if last_work.elapsed() < std::time::Duration::from_millis(2) { std::hint::spin_loop(); }
                    else { std::thread::sleep(std::time::Duration::from_micros(50)); }
                }
            }).map_err(|e| format!("native_cpu_miss_worker_start:{e}"))?
        };
        Ok(Self {
            layer_count,
            layout,
            device_address,
            policy_device: allocation.pointer as usize as u64,
            policy,
            profile_sha256: format!("{:x}", Sha256::digest(&bytes)),
            stop,
            counters,
            worker: Some(worker),
            _ring: ring,
            _policy_allocation: allocation,
        })
    }

    fn slot(
        &self,
        layer: usize,
        layers: usize,
        top_k: usize,
        hidden: usize,
    ) -> Result<Option<u64>, String> {
        if layers != self.layer_count
            || layer >= layers
            || top_k != self.layout.top_k
            || hidden != self.layout.hidden
        {
            return Err("native_cpu_miss_live_geometry_changed".into());
        }
        Ok(
            if self
                .policy
                .layers
                .as_ref()
                .is_some_and(|layers| !layers.contains(&layer))
            {
                None
            } else {
                Some(self.device_address + (layer * self.layout.bytes) as u64)
            },
        )
    }
}

impl Drop for NativeCpuMissPipeline {
    fn drop(&mut self) {
        // Only at owner retirement: keep workers and source leases alive until
        // their enclosing device graphs stop reading/waiting on these slots.
        let _ = crate::cuda_session_stream::synchronize_cuda_device("native_cpu_miss_owner_retire");
        self.stop.store(true, Ordering::Release);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

#[test]
#[ignore = "requires exclusive CUDA device ownership"]
fn native_cpu_miss_graph_preserves_all_expert_rows_and_cache_reuse() {
    assert_native_cpu_miss_graph(false);
    assert_native_cpu_miss_graph(true);
}

#[cfg(test)]
fn assert_native_cpu_miss_graph(warp_plan: bool) {
    let gate_plan = plan_packed_linear(CudaPackedLinearFormat::Q2_0, 1, 2560, 640, 1., 0.).unwrap();
    let down_plan = plan_packed_linear(CudaPackedLinearFormat::Q2_0, 1, 640, 2560, 1., 0.).unwrap();
    let payload = |salt: usize| {
        (0..gate_plan.packed_weight_bytes / 18)
            .flat_map(|block| {
                let mut bytes = [0u8; 18];
                bytes[..2].copy_from_slice(&(0x2400 + (block % 27) as u16).to_le_bytes());
                for i in 0..64 {
                    bytes[2 + i / 4] |=
                        (((i * 13 + i / 3 + block * 7 + salt) % 4) as u8) << (i % 4 * 2);
                }
                bytes
            })
            .collect::<Vec<_>>()
    };
    // These immutable source owners outlive the provider and every graph consumer.
    let weights = (0..20)
        .map(|i| (payload(i), payload(i + 3), payload(i + 1)))
        .collect::<Vec<_>>();
    let sources = weights
        .iter()
        .map(|(g, u, d)| CudaPackedQ2GatedFfnSource {
            gate_packed_weight: g,
            up_packed_weight: u,
            down_packed_weight: d,
        })
        .collect::<Vec<_>>();
    let mut binding = CudaPackedLinearBinding::bind("compute_86").unwrap();
    let slots = if warp_plan { 64 } else { 16 };
    binding.expert_cache_warp_plan = warp_plan;
    binding.expert_cache_ways = if warp_plan { 32 } else { 4 };
    binding.q2_native_blob_selected_pb1_linear_enabled = true;
    binding.q2_native_blob_selected_pb1_staged_activations_enabled = true;
    binding.q2_native_selected_cold_stage_enabled = true;
    binding.q2_standard_blob_selected_pb1_enabled = false;
    binding.q2_native_blob_selected_pb1_down_linear_sub8_enabled = false;
    let bytes = Q2_NATIVE_EXPERT_BLOB_BYTES;
    let resident = allocate(bytes * 10, "native_cpu_test_resident").unwrap();
    let mut cold = CudaPinnedHostBuffer::allocate_mapped(bytes * 10).unwrap();
    let mut packed = vec![0u8; bytes * 20];
    for (i, (g, u, d)) in weights.iter().enumerate() {
        repack_q2_native_expert_slot(&mut packed[i * bytes..(i + 1) * bytes], g, u, d).unwrap();
    }
    if let Some(path) = std::env::var_os("LOKAI_NATIVE_CPU_TEST_PACKED_EXPERTS") {
        let actual = std::fs::read(path).unwrap();
        assert_eq!(actual.len(), packed.len());
        // The raw descriptor catalog above supplies geometry only. Both CPU
        // and GPU execute these same source-derived native blobs below.
        packed = actual;
    }
    copy_host_to_device(
        resident.pointer,
        packed.as_ptr().cast(),
        bytes * 10,
        "native_cpu_test_resident",
    )
    .unwrap();
    cold.as_mut_slice().copy_from_slice(&packed[bytes * 10..]);
    let resident_address = resident.pointer as usize as u64;
    let cold_address = cold.mapped_device_address().unwrap();
    let mut cache = ExpertPackCache::new(bytes * (10 + slots), true, false, false, 0, slots, true);
    cache.slot_bytes = bytes;
    cache.capacity_slots = 10 + slots;
    cache.allocation = Some(resident);
    *binding.expert_pack_cache.lock().unwrap() = cache;
    binding
        .register_host_expert_catalog_layer(1, 20, 0, gate_plan, down_plan, &sources)
        .unwrap();
    binding
        .host_expert_catalog
        .lock()
        .unwrap()
        .as_mut()
        .unwrap()
        .mapped_native_layers[0] = Some(MappedNativeExpertLayer {
            buffer: cold.into(),
        expert_count: 10,
        cold_slots: (0..20)
            .map(|id| if id < 10 { None } else { Some(id - 10) })
            .collect(),
    });
    let upload = |data: &[u8]| {
        let allocation = allocate(data.len(), "native_cpu_test_upload").unwrap();
        copy_host_to_device(
            allocation.pointer,
            data.as_ptr().cast(),
            data.len(),
            "native_cpu_test_upload",
        )
        .unwrap();
        allocation
    };
    let catalog_values = (0..20)
        .flat_map(|i| {
            let address = if i < 10 {
                resident_address + (i * bytes) as u64
            } else {
                cold_address + ((i - 10) * bytes) as u64
            };
            [address; 3].into_iter().flat_map(u64::to_le_bytes)
        })
        .collect::<Vec<_>>();
    let catalog = upload(&catalog_values);
    let input = (0..2560)
        .map(|i| (i as f32 * 0.017).sin() * 0.1)
        .collect::<Vec<_>>();
    let input = upload(
        &input
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    let routes = (0..10).map(|i| (i + 1) as f32 / 55.).collect::<Vec<_>>();
    let routes = upload(
        &routes
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    let profile_path =
        std::env::temp_dir().join(format!("lokai-native-cpu-test-{}.json", std::process::id()));
    std::fs::write(
        &profile_path,
        serde_json::to_vec(&serde_json::json!({
            "schema": "lokai.native-cpu-miss-cost.v1", "cpu_threads": 12,
            "cpu_us": [0,170,240,0,334,0,0,0,493,0,0],
            "gpu_us": [0,120,232,345,458,571,684,797,910,1023,1136],
            "handoff_us": 10, "minimum_saving_us": 0, "layers": null,
        }))
        .unwrap(),
    )
    .unwrap();
    for misses in [0, 1, 2, 4, 8] {
        let ids = (0..10 - misses)
            .chain(10..10 + misses)
            .map(|i| i as u64)
            .collect::<Vec<_>>();
        let selected = upload(&ids.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
        let execute = || {
            let mut output = vec![0.0f32; 2560];
            binding
                .execute_sparse_moe_native_selected_pb1_contiguous_with_consumer(
                    gate_plan,
                    down_plan,
                    input.pointer as usize as u64,
                    2560,
                    selected.pointer as usize as u64,
                    routes.pointer as usize as u64,
                    1,
                    20,
                    0,
                    10,
                    false,
                    Some(catalog.pointer as usize as u64),
                    |result| {
                        binding.synchronize_execution_stream_for_validation()?;
                        copy_device_to_host(
                            output.as_mut_ptr().cast(),
                            result.routed.device_address as usize as *mut c_void,
                            output.len() * 4,
                            "native_cpu_test_result",
                        )?;
                        Ok(())
                    },
                )
                .unwrap()
                .unwrap();
            output
        };
        // Clear adaptive tags at each arm, so baseline warming cannot hide misses.
        let reset = |binding: &CudaPackedLinearBinding| {
            let cache = binding.expert_pack_cache.lock().unwrap();
            if let Some(metadata) = &cache.decode_cache_metadata {
                let zeros = vec![0u8; metadata.bytes];
                copy_host_to_device(
                    metadata.pointer,
                    zeros.as_ptr().cast(),
                    zeros.len(),
                    "native_cpu_test_reset",
                )
                .unwrap();
            }
        };
        reset(&binding);
        let reference = execute();
        // Mutating only the experiment policy between fully synchronized calls
        // also exercises graph identity isolation for an unchanged input address.
        binding.native_cpu_miss_profile = Some(profile_path.clone());
        reset(&binding);
        {
            let cache = binding.expert_pack_cache.lock().unwrap();
            let metadata = cache.decode_cache_metadata.as_ref().unwrap();
            let storage = cache.decode_cache_allocation.as_ref().unwrap();
            let mut tags = vec![0u64; 4 + slots * 2];
            tags[0] = 1;
            for slot in 0..slots {
                tags[4 + slot * 2] = 20;
                tags[5 + slot * 2] = 1;
                copy_host_to_device(
                    unsafe { storage.pointer.cast::<u8>().add(slot * bytes).cast() },
                    packed[19 * bytes..].as_ptr().cast(),
                    bytes,
                    "native_cpu_test_old_cached_expert",
                )
                .unwrap();
            }
            copy_host_to_device(
                metadata.pointer,
                tags.as_ptr().cast(),
                tags.len() * 8,
                "native_cpu_test_old_cached_tags",
            )
            .unwrap();
        }
        let mut output = vec![0.0f32; 2560];
        for _ in 0..3 {
            binding
                .execute_sparse_moe_native_selected_pb1_contiguous_with_consumer(
                    gate_plan,
                    down_plan,
                    input.pointer as usize as u64,
                    2560,
                    selected.pointer as usize as u64,
                    routes.pointer as usize as u64,
                    1,
                    20,
                    0,
                    10,
                    false,
                    Some(catalog.pointer as usize as u64),
                    |result| {
                        binding.synchronize_execution_stream_for_validation()?;
                        copy_device_to_host(
                            output.as_mut_ptr().cast(),
                            result.routed.device_address as usize as *mut c_void,
                            output.len() * 4,
                            "native_cpu_test_result",
                        )?;
                        Ok(())
                    },
                )
                .unwrap()
                .unwrap();
            let (_, _, max_abs, relative, _) = f32_error_summary(&reference, &output);
            eprintln!("native_cpu_miss_cuda_error:misses={misses}:relative_l2={relative}:max_abs={max_abs}");
            assert!(output.iter().all(|v| v.is_finite()));
            assert!(
                relative < 0.02,
                "misses={misses}:relative={relative}:max_abs={max_abs}"
            );
            let cache = binding.expert_pack_cache.lock().unwrap();
            let metadata = cache.decode_cache_metadata.as_ref().unwrap();
            let mut tags = vec![0u64; 4 + slots * 2];
            copy_device_to_host(
                tags.as_mut_ptr().cast(),
                metadata.pointer,
                tags.len() * 8,
                "native_cpu_test_restored_victims",
            )
            .unwrap();
            assert!(
                (0..slots).all(|slot| tags[4 + slot * 2] != 0),
                "CPU cancellation lost an occupied victim"
            );
        }
        binding.native_cpu_miss_profile = None;
    }
    let stats = binding.native_cpu_miss_snapshot().unwrap().unwrap();
    assert!(stats["jobs"].as_u64().unwrap() > 0);
    assert!(stats["experts"].as_u64().unwrap() > 0);
    assert_eq!(stats["failures"], 0);
    eprintln!("native_cpu_miss_cuda_test:{stats}");
    // Inject a CPU-only source failure: the graph must return nonfinite data,
    // not silently drop an expert, and the same worker must recover next time.
    binding.native_cpu_miss_profile = Some(profile_path.clone());
    let ids: Vec<u64> = (0..2).chain(10..18).collect();
    let selected = upload(&ids.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    let saved = binding
        .host_expert_catalog
        .lock()
        .unwrap()
        .as_mut()
        .unwrap()
        .mapped_native_layers[0]
        .as_mut()
        .unwrap()
        .cold_slots[17]
        .take();
    {
        let cache = binding.expert_pack_cache.lock().unwrap();
        let metadata = cache.decode_cache_metadata.as_ref().unwrap();
        let zeros = vec![0u8; metadata.bytes];
        copy_host_to_device(
            metadata.pointer,
            zeros.as_ptr().cast(),
            zeros.len(),
            "native_cpu_test_fault_reset",
        )
        .unwrap();
    }
    let mut failed = vec![0.0f32; 2560];
    binding
        .execute_sparse_moe_native_selected_pb1_contiguous_with_consumer(
            gate_plan,
            down_plan,
            input.pointer as usize as u64,
            2560,
            selected.pointer as usize as u64,
            routes.pointer as usize as u64,
            1,
            20,
            0,
            10,
            false,
            Some(catalog.pointer as usize as u64),
            |result| {
                binding.synchronize_execution_stream_for_validation()?;
                copy_device_to_host(
                    failed.as_mut_ptr().cast(),
                    result.routed.device_address as usize as *mut c_void,
                    failed.len() * 4,
                    "native_cpu_test_fault_output",
                )?;
                Ok(())
            },
        )
        .unwrap()
        .unwrap();
    assert!(failed.iter().any(|v| !v.is_finite()));
    assert_eq!(
        binding.native_cpu_miss_snapshot().unwrap().unwrap()["failures"],
        1
    );
    binding
        .host_expert_catalog
        .lock()
        .unwrap()
        .as_mut()
        .unwrap()
        .mapped_native_layers[0]
        .as_mut()
        .unwrap()
        .cold_slots[17] = saved;
    let retained = allocate(2560 * 4, "native_cpu_test_owner_retirement").unwrap();
    binding
        .execute_sparse_moe_native_selected_pb1_contiguous_with_consumer(
            gate_plan,
            down_plan,
            input.pointer as usize as u64,
            2560,
            selected.pointer as usize as u64,
            routes.pointer as usize as u64,
            1,
            20,
            0,
            10,
            false,
            Some(catalog.pointer as usize as u64),
            |result| {
                copy_device_to_device_async(
                    retained.pointer as usize as u64,
                    result.routed.device_address,
                    2560 * 4,
                    0,
                    "native_cpu_test_retained_consumer",
                )
            },
        )
        .unwrap()
        .unwrap();
    // No fixture synchronization here. Provider retirement must drain its graphs
    // while the dispatcher, source descriptors and slot owner are still live.
    drop(binding);
    let mut recovered = vec![0.0f32; 2560];
    copy_device_to_host(
        recovered.as_mut_ptr().cast(),
        retained.pointer,
        2560 * 4,
        "native_cpu_test_recovered_after_retirement",
    )
    .unwrap();
    assert!(recovered.iter().all(|v| v.is_finite()));
    std::fs::remove_file(profile_path).unwrap();
}
