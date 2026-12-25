#[test]
#[ignore = "requires exclusive CUDA ownership"]
fn prepared_q4_metadata_preserves_rows_graphs_and_retirement() {
    let plan = plan_packed_linear(CudaPackedLinearFormat::Q4K, 1, 6144, 2560, 1., 0.).unwrap();
    let mut weights = vec![0u8; plan.packed_weight_bytes];
    for (index, block) in weights.chunks_exact_mut(144).enumerate() {
        block[..2].copy_from_slice(&[0x3555u16, 0x3c00, 0x8000, 0x0001, 0xb955][index % 5].to_le_bytes());
        block[2..4].copy_from_slice(&[0x2aaau16, 0x3800, 0x0400, 0][index % 4].to_le_bytes());
        for i in 4..144 { block[i] = ((index * 37 + i * 11) % 256) as u8; }
    }
    if let Some(path) = std::env::var_os("LOKAI_Q4_METADATA_TEST_PACKED") {
        weights = std::fs::read(path).unwrap();
        assert_eq!(weights.len(), plan.packed_weight_bytes);
    }
    let upload = |data: &[u8]| {
        let allocation = allocate(data.len(), "prepared_q4_fixture").unwrap();
        copy_host_to_device(allocation.pointer, data.as_ptr().cast(), data.len(), "prepared_q4_upload").unwrap();
        allocation
    };
    let mut binding = CudaPackedLinearBinding::bind_with_device_weight_cache("compute_86", 64 * 1024 * 1024).unwrap();
    binding.q4_k_prepared_metadata_enabled = true;
    binding.mapped_native_expert_catalog_enabled = true;
    let mut admitted = binding.prepare_host_weights_async_arena(&[(plan, &weights)], false).unwrap().unwrap();
    let packed = admitted.remove(0);
    assert!(packed.stable_residency);
    let metadata_bytes = crate::q4_k_prepared_metadata::metadata_bytes(2560, 6144).unwrap();
    assert_eq!(binding.prepared_q4_output_snapshot().unwrap()["uploads"], 1);
    assert_eq!(binding.weight_cache.lock().unwrap().resident_bytes, weights.len() + metadata_bytes);
    binding.prepare_host_weights_async_arena(&[(plan, &weights)], true).unwrap().unwrap();
    assert_eq!(binding.prepared_q4_output_snapshot().unwrap()["uploads"], 1);
    let output = allocate(plan.output_bytes, "prepared_q4_result").unwrap();
    let read = |binding: &CudaPackedLinearBinding| {
        binding.synchronize_execution_stream_for_validation().unwrap();
        let mut result = vec![0f32; 2560];
        copy_device_to_host(result.as_mut_ptr().cast(), output.pointer, plan.output_bytes, "prepared_q4_read").unwrap();
        assert!(result.iter().all(|v| v.is_finite()));
        result.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    };
    for seed in [1, 17, 113, 239] {
        let q8 = upload(&(0..6144).map(|i| ((i * seed) % 256) as u8).collect::<Vec<_>>());
        let scales: Vec<f32> = (0..192).map(|i| [0., 0.0001, 0.013, 0.75][i % 4]).collect();
        let scales = upload(unsafe { std::slice::from_raw_parts(scales.as_ptr().cast(), scales.len() * 4) });
        let enqueue = |binding: &CudaPackedLinearBinding, stream| binding.enqueue_q8_pb1_projection(
            plan, packed.pointer as usize as u64, q8.pointer as usize as u64,
            scales.pointer as usize as u64, output.pointer as usize as u64, stream).unwrap();
        binding.q4_k_prepared_metadata_enabled = false;
        enqueue(&binding, 0);
        let expected = read(&binding);
        binding.q4_k_prepared_metadata_enabled = true;
        enqueue(&binding, 0);
        assert_eq!(read(&binding), expected);
        let stream = CudaSessionStream::create("prepared_q4_capture").unwrap();
        let capture = NativeCudaGraphCapture::begin(stream.address() as usize, "prepared_q4_capture").unwrap();
        enqueue(&binding, stream.address() as u64);
        let (graph, receipt) = capture.finish("prepared_q4_capture").unwrap();
        assert_eq!(receipt.node_types.kernel, 1);
        assert_eq!(receipt.node_count, 1);
        for _ in 0..3 {
            graph.launch(0, "prepared_q4_replay").unwrap();
            assert_eq!(read(&binding), expected);
        }
        assert_eq!(binding.prepared_q4_output_snapshot().unwrap()["uploads"], 1);
    }
    // A second stable source admitted without metadata must not allocate/upload
    // when first encountered inside capture. The graph uses the original route.
    let second_weights = weights.clone();
    binding.q4_k_prepared_metadata_enabled = false;
    let second = binding.prepare_host_weight(plan, &second_weights).unwrap();
    let q8 = upload(&(0..6144).map(|i| ((i * 239) % 256) as u8).collect::<Vec<_>>());
    let scales: Vec<f32> = vec![0.013; 192];
    let scales = upload(unsafe { std::slice::from_raw_parts(scales.as_ptr().cast(), scales.len() * 4) });
    let enqueue = |binding: &CudaPackedLinearBinding, pointer| binding.enqueue_q8_pb1_projection(
        plan, pointer, q8.pointer as usize as u64, scales.pointer as usize as u64,
        output.pointer as usize as u64, 0).unwrap();
    enqueue(&binding, second.pointer as usize as u64);
    let expected = read(&binding);
    binding.q4_k_prepared_metadata_enabled = true;
    let stream = CudaSessionStream::create("prepared_q4_deferred_capture").unwrap();
    binding.set_execution_stream_override(stream.address() as u64);
    let capture = NativeCudaGraphCapture::begin(stream.address() as usize, "prepared_q4_deferred_capture").unwrap();
    binding.prepare_host_weights_async_arena(&[(plan, &second_weights)], true).unwrap().unwrap();
    enqueue(&binding, second.pointer as usize as u64);
    let (graph, receipt) = capture.finish("prepared_q4_deferred_capture").unwrap();
    binding.set_execution_stream_override(0);
    assert_eq!(receipt.node_count, 1);
    assert_eq!(receipt.node_types.kernel, 1);
    graph.launch(0, "prepared_q4_deferred_replay").unwrap();
    assert_eq!(read(&binding), expected);
    drop(graph);
    assert_eq!(binding.prepared_q4_output_snapshot().unwrap()["capture_deferrals"], 1);
    assert_eq!(binding.prepared_q4_output_snapshot().unwrap()["uploads"], 1);
    binding.prepare_host_weight(plan, &second_weights).unwrap();
    enqueue(&binding, second.pointer as usize as u64);
    assert_eq!(read(&binding), expected);
    assert_eq!(binding.prepared_q4_output_snapshot().unwrap()["uploads"], 2);
    // Only fixed entries receive metadata; a bare reused address cannot select it.
    assert!(binding.weight_cache.lock().unwrap().prepared_q4_metadata.contains_key(&(second.pointer as usize)));
    let key = CudaPackedLinearBinding::weight_cache_key(plan, &weights);
    binding.weight_cache.lock().unwrap().graph_promoted_entries.insert(key);
    let released = binding.release_graph_residency_after_stream_sync().unwrap();
    assert_eq!(released, plan.packed_weight_bytes + metadata_bytes);
    assert!(!binding.weight_cache.lock().unwrap().prepared_q4_metadata.contains_key(&(packed.pointer as usize)));
    assert_eq!(binding.prepared_q4_output_snapshot().unwrap()["resident_entries"], 1);
    weights[0..2].copy_from_slice(&0x3a2bu16.to_le_bytes());
    let replacement = binding.prepare_host_weight(plan, &weights).unwrap();
    assert_eq!(binding.prepared_q4_output_snapshot().unwrap()["uploads"], 3);
    binding.q4_k_prepared_metadata_enabled = false;
    enqueue(&binding, replacement.pointer as usize as u64);
    let replaced_expected = read(&binding);
    binding.q4_k_prepared_metadata_enabled = true;
    enqueue(&binding, replacement.pointer as usize as u64);
    assert_eq!(read(&binding), replaced_expected);
    {
        let mut cache = binding.weight_cache.lock().unwrap();
        let removed = cache.prepared_q4_metadata.remove(&(second.pointer as usize)).unwrap();
        cache.resident_bytes -= removed.allocation.bytes;
        cache.limit_bytes = cache.resident_bytes;
    }
    binding.prepare_host_weight(plan, &second_weights).unwrap();
    // Static budget exhaustion is retryable under the shared cache policy;
    // live-headroom rejection, in contrast, is memoized for this source.
    assert_eq!(binding.prepared_q4_output_snapshot().unwrap()["denied_entries"], 0);
    assert_eq!(binding.prepared_q4_output_snapshot().unwrap()["uploads"], 3);
    enqueue(&binding, second.pointer as usize as u64);
    assert_eq!(read(&binding), expected);
    {
        let mut cache = binding.weight_cache.lock().unwrap();
        cache.limit_bytes += metadata_bytes;
        cache.reserve_bytes = usize::MAX;
    }
    binding.prepare_host_weight(plan, &second_weights).unwrap();
    assert_eq!(binding.prepared_q4_output_snapshot().unwrap()["denied_entries"], 1);
    assert_eq!(binding.prepared_q4_output_snapshot().unwrap()["uploads"], 3);
    enqueue(&binding, second.pointer as usize as u64);
    assert_eq!(read(&binding), expected);
    let mut cache = binding.weight_cache.lock().unwrap();
    let expected_bytes = cache.resident_bytes;
    assert_eq!(cache.retire_independent_work_allocations(), expected_bytes);
    assert!(cache.prepared_q4_metadata.is_empty());
    assert_eq!(cache.resident_bytes, 0);
    eprintln!("prepared_q4_full_differential:outputs=10240:graph_replays=12:bit_exact=true:retirement_bytes_accounted=true");
}
