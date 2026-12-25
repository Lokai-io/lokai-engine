#[test]
#[ignore = "requires exclusive CUDA ownership"]
fn prepared_flat_q4_metadata_preserves_all_rows_and_graphs() {
    let plans: Vec<_> = [10240, 6144, 48, 48].into_iter().map(|rows|
        plan_packed_linear(CudaPackedLinearFormat::Q4K, 1, 2560, rows, 1., 0.).unwrap()).collect();
    let weights: Vec<Vec<u8>> = plans.iter().enumerate().map(|(projection, plan)| {
        if let Some(root) = std::env::var_os("LOKAI_FLAT_Q4_TEST_WEIGHTS") {
            let data = std::fs::read(std::path::Path::new(&root).join(format!("{projection}.q4"))).unwrap();
            assert_eq!(data.len(), plan.packed_weight_bytes);
            return data;
        }
        let mut data = vec![0; plan.packed_weight_bytes];
        for (index, block) in data.chunks_exact_mut(144).enumerate() {
            block[..2].copy_from_slice(&[0x3555u16, 0xb955, 0x8000, 1][index % 4].to_le_bytes());
            block[2..4].copy_from_slice(&[0x2aaau16, 0x0400, 0, 0x3800][index % 4].to_le_bytes());
            for i in 4..144 { block[i] = ((index * 37 + i * 11 + projection * 19) % 256) as u8; }
        }
        data
    }).collect();
    let upload = |data: &[u8]| {
        let allocation = allocate(data.len(), "flat_q4_fixture").unwrap();
        copy_host_to_device(allocation.pointer, data.as_ptr().cast(), data.len(), "flat_q4_upload").unwrap();
        allocation
    };
    let mut binding = CudaPackedLinearBinding::bind_with_device_weight_cache("compute_86", 64 * 1024 * 1024).unwrap();
    binding.q4_k_flat_metadata_enabled = true;
    binding.flat_attention_q4_k_q8_mmvq_enabled = true;
    binding.mapped_native_expert_catalog_enabled = true;
    let requests: Vec<_> = plans.iter().zip(&weights).map(|(p,w)| (*p,w.as_slice())).collect();
    let sources: Vec<_> = plans.iter().zip(&weights).map(|(plan,w)| CudaPackedProjectionSource {
        plan: *plan, packed_weight: w, semantic: CudaPackedProjectionSemantic::UNKNOWN }).collect();
    let prepared = binding.prepare_host_weights_async_arena(&requests, false).unwrap().unwrap();
    let pointers: Vec<_> = prepared.iter().map(|p| p.pointer).collect();
    let total: usize = plans.iter().map(|p| p.output_rows).sum();
    let output = allocate(total * 4, "flat_q4_output").unwrap();
    let input = upload(&vec![0; 2560 * 4]);
    let scope = CudaPackedQ8ProjectionScope { q4_k: true, ..CudaPackedQ8ProjectionScope::DISABLED };
    let read = |binding: &CudaPackedLinearBinding| {
        binding.synchronize_execution_stream_for_validation().unwrap();
        let mut result = vec![0f32; total];
        copy_device_to_host(result.as_mut_ptr().cast(), output.pointer, total * 4, "flat_q4_read").unwrap();
        assert!(result.iter().all(|v| v.is_finite()));
        result.into_iter().map(f32::to_bits).collect::<Vec<_>>()
    };
    assert_eq!(binding.prepared_q4_output_snapshot().unwrap()["flat_resident_entries"], 4);
    let mut samples = Vec::new();
    for seed in [1, 17, 113, 239] {
        let q8 = upload(&(0..2560).map(|i| ((i * seed) % 256) as u8).collect::<Vec<_>>());
        let values: Vec<f32> = (0..80).map(|i| [0., 0.0001, 0.013, 0.75][i % 4]).collect();
        let scales = upload(unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), values.len() * 4) });
        let enqueue = |binding: &CudaPackedLinearBinding| binding.enqueue_flat_attention_projection_group_pb1(
            &sources, &pointers, input.pointer as usize as u64, Some(q8.pointer as usize as u64),
            Some(scales.pointer as usize as u64), scope, output.pointer as usize as u64).unwrap();
        binding.q4_k_flat_metadata_enabled = false;
        binding.q4_k_flat_row_tile = 4;
        enqueue(&binding);
        let expected = read(&binding);
        for row_tile in [1, 2, 4, 8, 16] { for enabled in [true, false] {
            binding.q4_k_flat_metadata_enabled = enabled;
            binding.q4_k_flat_row_tile = row_tile;
            enqueue(&binding);
            assert_eq!(read(&binding), expected, "seed={seed}:enabled={enabled}");
            let stream = CudaSessionStream::create("flat_q4_metadata_graph").unwrap();
            binding.set_execution_stream_override(stream.address());
            let capture = NativeCudaGraphCapture::begin(stream.address() as usize, "flat_q4_metadata").unwrap();
            for _ in 0..100 { enqueue(&binding); }
            let (graph, receipt) = capture.finish("flat_q4_metadata").unwrap();
            binding.set_execution_stream_override(0);
            assert_eq!(receipt.node_count, 100);
            for _ in 0..3 {
                let mut timeline = CudaDeviceTimeline::new_default_stream(2).unwrap();
                timeline.record().unwrap();
                graph.launch(0, "flat_q4_metadata_replay").unwrap();
                timeline.record().unwrap();
                timeline.synchronize_last().unwrap();
                samples.push(serde_json::json!({"seed": seed, "enabled": enabled, "row_tile": row_tile,
                    "device_us": timeline.elapsed_ns(0, 1).unwrap() as f64 / 100_000.}));
                assert_eq!(read(&binding), expected);
            }
        }}
    }
    // Clearing a weight owner also retires every derived header pointer.
    assert!(binding.release_independent_work_weight_cache_after_stream_sync().unwrap() > 0);
    assert_eq!(binding.prepared_q4_output_snapshot().unwrap()["resident_entries"], 0);
    eprintln!("flat_q4_metadata_differential:{}", serde_json::json!({"bit_exact": true,
        "rows_per_input": total, "inputs": 4, "graph_replays": 120,
        "scope": "component_not_model_throughput", "samples": samples}));
}
