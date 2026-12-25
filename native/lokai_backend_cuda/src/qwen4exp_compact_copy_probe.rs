// Included only in Linux provider tests; readback is outside the timed stream.
#[test]
#[ignore = "requires exclusive CUDA ownership"]
fn compact_expert_copy_cost_and_byte_parity() {
    let bytes = Q2_NATIVE_EXPERT_BLOB_BYTES;
    let mut binding = CudaPackedLinearBinding::bind("compute_86").unwrap();
    binding.expert_cache_ways = 32;
    binding.expert_cache_warp_plan = true;
    let mut cold = CudaPinnedHostBuffer::allocate_mapped(bytes * 10).unwrap();
    let pattern = |expert: usize, offset: usize| ((expert * 37 + offset / 128 + offset % 251) % 256) as u8;
    for (i, value) in cold.as_mut_slice().iter_mut().enumerate() {
        *value = pattern(i / bytes, i % bytes);
    }
    let resident_values: Vec<u8> = (0..bytes * 10)
        .map(|i| pattern(10 + i / bytes, i % bytes)).collect();
    let resident = allocate(resident_values.len(), "compact_copy_resident").unwrap();
    copy_host_to_device(resident.pointer, resident_values.as_ptr().cast(),
        resident_values.len(), "compact_copy_resident_upload").unwrap();
    let cache = allocate(bytes * 64, "compact_copy_cache").unwrap();
    let scratch = allocate(bytes * 10, "compact_copy_scratch").unwrap();
    let upload = |values: &[u64]| {
        let allocation = allocate(std::mem::size_of_val(values), "compact_copy_u64").unwrap();
        copy_host_to_device(allocation.pointer, values.as_ptr().cast(),
            allocation.bytes, "compact_copy_upload").unwrap();
        allocation
    };
    let catalog_values: Vec<u64> = (0..20).flat_map(|i| {
        let address = if i < 10 { cold.mapped_device_address().unwrap() + (i * bytes) as u64 }
            else { resident.pointer as usize as u64 + ((i - 10) * bytes) as u64 };
        [address; 3]
    }).collect();
    let catalog = upload(&catalog_values);
    let mut variants = vec![(0, false), (16, false), (16, true), (32, false), (32, true),
        (64, false), (64, true), (128, false), (128, true)];
    if std::env::var("LOKAI_EXPERT_COPY_PROBE_REVERSE").as_deref() == Ok("1") {
        variants.reverse();
    }
    for (ctas, wide) in variants {
        binding.expert_cache_compact_copy_ctas = ctas;
        binding.expert_cache_compact_copy_wide = wide;
        for misses in [0usize, 1, 2, 4, 8, 10] {
            // All cases have ten unique routes, including the zero-miss case.
            let selected_values: Vec<u64> = (0..misses as u64)
                .chain(10..(20 - misses) as u64).collect();
            assert_eq!(selected_values.len(), 10);
            let selected = upload(&selected_values);
            let staged = upload(&[0; 60]);
            let metadata = upload(&[0; 132]);
            let plan = upload(&[0; 40]);
            let enqueue = |generation| binding.enqueue_selected_expert_cache(
                catalog.pointer as usize as u64, selected.pointer as usize as u64,
                (scratch.pointer as usize as u64, staged.pointer as usize as u64,
                 resident.pointer as usize as u64, (bytes * 10) as u64),
                (cache.pointer as usize as u64, metadata.pointer as usize as u64,
                 64, plan.pointer as usize as u64), 20, 10, generation, 0, None, None);
            enqueue(0).unwrap();
            binding.synchronize_execution_stream_for_validation().unwrap();
            let mut batches = Vec::new();
            for batch in 0..7 {
                let mut timeline = CudaDeviceTimeline::new_default_stream(2).unwrap();
                timeline.record().unwrap();
                for iteration in 0..100 { enqueue(1 + batch * 100 + iteration).unwrap(); }
                timeline.record().unwrap();
                timeline.synchronize_last().unwrap();
                batches.push(timeline.elapsed_ns(0, 1).unwrap() as f64 / 100_000.0);
            }
            batches.sort_by(f64::total_cmp);
            let mut pointers = [0u64; 60];
            copy_device_to_host(pointers.as_mut_ptr().cast(), staged.pointer,
                std::mem::size_of_val(&pointers), "compact_copy_pointers").unwrap();
            for &expert in &selected_values {
                let mut output = vec![0u8; bytes];
                copy_device_to_host(output.as_mut_ptr().cast(),
                    pointers[expert as usize * 3] as usize as *mut c_void,
                    bytes, "compact_copy_readback").unwrap();
                assert!(output.iter().enumerate().all(|(i, &value)| value == pattern(expert as usize, i)));
            }
            eprintln!("{}", serde_json::json!({
                "schema": "lokai.compact-selected-expert-copy-cost.v1",
                "claim_scope": "mapped_host_plan_and_copy_component_not_model_throughput",
                "configuration": binding.device_expert_cache_copy_configuration(),
                "cold_experts": misses, "selected_routes": 10, "blob_bytes": bytes,
                "cache_ways": 32, "cache_slots": 64,
                "copies_per_batch": 100, "batches": 7, "median_device_us": batches[3],
                "min_device_us": batches[0], "max_device_us": batches[6],
                "readback_exact": true,
            }));
        }
    }
}
