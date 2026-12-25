#[test]
#[ignore = "requires exclusive CUDA ownership"]
fn paired_q4_k_output_preserves_original_row_bits() {
    let plan = plan_packed_linear(CudaPackedLinearFormat::Q4K, 1, 6144, 2560, 1., 0.).unwrap();
    let mut weights = vec![0u8; plan.packed_weight_bytes];
    for (index, block) in weights.chunks_exact_mut(144).enumerate() {
        block[..2].copy_from_slice(&[0x3555u16, 0x3c00, 0x8000, 0x0001, 0xb955][index % 5].to_le_bytes());
        block[2..4].copy_from_slice(&[0x2aaau16, 0x3800, 0x0400, 0][index % 4].to_le_bytes());
        for i in 4..144 { block[i] = ((index * 37 + i * 11) % 256) as u8; }
    }
    let upload = |data: &[u8]| {
        let allocation = allocate(data.len(), "paired_output_fixture").unwrap();
        copy_host_to_device(allocation.pointer, data.as_ptr().cast(), data.len(), "paired_output_upload").unwrap();
        allocation
    };
    let mut binding = CudaPackedLinearBinding::bind("compute_86").unwrap();
    binding.q4_k_q8_mmvq_output_enabled = false;
    binding.q4_k_q8_parallel_k_output_enabled = false;
    let weights = upload(&weights);
    for seed in [1, 17, 113, 239] {
        let input: Vec<u8> = (0..6144).map(|i| ((i * seed) % 256) as u8).collect();
        let scales: Vec<f32> = (0..192).map(|i| [0., 0.0001, 0.013, 0.75][i % 4]).collect();
        let input = upload(&input);
        let scales = upload(unsafe { std::slice::from_raw_parts(scales.as_ptr().cast(), scales.len() * 4) });
        let output = allocate(plan.output_bytes, "paired_output_result").unwrap();
        let mut previous: Option<Vec<u32>> = None;
        for enabled in [false, true] {
            binding.q4_k_q8_paired_output_enabled = enabled;
            binding.enqueue_q8_pb1_projection(plan, weights.pointer as usize as u64,
                input.pointer as usize as u64, scales.pointer as usize as u64,
                output.pointer as usize as u64, 0).unwrap();
            binding.synchronize_execution_stream_for_validation().unwrap();
            let mut result = vec![0f32; 2560];
            copy_device_to_host(result.as_mut_ptr().cast(), output.pointer,
                plan.output_bytes, "paired_output_readback").unwrap();
            assert!(result.iter().all(|v| v.is_finite()));
            let bits: Vec<u32> = result.iter().map(|v| v.to_bits()).collect();
            if let Some(previous) = &previous { assert_eq!(&bits, previous); }
            previous = Some(bits);
        }
    }
    eprintln!("paired_output_full_differential:outputs=10240:bit_exact=true");
}
