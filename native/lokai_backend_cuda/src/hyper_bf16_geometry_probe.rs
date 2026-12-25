#[test]
#[ignore = "requires exclusive CUDA ownership"]
fn hyper_bf16_geometry_full_rows_and_graphs() {
    let upload = |data: &[u8]| {
        let a = allocate(data.len(), "hyper_geometry_fixture").unwrap();
        copy_host_to_device(a.pointer, data.as_ptr().cast(), data.len(), "hyper_geometry_fixture").unwrap();
        a
    };
    let weights = |name: &str, n: usize, seed: usize| {
        if let Some(root) = std::env::var_os("LOKAI_HYPER_TEST_WEIGHTS") {
            let bytes = std::fs::read(std::path::Path::new(&root).join(format!("{name}.bf16"))).unwrap();
            assert_eq!(bytes.len(), n * 2);
            bytes
        } else {
            (0..n).flat_map(|i| ((((((i * seed) % 127) as f32 - 63.) / 1024.).to_bits()
                >> 16) as u16).to_le_bytes()).collect::<Vec<_>>()
        }
    };
    let down = upload(&weights("down", 320 * 10240, 37));
    let up = upload(&weights("up", 10240 * 320, 53));
    let inject = upload(&weights("inject", 4 * 10240, 17));
    let activated = allocate(320 * 4, "hyper_geometry_activated").unwrap();
    let injection = allocate(4 * 4, "hyper_geometry_injection").unwrap();
    let mixed = allocate(2560 * 4, "hyper_geometry_mixed").unwrap();
    let mut binding = CudaPackedLinearBinding::bind("compute_86").unwrap();
    let addr = |a: &DeviceAllocation| a.pointer as usize as u64;
    let read = |binding: &CudaPackedLinearBinding, a: &DeviceAllocation, n| {
        binding.synchronize_execution_stream_for_validation().unwrap();
        let mut v = vec![0f32; n];
        copy_device_to_host(v.as_mut_ptr().cast(), a.pointer, n * 4, "hyper_geometry_read").unwrap();
        assert!(v.iter().all(|v| v.is_finite()));
        v.into_iter().map(f32::to_bits).collect::<Vec<_>>()
    };
    let mut samples = Vec::new();
    for seed in [1, 17, 113, 239] {
        let input: Vec<f32> = (0..10240).map(|i| ((i * seed % 256) as f32 - 128.) / 128.).collect();
        let input = upload(unsafe { std::slice::from_raw_parts(input.as_ptr().cast(), input.len() * 4) });
        binding.hyper_bf16_down_warps = 8;
        binding.enqueue_hyper_down_inject_normalized_pb1(addr(&input), addr(&down), addr(&inject),
            addr(&activated), addr(&injection), 2560, 4, 320).unwrap();
        let expected_down = read(&binding, &activated, 320);
        let expected_inject = read(&binding, &injection, 4);
        for (direct, split) in [(false, false), (true, false), (false, true)] { for warps in [4, 8] {
            binding.hyper_bf16_down_split = split;
            binding.hyper_bf16_down_direct = direct;
            binding.hyper_bf16_down_warps = warps;
            binding.enqueue_hyper_down_inject_normalized_pb1(addr(&input), addr(&down), addr(&inject),
                addr(&activated), addr(&injection), 2560, 4, 320).unwrap();
            assert_eq!(read(&binding, &activated, 320), expected_down);
            assert_eq!(read(&binding, &injection, 4), expected_inject);
        }}
        binding.hyper_bf16_down_split = false;
        binding.hyper_bf16_down_direct = false;
        binding.hyper_bf16_down_warps = 4;
        binding.enqueue_hyper_down_inject_normalized_pb1(addr(&input), addr(&down), addr(&inject),
            addr(&activated), addr(&injection), 2560, 4, 320).unwrap();
        assert_eq!(read(&binding, &activated, 320), expected_down);
        assert_eq!(read(&binding, &injection, 4), expected_inject);
        binding.hyper_bf16_up_features = 0;
        binding.enqueue_hyper_up_mix_normalized_pb1(addr(&input), addr(&up), addr(&activated),
            addr(&mixed), 2560, 4, 320).unwrap();
        let expected_up = read(&binding, &mixed, 2560);
        for features in [8, 16, 32] {
            binding.hyper_bf16_up_features = features;
            binding.enqueue_hyper_up_mix_normalized_pb1(addr(&input), addr(&up), addr(&activated),
                addr(&mixed), 2560, 4, 320).unwrap();
            assert_eq!(read(&binding, &mixed, 2560), expected_up, "seed={seed}:features={features}");
        }
        if seed == 1 {
            for (warps, features, direct, split) in [
                (8, 0, false, false), (4, 0, false, false), (4, 8, false, false),
                (4, 16, false, false), (4, 32, false, false), (4, 8, true, false),
                (8, 8, true, false), (4, 8, false, true), (8, 8, false, true),
                (8, 8, false, false),
            ] {
                binding.hyper_bf16_down_direct = direct;
                binding.hyper_bf16_down_split = split;
                binding.hyper_bf16_down_warps = warps;
                binding.hyper_bf16_up_features = features;
                let stream = CudaSessionStream::create("hyper_geometry_graph").unwrap();
                binding.set_execution_stream_override(stream.address());
                let capture = NativeCudaGraphCapture::begin(stream.address() as usize, "hyper_geometry").unwrap();
                for _ in 0..200 {
                    binding.enqueue_hyper_down_inject_normalized_pb1(addr(&input), addr(&down), addr(&inject),
                        addr(&activated), addr(&injection), 2560, 4, 320).unwrap();
                    binding.enqueue_hyper_up_mix_normalized_pb1(addr(&input), addr(&up), addr(&activated),
                        addr(&mixed), 2560, 4, 320).unwrap();
                }
                let (graph, receipt) = capture.finish("hyper_geometry").unwrap();
                binding.set_execution_stream_override(0);
                assert_eq!(receipt.node_types.kernel, 400);
                graph.launch(0, "hyper_geometry_warm").unwrap();
                assert_eq!(read(&binding, &mixed, 2560), expected_up);
                for _ in 0..5 {
                    let t = Instant::now();
                    graph.launch(0, "hyper_geometry_measure").unwrap();
                    binding.synchronize_execution_stream_for_validation().unwrap();
                    samples.push(serde_json::json!({"down_warps": warps, "up_features": features, "down_direct": direct, "split": split, "hidden": 2560,
                        "warm_pair_us": t.elapsed().as_secs_f64() * 1e6 / 200.}));
                }

            }
            binding.hyper_bf16_down_split = false;
        }
        binding.hyper_bf16_down_direct = false;
    }
    let input_qwen4: Vec<f32> = (0..8192).map(|i| ((i * 113 % 257) as f32 - 128.) / 128.).collect();
    let input_qwen4 = upload(unsafe { std::slice::from_raw_parts(
        input_qwen4.as_ptr().cast(), input_qwen4.len() * 4) });
    binding.hyper_bf16_down_direct = false;
    binding.hyper_bf16_down_warps = 8;
    binding.enqueue_hyper_down_inject_normalized_pb1(addr(&input_qwen4), addr(&down), addr(&inject),
        addr(&activated), addr(&injection), 2048, 4, 256).unwrap();
    let expected_qwen4_down = read(&binding, &activated, 256);
    let expected_qwen4_inject = read(&binding, &injection, 4);
    for (direct, split) in [(false, false), (true, false), (false, true)] { for warps in [4, 8] {
        binding.hyper_bf16_down_split = split;
        binding.hyper_bf16_down_direct = direct;
        binding.hyper_bf16_down_warps = warps;
        binding.enqueue_hyper_down_inject_normalized_pb1(addr(&input_qwen4), addr(&down), addr(&inject),
            addr(&activated), addr(&injection), 2048, 4, 256).unwrap();
        assert_eq!(read(&binding, &activated, 256), expected_qwen4_down);
        assert_eq!(read(&binding, &injection, 4), expected_qwen4_inject);
    }}
    binding.hyper_bf16_up_features = 0;
    binding.enqueue_hyper_up_mix_normalized_pb1(addr(&input_qwen4), addr(&up), addr(&activated),
        addr(&mixed), 2048, 4, 256).unwrap();
    let expected_qwen4 = read(&binding, &mixed, 2048);
    for features in [8, 16, 32] {
        binding.hyper_bf16_up_features = features;
        binding.enqueue_hyper_up_mix_normalized_pb1(addr(&input_qwen4), addr(&up), addr(&activated),
            addr(&mixed), 2048, 4, 256).unwrap();
        assert_eq!(read(&binding, &mixed, 2048), expected_qwen4, "Qwen4: features={features}");
    }
    let expected_up = expected_qwen4;
    for (warps, split) in [(8, false), (4, false), (4, true), (8, true)] {
        binding.hyper_bf16_down_direct = false;
        binding.hyper_bf16_down_split = split;
        binding.hyper_bf16_down_warps = warps;
        binding.hyper_bf16_up_features = 8;
        let stream = CudaSessionStream::create("hyper_geometry_graph").unwrap();
        binding.set_execution_stream_override(stream.address());
        let capture = NativeCudaGraphCapture::begin(stream.address() as usize, "hyper_geometry").unwrap();
        for _ in 0..200 {
            binding.enqueue_hyper_down_inject_normalized_pb1(addr(&input_qwen4), addr(&down), addr(&inject),
                addr(&activated), addr(&injection), 2048, 4, 256).unwrap();
            binding.enqueue_hyper_up_mix_normalized_pb1(addr(&input_qwen4), addr(&up), addr(&activated),
                addr(&mixed), 2048, 4, 256).unwrap();
        }
        let (graph, receipt) = capture.finish("hyper_geometry").unwrap();
        binding.set_execution_stream_override(0);
        assert_eq!(receipt.node_types.kernel, 400);
        graph.launch(0, "hyper_geometry_warm").unwrap();
        assert_eq!(read(&binding, &mixed, 2048), expected_up);
        for _ in 0..5 {
            let t = Instant::now();
            graph.launch(0, "hyper_geometry_measure").unwrap();
            binding.synchronize_execution_stream_for_validation().unwrap();
            samples.push(serde_json::json!({"down_warps": warps, "up_features": 8, "down_direct": false, "split": split, "hidden": 2048,
                "warm_pair_us": t.elapsed().as_secs_f64() * 1e6 / 200.}));
        }

    }
    eprintln!("hyper_geometry_differential:{}", serde_json::json!({"bit_exact": true,
        "down_outputs": 7776, "up_outputs": 30720, "qwen4_up_outputs": 6144,
        "qwen4_down_outputs": 1560,
        "samples": samples,
        "timing_scope": "warm_component_graph_not_model_throughput"}));
}
