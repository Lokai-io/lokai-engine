#[test]
#[ignore = "requires exclusive CUDA ownership"]
fn q8_cell_geometry_full_rows_and_graphs() {
    let mut binding = CudaPackedLinearBinding::bind("compute_86").unwrap();
    let variants = bind_bundled_cuda_module(
        "q8_cell_geometry_probe",
        "q8_cell_geometry_probe.cu",
        "compute_86",
        include_str!("../kernels/q8_cell_geometry_probe.cu"),
        binding.packed_math_mode,
    )
    .unwrap();
    let direct = binding
        ._module
        .required_function("lokai_cuda_packed_linear_q8_0_cell2048_pb1_f32")
        .unwrap();
    binding.q8_0_cell2048_pb1_enabled = true;
    binding.q8_0_blocks8_pb1_enabled = false;
    binding.q8_0_lane_accum_pb1_enabled = false;
    binding.q8_cta_row_pb1_enabled = false;
    let ptr = |mem: &DeviceAllocation| mem.pointer as usize as u64;
    let upload = |values: &[u8]| {
        let out = allocate(values.len(), "q8_cell_probe").unwrap();
        copy_host_to_device(
            out.pointer,
            values.as_ptr().cast(),
            values.len(),
            "q8_cell_probe",
        )
        .unwrap();
        out
    };
    let x = upload(
        &(0..2048)
            .map(|i| (i * 73 + i / 33) as u8)
            .collect::<Vec<_>>(),
    );
    let xs = upload(
        &(0..64)
            .flat_map(|i| ((i + 5) as f32 / 253.).to_le_bytes())
            .collect::<Vec<_>>(),
    );
    for (rows, alpha, beta) in [(19, 0.75, 0.5), (4096, 1., 0.), (8192, 1., 0.)] {
        let plan =
            plan_packed_linear(CudaPackedLinearFormat::Q8_0, 1, 2048, rows, alpha, beta).unwrap();
        let slots = if rows == 19 { 1 } else { 8192 / rows * 4 };
        let mut original = vec![0u8; plan.packed_weight_bytes * slots];
        let mut seed = 71053u32;
        for (i, cell) in original.chunks_exact_mut(34).enumerate() {
            let scale = 0x1000u16 + (i.wrapping_mul(161) % 0x1fff) as u16;
            cell[..2].copy_from_slice(&scale.to_le_bytes());
            for code in cell[2..].chunks_exact_mut(4) {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                code.copy_from_slice(&seed.to_le_bytes());
            }
        }
        let packed = upload(&original);
        let output = upload(&vec![0x3c; (rows + 2) * 4]);
        let run = |binding: &CudaPackedLinearBinding, w: &DeviceAllocation, slot: usize, stream| {
            binding
                .enqueue_q8_pb1_projection(
                    plan,
                    ptr(w) + (slot * plan.packed_weight_bytes) as u64,
                    ptr(&x),
                    ptr(&xs),
                    ptr(&output),
                    stream,
                )
                .unwrap();
        };
        let checked = |binding: &CudaPackedLinearBinding, w: &DeviceAllocation, slot| {
            let initial = vec![0x3cu8; output.bytes];
            copy_host_to_device(
                output.pointer,
                initial.as_ptr().cast(),
                output.bytes,
                "q8_reset",
            )
            .unwrap();
            run(binding, w, slot, 0);
            binding
                .synchronize_execution_stream_for_validation()
                .unwrap();
            let mut values = vec![0u32; rows + 2];
            copy_device_to_host(
                values.as_mut_ptr().cast(),
                output.pointer,
                output.bytes,
                "q8_answer",
            )
            .unwrap();
            assert_eq!(&values[rows..], &[0x3c3c3c3c; 2]);
            assert!(values[..rows]
                .iter()
                .all(|&v| v != 0x3c3c3c3c && f32::from_bits(v).is_finite()));
            values
        };
        binding.q8_0_cell2048_pb1_function = direct;
        let reference = (0..slots)
            .map(|i| checked(&binding, &packed, i))
            .collect::<Vec<_>>();
        let mut graphs = Vec::new();
        let mut views = Vec::new();
        for layout in 1..=3 {
            let mut tmp = vec![0u8; original.len()];
            for (row, to) in original.chunks_exact(2176).zip(tmp.chunks_exact_mut(2176)) {
                for (b, cell) in row.chunks_exact(34).enumerate() {
                    to[2048 + b * 2..2050 + b * 2].copy_from_slice(&cell[..2]);
                    let word = if layout == 1 {
                        32
                    } else if layout == 2 {
                        4
                    } else {
                        16
                    };
                    for (j, part) in cell[2..].chunks_exact(word).enumerate() {
                        let pos = b / 32 * 1024 + (32 * j + b % 32) * word;
                        to[pos..pos + word].copy_from_slice(part);
                    }
                }
            }
            views.push(upload(&tmp));
        }
        for layout in -1i32..=3 {
            binding.q8_0_cell2048_pb1_function = if layout < 0 {
                direct
            } else {
                variants
                    .required_function(&format!("q8_probe_{layout}"))
                    .unwrap()
            };
            let w = if layout > 0 {
                &views[layout as usize - 1]
            } else {
                &packed
            };
            for (slot, expected) in reference.iter().enumerate() {
                let actual = checked(&binding, w, slot);
                for (r, (&a, &e)) in actual.iter().zip(expected).enumerate() {
                    assert_eq!(a, e, "layout {layout}, slot {slot}, row {r}");
                }
            }
            if slots == 1 {
                continue;
            }
            let stream = CudaSessionStream::create("q8_geometry_graph").unwrap();
            let capture =
                NativeCudaGraphCapture::begin(stream.address() as usize, "q8_geometry").unwrap();
            for i in 0..192 {
                run(&binding, w, i % slots, stream.address());
            }
            let (graph, receipt) = capture.finish("q8_geometry").unwrap();
            assert_eq!(receipt.node_types.kernel, 192);
            graph.launch(0, "q8_geometry_warm").unwrap();
            binding
                .synchronize_execution_stream_for_validation()
                .unwrap();
            graphs.push(graph);
        }
        let mut samples = vec![Vec::new(); graphs.len()];
        for pass in 0..15 {
            for i in 0..graphs.len() {
                let index = (pass + i) % graphs.len();
                let start = Instant::now();
                graphs[index].launch(0, "q8_geometry_measure").unwrap();
                binding
                    .synchronize_execution_stream_for_validation()
                    .unwrap();
                let ns = start.elapsed().as_nanos() / 192;
                samples[index].push(ns);
            }
        }
        drop(graphs);
        eprintln!(
            "q8_geometry_differential:{}",
            serde_json::json!({
                "rows": rows, "slots": slots, "bit_exact": true,
                "layouts": ["direct", "dual", "aligned", "transposed", "striped"],
                "nanoseconds_per_kernel": samples,
            })
        );
    }
}
