//! Repeat nonzero block scoring to catch shared norm/dot scratch races.
#[cfg(target_os = "linux")]
fn run() -> Result<(), String> {
    use lokai_backend_cuda::cuda_nvrtc_module::{bind_bundled_cuda_module, CudaNvrtcMathMode};
    use lokai_backend_cuda::cuda_session_stream::{synchronize_cuda_device, CudaSessionWorkspace};
    use std::ffi::c_void;

    fn upload(label: &str, values: &[f32]) -> Result<CudaSessionWorkspace, String> {
        let result = CudaSessionWorkspace::allocate(std::mem::size_of_val(values), label)?;
        result.copy_from_host(values)?;
        Ok(result)
    }
    let source = match std::env::args().nth(1) {
        Some(path) => std::fs::read_to_string(path).map_err(|error| error.to_string())?,
        None => include_str!("../src/qwen4exp_sparse_indexed_attention_runtime.cu").to_owned(),
    };
    // Force a legal uneven warp schedule at the suspect read. This mutation is
    // confined to the probe; the model always compiles the unmodified kernel.
    let read = "float inverse = rsqrtf(reduction[0] / (float)index_dim + epsilon);";
    if !source.contains(read) {
        return Err("norm reuse probe anchor missing".into());
    }
    let source = source.replacen(
        read,
        r#"
        if (threadIdx.x >= 64U) {
            unsigned long long start = clock64();
            while (clock64() - start < 4096ULL) { asm volatile(""); }
        }
        float inverse = rsqrtf(((volatile float*)reduction)[0] / (float)index_dim + epsilon);
    "#,
        1,
    );
    const BLOCKS: usize = 2048;
    const REPEATS: usize = 64;
    const DIM: usize = 128;
    const HEADS: usize = 4;
    let mut seed = 17u32;
    let mut random = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        ((seed >> 8) as f32 / 16777216.0 - 0.5) * 4.0
    };
    let keys: Vec<f32> = (0..BLOCKS * 4 * DIM).map(|_| random()).collect();
    let queries: Vec<f32> = (0..HEADS * DIM).map(|_| random()).collect();
    let norms: Vec<f32> = (0..DIM).map(|_| 1.0 + random() * 0.1).collect();
    let key = upload("probe_keys", &keys)?;
    let query = upload("probe_queries", &queries)?;
    let norm = upload("probe_norms", &norms)?;
    let step = CudaSessionWorkspace::allocate(16, "probe_step")?;
    step.copy_from_host(&[8191u32, 8192, BLOCKS as u32, 2051])?;
    let scores = CudaSessionWorkspace::allocate(BLOCKS * REPEATS * 4, "probe_scores")?;
    let module = bind_bundled_cuda_module(
        "qsa_reduction_reuse_probe",
        "qsa.cu",
        "compute_86",
        &source,
        CudaNvrtcMathMode::Strict,
    )?;
    let kernel = module.required_function("lokai_qwen4exp_qsa_block_scores_f32")?;
    for repeat in 0..REPEATS {
        let mut q = query.address();
        let mut k = key.address();
        let mut n = norm.address();
        let mut s = step.address();
        let mut out = scores.address() + (repeat * BLOCKS * 4) as u64;
        let mut heads = HEADS as u64;
        let mut dim = DIM as u64;
        let mut rope = 64u64;
        let mut block = 4u64;
        let mut theta = 10000.0f32;
        let mut epsilon = 1e-6f32;
        let mut args = [
            (&mut q as *mut u64).cast::<c_void>(),
            (&mut k as *mut u64).cast(),
            (&mut n as *mut u64).cast(),
            (&mut s as *mut u64).cast(),
            (&mut out as *mut u64).cast(),
            (&mut heads as *mut u64).cast(),
            (&mut dim as *mut u64).cast(),
            (&mut rope as *mut u64).cast(),
            (&mut block as *mut u64).cast(),
            (&mut theta as *mut f32).cast(),
            (&mut epsilon as *mut f32).cast(),
        ];
        unsafe {
            module.launch_function(
                kernel,
                [BLOCKS as u32, 1, 1],
                [DIM as u32, 1, 1],
                0,
                0,
                &mut args,
            )?;
        }
    }
    synchronize_cuda_device("qsa_reduction_reuse_probe")?;
    let mut actual = vec![0.0f32; BLOCKS * REPEATS];
    scores.copy_to_host(&mut actual)?;
    let mismatches = actual
        .chunks_exact(BLOCKS)
        .skip(1)
        .flat_map(|row| row.iter().zip(&actual[..BLOCKS]))
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    let mut max_error = 0.0f32;
    for block in 0..BLOCKS {
        let mut pooled = [0.0f32; DIM];
        for dim in 0..DIM {
            for row in 0..4 {
                pooled[dim] += keys[(block * 4 + row) * DIM + dim] / 4.0;
            }
        }
        let inverse = (pooled.iter().map(|v| v * v).sum::<f32>() / DIM as f32 + 1e-6)
            .sqrt()
            .recip();
        let normalized: Vec<f32> = pooled
            .iter()
            .zip(&norms)
            .map(|(v, n)| v * inverse * n)
            .collect();
        let mut rotated = normalized.clone();
        for dim in 0..32 {
            let angle = (block * 4) as f32 / 10000.0f32.powf((2 * dim) as f32 / 64.0);
            rotated[dim] = normalized[dim] * angle.cos() - normalized[dim + 32] * angle.sin();
            rotated[dim + 32] = normalized[dim + 32] * angle.cos() + normalized[dim] * angle.sin();
        }
        let expected = queries
            .chunks_exact(DIM)
            .map(|q| {
                q.iter()
                    .zip(&rotated)
                    .map(|(a, b)| a * b)
                    .sum::<f32>()
                    .max(0.0)
            })
            .sum::<f32>()
            / (DIM as f32).sqrt();
        for repeat in 0..REPEATS {
            let value = actual[repeat * BLOCKS + block];
            if !value.is_finite() {
                return Err("nonfinite block score".into());
            }
            max_error = max_error.max((value - expected).abs());
        }
    }
    println!(
        "{}",
        serde_json::json!({"blocks": BLOCKS, "repeats": REPEATS,
        "test_only_warp_delay_cycles": 4096,
        "cross_repeat_bit_mismatches": mismatches, "max_cpu_oracle_absolute_error": max_error})
    );
    if mismatches != 0 || max_error > 0.001 {
        return Err("block scoring reduction reuse regression".into());
    }
    Ok(())
}

fn main() {
    #[cfg(target_os = "linux")]
    if let Err(error) = run() {
        eprintln!("{error}");
        std::process::exit(1);
    }
    #[cfg(not(target_os = "linux"))]
    panic!("CUDA regression probe requires Linux");
}
