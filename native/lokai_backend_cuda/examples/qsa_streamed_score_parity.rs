//! Differential kernel check, not a model-throughput qualification.
#[cfg(target_os = "linux")]
fn main() -> Result<(), String> {
    use lokai_backend_cuda::cuda_nvrtc_module::{bind_bundled_cuda_module, CudaNvrtcMathMode};
    use lokai_backend_cuda::cuda_session_stream::CudaSessionWorkspace;
    use std::ffi::c_void;
    let rows = 4usize;
    let heads = 16usize;
    let kv_heads = 2usize;
    let selections = 65usize;
    let dim = 256usize;
    let query = (0..rows * heads * dim)
        .map(|i| (((i * 13 % 257) as f32 - 128.0) / 73.0).to_bits() >> 16)
        .map(|v| v as u16).collect::<Vec<_>>();
    let keys = (0..129 * kv_heads * dim)
        .map(|i| (((i * 19 % 509) as f32 - 254.0) / 113.0).to_bits() >> 16)
        .map(|v| v as u16).collect::<Vec<_>>();
    let counts = [1u32, 17, 64, 65];
    let slots = (0..rows * selections).map(|i| (i * 31 % 129) as u32).collect::<Vec<_>>();
    let q = CudaSessionWorkspace::allocate(query.len() * 2, "qsa_parity.q")?;
    let k = CudaSessionWorkspace::allocate(keys.len() * 2, "qsa_parity.k")?;
    let c = CudaSessionWorkspace::allocate(counts.len() * 4, "qsa_parity.counts")?;
    let s = CudaSessionWorkspace::allocate(slots.len() * 4, "qsa_parity.slots")?;
    q.copy_from_host(&query)?;
    k.copy_from_host(&keys)?;
    c.copy_from_host(&counts)?;
    s.copy_from_host(&slots)?;
    let module = bind_bundled_cuda_module("qsa_streamed_parity.v1", "qsa.cu", "compute_86",
        include_str!("../src/qwen4exp_sparse_indexed_bf16_gemm_runtime.cu"),
        CudaNvrtcMathMode::Default)?;
    let mut outputs = Vec::new();
    let mut resources = Vec::new();
    for name in ["lokai_qwen4exp_qsa_indexed_wmma_scores_rows_bf16",
                 "lokai_qwen4exp_qsa_indexed_wmma_scores_streamed_rows_bf16"] {
        let output = CudaSessionWorkspace::allocate(rows * heads * selections * 4, "qsa_parity.output")?;
        let mut addresses = [q.address(), k.address(), c.address(), s.address(), output.address(),
            rows as u64, heads as u64, kv_heads as u64, selections as u64, dim as u64];
        let mut args = addresses.iter_mut().map(|v| (v as *mut u64).cast::<c_void>()).collect::<Vec<_>>();
        unsafe {
            module.launch_function(module.required_function(name)?,
                [selections.div_ceil(64) as u32, 1, (rows * kv_heads) as u32],
                [128, 1, 1], 0, 0, &mut args)?;
        }
        let mut values = vec![0.0f32; rows * heads * selections];
        output.copy_to_host(&mut values)?;
        outputs.push(values);
        resources.push(module.function_resource_snapshot(name, 128)?);
    }
    if outputs[0].iter().zip(&outputs[1]).any(|(a, b)| !a.is_finite() || a.to_bits() != b.to_bits()) {
        return Err("qsa_streamed_scores_not_bit_identical".into());
    }
    println!("{}", serde_json::json!({"schema": "lokai.qsa-streamed-score-parity.v1",
        "model_throughput_qualified": false, "bit_identical": true,
        "values": outputs[0].len(), "resources": resources}));
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("qsa_streamed_score_parity requires an isolated Linux CUDA device");
    std::process::exit(1);
}
