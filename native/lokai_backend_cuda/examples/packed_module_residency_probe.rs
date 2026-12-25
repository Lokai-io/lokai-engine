#[cfg(target_os = "linux")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use libloading::{Library, Symbol};
    use lokai_backend_cuda::cuda_packed_linear_runtime::CudaPackedLinearBinding;
    use lokai_backend_cuda::cuda_session_stream::CudaSessionWorkspace;
    use serde_json::json;
    use std::time::Instant;

    let runtime = unsafe { Library::new("libcudart.so.12") }
        .or_else(|_| unsafe { Library::new("libcudart.so.13") })?;
    let memory: Symbol<'_, unsafe extern "C" fn(*mut usize, *mut usize) -> i32> =
        unsafe { runtime.get(b"cudaMemGetInfo\0")? };
    let _context = CudaSessionWorkspace::allocate(4, "module_residency_probe")?;
    let mut records = Vec::new();
    let mut sample = |stage: &str, elapsed_us: u128| -> Result<(), String> {
        let (mut free, mut total) = (0, 0);
        let status = unsafe { memory(&mut free, &mut total) };
        if status != 0 { return Err(format!("module_probe_memory_failed:{status}")); }
        records.push(json!({"stage": stage, "free_bytes": free,
            "total_bytes": total, "elapsed_us": elapsed_us}));
        Ok(())
    };
    sample("context_only", 0)?;
    let started = Instant::now();
    let first = CudaPackedLinearBinding::bind_with_device_weight_cache("compute_86", 1)?;
    sample("one_binding", started.elapsed().as_micros())?;
    let started = Instant::now();
    let second = CudaPackedLinearBinding::bind_with_device_weight_cache("compute_86", 1)?;
    sample("two_bindings", started.elapsed().as_micros())?;
    drop(first);
    sample("second_binding_only", 0)?;
    drop(second);
    sample("bindings_dropped", 0)?;
    println!("{}", serde_json::to_string_pretty(&json!({
        "schema": "lokai.cuda.packed-module-memory-probe.v1",
        "inference_throughput_qualification": false, "records": records,
    }))?);
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("The CUDA module residency probe requires Linux CUDA.");
}
