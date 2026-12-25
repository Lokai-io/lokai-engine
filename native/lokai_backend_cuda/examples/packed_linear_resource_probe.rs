#[cfg(target_os = "linux")]
fn main() {
    use libloading::Library;
    use lokai_backend_cuda::cuda_nvrtc_module::{bind_bundled_cuda_module, CudaNvrtcMathMode};
    use std::ffi::{c_int, c_void};

    const SOURCE: &str = include_str!("../src/cuda_packed_linear.cu");
    const DEFAULT_KERNEL: &str = "lokai_cuda_packed_flat_attention_projection_group_pb1_f32";

    let result = (|| -> Result<(), String> {
        type CudaFree = unsafe extern "C" fn(*mut c_void) -> c_int;
        let runtime = ["libcudart.so.13", "libcudart.so.12", "libcudart.so"]
            .into_iter()
            .find_map(|name| unsafe { Library::new(name).ok() })
            .ok_or_else(|| "cuda_runtime_library_unavailable".to_owned())?;
        let cuda_free = unsafe {
            *runtime
                .get::<CudaFree>(b"cudaFree\0")
                .map_err(|error| error.to_string())?
        };
        let status = unsafe { cuda_free(std::ptr::null_mut()) };
        if status != 0 {
            return Err(format!("cuda_runtime_context_init_failed:{status}"));
        }
        let architecture = std::env::var("LOKAI_ENGINE_CUDA_NVRTC_ARCH")
            .unwrap_or_else(|_| "compute_86".to_owned());
        let module = bind_bundled_cuda_module(
            "cuda_packed_linear_resource_probe_v1",
            "cuda_packed_linear.cu",
            &architecture,
            SOURCE,
            CudaNvrtcMathMode::Default,
        )?;
        let kernels = std::env::var("LOKAI_CUDA_RESOURCE_KERNELS")
            .unwrap_or_else(|_| DEFAULT_KERNEL.to_owned())
            .split(',')
            .map(str::trim)
            .filter(|kernel| !kernel.is_empty())
            .map(str::to_owned)
            .collect::<Vec<_>>();
        let resources = kernels
            .iter()
            .flat_map(|kernel| {
                [128, 256, 512]
                    .into_iter()
                    .map(move |threads| (kernel, threads))
            })
            .map(|(kernel, threads)| module.function_resource_snapshot(kernel, threads))
            .collect::<Result<Vec<_>, _>>()?;
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "schema": "lokai.cuda.packed-linear-resource-probe.v1",
                "architecture": architecture,
                "resources": resources,
            }))
            .map_err(|error| error.to_string())?
        );
        Ok(())
    })();
    if let Err(error) = result {
        eprintln!("packed_linear_resource_probe_failed={error}");
        std::process::exit(1);
    }
}

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("packed_linear_resource_probe requires Linux CUDA");
}
