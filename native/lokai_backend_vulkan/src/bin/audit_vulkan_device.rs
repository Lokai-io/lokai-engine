use lokai_backend_vulkan::pixel_compute::Gpu;
use serde_json::json;
use std::time::Instant;

fn main() {
    let started = Instant::now();
    let result = unsafe { Gpu::new() };
    match result {
        Ok(gpu) => {
            let inventory = gpu.inventory.clone();
            let finish = unsafe { gpu.finish() };
            let receipt = json!({
                "schema": "lokai.vulkan_device_admission_probe.v1",
                "status": if finish.is_ok() { "admitted" } else { "cleanup_failed" },
                "system_loader": "/system/lib64/libvulkan.so",
                "software_fallback_allowed": false,
                "elapsed_ms": started.elapsed().as_secs_f64() * 1000.0,
                "inventory": inventory,
                "cleanup_error": finish.err().map(|error| error.to_string()),
            });
            println!("{}", serde_json::to_string_pretty(&receipt).unwrap());
            if receipt["status"] != "admitted" {
                std::process::exit(2);
            }
        }
        Err(error) => {
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "schema": "lokai.vulkan_device_admission_probe.v1",
                    "status": "rejected",
                    "system_loader": "/system/lib64/libvulkan.so",
                    "software_fallback_allowed": false,
                    "elapsed_ms": started.elapsed().as_secs_f64() * 1000.0,
                    "error": error.to_string(),
                }))
                .unwrap()
            );
            std::process::exit(2);
        }
    }
}
