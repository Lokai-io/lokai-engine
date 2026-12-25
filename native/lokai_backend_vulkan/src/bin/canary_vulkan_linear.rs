use lokai_backend_vulkan::pixel_compute::Gpu;
use serde_json::json;
use std::{env, ffi::CStr, fs, time::Instant};

fn percentile(sorted: &[f64], numerator: usize, denominator: usize) -> f64 {
    let index = ((sorted.len() - 1) * numerator).div_ceil(denominator);
    sorted[index]
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let shader_path = env::args().nth(1).ok_or("SPIR-V shader path required")?;
    let shader = fs::read(&shader_path)?;
    let input_columns = 256usize;
    let output_rows = 4usize;
    let iterations = 64usize;

    let x = (0..input_columns)
        .map(|index| ((index % 5) + 1) as f32)
        .collect::<Vec<_>>();
    let matrix = (0..output_rows)
        .flat_map(|row| (0..input_columns).map(move |column| (((row + column) % 7) + 1) as f32))
        .collect::<Vec<_>>();
    let expected = (0..output_rows)
        .map(|row| {
            (0..input_columns)
                .map(|column| x[column] * matrix[row * input_columns + column])
                .sum::<f32>()
        })
        .collect::<Vec<_>>();

    let total_started = Instant::now();
    let mut gpu = unsafe { Gpu::new()? };
    let inventory = gpu.inventory.clone();
    let x_buffer = unsafe { gpu.floats(&x)? };
    let matrix_buffer = unsafe { gpu.floats(&matrix)? };
    let output_buffer = unsafe { gpu.floats(&vec![0.0; output_rows])? };
    let params_buffer = unsafe { gpu.params(input_columns, output_rows, 0)? };
    let unused_buffer = unsafe { gpu.buffer(&[0, 0, 0, 0])? };
    let entry = CStr::from_bytes_with_nul(b"main\0")?;
    let pipeline = unsafe { gpu.pipeline(&shader, entry)? };
    let program = unsafe {
        gpu.program(&[(
            &pipeline,
            [
                &x_buffer,
                &matrix_buffer,
                &output_buffer,
                &params_buffer,
                &unused_buffer,
            ],
            output_rows - 1,
        )])?
    };

    let mut submit_ms = Vec::with_capacity(iterations);
    let mut wait_ms = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        submit_ms.push(unsafe { gpu.submit_async(&program)? });
        wait_ms.push(unsafe { gpu.wait(&program)? });
    }
    unsafe { gpu.invalidate(&output_buffer)? };
    let output = unsafe { gpu.read(&output_buffer) };
    let exact = output == expected;

    unsafe {
        gpu.free_program(program);
        gpu.free_pipeline(pipeline);
        gpu.free(unused_buffer);
        gpu.free(params_buffer);
        gpu.free(output_buffer);
        gpu.free(matrix_buffer);
        gpu.free(x_buffer);
    }
    let peak_owned_bytes = gpu.peak;
    unsafe { gpu.finish()? };

    submit_ms.sort_by(f64::total_cmp);
    wait_ms.sort_by(f64::total_cmp);
    let receipt = json!({
        "schema": "lokai.vulkan_owned_linear_canary.v1",
        "status": if exact { "passed" } else { "failed" },
        "system_loader": "/system/lib64/libvulkan.so",
        "software_fallback_allowed": false,
        "shader_path": shader_path,
        "input_columns": input_columns,
        "output_rows": output_rows,
        "iterations": iterations,
        "output": output,
        "expected": expected,
        "exact": exact,
        "submit_ms_p50": percentile(&submit_ms, 50, 100),
        "submit_ms_p95": percentile(&submit_ms, 95, 100),
        "wait_ms_p50": percentile(&wait_ms, 50, 100),
        "wait_ms_p95": percentile(&wait_ms, 95, 100),
        "peak_owned_bytes": peak_owned_bytes,
        "total_wall_ms": total_started.elapsed().as_secs_f64() * 1000.0,
        "inventory": inventory,
    });
    println!("{}", serde_json::to_string_pretty(&receipt)?);
    if !exact {
        return Err("Vulkan linear output parity failed".into());
    }
    Ok(())
}
