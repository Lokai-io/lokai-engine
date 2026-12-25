#[cfg(target_os = "linux")]
mod linux {
    use libloading::Library;
    use lokai_backend_cuda::q1_q8_ffn_runtime;
    use serde_json::json;
    use std::ffi::c_void;
    use std::time::Instant;

    type CudaMalloc = unsafe extern "C" fn(*mut *mut c_void, usize) -> i32;
    type CudaFree = unsafe extern "C" fn(*mut c_void) -> i32;
    type CudaMemcpy = unsafe extern "C" fn(*mut c_void, *const c_void, usize, i32) -> i32;
    type CudaDeviceSynchronize = unsafe extern "C" fn() -> i32;

    struct DeviceBuffer {
        pointer: *mut c_void,
        free: CudaFree,
    }

    impl Drop for DeviceBuffer {
        fn drop(&mut self) {
            unsafe {
                let _ = (self.free)(self.pointer);
            }
        }
    }

    pub fn run() -> Result<(), String> {
        let library = unsafe { Library::new("libcudart.so.12") }
            .or_else(|_| unsafe { Library::new("libcudart.so") })
            .map_err(|error| error.to_string())?;
        let malloc = unsafe {
            *library
                .get::<CudaMalloc>(b"cudaMalloc\0")
                .map_err(|e| e.to_string())?
        };
        let free = unsafe {
            *library
                .get::<CudaFree>(b"cudaFree\0")
                .map_err(|e| e.to_string())?
        };
        let memcpy = unsafe {
            *library
                .get::<CudaMemcpy>(b"cudaMemcpy\0")
                .map_err(|e| e.to_string())?
        };
        let synchronize = unsafe {
            *library
                .get::<CudaDeviceSynchronize>(b"cudaDeviceSynchronize\0")
                .map_err(|e| e.to_string())?
        };
        if unsafe { free(std::ptr::null_mut()) } != 0 {
            return Err("cuda context initialization failed".into());
        }

        let cols = 5_120usize;
        let rows = [10_240usize, 2_048, 32, 32];
        let mut offsets = [0u64; 4];
        for index in 1..rows.len() {
            offsets[index] = offsets[index - 1] + rows[index - 1] as u64;
        }
        let input = (0..cols)
            .map(|index| (((index * 17 + 3) % 37) as f32 - 18.0) * 0.017)
            .collect::<Vec<_>>();
        let weights = rows
            .iter()
            .enumerate()
            .map(|(spec, rows)| pack_q1(*rows, cols, spec))
            .collect::<Vec<_>>();
        let input_device = upload(malloc, free, memcpy, input.as_ptr().cast(), input.len() * 4)?;
        let weight_devices = weights
            .iter()
            .map(|weight| upload(malloc, free, memcpy, weight.as_ptr().cast(), weight.len()))
            .collect::<Result<Vec<_>, _>>()?;
        let output_values = rows.iter().sum::<usize>();
        let output_device = allocate(malloc, free, output_values * 4)?;
        let pointers = weight_devices
            .iter()
            .map(|buffer| buffer.pointer.cast_const().cast::<u8>())
            .collect::<Vec<_>>();
        let row_u64 = rows.map(|value| value as u64);

        let warm_started = Instant::now();
        let warm_launch_us = unsafe {
            q1_q8_ffn_runtime::grouped_projection(
                &pointers,
                &offsets,
                &row_u64,
                input_device.pointer.cast_const(),
                output_device.pointer,
                cols,
                0,
            )?
        };
        let status = unsafe { synchronize() };
        if status != 0 {
            return Err(format!("cudaDeviceSynchronize:{status}"));
        }
        let warm_wall_us = warm_started.elapsed().as_micros() as u64;
        let repetitions = 200u64;
        let started = Instant::now();
        let mut launch_host_us = 0u64;
        for _ in 0..repetitions {
            launch_host_us += unsafe {
                q1_q8_ffn_runtime::grouped_projection(
                    &pointers,
                    &offsets,
                    &row_u64,
                    input_device.pointer.cast_const(),
                    output_device.pointer,
                    cols,
                    0,
                )?
            };
        }
        let status = unsafe { synchronize() };
        if status != 0 {
            return Err(format!("cudaDeviceSynchronizeTimed:{status}"));
        }
        let repeated_wall_us = started.elapsed().as_micros() as u64;
        let mut output = vec![0.0f32; output_values];
        let status = unsafe {
            memcpy(
                output.as_mut_ptr().cast(),
                output_device.pointer.cast_const(),
                output_values * 4,
                2,
            )
        };
        if status != 0 {
            return Err(format!("cudaMemcpyD2H:{status}"));
        }

        let (q, scales) = quantize_q8(&input);
        let mut max_abs_error = 0.0f32;
        let mut checked = 0usize;
        for (spec, spec_rows) in rows.iter().enumerate() {
            for row in [0usize, 1, spec_rows / 2, spec_rows - 1] {
                let expected = reference_row(&q, &scales, &weights[spec], row, cols);
                let actual = output[offsets[spec] as usize + row];
                max_abs_error = max_abs_error.max((expected - actual).abs());
                checked += 1;
            }
        }
        let ok = max_abs_error <= 0.002;
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "schema_version": "lokai.cuda_q1_q8_grouped_projection_probe.v1",
                "ok": ok,
                "shape": {"spec_rows": rows, "cols": cols},
                "checked_rows": checked,
                "max_abs_error": max_abs_error,
                "warm_launch_host_us": warm_launch_us,
                "warm_launch_to_synchronized_us": warm_wall_us,
                "timed_repetitions": repetitions,
                "mean_launch_host_us": launch_host_us as f64 / repetitions as f64,
                "mean_launch_to_synchronized_us": repeated_wall_us as f64 / repetitions as f64,
                "runtime": q1_q8_ffn_runtime::report(),
            }))
            .unwrap()
        );
        if ok {
            Ok(())
        } else {
            Err(format!("grouped projection parity error {max_abs_error}"))
        }
    }

    fn allocate(malloc: CudaMalloc, free: CudaFree, bytes: usize) -> Result<DeviceBuffer, String> {
        let mut pointer = std::ptr::null_mut();
        let status = unsafe { malloc(&mut pointer, bytes) };
        if status != 0 || pointer.is_null() {
            return Err(format!("cudaMalloc:{status}:{bytes}"));
        }
        Ok(DeviceBuffer { pointer, free })
    }

    fn upload(
        malloc: CudaMalloc,
        free: CudaFree,
        memcpy: CudaMemcpy,
        source: *const c_void,
        bytes: usize,
    ) -> Result<DeviceBuffer, String> {
        let buffer = allocate(malloc, free, bytes)?;
        let status = unsafe { memcpy(buffer.pointer, source, bytes, 1) };
        if status != 0 {
            return Err(format!("cudaMemcpyH2D:{status}:{bytes}"));
        }
        Ok(buffer)
    }

    fn pack_q1(rows: usize, cols: usize, spec: usize) -> Vec<u8> {
        let groups = cols / 128;
        let mut output = Vec::with_capacity(rows * groups * 18);
        for row in 0..rows {
            for group in 0..groups {
                output.extend_from_slice(&0x3c00u16.to_le_bytes());
                for byte in 0..16 {
                    let mut signs = 0u8;
                    for bit in 0..8 {
                        let col = group * 128 + byte * 8 + bit;
                        if (row * 13 + col * 7 + spec * 5) % 11 >= 5 {
                            signs |= 1 << bit;
                        }
                    }
                    output.push(signs);
                }
            }
        }
        output
    }

    fn quantize_q8(input: &[f32]) -> (Vec<i8>, Vec<f32>) {
        let mut values = vec![0i8; input.len()];
        let mut scales = Vec::with_capacity(input.len() / 32);
        for (block, chunk) in input.chunks_exact(32).enumerate() {
            let scale = chunk
                .iter()
                .fold(0.0f32, |value, item| value.max(item.abs()))
                / 127.0;
            scales.push(scale);
            for (index, value) in chunk.iter().enumerate() {
                values[block * 32 + index] = (value / scale).round().clamp(-127.0, 127.0) as i8;
            }
        }
        (values, scales)
    }

    fn reference_row(q: &[i8], scales: &[f32], weights: &[u8], row: usize, cols: usize) -> f32 {
        let groups = cols / 128;
        let mut total = 0.0f32;
        for group in 0..groups {
            let base = (row * groups + group) * 18;
            for index in 0..128 {
                let positive = ((weights[base + 2 + index / 8] >> (index % 8)) & 1) != 0;
                let sign = if positive { 1.0 } else { -1.0 };
                let col = group * 128 + index;
                total += q[col] as f32 * scales[col / 32] * sign;
            }
        }
        total
    }
}

#[cfg(target_os = "linux")]
fn main() {
    if let Err(error) = linux::run() {
        eprintln!("{error}");
        std::process::exit(1);
    }
}

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("probe_q1_q8_grouped_projection requires Linux CUDA");
    std::process::exit(2);
}
