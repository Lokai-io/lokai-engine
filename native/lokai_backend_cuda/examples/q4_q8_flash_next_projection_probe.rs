#[cfg(target_os = "linux")]
mod linux_probe {
    use libloading::Library;
    use lokai_backend_cuda::cuda_nvrtc_module::{bind_bundled_cuda_module, CudaNvrtcMathMode};
    use serde_json::json;
    use std::ffi::{c_int, c_void};

    const CUDA_MEMCPY_HOST_TO_DEVICE: c_int = 1;
    const CUDA_MEMCPY_DEVICE_TO_HOST: c_int = 2;
    const THREADS: u32 = 256;
    const SOURCE: &str = include_str!("../experiments/q4_q8_projection_probe.cu");

    type CudaMalloc = unsafe extern "C" fn(*mut *mut c_void, usize) -> c_int;
    type CudaFree = unsafe extern "C" fn(*mut c_void) -> c_int;
    type CudaMemcpy = unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> c_int;
    type CudaDeviceSynchronize = unsafe extern "C" fn() -> c_int;
    type CudaEventCreate = unsafe extern "C" fn(*mut *mut c_void) -> c_int;
    type CudaEventRecord = unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int;
    type CudaEventSynchronize = unsafe extern "C" fn(*mut c_void) -> c_int;
    type CudaEventElapsedTime = unsafe extern "C" fn(*mut f32, *mut c_void, *mut c_void) -> c_int;
    type CudaEventDestroy = unsafe extern "C" fn(*mut c_void) -> c_int;
    type CuLaunchKernel = unsafe extern "C" fn(
        *mut c_void,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        *mut c_void,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> c_int;

    struct RuntimeApi {
        _library: Library,
        malloc: CudaMalloc,
        free: CudaFree,
        memcpy: CudaMemcpy,
        device_synchronize: CudaDeviceSynchronize,
        event_create: CudaEventCreate,
        event_record: CudaEventRecord,
        event_synchronize: CudaEventSynchronize,
        event_elapsed_time: CudaEventElapsedTime,
        event_destroy: CudaEventDestroy,
    }

    impl RuntimeApi {
        fn load() -> Result<Self, String> {
            let library = open_first(&["libcudart.so.13", "libcudart.so.12", "libcudart.so"])?;
            unsafe {
                Ok(Self {
                    malloc: symbol(&library, b"cudaMalloc\0")?,
                    free: symbol(&library, b"cudaFree\0")?,
                    memcpy: symbol(&library, b"cudaMemcpy\0")?,
                    device_synchronize: symbol(&library, b"cudaDeviceSynchronize\0")?,
                    event_create: symbol(&library, b"cudaEventCreate\0")?,
                    event_record: symbol(&library, b"cudaEventRecord\0")?,
                    event_synchronize: symbol(&library, b"cudaEventSynchronize\0")?,
                    event_elapsed_time: symbol(&library, b"cudaEventElapsedTime\0")?,
                    event_destroy: symbol(&library, b"cudaEventDestroy\0")?,
                    _library: library,
                })
            }
        }

        fn require(&self, status: c_int, stage: &str) -> Result<(), String> {
            if status == 0 {
                Ok(())
            } else {
                Err(format!("{stage}:{status}"))
            }
        }

        fn synchronize(&self, stage: &str) -> Result<(), String> {
            self.require(unsafe { (self.device_synchronize)() }, stage)
        }

        fn upload<T>(&self, values: &[T], label: &str) -> Result<DeviceAllocation, String> {
            let bytes = std::mem::size_of_val(values);
            let allocation = DeviceAllocation::new(self, bytes, label)?;
            self.require(
                unsafe {
                    (self.memcpy)(
                        allocation.pointer,
                        values.as_ptr().cast(),
                        bytes,
                        CUDA_MEMCPY_HOST_TO_DEVICE,
                    )
                },
                &format!("cudaMemcpyH2D:{label}"),
            )?;
            Ok(allocation)
        }

        fn download<T: Copy + Default>(
            &self,
            allocation: &DeviceAllocation,
            count: usize,
            label: &str,
        ) -> Result<Vec<T>, String> {
            let mut values = vec![T::default(); count];
            let bytes = std::mem::size_of_val(values.as_slice());
            if bytes > allocation.bytes {
                return Err(format!(
                    "download_overflow:{label}:{bytes}>{}",
                    allocation.bytes
                ));
            }
            self.require(
                unsafe {
                    (self.memcpy)(
                        values.as_mut_ptr().cast(),
                        allocation.pointer,
                        bytes,
                        CUDA_MEMCPY_DEVICE_TO_HOST,
                    )
                },
                &format!("cudaMemcpyD2H:{label}"),
            )?;
            Ok(values)
        }

        fn elapsed_ms_per_iteration<F>(
            &self,
            iterations: usize,
            mut launch: F,
        ) -> Result<f32, String>
        where
            F: FnMut() -> Result<(), String>,
        {
            let mut start = std::ptr::null_mut();
            let mut stop = std::ptr::null_mut();
            self.require(
                unsafe { (self.event_create)(&mut start) },
                "cudaEventCreate:start",
            )?;
            self.require(
                unsafe { (self.event_create)(&mut stop) },
                "cudaEventCreate:stop",
            )?;
            self.require(
                unsafe { (self.event_record)(start, std::ptr::null_mut()) },
                "cudaEventRecord:start",
            )?;
            for _ in 0..iterations {
                launch()?;
            }
            self.require(
                unsafe { (self.event_record)(stop, std::ptr::null_mut()) },
                "cudaEventRecord:stop",
            )?;
            self.require(
                unsafe { (self.event_synchronize)(stop) },
                "cudaEventSynchronize:stop",
            )?;
            let mut elapsed = 0.0f32;
            self.require(
                unsafe { (self.event_elapsed_time)(&mut elapsed, start, stop) },
                "cudaEventElapsedTime",
            )?;
            self.require(
                unsafe { (self.event_destroy)(stop) },
                "cudaEventDestroy:stop",
            )?;
            self.require(
                unsafe { (self.event_destroy)(start) },
                "cudaEventDestroy:start",
            )?;
            Ok(elapsed / iterations as f32)
        }
    }

    struct DriverApi {
        _library: Library,
        launch_kernel: CuLaunchKernel,
    }

    impl DriverApi {
        fn load() -> Result<Self, String> {
            let library = open_first(&["libcuda.so.1", "libcuda.so"])?;
            unsafe {
                Ok(Self {
                    launch_kernel: symbol(&library, b"cuLaunchKernel\0")?,
                    _library: library,
                })
            }
        }

        fn launch(
            &self,
            function: usize,
            grid_x: u32,
            args: &mut [*mut c_void],
            label: &str,
        ) -> Result<(), String> {
            let status = unsafe {
                (self.launch_kernel)(
                    function as *mut c_void,
                    grid_x,
                    1,
                    1,
                    THREADS,
                    1,
                    1,
                    0,
                    std::ptr::null_mut(),
                    args.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            };
            if status == 0 {
                Ok(())
            } else {
                Err(format!("cuLaunchKernel:{label}:{status}"))
            }
        }
    }

    struct DeviceAllocation {
        pointer: *mut c_void,
        bytes: usize,
        free: CudaFree,
    }

    impl DeviceAllocation {
        fn new(runtime: &RuntimeApi, bytes: usize, label: &str) -> Result<Self, String> {
            if bytes == 0 {
                return Err(format!("cudaMalloc_empty:{label}"));
            }
            let mut pointer = std::ptr::null_mut();
            runtime.require(
                unsafe { (runtime.malloc)(&mut pointer, bytes) },
                &format!("cudaMalloc:{label}"),
            )?;
            if pointer.is_null() {
                return Err(format!("cudaMalloc_null:{label}"));
            }
            Ok(Self {
                pointer,
                bytes,
                free: runtime.free,
            })
        }
    }

    impl Drop for DeviceAllocation {
        fn drop(&mut self) {
            if !self.pointer.is_null() {
                unsafe {
                    let _ = (self.free)(self.pointer);
                }
                self.pointer = std::ptr::null_mut();
            }
        }
    }

    unsafe fn symbol<T: Copy>(library: &Library, name: &[u8]) -> Result<T, String> {
        library
            .get::<T>(name)
            .map(|symbol| *symbol)
            .map_err(|error| error.to_string())
    }

    fn open_first(names: &[&str]) -> Result<Library, String> {
        let mut errors = Vec::new();
        for name in names {
            match unsafe { Library::new(name) } {
                Ok(library) => return Ok(library),
                Err(error) => errors.push(format!("{name}:{error}")),
            }
        }
        Err(format!("library_unavailable:{}", errors.join("|")))
    }

    fn next_random(state: &mut u32) -> u32 {
        *state ^= *state << 13;
        *state ^= *state >> 17;
        *state ^= *state << 5;
        *state
    }

    fn random_input(state: &mut u32) -> f32 {
        const INVERSE: f32 = 1.0 / 16_777_215.0;
        ((next_random(state) & 0x00FF_FFFF) as f32 * INVERSE) * 2.0 - 1.0
    }

    fn compare_outputs(reference: &[f32], candidate: &[f32]) -> (serde_json::Value, bool) {
        let mut squared_error = 0.0f64;
        let mut reference_energy = 0.0f64;
        let mut candidate_energy = 0.0f64;
        let mut dot = 0.0f64;
        let mut max_absolute_error = 0.0f64;
        let mut max_relative_error = 0.0f64;
        let mut finite = true;
        let mut bitwise_equal = true;
        let mut reference_argmax = 0usize;
        let mut candidate_argmax = 0usize;
        for (index, (&expected, &actual)) in reference.iter().zip(candidate).enumerate() {
            finite &= expected.is_finite() && actual.is_finite();
            bitwise_equal &= expected.to_bits() == actual.to_bits();
            let expected_f64 = f64::from(expected);
            let actual_f64 = f64::from(actual);
            let error = actual_f64 - expected_f64;
            squared_error += error * error;
            reference_energy += expected_f64 * expected_f64;
            candidate_energy += actual_f64 * actual_f64;
            dot += expected_f64 * actual_f64;
            max_absolute_error = max_absolute_error.max(error.abs());
            max_relative_error =
                max_relative_error.max(error.abs() / expected_f64.abs().max(1.0e-12));
            if reference[index] > reference[reference_argmax] {
                reference_argmax = index;
            }
            if candidate[index] > candidate[candidate_argmax] {
                candidate_argmax = index;
            }
        }
        let rmse = (squared_error / reference.len() as f64).sqrt();
        let normalized_rmse = (squared_error / reference_energy.max(f64::MIN_POSITIVE)).sqrt();
        let cosine_similarity = dot
            / (reference_energy * candidate_energy)
                .max(f64::MIN_POSITIVE)
                .sqrt();
        (
            json!({
                "finite": finite,
                "bitwise_equal": bitwise_equal,
                "rmse": rmse,
                "normalized_rmse": normalized_rmse,
                "max_absolute_error": max_absolute_error,
                "max_relative_error": max_relative_error,
                "cosine_similarity": cosine_similarity,
                "reference_argmax": reference_argmax,
                "candidate_argmax": candidate_argmax,
                "argmax_equal": reference_argmax == candidate_argmax,
            }),
            finite,
        )
    }

    struct Launches<'a> {
        driver: &'a DriverApi,
        reference_function: usize,
        exact_function: usize,
        quantize_function: usize,
        q8_function: usize,
        input: &'a DeviceAllocation,
        payload: &'a DeviceAllocation,
        reference: &'a DeviceAllocation,
        candidate: &'a DeviceAllocation,
        q8: &'a DeviceAllocation,
        q8_scales: &'a DeviceAllocation,
        rows: u64,
        cols: u64,
        projection_grid: u32,
        quantize_grid: u32,
    }

    impl Launches<'_> {
        fn reference(&self) -> Result<(), String> {
            let mut input = self.input.pointer.cast::<f32>();
            let mut payload = self.payload.pointer.cast::<u8>();
            let mut output = self.reference.pointer.cast::<f32>();
            let mut rows = self.rows;
            let mut cols = self.cols;
            let mut args = [
                (&mut input as *mut *mut f32).cast(),
                (&mut payload as *mut *mut u8).cast(),
                (&mut output as *mut *mut f32).cast(),
                (&mut rows as *mut u64).cast(),
                (&mut cols as *mut u64).cast(),
            ];
            self.driver.launch(
                self.reference_function,
                self.projection_grid,
                &mut args,
                "q4_f32_current",
            )
        }

        fn exact_candidate(&self) -> Result<(), String> {
            let mut input = self.input.pointer.cast::<f32>();
            let mut payload = self.payload.pointer.cast::<u8>();
            let mut output = self.candidate.pointer.cast::<f32>();
            let mut rows = self.rows;
            let mut cols = self.cols;
            let mut args = [
                (&mut input as *mut *mut f32).cast(),
                (&mut payload as *mut *mut u8).cast(),
                (&mut output as *mut *mut f32).cast(),
                (&mut rows as *mut u64).cast(),
                (&mut cols as *mut u64).cast(),
            ];
            self.driver.launch(
                self.exact_function,
                self.projection_grid,
                &mut args,
                "q4_f32_vector_headers",
            )
        }

        fn quantize(&self) -> Result<(), String> {
            let mut input = self.input.pointer.cast::<f32>();
            let mut q8 = self.q8.pointer.cast::<i8>();
            let mut scales = self.q8_scales.pointer.cast::<f32>();
            let mut values = self.cols;
            let mut args = [
                (&mut input as *mut *mut f32).cast(),
                (&mut q8 as *mut *mut i8).cast(),
                (&mut scales as *mut *mut f32).cast(),
                (&mut values as *mut u64).cast(),
            ];
            self.driver.launch(
                self.quantize_function,
                self.quantize_grid,
                &mut args,
                "q8_quantize",
            )
        }

        fn q8_candidate(&self) -> Result<(), String> {
            let mut q8 = self.q8.pointer.cast::<i8>();
            let mut scales = self.q8_scales.pointer.cast::<f32>();
            let mut payload = self.payload.pointer.cast::<u8>();
            let mut output = self.candidate.pointer.cast::<f32>();
            let mut rows = self.rows;
            let mut cols = self.cols;
            let mut args = [
                (&mut q8 as *mut *mut i8).cast(),
                (&mut scales as *mut *mut f32).cast(),
                (&mut payload as *mut *mut u8).cast(),
                (&mut output as *mut *mut f32).cast(),
                (&mut rows as *mut u64).cast(),
                (&mut cols as *mut u64).cast(),
            ];
            self.driver.launch(
                self.q8_function,
                self.projection_grid,
                &mut args,
                "q4_q8_dp4a",
            )
        }
    }

    pub fn run() -> Result<(), String> {
        let mut arguments = std::env::args().skip(1);
        let rows = arguments
            .next()
            .map(|value| value.parse::<u64>())
            .transpose()
            .map_err(|error| error.to_string())?
            .unwrap_or(6144);
        let cols = arguments
            .next()
            .map(|value| value.parse::<u64>())
            .transpose()
            .map_err(|error| error.to_string())?
            .unwrap_or(5120);
        let iterations = arguments
            .next()
            .map(|value| value.parse::<usize>())
            .transpose()
            .map_err(|error| error.to_string())?
            .unwrap_or(500);
        let format = arguments.next().unwrap_or_else(|| "q4_k".to_owned());
        if format != "q2_0" && format != "q4_k" && format != "q3_k" && format != "iq4_xs" {
            return Err(format!("unsupported_format:{format}"));
        }
        let required_alignment = if format == "q2_0" { 128 } else { 256 };
        if rows == 0 || cols == 0 || cols % required_alignment != 0 || iterations == 0 {
            return Err("invalid_shape_or_iterations".into());
        }

        let runtime = RuntimeApi::load()?;
        runtime.require(
            unsafe { (runtime.free)(std::ptr::null_mut()) },
            "cudaFree:init",
        )?;
        let driver = DriverApi::load()?;
        let architecture = std::env::var("LOKAI_ENGINE_CUDA_NVRTC_ARCH")
            .unwrap_or_else(|_| "compute_86".to_owned());
        let module = bind_bundled_cuda_module(
            "cuda_q4_q8_flash_next_shape_probe_v1",
            "q4_q8_projection_probe.cu",
            &architecture,
            SOURCE,
            CudaNvrtcMathMode::Default,
        )?;
        let (reference_symbol, exact_symbol, q8_symbol, block_columns, block_bytes) =
            if format == "q2_0" {
                (
                    "lokai_probe_q2_0_f32_current_warp_row",
                    "lokai_probe_q2_0_f32_current_warp_row",
                    "lokai_probe_q2_0_q8_1_dp4a_warp_row",
                    64u64,
                    18u64,
                )
            } else if format == "q3_k" {
                (
                    "lokai_probe_q3_k_f32_current_warp_row",
                    "lokai_probe_q3_k_f32_vector_headers_warp_row",
                    "lokai_probe_q3_k_q8_1_dp4a_warp_row",
                    256u64,
                    110u64,
                )
            } else if format == "iq4_xs" {
                (
                    "lokai_probe_iq4_xs_f32_current_warp_row",
                    "lokai_probe_iq4_xs_f32_current_warp_row",
                    "lokai_probe_iq4_xs_q8_1_dp4a_warp_row",
                    256u64,
                    136u64,
                )
            } else {
                (
                    "lokai_probe_q4_k_f32_current_warp_row",
                    "lokai_probe_q4_k_f32_warp_row",
                    "lokai_probe_q4_k_q8_1_dp4a_warp_row",
                    256u64,
                    144u64,
                )
            };
        let reference_function = module.required_function(reference_symbol)?;
        let exact_function = module.required_function(exact_symbol)?;
        let quantize_function = module.required_function("lokai_probe_quantize_q8_1_f32")?;
        let q8_function = module.required_function(q8_symbol)?;

        let blocks_per_row = cols / block_columns;
        let payload_bytes = usize::try_from(rows * blocks_per_row * block_bytes)
            .map_err(|_| "payload_size_overflow".to_owned())?;
        let mut input = vec![0.0f32; cols as usize];
        let mut payload = vec![0u8; payload_bytes];
        let mut random_state = 0x51A7_C0DEu32;
        for value in &mut input {
            *value = random_input(&mut random_state);
        }
        for block in 0..rows * blocks_per_row {
            let base = block as usize * block_bytes as usize;
            for value in &mut payload[base..base + block_bytes as usize] {
                *value = next_random(&mut random_state) as u8;
            }
            if format == "q2_0" {
                // Q2_0 uses one finite scale per 64 values: d=2^-7.
                payload[base] = 0x00;
                payload[base + 1] = 0x20;
            } else if format == "q3_k" {
                // Q3_K scale bytes are arbitrary packed signed values; d=2^-7.
                payload[base + 108] = 0x00;
                payload[base + 109] = 0x20;
            } else if format == "iq4_xs" {
                // IQ4_XS uses one finite block scale and packed group scales.
                payload[base] = 0x00;
                payload[base + 1] = 0x20;
            } else {
                // Deterministic, finite Q4_K headers: d=2^-7 and dmin=2^-10.
                payload[base] = 0x00;
                payload[base + 1] = 0x20;
                payload[base + 2] = 0x00;
                payload[base + 3] = 0x14;
            }
        }

        let device_input = runtime.upload(&input, "input")?;
        let device_payload = runtime.upload(&payload, "payload")?;
        let device_reference = DeviceAllocation::new(
            &runtime,
            rows as usize * std::mem::size_of::<f32>(),
            "reference",
        )?;
        let device_candidate = DeviceAllocation::new(
            &runtime,
            rows as usize * std::mem::size_of::<f32>(),
            "candidate",
        )?;
        let device_q8 = DeviceAllocation::new(&runtime, cols as usize, "q8")?;
        let device_q8_scales = DeviceAllocation::new(
            &runtime,
            cols as usize / 32 * std::mem::size_of::<f32>(),
            "q8_scales",
        )?;
        let warps = THREADS / 32;
        let launches = Launches {
            driver: &driver,
            reference_function,
            exact_function,
            quantize_function,
            q8_function,
            input: &device_input,
            payload: &device_payload,
            reference: &device_reference,
            candidate: &device_candidate,
            q8: &device_q8,
            q8_scales: &device_q8_scales,
            rows,
            cols,
            projection_grid: u32::try_from(rows.div_ceil(u64::from(warps)))
                .map_err(|_| "projection_grid_overflow".to_owned())?,
            quantize_grid: u32::try_from((cols / 32).div_ceil(u64::from(warps)))
                .map_err(|_| "quantize_grid_overflow".to_owned())?,
        };

        for _ in 0..20 {
            launches.reference()?;
            launches.exact_candidate()?;
            launches.quantize()?;
            launches.q8_candidate()?;
        }
        runtime.synchronize("warmup")?;
        launches.reference()?;
        launches.exact_candidate()?;
        runtime.synchronize("exact_correctness")?;
        let reference = runtime.download::<f32>(&device_reference, rows as usize, "reference")?;
        let exact_candidate =
            runtime.download::<f32>(&device_candidate, rows as usize, "exact_candidate")?;
        launches.quantize()?;
        launches.q8_candidate()?;
        runtime.synchronize("q8_correctness")?;
        let q8_candidate =
            runtime.download::<f32>(&device_candidate, rows as usize, "q8_candidate")?;
        let (exact_comparison, exact_finite) = compare_outputs(&reference, &exact_candidate);
        let (q8_comparison, q8_finite) = compare_outputs(&reference, &q8_candidate);

        let reference_ms = runtime.elapsed_ms_per_iteration(iterations, || launches.reference())?;
        let exact_f32_ms =
            runtime.elapsed_ms_per_iteration(iterations, || launches.exact_candidate())?;
        launches.quantize()?;
        runtime.synchronize("q8_reuse_prepare")?;
        let q8_reused_ms =
            runtime.elapsed_ms_per_iteration(iterations, || launches.q8_candidate())?;
        let q8_full_ms = runtime.elapsed_ms_per_iteration(iterations, || {
            launches.quantize()?;
            launches.q8_candidate()
        })?;

        let receipt = json!({
            "schema": "lokai.qwen38.flash_next.quant_projection_shape_probe.v3",
            "architecture": architecture,
            "format": format,
            "rows": rows,
            "cols": cols,
            "iterations": iterations,
            "payload_bytes": payload_bytes,
            "reference_ms": reference_ms,
            "exact_f32_ms": exact_f32_ms,
            "exact_f32_speedup": reference_ms / exact_f32_ms,
            "q8_reused_ms": q8_reused_ms,
            "q8_quantize_and_projection_ms": q8_full_ms,
            "q8_reused_speedup": reference_ms / q8_reused_ms,
            "q8_full_speedup": reference_ms / q8_full_ms,
            "exact_f32_comparison": exact_comparison,
            "q8_comparison": q8_comparison,
            "resources": {
                "reference": module.function_resource_snapshot(
                    reference_symbol,
                    THREADS as i32,
                )?,
                "exact_f32": module.function_resource_snapshot(
                    exact_symbol,
                    THREADS as i32,
                )?,
                "quantize": module.function_resource_snapshot(
                    "lokai_probe_quantize_q8_1_f32",
                    THREADS as i32,
                )?,
                "candidate": module.function_resource_snapshot(
                    q8_symbol,
                    THREADS as i32,
                )?,
            },
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&receipt).map_err(|error| error.to_string())?
        );
        if exact_finite && q8_finite {
            Ok(())
        } else {
            Err("non_finite_output".into())
        }
    }
}

#[cfg(target_os = "linux")]
fn main() {
    if let Err(error) = linux_probe::run() {
        eprintln!("q4_q8_flash_next_projection_probe_failed={error}");
        std::process::exit(1);
    }
}

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("q4_q8_flash_next_projection_probe requires Linux CUDA");
}
