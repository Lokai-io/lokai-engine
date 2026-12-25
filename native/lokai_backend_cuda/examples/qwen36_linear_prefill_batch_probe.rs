#[cfg(target_os = "linux")]
mod linux_probe {
    use libloading::Library;
    use lokai_backend_cuda::qwen35_linear_attention_runtime::{
        launch_linear_attention_prefill_batch, launch_linear_attention_rows,
        Qwen35LinearAttentionPrefillBatchRequest, Qwen35LinearAttentionRowsRequest,
    };
    use lokai_backend_cuda::qwen35_shared_kernel_module_runtime::bind_qwen35_linear_kernel_module;
    use serde_json::json;
    use std::ffi::c_void;
    use std::time::Instant;

    type CudaMalloc = unsafe extern "C" fn(*mut *mut c_void, usize) -> i32;
    type CudaFree = unsafe extern "C" fn(*mut c_void) -> i32;
    type CudaHostAlloc = unsafe extern "C" fn(*mut *mut c_void, usize, u32) -> i32;
    type CudaFreeHost = unsafe extern "C" fn(*mut c_void) -> i32;
    type CudaMemcpy = unsafe extern "C" fn(*mut c_void, *const c_void, usize, i32) -> i32;
    type CudaMemset = unsafe extern "C" fn(*mut c_void, i32, usize) -> i32;
    type CudaDeviceSynchronize = unsafe extern "C" fn() -> i32;

    struct CudaApi {
        _library: Library,
        malloc: CudaMalloc,
        free: CudaFree,
        host_alloc: CudaHostAlloc,
        free_host: CudaFreeHost,
        memcpy: CudaMemcpy,
        memset: CudaMemset,
        synchronize: CudaDeviceSynchronize,
    }

    impl CudaApi {
        fn load() -> Result<Self, String> {
            let library = ["libcudart.so.12", "libcudart.so"]
                .iter()
                .find_map(|name| unsafe { Library::new(name).ok() })
                .ok_or_else(|| "cuda_runtime_library_not_found".to_string())?;
            unsafe {
                let malloc = *library
                    .get::<CudaMalloc>(b"cudaMalloc\0")
                    .map_err(|error| format!("cudaMalloc:{error}"))?;
                let free = *library
                    .get::<CudaFree>(b"cudaFree\0")
                    .map_err(|error| format!("cudaFree:{error}"))?;
                let host_alloc = *library
                    .get::<CudaHostAlloc>(b"cudaHostAlloc\0")
                    .map_err(|error| format!("cudaHostAlloc:{error}"))?;
                let free_host = *library
                    .get::<CudaFreeHost>(b"cudaFreeHost\0")
                    .map_err(|error| format!("cudaFreeHost:{error}"))?;
                let memcpy = *library
                    .get::<CudaMemcpy>(b"cudaMemcpy\0")
                    .map_err(|error| format!("cudaMemcpy:{error}"))?;
                let memset = *library
                    .get::<CudaMemset>(b"cudaMemset\0")
                    .map_err(|error| format!("cudaMemset:{error}"))?;
                let synchronize = *library
                    .get::<CudaDeviceSynchronize>(b"cudaDeviceSynchronize\0")
                    .map_err(|error| format!("cudaDeviceSynchronize:{error}"))?;
                Ok(Self {
                    _library: library,
                    malloc,
                    free,
                    host_alloc,
                    free_host,
                    memcpy,
                    memset,
                    synchronize,
                })
            }
        }

        fn check(status: i32, label: &str) -> Result<(), String> {
            if status == 0 {
                Ok(())
            } else {
                Err(format!("{label}:cuda_status={status}"))
            }
        }
    }

    struct DeviceBuffer<'a> {
        api: &'a CudaApi,
        ptr: *mut c_void,
        bytes: usize,
    }

    impl<'a> DeviceBuffer<'a> {
        fn new(api: &'a CudaApi, bytes: usize, label: &str) -> Result<Self, String> {
            if bytes == 0 {
                return Err(format!("{label}:zero_byte_allocation"));
            }
            let mut ptr = std::ptr::null_mut();
            CudaApi::check(unsafe { (api.malloc)(&mut ptr, bytes) }, label)?;
            Ok(Self { api, ptr, bytes })
        }

        fn from_slice<T: Copy>(
            api: &'a CudaApi,
            values: &[T],
            label: &str,
        ) -> Result<Self, String> {
            let bytes = values
                .len()
                .checked_mul(std::mem::size_of::<T>())
                .ok_or_else(|| format!("{label}:byte_overflow"))?;
            let buffer = Self::new(api, bytes, label)?;
            CudaApi::check(
                unsafe { (api.memcpy)(buffer.ptr, values.as_ptr().cast::<c_void>(), bytes, 1) },
                &format!("{label}:h2d"),
            )?;
            Ok(buffer)
        }

        fn zero(&self, label: &str) -> Result<(), String> {
            CudaApi::check(unsafe { (self.api.memset)(self.ptr, 0, self.bytes) }, label)
        }

        fn to_vec_f32(&self, values: usize, label: &str) -> Result<Vec<f32>, String> {
            let bytes = values
                .checked_mul(std::mem::size_of::<f32>())
                .ok_or_else(|| format!("{label}:byte_overflow"))?;
            if bytes > self.bytes {
                return Err(format!("{label}:copy_exceeds_allocation"));
            }
            let mut output = vec![0.0f32; values];
            CudaApi::check(
                unsafe {
                    (self.api.memcpy)(
                        output.as_mut_ptr().cast::<c_void>(),
                        self.ptr.cast_const(),
                        bytes,
                        2,
                    )
                },
                &format!("{label}:d2h"),
            )?;
            Ok(output)
        }

        fn to_vec_f32_uninitialized(&self, values: usize, label: &str) -> Result<Vec<f32>, String> {
            let bytes = values
                .checked_mul(std::mem::size_of::<f32>())
                .ok_or_else(|| format!("{label}:byte_overflow"))?;
            if bytes > self.bytes {
                return Err(format!("{label}:copy_exceeds_allocation"));
            }
            let mut output = Vec::<f32>::with_capacity(values);
            CudaApi::check(
                unsafe {
                    (self.api.memcpy)(
                        output.as_mut_ptr().cast::<c_void>(),
                        self.ptr.cast_const(),
                        bytes,
                        2,
                    )
                },
                &format!("{label}:d2h"),
            )?;
            // Synchronous cudaMemcpy initialized every element before the vector is exposed.
            unsafe { output.set_len(values) };
            Ok(output)
        }

        fn address(&self) -> u64 {
            self.ptr as usize as u64
        }

        fn address_f32_offset(&self, values: usize) -> u64 {
            (unsafe { self.ptr.cast::<f32>().add(values) }) as usize as u64
        }
    }

    impl Drop for DeviceBuffer<'_> {
        fn drop(&mut self) {
            let _ = unsafe { (self.api.free)(self.ptr) };
        }
    }

    struct PinnedHostBuffer<'a> {
        api: &'a CudaApi,
        ptr: *mut c_void,
        bytes: usize,
    }

    impl<'a> PinnedHostBuffer<'a> {
        fn new(api: &'a CudaApi, bytes: usize, label: &str) -> Result<Self, String> {
            if bytes == 0 {
                return Err(format!("{label}:zero_byte_pinned_allocation"));
            }
            let mut ptr = std::ptr::null_mut();
            CudaApi::check(unsafe { (api.host_alloc)(&mut ptr, bytes, 0) }, label)?;
            Ok(Self { api, ptr, bytes })
        }

        fn read_f32(
            &self,
            source: &DeviceBuffer<'_>,
            values: usize,
            label: &str,
        ) -> Result<Vec<f32>, String> {
            let bytes = values
                .checked_mul(std::mem::size_of::<f32>())
                .ok_or_else(|| format!("{label}:byte_overflow"))?;
            if bytes > self.bytes || bytes > source.bytes {
                return Err(format!("{label}:copy_exceeds_allocation"));
            }
            CudaApi::check(
                unsafe { (self.api.memcpy)(self.ptr, source.ptr.cast_const(), bytes, 2) },
                &format!("{label}:d2h"),
            )?;
            let mut output = vec![0.0f32; values];
            unsafe {
                std::ptr::copy_nonoverlapping(self.ptr.cast::<f32>(), output.as_mut_ptr(), values);
            }
            Ok(output)
        }
    }

    impl Drop for PinnedHostBuffer<'_> {
        fn drop(&mut self) {
            let _ = unsafe { (self.api.free_host)(self.ptr) };
        }
    }

    fn deterministic_values(len: usize, scale: f32, phase: usize) -> Vec<f32> {
        (0..len)
            .map(|index| {
                let mixed = index
                    .wrapping_mul(1_103_515_245)
                    .wrapping_add(12_345 + phase * 97);
                let centered = ((mixed >> 8) & 0xffff) as f32 / 32_767.5 - 1.0;
                centered * scale
            })
            .collect()
    }

    fn compare_exact(lhs: &[f32], rhs: &[f32]) -> serde_json::Value {
        let mut mismatches = 0usize;
        let mut first_mismatch = None;
        let mut max_abs_diff = 0.0f32;
        for (index, (left, right)) in lhs.iter().zip(rhs).enumerate() {
            if left.to_bits() != right.to_bits() {
                mismatches += 1;
                if first_mismatch.is_none() {
                    first_mismatch = Some(index);
                }
                max_abs_diff = max_abs_diff.max((left - right).abs());
            }
        }
        json!({
            "bitwise_exact": mismatches == 0 && lhs.len() == rhs.len(),
            "mismatches": mismatches,
            "first_mismatch": first_mismatch,
            "max_abs_diff": max_abs_diff,
            "values": lhs.len(),
        })
    }

    pub fn run() -> Result<(), String> {
        let sequences = std::env::var("LOKAI_PREFILL_BATCH_PROBE_SEQUENCES")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(64);
        let rows_per_sequence = std::env::var("LOKAI_PREFILL_BATCH_PROBE_ROWS")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(12);
        let repeats = std::env::var("LOKAI_PREFILL_BATCH_PROBE_REPEATS")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(5);
        if sequences == 0 || rows_per_sequence == 0 || repeats == 0 || sequences > 65_535 {
            return Err("invalid_probe_shape".into());
        }
        let architecture = std::env::var("LOKAI_PREFILL_BATCH_PROBE_ARCH")
            .unwrap_or_else(|_| "compute_86".to_owned());
        let num_k_heads = 16usize;
        let num_v_heads = 48usize;
        let head_k_dim = 128usize;
        let head_v_dim = 128usize;
        let conv_kernel = 4usize;
        let tail_rows = conv_kernel - 1;
        let key_dim = num_k_heads * head_k_dim;
        let value_dim = num_v_heads * head_v_dim;
        let qkv_dim = 2 * key_dim + value_dim;
        let total_rows = sequences * rows_per_sequence;
        let state_values_per_sequence = num_v_heads * head_k_dim * head_v_dim;
        let state_values = sequences * state_values_per_sequence;
        let tail_values_per_sequence = tail_rows * qkv_dim;
        let tail_values = sequences * tail_values_per_sequence;
        let output_values = total_rows * value_dim;

        let row_offsets: Vec<u64> = (0..sequences)
            .map(|sequence| (sequence * rows_per_sequence) as u64)
            .collect();
        let row_lengths = vec![rows_per_sequence as u64; sequences];
        let qkv = deterministic_values(total_rows * qkv_dim, 0.025, 1);
        let z = deterministic_values(output_values, 0.1, 2);
        let alpha = deterministic_values(total_rows * num_v_heads, 0.1, 3);
        let beta = deterministic_values(total_rows * num_v_heads, 0.1, 4);
        let conv = deterministic_values(qkv_dim * conv_kernel, 0.05, 5);
        let a_log = deterministic_values(num_v_heads, 0.1, 6);
        let dt_bias = deterministic_values(num_v_heads, 0.1, 7);
        let linear_norm = deterministic_values(head_v_dim, 0.1, 8)
            .into_iter()
            .map(|value| value + 1.0)
            .collect::<Vec<_>>();

        let api = CudaApi::load()?;
        CudaApi::check(
            unsafe { (api.free)(std::ptr::null_mut()) },
            "cuda_context_initialize",
        )?;
        let kernels = bind_qwen35_linear_kernel_module(&architecture)?;
        let handles = kernels.handles();
        let qkv_dev = DeviceBuffer::from_slice(&api, &qkv, "qkv")?;
        let z_dev = DeviceBuffer::from_slice(&api, &z, "z")?;
        let alpha_dev = DeviceBuffer::from_slice(&api, &alpha, "alpha")?;
        let beta_dev = DeviceBuffer::from_slice(&api, &beta, "beta")?;
        let offsets_dev = DeviceBuffer::from_slice(&api, &row_offsets, "row_offsets")?;
        let lengths_dev = DeviceBuffer::from_slice(&api, &row_lengths, "row_lengths")?;
        let conv_dev = DeviceBuffer::from_slice(&api, &conv, "conv")?;
        let a_log_dev = DeviceBuffer::from_slice(&api, &a_log, "a_log")?;
        let dt_bias_dev = DeviceBuffer::from_slice(&api, &dt_bias, "dt_bias")?;
        let linear_norm_dev = DeviceBuffer::from_slice(&api, &linear_norm, "linear_norm")?;

        let qkv_batch = DeviceBuffer::new(&api, qkv.len() * 4, "qkv_batch")?;
        let tail_batch = DeviceBuffer::new(&api, tail_values * 4, "tail_batch")?;
        let state_batch = DeviceBuffer::new(&api, state_values * 4, "state_batch")?;
        let output_batch = DeviceBuffer::new(&api, output_values * 4, "output_batch")?;
        let qkv_serial = DeviceBuffer::new(&api, qkv.len() * 4, "qkv_serial")?;
        let tail_serial = DeviceBuffer::new(&api, tail_values * 4, "tail_serial")?;
        let state_serial = DeviceBuffer::new(&api, state_values * 4, "state_serial")?;
        let output_serial = DeviceBuffer::new(&api, output_values * 4, "output_serial")?;

        let clear_batch = || -> Result<(), String> {
            qkv_batch.zero("qkv_batch:zero")?;
            tail_batch.zero("tail_batch:zero")?;
            state_batch.zero("state_batch:zero")?;
            output_batch.zero("output_batch:zero")?;
            Ok(())
        };
        let clear_serial = || -> Result<(), String> {
            qkv_serial.zero("qkv_serial:zero")?;
            tail_serial.zero("tail_serial:zero")?;
            state_serial.zero("state_serial:zero")?;
            output_serial.zero("output_serial:zero")?;
            Ok(())
        };
        let launch_batch = || -> Result<(), String> {
            launch_linear_attention_prefill_batch(Qwen35LinearAttentionPrefillBatchRequest {
                conv_silu_qk_norm_sequence_rows_function_handle: handles
                    .conv_silu_qk_norm_sequence_rows
                    as usize,
                recurrent_sequence_rows_function_handle: handles.recurrent_sequence_rows as usize,
                qkv_input_device_address: qkv_dev.address(),
                qkv_output_device_address: qkv_batch.address(),
                z_device_address: z_dev.address(),
                alpha_device_address: alpha_dev.address(),
                beta_device_address: beta_dev.address(),
                row_offsets_device_address: offsets_dev.address(),
                row_lengths_device_address: lengths_dev.address(),
                conv_tail_device_address: tail_batch.address(),
                recurrent_state_device_address: state_batch.address(),
                conv_device_address: conv_dev.address(),
                a_state_device_address: a_log_dev.address(),
                dt_bias_device_address: dt_bias_dev.address(),
                linear_norm_device_address: linear_norm_dev.address(),
                output_device_address: output_batch.address(),
                total_rows,
                sequences,
                qkv_dim,
                num_k_heads,
                num_v_heads,
                head_k_dim,
                head_v_dim,
                conv_kernel,
                tail_rows,
                direct_ssm_a: false,
                kv_head_modulo_mapping: false,
                recurrent_numeric_policy: 1,
                conv_silu_numeric_policy: 1,
                epsilon: 1.0e-6,
                stream_address: 0,
                label: "qwen36_linear_prefill_batch_probe",
            })
            .map_err(|error| format!("batch_launch:{error:?}"))?;
            CudaApi::check(unsafe { (api.synchronize)() }, "batch_synchronize")
        };
        let launch_serial = || -> Result<(), String> {
            for sequence in 0..sequences {
                let row_offset = sequence * rows_per_sequence;
                launch_linear_attention_rows(Qwen35LinearAttentionRowsRequest {
                    conv_silu_qk_norm_rows_function_handle: handles.conv_silu_qk_norm_rows as usize,
                    recurrent_rows_function_handle: handles.recurrent_rows as usize,
                    qkv_input_device_address: qkv_dev.address_f32_offset(row_offset * qkv_dim),
                    qkv_output_device_address: qkv_serial.address_f32_offset(row_offset * qkv_dim),
                    z_device_address: z_dev.address_f32_offset(row_offset * value_dim),
                    alpha_device_address: alpha_dev.address_f32_offset(row_offset * num_v_heads),
                    beta_device_address: beta_dev.address_f32_offset(row_offset * num_v_heads),
                    conv_tail_device_address: tail_serial
                        .address_f32_offset(sequence * tail_values_per_sequence),
                    recurrent_state_device_address: state_serial
                        .address_f32_offset(sequence * state_values_per_sequence),
                    conv_device_address: conv_dev.address(),
                    a_state_device_address: a_log_dev.address(),
                    dt_bias_device_address: dt_bias_dev.address(),
                    linear_norm_device_address: linear_norm_dev.address(),
                    output_device_address: output_serial.address_f32_offset(row_offset * value_dim),
                    rows: rows_per_sequence,
                    qkv_dim,
                    num_k_heads,
                    num_v_heads,
                    head_k_dim,
                    head_v_dim,
                    conv_kernel,
                    tail_rows,
                    direct_ssm_a: false,
                    fast_silu: false,
                    kv_head_modulo_mapping: false,
                    layer_index: None,
                    parallel_state: false,
                    tiled_recurrent_output: false,
                    recurrent_numeric_policy: 1,
                    conv_silu_numeric_policy: 1,
                    epsilon: 1.0e-6,
                    stream_address: 0,
                    label: "qwen36_linear_prefill_serial_probe",
                })
                .map_err(|error| format!("serial_launch:{sequence}:{error:?}"))?;
            }
            CudaApi::check(unsafe { (api.synchronize)() }, "serial_synchronize")
        };

        clear_batch()?;
        launch_batch()?;
        clear_serial()?;
        launch_serial()?;
        let batch_output = output_batch.to_vec_f32(output_values, "batch_output")?;
        let serial_output = output_serial.to_vec_f32(output_values, "serial_output")?;
        let batch_state = state_batch.to_vec_f32(state_values, "batch_state")?;
        let serial_state = state_serial.to_vec_f32(state_values, "serial_state")?;
        let batch_tail = tail_batch.to_vec_f32(tail_values, "batch_tail")?;
        let serial_tail = tail_serial.to_vec_f32(tail_values, "serial_tail")?;

        let pinned_state = PinnedHostBuffer::new(&api, state_values * 4, "pinned_state")?;
        let pinned_state_values =
            pinned_state.read_f32(&state_batch, state_values, "pinned_state_read")?;
        let pinned_state_exactness = compare_exact(&batch_state, &pinned_state_values);
        let uninitialized_state_values =
            state_batch.to_vec_f32_uninitialized(state_values, "uninitialized_state_read")?;
        let uninitialized_state_exactness =
            compare_exact(&batch_state, &uninitialized_state_values);
        let mut pageable_state_read_ms = Vec::with_capacity(repeats);
        let mut uninitialized_state_read_ms = Vec::with_capacity(repeats);
        let mut pinned_state_read_ms = Vec::with_capacity(repeats);
        for sample in 0..repeats {
            let read_zeroed = || -> Result<f64, String> {
                let started = Instant::now();
                let values = state_batch.to_vec_f32(state_values, "pageable_state_timing")?;
                let elapsed = started.elapsed().as_secs_f64() * 1000.0;
                std::hint::black_box(values);
                Ok(elapsed)
            };
            let read_uninitialized = || -> Result<f64, String> {
                let started = Instant::now();
                let values = state_batch
                    .to_vec_f32_uninitialized(state_values, "uninitialized_state_timing")?;
                let elapsed = started.elapsed().as_secs_f64() * 1000.0;
                std::hint::black_box(values);
                Ok(elapsed)
            };
            if sample % 2 == 0 {
                uninitialized_state_read_ms.push(read_uninitialized()?);
                pageable_state_read_ms.push(read_zeroed()?);
            } else {
                pageable_state_read_ms.push(read_zeroed()?);
                uninitialized_state_read_ms.push(read_uninitialized()?);
            }

            let started = Instant::now();
            let values =
                pinned_state.read_f32(&state_batch, state_values, "pinned_state_timing")?;
            pinned_state_read_ms.push(started.elapsed().as_secs_f64() * 1000.0);
            std::hint::black_box(values);
        }

        let mut batch_ms = Vec::with_capacity(repeats);
        let mut serial_ms = Vec::with_capacity(repeats);
        for _ in 0..repeats {
            clear_batch()?;
            let started = Instant::now();
            launch_batch()?;
            batch_ms.push(started.elapsed().as_secs_f64() * 1000.0);
            clear_serial()?;
            let started = Instant::now();
            launch_serial()?;
            serial_ms.push(started.elapsed().as_secs_f64() * 1000.0);
        }
        let average = |values: &[f64]| values.iter().sum::<f64>() / values.len() as f64;
        let batch_average = average(&batch_ms);
        let serial_average = average(&serial_ms);
        let pageable_state_read_average = average(&pageable_state_read_ms);
        let uninitialized_state_read_average = average(&uninitialized_state_read_ms);
        let pinned_state_read_average = average(&pinned_state_read_ms);
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "schema_version": "lokai.qwen36_linear_prefill_batch_probe.v1",
                "architecture": architecture,
                "shape": {
                    "sequences": sequences,
                    "rows_per_sequence": rows_per_sequence,
                    "total_rows": total_rows,
                    "qkv_dim": qkv_dim,
                    "value_dim": value_dim,
                    "state_bytes": state_values * 4,
                },
                "exactness": {
                    "output": compare_exact(&batch_output, &serial_output),
                    "state": compare_exact(&batch_state, &serial_state),
                    "uninitialized_state": uninitialized_state_exactness,
                    "pinned_state": pinned_state_exactness,
                    "conv_tail": compare_exact(&batch_tail, &serial_tail),
                },
                "timing_ms": {
                    "batch_samples": batch_ms,
                    "serial_samples": serial_ms,
                    "batch_average": batch_average,
                    "serial_average": serial_average,
                    "speedup": serial_average / batch_average,
                    "launches_batch": 2,
                    "launches_serial": sequences * 2,
                },
                "state_readback_timing_ms": {
                    "pageable_samples": pageable_state_read_ms,
                    "uninitialized_samples": uninitialized_state_read_ms,
                    "pinned_samples": pinned_state_read_ms,
                    "pageable_average": pageable_state_read_average,
                    "uninitialized_average": uninitialized_state_read_average,
                    "pinned_average": pinned_state_read_average,
                    "uninitialized_speedup": pageable_state_read_average / uninitialized_state_read_average,
                    "pinned_speedup": pageable_state_read_average / pinned_state_read_average,
                },
            }))
            .map_err(|error| error.to_string())?
        );
        Ok(())
    }
}

#[cfg(target_os = "linux")]
fn main() {
    if let Err(error) = linux_probe::run() {
        eprintln!("{error}");
        std::process::exit(1);
    }
}

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("qwen36_linear_prefill_batch_probe requires Linux CUDA");
    std::process::exit(2);
}
