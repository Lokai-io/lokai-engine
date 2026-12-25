#[cfg(target_os = "linux")]
mod linux {
    use libloading::Library;
    use lokai_backend_cuda::bf16_projection_runtime::{
        CudaBf16ProjectionRequest, CudaBf16ProjectionSession,
        CudaBf16StridedBatchedProjectionRequest,
    };
    use lokai_backend_cuda::cuda_nvrtc_module::{
        bind_bundled_cuda_module, source_identity, CudaNvrtcMathMode, CudaNvrtcModule,
    };
    use lokai_backend_cuda::cuda_session_stream::CudaSessionStream;
    use serde_json::json;
    use std::ffi::c_void;
    use std::mem::size_of_val;
    use std::time::Instant;

    const ROWS: usize = 11_969;
    const TILE_ROWS: usize = 256;
    const HEADS: usize = 24;
    const KV_HEADS: usize = 4;
    const HEAD_DIM: usize = 256;
    const ROPE_DIM: usize = 64;
    const GROUP_HEADS: usize = 2;
    const THREADS: usize = 256;
    const QUERY_WIDTH: usize = HEADS * HEAD_DIM * 2;
    const VALUE_WIDTH: usize = HEADS * HEAD_DIM;
    const KV_WIDTH: usize = KV_HEADS * HEAD_DIM;
    const CONTROL_LABEL: &str = "qwen35_gqa2_f32_kv_probe_v1";
    const CANDIDATE_LABEL: &str = "qwen35_gqa2_bf16_kv_probe_v1";
    const FAST_MATH_LABEL: &str = "qwen35_gqa2_f32_fast_math_probe_v1";
    const WARP8_SOURCE: &str =
        include_str!("../../experiments/qwen3_5_full_attention_segmented_online_warp8.cu");
    const WARP24_SOURCE: &str =
        include_str!("../../kernels/qwen3_5_full_attention_segmented_online_warp24.cu");
    const GQA_SOURCE: &str =
        include_str!("../../experiments/qwen3_5_full_attention_segmented_online_gqa.cu");
    const TILED_GEMM_SOURCE: &str =
        include_str!("../../experiments/qwen3_5_full_attention_tiled_bf16_gemm_probe.cu");
    const BATCHED_DECODE_SOURCE: &str =
        include_str!("../../experiments/qwen3_5_full_attention_decode_batched_bf16_gemm.cu");
    const FUNCTION: &str = "lokai_qwen35_full_attention_rows_segmented_gqa2_f32";
    const DECODE_CONTROL_FUNCTION: &str =
        "lokai_qwen35_full_attention_rows_segmented_warp24_max_shortcut_f32";
    const TILED_PREPARE_Q: &str = "lokai_qwen35_tiled_prepare_q_bf16";
    const TILED_PACK_K_V: &str = "lokai_qwen35_tiled_pack_k_v_bf16";
    const TILED_SOFTMAX: &str = "lokai_qwen35_tiled_causal_softmax_bf16";
    const TILED_GATE_SCATTER: &str = "lokai_qwen35_tiled_gate_scatter_f32";
    const BATCHED_PREPARE_Q: &str = "lokai_qwen35_decode_prepare_q_bf16_all";
    const BATCHED_PACK_K_V: &str = "lokai_qwen35_decode_pack_k_v_bf16_all";
    const BATCHED_PACK_K_V_NATURAL: &str = "lokai_qwen35_decode_pack_k_v_bf16_natural_all";
    const BATCHED_APPEND_K_V_NATURAL: &str = "lokai_qwen35_decode_append_k_v_bf16_natural_all";
    const BATCHED_SOFTMAX: &str = "lokai_qwen35_decode_softmax_bf16_all";
    const BATCHED_GATE_SCATTER: &str = "lokai_qwen35_decode_gate_scatter_f32_all";

    type CudaMalloc = unsafe extern "C" fn(*mut *mut c_void, usize) -> i32;
    type CudaFree = unsafe extern "C" fn(*mut c_void) -> i32;
    type CudaMemcpy = unsafe extern "C" fn(*mut c_void, *const c_void, usize, i32) -> i32;

    struct DeviceBuffer {
        pointer: *mut c_void,
        bytes: usize,
        free: CudaFree,
    }

    impl Drop for DeviceBuffer {
        fn drop(&mut self) {
            unsafe {
                let _ = (self.free)(self.pointer);
            }
        }
    }

    struct CudaRuntime {
        _library: Library,
        malloc: CudaMalloc,
        free: CudaFree,
        memcpy: CudaMemcpy,
    }

    impl CudaRuntime {
        fn load() -> Result<Self, String> {
            let library = unsafe { Library::new("libcudart.so.12") }
                .or_else(|_| unsafe { Library::new("libcudart.so") })
                .map_err(|error| error.to_string())?;
            let malloc = unsafe {
                *library
                    .get::<CudaMalloc>(b"cudaMalloc\0")
                    .map_err(|error| error.to_string())?
            };
            let free = unsafe {
                *library
                    .get::<CudaFree>(b"cudaFree\0")
                    .map_err(|error| error.to_string())?
            };
            let memcpy = unsafe {
                *library
                    .get::<CudaMemcpy>(b"cudaMemcpy\0")
                    .map_err(|error| error.to_string())?
            };
            Ok(Self {
                _library: library,
                malloc,
                free,
                memcpy,
            })
        }

        fn allocate(&self, bytes: usize) -> Result<DeviceBuffer, String> {
            let mut pointer = std::ptr::null_mut();
            let status = unsafe { (self.malloc)(&mut pointer, bytes) };
            if status != 0 || pointer.is_null() {
                return Err(format!("cudaMalloc:{status}:{bytes}"));
            }
            Ok(DeviceBuffer {
                pointer,
                bytes,
                free: self.free,
            })
        }

        fn allocate_f32(&self, values: usize) -> Result<DeviceBuffer, String> {
            self.allocate(values.checked_mul(4).ok_or("f32 allocation overflow")?)
        }

        fn upload<T>(&self, source: &[T]) -> Result<DeviceBuffer, String> {
            let bytes = size_of_val(source);
            let buffer = self.allocate(bytes)?;
            let status = unsafe { (self.memcpy)(buffer.pointer, source.as_ptr().cast(), bytes, 1) };
            if status != 0 {
                return Err(format!("cudaMemcpyH2D:{status}:{bytes}"));
            }
            Ok(buffer)
        }

        fn download_f32(&self, source: &DeviceBuffer, values: usize) -> Result<Vec<f32>, String> {
            let bytes = values
                .checked_mul(4)
                .filter(|bytes| *bytes <= source.bytes)
                .ok_or("f32 download overflow")?;
            let mut output = vec![0.0f32; values];
            let status =
                unsafe { (self.memcpy)(output.as_mut_ptr().cast(), source.pointer, bytes, 2) };
            if status != 0 {
                return Err(format!("cudaMemcpyD2H:{status}:{bytes}"));
            }
            Ok(output)
        }
    }

    fn combined_source() -> String {
        format!(
            "{WARP8_SOURCE}\n#define LOKAI_SEGMENTED_GQA_GROUPED_ONLY 1\n{GQA_SOURCE}\n#undef LOKAI_SEGMENTED_GQA_GROUPED_ONLY\n{WARP24_SOURCE}\n"
        )
    }

    fn bf16_cache_source(control: &str) -> Result<String, String> {
        let replacements = [
            ("const float* k_cache", "const unsigned short* k_cache"),
            ("const float* v_cache", "const unsigned short* v_cache"),
            (
                "float key = k_cache[k_base + dim];",
                "float key = lokai_probe_bf16_to_f32(k_cache[k_base + dim]);",
            ),
            (
                "float source_value = v_cache[v_base + dim];",
                "float source_value = lokai_probe_bf16_to_f32(v_cache[v_base + dim]);",
            ),
        ];
        let mut candidate = control.to_owned();
        for (needle, replacement) in replacements {
            let matches = candidate.matches(needle).count();
            if matches == 0 {
                return Err(format!("bf16 source transform missing:{needle}"));
            }
            candidate = candidate.replace(needle, replacement);
        }
        Ok(format!(
            "__device__ __forceinline__ float lokai_probe_bf16_to_f32(unsigned short value) {{\n    return __uint_as_float(((unsigned int)value) << 16U);\n}}\n{candidate}"
        ))
    }

    fn f32_to_bf16_rne(value: f32) -> u16 {
        let bits = value.to_bits();
        let rounding_bias = 0x7fff + ((bits >> 16) & 1);
        (bits.wrapping_add(rounding_bias) >> 16) as u16
    }

    fn patterned(length: usize, scale: f32, modulus: usize, offset: usize) -> Vec<f32> {
        (0..length)
            .map(|index| {
                let centered =
                    ((index.wrapping_mul(17) + offset) % modulus) as i32 - (modulus as i32 / 2);
                centered as f32 * scale
            })
            .collect()
    }

    struct SweepBuffers {
        projected_q: DeviceBuffer,
        q_norm: DeviceBuffer,
        k_f32: DeviceBuffer,
        v_f32: DeviceBuffer,
        k_bf16: DeviceBuffer,
        v_bf16: DeviceBuffer,
        control_output: DeviceBuffer,
        candidate_output: DeviceBuffer,
        fast_math_output: DeviceBuffer,
        tensor_q: DeviceBuffer,
        tensor_k: DeviceBuffer,
        tensor_scores: DeviceBuffer,
        tiled_v_transposed: DeviceBuffer,
        tiled_probabilities: DeviceBuffer,
        tiled_group_output: DeviceBuffer,
        tiled_output: DeviceBuffer,
        batched_query: DeviceBuffer,
        batched_k: DeviceBuffer,
        batched_v_transposed: DeviceBuffer,
        batched_scores: DeviceBuffer,
        batched_probabilities: DeviceBuffer,
        batched_group_output: DeviceBuffer,
        batched_output: DeviceBuffer,
        natural_k: DeviceBuffer,
        natural_v: DeviceBuffer,
        natural_output: DeviceBuffer,
    }

    impl SweepBuffers {
        fn create(cuda: &CudaRuntime) -> Result<Self, String> {
            let projected_q = patterned(TILE_ROWS * QUERY_WIDTH, 0.0004, 257, 11);
            let q_norm = (0..HEAD_DIM)
                .map(|index| 0.98 + (index % 17) as f32 * 0.0025)
                .collect::<Vec<_>>();
            let k = patterned(ROWS * KV_WIDTH, 0.0005, 251, 23);
            let v = patterned(ROWS * KV_WIDTH, 0.0007, 241, 37);
            let k_bf16 = k.iter().copied().map(f32_to_bf16_rne).collect::<Vec<_>>();
            let v_bf16 = v.iter().copied().map(f32_to_bf16_rne).collect::<Vec<_>>();
            let tensor_query_rows = TILE_ROWS * (HEADS / KV_HEADS);
            let tensor_q = patterned(tensor_query_rows * HEAD_DIM, 0.0004, 257, 41)
                .into_iter()
                .map(f32_to_bf16_rne)
                .collect::<Vec<_>>();
            let tensor_k = patterned(ROWS * HEAD_DIM, 0.0005, 251, 53)
                .into_iter()
                .map(f32_to_bf16_rne)
                .collect::<Vec<_>>();
            Ok(Self {
                projected_q: cuda.upload(&projected_q)?,
                q_norm: cuda.upload(&q_norm)?,
                k_f32: cuda.upload(&k)?,
                v_f32: cuda.upload(&v)?,
                k_bf16: cuda.upload(&k_bf16)?,
                v_bf16: cuda.upload(&v_bf16)?,
                control_output: cuda.allocate_f32(TILE_ROWS * VALUE_WIDTH)?,
                candidate_output: cuda.allocate_f32(TILE_ROWS * VALUE_WIDTH)?,
                fast_math_output: cuda.allocate_f32(TILE_ROWS * VALUE_WIDTH)?,
                tensor_q: cuda.upload(&tensor_q)?,
                tensor_k: cuda.upload(&tensor_k)?,
                tensor_scores: cuda.allocate_f32(tensor_query_rows * ROWS)?,
                tiled_v_transposed: cuda.allocate(ROWS * HEAD_DIM * 2)?,
                tiled_probabilities: cuda.allocate(tensor_query_rows * ROWS * 2)?,
                tiled_group_output: cuda.allocate_f32(tensor_query_rows * HEAD_DIM)?,
                tiled_output: cuda.allocate_f32(TILE_ROWS * VALUE_WIDTH)?,
                batched_query: cuda.allocate(HEADS * HEAD_DIM * 2)?,
                batched_k: cuda.allocate(KV_HEADS * ROWS * HEAD_DIM * 2)?,
                batched_v_transposed: cuda.allocate(KV_HEADS * ROWS * HEAD_DIM * 2)?,
                batched_scores: cuda.allocate_f32(HEADS * ROWS)?,
                batched_probabilities: cuda.allocate(HEADS * ROWS * 2)?,
                batched_group_output: cuda.allocate_f32(VALUE_WIDTH)?,
                batched_output: cuda.allocate_f32(VALUE_WIDTH)?,
                natural_k: cuda.allocate(KV_HEADS * ROWS * HEAD_DIM * 2)?,
                natural_v: cuda.allocate(KV_HEADS * ROWS * HEAD_DIM * 2)?,
                natural_output: cuda.allocate_f32(VALUE_WIDTH)?,
            })
        }
    }

    struct SweepRequest<'a> {
        module: &'a CudaNvrtcModule,
        function: usize,
        projected_q: &'a DeviceBuffer,
        q_norm: &'a DeviceBuffer,
        k_cache: &'a DeviceBuffer,
        v_cache: &'a DeviceBuffer,
        output: &'a DeviceBuffer,
        stream_address: u64,
        label: &'a str,
    }

    fn run_sweep(stream: &CudaSessionStream, request: SweepRequest<'_>) -> Result<f64, String> {
        let started = Instant::now();
        for tile_start in (0..ROWS).step_by(TILE_ROWS) {
            let tile_rows = (ROWS - tile_start).min(TILE_ROWS);
            let mut projected_q = request.projected_q.pointer;
            let mut canonical_q = request.projected_q.pointer;
            let mut q_norm = request.q_norm.pointer;
            let mut k_cache = request.k_cache.pointer;
            let mut v_cache = request.v_cache.pointer;
            let mut output = request.output.pointer;
            let mut cache_rows_before = tile_start as u64;
            let mut rows = tile_rows as u64;
            let mut heads = HEADS as u64;
            let mut kv_heads = KV_HEADS as u64;
            let mut head_dim = HEAD_DIM as u64;
            let mut rope_dim = ROPE_DIM as u64;
            let mut rope_theta = 10_000_000.0f32;
            let mut epsilon = 1.0e-6f32;
            let mut numeric_policy = 0u32;
            let mut arguments = [
                (&mut projected_q as *mut *mut c_void).cast::<c_void>(),
                (&mut canonical_q as *mut *mut c_void).cast::<c_void>(),
                (&mut q_norm as *mut *mut c_void).cast::<c_void>(),
                (&mut k_cache as *mut *mut c_void).cast::<c_void>(),
                (&mut v_cache as *mut *mut c_void).cast::<c_void>(),
                (&mut output as *mut *mut c_void).cast::<c_void>(),
                (&mut cache_rows_before as *mut u64).cast::<c_void>(),
                (&mut rows as *mut u64).cast::<c_void>(),
                (&mut heads as *mut u64).cast::<c_void>(),
                (&mut kv_heads as *mut u64).cast::<c_void>(),
                (&mut head_dim as *mut u64).cast::<c_void>(),
                (&mut rope_dim as *mut u64).cast::<c_void>(),
                (&mut rope_theta as *mut f32).cast::<c_void>(),
                (&mut epsilon as *mut f32).cast::<c_void>(),
                (&mut numeric_policy as *mut u32).cast::<c_void>(),
            ];
            let query_heads_per_kv = HEADS / KV_HEADS;
            let groups_per_kv = query_heads_per_kv.div_ceil(GROUP_HEADS);
            unsafe {
                request.module.launch_function(
                    request.function,
                    [(KV_HEADS * groups_per_kv) as u32, tile_rows as u32, 1],
                    [THREADS as u32, 1, 1],
                    0,
                    request.stream_address,
                    &mut arguments,
                )?;
            }
        }
        stream.synchronize(request.label)?;
        Ok(started.elapsed().as_secs_f64() * 1_000.0)
    }

    fn mean(values: &[f64]) -> f64 {
        values.iter().sum::<f64>() / values.len() as f64
    }

    fn run_tensor_qk_sweep(
        stream: &CudaSessionStream,
        session: &mut CudaBf16ProjectionSession,
        buffers: &SweepBuffers,
    ) -> Result<f64, String> {
        let query_heads_per_kv = HEADS / KV_HEADS;
        let started = Instant::now();
        for tile_start in (0..ROWS).step_by(TILE_ROWS) {
            let tile_rows = (ROWS - tile_start).min(TILE_ROWS);
            let query_rows = tile_rows * query_heads_per_kv;
            let prefix_rows = tile_start + tile_rows;
            for _ in 0..KV_HEADS {
                session.enqueue(CudaBf16ProjectionRequest {
                    input_bf16_device_address: buffers.tensor_q.pointer as usize as u64,
                    weight_bf16_device_address: buffers.tensor_k.pointer as usize as u64,
                    output_f32_device_address: buffers.tensor_scores.pointer as usize as u64,
                    rows: query_rows,
                    input_size: HEAD_DIM,
                    output_size: prefix_rows,
                })?;
            }
        }
        stream.synchronize("qwen35_gqa2_tensor_qk_sweep")?;
        Ok(started.elapsed().as_secs_f64() * 1_000.0)
    }

    #[derive(Clone, Copy)]
    struct TiledFunctions {
        prepare_q: usize,
        pack_k_v: usize,
        softmax: usize,
        gate_scatter: usize,
    }

    #[derive(Clone, Copy)]
    struct BatchedDecodeFunctions {
        prepare_q: usize,
        pack_k_v: usize,
        pack_k_v_natural: usize,
        append_k_v_natural: usize,
        softmax: usize,
        gate_scatter: usize,
    }

    fn run_tiled_attention_sweep(
        stream: &CudaSessionStream,
        module: &CudaNvrtcModule,
        functions: TiledFunctions,
        projection: &mut CudaBf16ProjectionSession,
        buffers: &SweepBuffers,
    ) -> Result<f64, String> {
        let query_heads = HEADS / KV_HEADS;
        let started = Instant::now();
        for tile_start in (0..ROWS).step_by(TILE_ROWS) {
            let tile_rows = (ROWS - tile_start).min(TILE_ROWS);
            let prefix_rows = tile_start + tile_rows;
            let query_rows = tile_rows * query_heads;
            for kv_head_value in 0..KV_HEADS {
                let mut projected_q = buffers.projected_q.pointer;
                let mut q_norm = buffers.q_norm.pointer;
                let mut query_bf16 = buffers.tensor_q.pointer;
                let mut cache_rows_before = tile_start as u64;
                let mut rows = tile_rows as u64;
                let mut heads = HEADS as u64;
                let mut kv_heads = KV_HEADS as u64;
                let mut kv_head = kv_head_value as u64;
                let mut head_dim = HEAD_DIM as u64;
                let mut rope_dim = ROPE_DIM as u64;
                let mut rope_theta = 10_000_000.0f32;
                let mut epsilon = 1.0e-6f32;
                let mut prepare_args = [
                    (&mut projected_q as *mut *mut c_void).cast::<c_void>(),
                    (&mut q_norm as *mut *mut c_void).cast::<c_void>(),
                    (&mut query_bf16 as *mut *mut c_void).cast::<c_void>(),
                    (&mut cache_rows_before as *mut u64).cast::<c_void>(),
                    (&mut rows as *mut u64).cast::<c_void>(),
                    (&mut heads as *mut u64).cast::<c_void>(),
                    (&mut kv_heads as *mut u64).cast::<c_void>(),
                    (&mut kv_head as *mut u64).cast::<c_void>(),
                    (&mut head_dim as *mut u64).cast::<c_void>(),
                    (&mut rope_dim as *mut u64).cast::<c_void>(),
                    (&mut rope_theta as *mut f32).cast::<c_void>(),
                    (&mut epsilon as *mut f32).cast::<c_void>(),
                ];
                unsafe {
                    module.launch_function(
                        functions.prepare_q,
                        [query_rows as u32, 1, 1],
                        [256, 1, 1],
                        0,
                        stream.address(),
                        &mut prepare_args,
                    )?;
                }

                let mut k_cache = buffers.k_f32.pointer;
                let mut v_cache = buffers.v_f32.pointer;
                let mut packed_k = buffers.tensor_k.pointer;
                let mut packed_v_transposed = buffers.tiled_v_transposed.pointer;
                let mut prefix_rows_u64 = prefix_rows as u64;
                let mut pack_args = [
                    (&mut k_cache as *mut *mut c_void).cast::<c_void>(),
                    (&mut v_cache as *mut *mut c_void).cast::<c_void>(),
                    (&mut packed_k as *mut *mut c_void).cast::<c_void>(),
                    (&mut packed_v_transposed as *mut *mut c_void).cast::<c_void>(),
                    (&mut prefix_rows_u64 as *mut u64).cast::<c_void>(),
                    (&mut kv_heads as *mut u64).cast::<c_void>(),
                    (&mut kv_head as *mut u64).cast::<c_void>(),
                    (&mut head_dim as *mut u64).cast::<c_void>(),
                ];
                unsafe {
                    module.launch_function(
                        functions.pack_k_v,
                        [prefix_rows as u32, 1, 1],
                        [256, 1, 1],
                        0,
                        stream.address(),
                        &mut pack_args,
                    )?;
                }

                projection.enqueue(CudaBf16ProjectionRequest {
                    input_bf16_device_address: buffers.tensor_q.pointer as usize as u64,
                    weight_bf16_device_address: buffers.tensor_k.pointer as usize as u64,
                    output_f32_device_address: buffers.tensor_scores.pointer as usize as u64,
                    rows: query_rows,
                    input_size: HEAD_DIM,
                    output_size: prefix_rows,
                })?;

                let mut scores = buffers.tensor_scores.pointer;
                let mut probabilities = buffers.tiled_probabilities.pointer;
                let mut query_heads_u64 = query_heads as u64;
                let mut softmax_args = [
                    (&mut scores as *mut *mut c_void).cast::<c_void>(),
                    (&mut probabilities as *mut *mut c_void).cast::<c_void>(),
                    (&mut cache_rows_before as *mut u64).cast::<c_void>(),
                    (&mut rows as *mut u64).cast::<c_void>(),
                    (&mut query_heads_u64 as *mut u64).cast::<c_void>(),
                    (&mut prefix_rows_u64 as *mut u64).cast::<c_void>(),
                    (&mut head_dim as *mut u64).cast::<c_void>(),
                ];
                unsafe {
                    module.launch_function(
                        functions.softmax,
                        [query_rows as u32, 1, 1],
                        [256, 1, 1],
                        0,
                        stream.address(),
                        &mut softmax_args,
                    )?;
                }

                projection.enqueue(CudaBf16ProjectionRequest {
                    input_bf16_device_address: buffers.tiled_probabilities.pointer as usize as u64,
                    weight_bf16_device_address: buffers.tiled_v_transposed.pointer as usize as u64,
                    output_f32_device_address: buffers.tiled_group_output.pointer as usize as u64,
                    rows: query_rows,
                    input_size: prefix_rows,
                    output_size: HEAD_DIM,
                })?;

                let mut grouped_output = buffers.tiled_group_output.pointer;
                let mut core = buffers.tiled_output.pointer;
                let mut scatter_args = [
                    (&mut projected_q as *mut *mut c_void).cast::<c_void>(),
                    (&mut grouped_output as *mut *mut c_void).cast::<c_void>(),
                    (&mut core as *mut *mut c_void).cast::<c_void>(),
                    (&mut rows as *mut u64).cast::<c_void>(),
                    (&mut heads as *mut u64).cast::<c_void>(),
                    (&mut kv_heads as *mut u64).cast::<c_void>(),
                    (&mut kv_head as *mut u64).cast::<c_void>(),
                    (&mut head_dim as *mut u64).cast::<c_void>(),
                ];
                unsafe {
                    module.launch_function(
                        functions.gate_scatter,
                        [query_rows as u32, 1, 1],
                        [256, 1, 1],
                        0,
                        stream.address(),
                        &mut scatter_args,
                    )?;
                }
            }
        }
        stream.synchronize("qwen35_gqa2_tiled_attention_sweep")?;
        Ok(started.elapsed().as_secs_f64() * 1_000.0)
    }

    fn run_decode_control(
        stream: &CudaSessionStream,
        module: &CudaNvrtcModule,
        function: usize,
        buffers: &SweepBuffers,
        context_rows: usize,
    ) -> Result<f64, String> {
        if context_rows == 0 || context_rows > ROWS {
            return Err(format!(
                "decode control context out of range:{context_rows}"
            ));
        }
        let mut projected_q = buffers.projected_q.pointer;
        let mut canonical_q = buffers.projected_q.pointer;
        let mut q_norm = buffers.q_norm.pointer;
        let mut k_cache = buffers.k_f32.pointer;
        let mut v_cache = buffers.v_f32.pointer;
        let mut output = buffers.control_output.pointer;
        let mut cache_rows_before = (context_rows - 1) as u64;
        let mut rows = 1u64;
        let mut heads = HEADS as u64;
        let mut kv_heads = KV_HEADS as u64;
        let mut head_dim = HEAD_DIM as u64;
        let mut rope_dim = ROPE_DIM as u64;
        let mut rope_theta = 10_000_000.0f32;
        let mut epsilon = 1.0e-6f32;
        let mut numeric_policy = 0u32;
        let mut use_supplied_rotary = 0u32;
        let mut supplied_rotary = [0.0f32; 64];
        let mut arguments = [
            (&mut projected_q as *mut *mut c_void).cast::<c_void>(),
            (&mut canonical_q as *mut *mut c_void).cast::<c_void>(),
            (&mut q_norm as *mut *mut c_void).cast::<c_void>(),
            (&mut k_cache as *mut *mut c_void).cast::<c_void>(),
            (&mut v_cache as *mut *mut c_void).cast::<c_void>(),
            (&mut output as *mut *mut c_void).cast::<c_void>(),
            (&mut cache_rows_before as *mut u64).cast::<c_void>(),
            (&mut rows as *mut u64).cast::<c_void>(),
            (&mut heads as *mut u64).cast::<c_void>(),
            (&mut kv_heads as *mut u64).cast::<c_void>(),
            (&mut head_dim as *mut u64).cast::<c_void>(),
            (&mut rope_dim as *mut u64).cast::<c_void>(),
            (&mut rope_theta as *mut f32).cast::<c_void>(),
            (&mut epsilon as *mut f32).cast::<c_void>(),
            (&mut numeric_policy as *mut u32).cast::<c_void>(),
            (&mut use_supplied_rotary as *mut u32).cast::<c_void>(),
            (&mut supplied_rotary as *mut [f32; 64]).cast::<c_void>(),
        ];
        let started = Instant::now();
        unsafe {
            module.launch_function(
                function,
                [HEADS as u32, 1, 1],
                [768, 1, 1],
                0,
                stream.address(),
                &mut arguments,
            )?;
        }
        stream.synchronize("qwen35_warp24_decode_control")?;
        Ok(started.elapsed().as_secs_f64() * 1_000.0)
    }

    fn run_tiled_attention_decode(
        stream: &CudaSessionStream,
        module: &CudaNvrtcModule,
        functions: TiledFunctions,
        projection: &mut CudaBf16ProjectionSession,
        buffers: &SweepBuffers,
        context_rows: usize,
    ) -> Result<f64, String> {
        if context_rows == 0 || context_rows > ROWS {
            return Err(format!("tiled decode context out of range:{context_rows}"));
        }
        let query_heads = HEADS / KV_HEADS;
        let query_rows = query_heads;
        let started = Instant::now();
        for kv_head_value in 0..KV_HEADS {
            let mut projected_q = buffers.projected_q.pointer;
            let mut q_norm = buffers.q_norm.pointer;
            let mut query_bf16 = buffers.tensor_q.pointer;
            let mut cache_rows_before = (context_rows - 1) as u64;
            let mut rows = 1u64;
            let mut heads = HEADS as u64;
            let mut kv_heads = KV_HEADS as u64;
            let mut kv_head = kv_head_value as u64;
            let mut head_dim = HEAD_DIM as u64;
            let mut rope_dim = ROPE_DIM as u64;
            let mut rope_theta = 10_000_000.0f32;
            let mut epsilon = 1.0e-6f32;
            let mut prepare_args = [
                (&mut projected_q as *mut *mut c_void).cast::<c_void>(),
                (&mut q_norm as *mut *mut c_void).cast::<c_void>(),
                (&mut query_bf16 as *mut *mut c_void).cast::<c_void>(),
                (&mut cache_rows_before as *mut u64).cast::<c_void>(),
                (&mut rows as *mut u64).cast::<c_void>(),
                (&mut heads as *mut u64).cast::<c_void>(),
                (&mut kv_heads as *mut u64).cast::<c_void>(),
                (&mut kv_head as *mut u64).cast::<c_void>(),
                (&mut head_dim as *mut u64).cast::<c_void>(),
                (&mut rope_dim as *mut u64).cast::<c_void>(),
                (&mut rope_theta as *mut f32).cast::<c_void>(),
                (&mut epsilon as *mut f32).cast::<c_void>(),
            ];
            unsafe {
                module.launch_function(
                    functions.prepare_q,
                    [query_rows as u32, 1, 1],
                    [256, 1, 1],
                    0,
                    stream.address(),
                    &mut prepare_args,
                )?;
            }

            let mut k_cache = buffers.k_f32.pointer;
            let mut v_cache = buffers.v_f32.pointer;
            let mut packed_k = buffers.tensor_k.pointer;
            let mut packed_v_transposed = buffers.tiled_v_transposed.pointer;
            let mut prefix_rows = context_rows as u64;
            let mut pack_args = [
                (&mut k_cache as *mut *mut c_void).cast::<c_void>(),
                (&mut v_cache as *mut *mut c_void).cast::<c_void>(),
                (&mut packed_k as *mut *mut c_void).cast::<c_void>(),
                (&mut packed_v_transposed as *mut *mut c_void).cast::<c_void>(),
                (&mut prefix_rows as *mut u64).cast::<c_void>(),
                (&mut kv_heads as *mut u64).cast::<c_void>(),
                (&mut kv_head as *mut u64).cast::<c_void>(),
                (&mut head_dim as *mut u64).cast::<c_void>(),
            ];
            unsafe {
                module.launch_function(
                    functions.pack_k_v,
                    [context_rows as u32, 1, 1],
                    [256, 1, 1],
                    0,
                    stream.address(),
                    &mut pack_args,
                )?;
            }

            projection.enqueue(CudaBf16ProjectionRequest {
                input_bf16_device_address: buffers.tensor_q.pointer as usize as u64,
                weight_bf16_device_address: buffers.tensor_k.pointer as usize as u64,
                output_f32_device_address: buffers.tensor_scores.pointer as usize as u64,
                rows: query_rows,
                input_size: HEAD_DIM,
                output_size: context_rows,
            })?;

            let mut scores = buffers.tensor_scores.pointer;
            let mut probabilities = buffers.tiled_probabilities.pointer;
            let mut query_heads_u64 = query_heads as u64;
            let mut softmax_args = [
                (&mut scores as *mut *mut c_void).cast::<c_void>(),
                (&mut probabilities as *mut *mut c_void).cast::<c_void>(),
                (&mut cache_rows_before as *mut u64).cast::<c_void>(),
                (&mut rows as *mut u64).cast::<c_void>(),
                (&mut query_heads_u64 as *mut u64).cast::<c_void>(),
                (&mut prefix_rows as *mut u64).cast::<c_void>(),
                (&mut head_dim as *mut u64).cast::<c_void>(),
            ];
            unsafe {
                module.launch_function(
                    functions.softmax,
                    [query_rows as u32, 1, 1],
                    [256, 1, 1],
                    0,
                    stream.address(),
                    &mut softmax_args,
                )?;
            }

            projection.enqueue(CudaBf16ProjectionRequest {
                input_bf16_device_address: buffers.tiled_probabilities.pointer as usize as u64,
                weight_bf16_device_address: buffers.tiled_v_transposed.pointer as usize as u64,
                output_f32_device_address: buffers.tiled_group_output.pointer as usize as u64,
                rows: query_rows,
                input_size: context_rows,
                output_size: HEAD_DIM,
            })?;

            let mut grouped_output = buffers.tiled_group_output.pointer;
            let mut core = buffers.tiled_output.pointer;
            let mut scatter_args = [
                (&mut projected_q as *mut *mut c_void).cast::<c_void>(),
                (&mut grouped_output as *mut *mut c_void).cast::<c_void>(),
                (&mut core as *mut *mut c_void).cast::<c_void>(),
                (&mut rows as *mut u64).cast::<c_void>(),
                (&mut heads as *mut u64).cast::<c_void>(),
                (&mut kv_heads as *mut u64).cast::<c_void>(),
                (&mut kv_head as *mut u64).cast::<c_void>(),
                (&mut head_dim as *mut u64).cast::<c_void>(),
            ];
            unsafe {
                module.launch_function(
                    functions.gate_scatter,
                    [query_rows as u32, 1, 1],
                    [256, 1, 1],
                    0,
                    stream.address(),
                    &mut scatter_args,
                )?;
            }
        }
        stream.synchronize("qwen35_tiled_bf16_gemm_decode")?;
        Ok(started.elapsed().as_secs_f64() * 1_000.0)
    }

    fn run_batched_attention_decode(
        stream: &CudaSessionStream,
        module: &CudaNvrtcModule,
        functions: BatchedDecodeFunctions,
        projection: &mut CudaBf16ProjectionSession,
        buffers: &SweepBuffers,
        context_rows: usize,
        pack_cache: bool,
    ) -> Result<f64, String> {
        if context_rows == 0 || context_rows > ROWS {
            return Err(format!(
                "batched decode context out of range:{context_rows}"
            ));
        }
        let query_heads = HEADS / KV_HEADS;
        let query_stride = query_heads * HEAD_DIM;
        let cache_stride = context_rows * HEAD_DIM;
        let score_stride = query_heads * context_rows;
        let output_stride = query_heads * HEAD_DIM;
        let started = Instant::now();

        let mut projected_q = buffers.projected_q.pointer;
        let mut q_norm = buffers.q_norm.pointer;
        let mut query_bf16 = buffers.batched_query.pointer;
        let mut position = (context_rows - 1) as u64;
        let mut heads = HEADS as u64;
        let mut head_dim = HEAD_DIM as u64;
        let mut rope_dim = ROPE_DIM as u64;
        let mut rope_theta = 10_000_000.0f32;
        let mut epsilon = 1.0e-6f32;
        let mut use_supplied_rotary = 0u32;
        let mut supplied_rotary = [0.0f32; 64];
        let mut prepare_args = [
            (&mut projected_q as *mut *mut c_void).cast::<c_void>(),
            (&mut q_norm as *mut *mut c_void).cast::<c_void>(),
            (&mut query_bf16 as *mut *mut c_void).cast::<c_void>(),
            (&mut position as *mut u64).cast::<c_void>(),
            (&mut heads as *mut u64).cast::<c_void>(),
            (&mut head_dim as *mut u64).cast::<c_void>(),
            (&mut rope_dim as *mut u64).cast::<c_void>(),
            (&mut rope_theta as *mut f32).cast::<c_void>(),
            (&mut epsilon as *mut f32).cast::<c_void>(),
            (&mut use_supplied_rotary as *mut u32).cast::<c_void>(),
            (&mut supplied_rotary as *mut [f32; 64]).cast::<c_void>(),
        ];
        unsafe {
            module.launch_function(
                functions.prepare_q,
                [HEADS as u32, 1, 1],
                [256, 1, 1],
                0,
                stream.address(),
                &mut prepare_args,
            )?;
        }

        let mut prefix_rows = context_rows as u64;
        let mut kv_heads = KV_HEADS as u64;
        if pack_cache {
            let mut k_cache = buffers.k_f32.pointer;
            let mut v_cache = buffers.v_f32.pointer;
            let mut packed_k = buffers.batched_k.pointer;
            let mut packed_v_transposed = buffers.batched_v_transposed.pointer;
            let mut pack_args = [
                (&mut k_cache as *mut *mut c_void).cast::<c_void>(),
                (&mut v_cache as *mut *mut c_void).cast::<c_void>(),
                (&mut packed_k as *mut *mut c_void).cast::<c_void>(),
                (&mut packed_v_transposed as *mut *mut c_void).cast::<c_void>(),
                (&mut prefix_rows as *mut u64).cast::<c_void>(),
                (&mut kv_heads as *mut u64).cast::<c_void>(),
                (&mut head_dim as *mut u64).cast::<c_void>(),
            ];
            let packed_values = KV_HEADS * context_rows * HEAD_DIM;
            unsafe {
                module.launch_function(
                    functions.pack_k_v,
                    [packed_values.div_ceil(256) as u32, 1, 1],
                    [256, 1, 1],
                    0,
                    stream.address(),
                    &mut pack_args,
                )?;
            }
        }

        projection.enqueue_strided_batched(CudaBf16StridedBatchedProjectionRequest {
            input_bf16_device_address: buffers.batched_query.pointer as usize as u64,
            weight_bf16_device_address: buffers.batched_k.pointer as usize as u64,
            output_f32_device_address: buffers.batched_scores.pointer as usize as u64,
            rows: query_heads,
            input_size: HEAD_DIM,
            output_size: context_rows,
            input_stride_values: query_stride,
            weight_stride_values: cache_stride,
            output_stride_values: score_stride,
            batch_count: KV_HEADS,
        })?;

        let mut scores = buffers.batched_scores.pointer;
        let mut probabilities = buffers.batched_probabilities.pointer;
        let mut softmax_args = [
            (&mut scores as *mut *mut c_void).cast::<c_void>(),
            (&mut probabilities as *mut *mut c_void).cast::<c_void>(),
            (&mut heads as *mut u64).cast::<c_void>(),
            (&mut prefix_rows as *mut u64).cast::<c_void>(),
            (&mut head_dim as *mut u64).cast::<c_void>(),
        ];
        unsafe {
            module.launch_function(
                functions.softmax,
                [HEADS as u32, 1, 1],
                [256, 1, 1],
                0,
                stream.address(),
                &mut softmax_args,
            )?;
        }

        projection.enqueue_strided_batched(CudaBf16StridedBatchedProjectionRequest {
            input_bf16_device_address: buffers.batched_probabilities.pointer as usize as u64,
            weight_bf16_device_address: buffers.batched_v_transposed.pointer as usize as u64,
            output_f32_device_address: buffers.batched_group_output.pointer as usize as u64,
            rows: query_heads,
            input_size: context_rows,
            output_size: HEAD_DIM,
            input_stride_values: score_stride,
            weight_stride_values: cache_stride,
            output_stride_values: output_stride,
            batch_count: KV_HEADS,
        })?;

        let mut grouped_output = buffers.batched_group_output.pointer;
        let mut core = buffers.batched_output.pointer;
        let mut scatter_args = [
            (&mut projected_q as *mut *mut c_void).cast::<c_void>(),
            (&mut grouped_output as *mut *mut c_void).cast::<c_void>(),
            (&mut core as *mut *mut c_void).cast::<c_void>(),
            (&mut heads as *mut u64).cast::<c_void>(),
            (&mut head_dim as *mut u64).cast::<c_void>(),
        ];
        unsafe {
            module.launch_function(
                functions.gate_scatter,
                [VALUE_WIDTH.div_ceil(256) as u32, 1, 1],
                [256, 1, 1],
                0,
                stream.address(),
                &mut scatter_args,
            )?;
        }
        stream.synchronize("qwen35_batched_bf16_gemm_decode")?;
        Ok(started.elapsed().as_secs_f64() * 1_000.0)
    }

    fn run_natural_attention_decode(
        stream: &CudaSessionStream,
        module: &CudaNvrtcModule,
        functions: BatchedDecodeFunctions,
        projection: &mut CudaBf16ProjectionSession,
        buffers: &SweepBuffers,
        context_rows: usize,
        initialize_cache: bool,
    ) -> Result<f64, String> {
        if context_rows == 0 || context_rows > ROWS {
            return Err(format!(
                "natural decode context out of range:{context_rows}"
            ));
        }
        let query_heads = HEADS / KV_HEADS;
        let query_stride = query_heads * HEAD_DIM;
        let cache_stride = ROWS * HEAD_DIM;
        let score_stride = query_heads * context_rows;
        let output_stride = query_heads * HEAD_DIM;
        let started = Instant::now();

        let mut projected_q = buffers.projected_q.pointer;
        let mut q_norm = buffers.q_norm.pointer;
        let mut query_bf16 = buffers.batched_query.pointer;
        let mut position = (context_rows - 1) as u64;
        let mut heads = HEADS as u64;
        let mut head_dim = HEAD_DIM as u64;
        let mut rope_dim = ROPE_DIM as u64;
        let mut rope_theta = 10_000_000.0f32;
        let mut epsilon = 1.0e-6f32;
        let mut use_supplied_rotary = 0u32;
        let mut supplied_rotary = [0.0f32; 64];
        let mut prepare_args = [
            (&mut projected_q as *mut *mut c_void).cast::<c_void>(),
            (&mut q_norm as *mut *mut c_void).cast::<c_void>(),
            (&mut query_bf16 as *mut *mut c_void).cast::<c_void>(),
            (&mut position as *mut u64).cast::<c_void>(),
            (&mut heads as *mut u64).cast::<c_void>(),
            (&mut head_dim as *mut u64).cast::<c_void>(),
            (&mut rope_dim as *mut u64).cast::<c_void>(),
            (&mut rope_theta as *mut f32).cast::<c_void>(),
            (&mut epsilon as *mut f32).cast::<c_void>(),
            (&mut use_supplied_rotary as *mut u32).cast::<c_void>(),
            (&mut supplied_rotary as *mut [f32; 64]).cast::<c_void>(),
        ];
        unsafe {
            module.launch_function(
                functions.prepare_q,
                [HEADS as u32, 1, 1],
                [256, 1, 1],
                0,
                stream.address(),
                &mut prepare_args,
            )?;
        }

        let mut k_cache = buffers.k_f32.pointer;
        let mut v_cache = buffers.v_f32.pointer;
        let mut packed_k = buffers.natural_k.pointer;
        let mut packed_v = buffers.natural_v.pointer;
        let mut prefix_rows = context_rows as u64;
        let mut capacity_rows = ROWS as u64;
        let mut kv_heads = KV_HEADS as u64;
        if initialize_cache {
            let mut pack_args = [
                (&mut k_cache as *mut *mut c_void).cast::<c_void>(),
                (&mut v_cache as *mut *mut c_void).cast::<c_void>(),
                (&mut packed_k as *mut *mut c_void).cast::<c_void>(),
                (&mut packed_v as *mut *mut c_void).cast::<c_void>(),
                (&mut prefix_rows as *mut u64).cast::<c_void>(),
                (&mut capacity_rows as *mut u64).cast::<c_void>(),
                (&mut kv_heads as *mut u64).cast::<c_void>(),
                (&mut head_dim as *mut u64).cast::<c_void>(),
            ];
            let packed_values = KV_HEADS * context_rows * HEAD_DIM;
            unsafe {
                module.launch_function(
                    functions.pack_k_v_natural,
                    [packed_values.div_ceil(256) as u32, 1, 1],
                    [256, 1, 1],
                    0,
                    stream.address(),
                    &mut pack_args,
                )?;
            }
        } else {
            let mut row = (context_rows - 1) as u64;
            let mut append_args = [
                (&mut k_cache as *mut *mut c_void).cast::<c_void>(),
                (&mut v_cache as *mut *mut c_void).cast::<c_void>(),
                (&mut packed_k as *mut *mut c_void).cast::<c_void>(),
                (&mut packed_v as *mut *mut c_void).cast::<c_void>(),
                (&mut row as *mut u64).cast::<c_void>(),
                (&mut capacity_rows as *mut u64).cast::<c_void>(),
                (&mut kv_heads as *mut u64).cast::<c_void>(),
                (&mut head_dim as *mut u64).cast::<c_void>(),
            ];
            unsafe {
                module.launch_function(
                    functions.append_k_v_natural,
                    [(KV_HEADS * HEAD_DIM).div_ceil(256) as u32, 1, 1],
                    [256, 1, 1],
                    0,
                    stream.address(),
                    &mut append_args,
                )?;
            }
        }

        projection.enqueue_strided_batched(CudaBf16StridedBatchedProjectionRequest {
            input_bf16_device_address: buffers.batched_query.pointer as usize as u64,
            weight_bf16_device_address: buffers.natural_k.pointer as usize as u64,
            output_f32_device_address: buffers.batched_scores.pointer as usize as u64,
            rows: query_heads,
            input_size: HEAD_DIM,
            output_size: context_rows,
            input_stride_values: query_stride,
            weight_stride_values: cache_stride,
            output_stride_values: score_stride,
            batch_count: KV_HEADS,
        })?;

        let mut scores = buffers.batched_scores.pointer;
        let mut probabilities = buffers.batched_probabilities.pointer;
        let mut softmax_args = [
            (&mut scores as *mut *mut c_void).cast::<c_void>(),
            (&mut probabilities as *mut *mut c_void).cast::<c_void>(),
            (&mut heads as *mut u64).cast::<c_void>(),
            (&mut prefix_rows as *mut u64).cast::<c_void>(),
            (&mut head_dim as *mut u64).cast::<c_void>(),
        ];
        unsafe {
            module.launch_function(
                functions.softmax,
                [HEADS as u32, 1, 1],
                [256, 1, 1],
                0,
                stream.address(),
                &mut softmax_args,
            )?;
        }

        projection.enqueue_right_strided_batched(CudaBf16StridedBatchedProjectionRequest {
            input_bf16_device_address: buffers.batched_probabilities.pointer as usize as u64,
            weight_bf16_device_address: buffers.natural_v.pointer as usize as u64,
            output_f32_device_address: buffers.batched_group_output.pointer as usize as u64,
            rows: query_heads,
            input_size: context_rows,
            output_size: HEAD_DIM,
            input_stride_values: score_stride,
            weight_stride_values: cache_stride,
            output_stride_values: output_stride,
            batch_count: KV_HEADS,
        })?;

        let mut grouped_output = buffers.batched_group_output.pointer;
        let mut core = buffers.natural_output.pointer;
        let mut scatter_args = [
            (&mut projected_q as *mut *mut c_void).cast::<c_void>(),
            (&mut grouped_output as *mut *mut c_void).cast::<c_void>(),
            (&mut core as *mut *mut c_void).cast::<c_void>(),
            (&mut heads as *mut u64).cast::<c_void>(),
            (&mut head_dim as *mut u64).cast::<c_void>(),
        ];
        unsafe {
            module.launch_function(
                functions.gate_scatter,
                [VALUE_WIDTH.div_ceil(256) as u32, 1, 1],
                [256, 1, 1],
                0,
                stream.address(),
                &mut scatter_args,
            )?;
        }
        stream.synchronize("qwen35_natural_bf16_gemm_decode")?;
        Ok(started.elapsed().as_secs_f64() * 1_000.0)
    }

    fn quality(control: &[f32], candidate: &[f32]) -> serde_json::Value {
        let mut max_abs = 0.0f64;
        let mut abs_sum = 0.0f64;
        let mut square_sum = 0.0f64;
        let mut dot = 0.0f64;
        let mut control_square = 0.0f64;
        let mut candidate_square = 0.0f64;
        let mut finite = true;
        for (&left, &right) in control.iter().zip(candidate) {
            finite &= left.is_finite() && right.is_finite();
            let difference = f64::from(left) - f64::from(right);
            let absolute = difference.abs();
            max_abs = max_abs.max(absolute);
            abs_sum += absolute;
            square_sum += difference * difference;
            dot += f64::from(left) * f64::from(right);
            control_square += f64::from(left) * f64::from(left);
            candidate_square += f64::from(right) * f64::from(right);
        }
        let count = control.len().max(1) as f64;
        let cosine = dot / (control_square.sqrt() * candidate_square.sqrt()).max(f64::MIN_POSITIVE);
        json!({
            "finite": finite,
            "values_compared": control.len(),
            "max_abs": max_abs,
            "mean_abs": abs_sum / count,
            "rmse": (square_sum / count).sqrt(),
            "cosine_similarity": cosine,
        })
    }

    fn collect_decode_results(
        cuda: &CudaRuntime,
        stream: &CudaSessionStream,
        control_module: &CudaNvrtcModule,
        decode_control_function: usize,
        tiled_module: &CudaNvrtcModule,
        tiled_functions: TiledFunctions,
        batched_module: &CudaNvrtcModule,
        batched_functions: BatchedDecodeFunctions,
        tensor_projection: &mut CudaBf16ProjectionSession,
        buffers: &SweepBuffers,
    ) -> Result<Vec<serde_json::Value>, String> {
        let mut decode_results = Vec::new();
        for context_rows in [3_200usize, ROWS] {
            run_decode_control(
                stream,
                control_module,
                decode_control_function,
                buffers,
                context_rows,
            )?;
            run_tiled_attention_decode(
                stream,
                tiled_module,
                tiled_functions,
                tensor_projection,
                buffers,
                context_rows,
            )?;
            run_batched_attention_decode(
                stream,
                batched_module,
                batched_functions,
                tensor_projection,
                buffers,
                context_rows,
                true,
            )?;
            let mut decode_control_ms = Vec::new();
            let mut decode_tiled_ms = Vec::new();
            for tiled in [false, true, true, false, false, true, true, false] {
                let elapsed = if tiled {
                    run_tiled_attention_decode(
                        stream,
                        tiled_module,
                        tiled_functions,
                        tensor_projection,
                        buffers,
                        context_rows,
                    )?
                } else {
                    run_decode_control(
                        stream,
                        control_module,
                        decode_control_function,
                        buffers,
                        context_rows,
                    )?
                };
                if tiled {
                    decode_tiled_ms.push(elapsed);
                } else {
                    decode_control_ms.push(elapsed);
                }
            }
            run_decode_control(
                stream,
                control_module,
                decode_control_function,
                buffers,
                context_rows,
            )?;
            run_tiled_attention_decode(
                stream,
                tiled_module,
                tiled_functions,
                tensor_projection,
                buffers,
                context_rows,
            )?;
            let decode_control_output = cuda.download_f32(&buffers.control_output, VALUE_WIDTH)?;
            let decode_tiled_output = cuda.download_f32(&buffers.tiled_output, VALUE_WIDTH)?;
            let decode_quality = quality(&decode_control_output, &decode_tiled_output);
            let decode_control_mean = mean(&decode_control_ms);
            let decode_tiled_mean = mean(&decode_tiled_ms);
            let decode_speedup = decode_control_mean / decode_tiled_mean;
            let mut decode_batched_control_ms = Vec::new();
            let mut decode_batched_ms = Vec::new();
            for batched in [false, true, true, false, false, true, true, false] {
                let elapsed = if batched {
                    run_batched_attention_decode(
                        stream,
                        batched_module,
                        batched_functions,
                        tensor_projection,
                        buffers,
                        context_rows,
                        true,
                    )?
                } else {
                    run_decode_control(
                        stream,
                        control_module,
                        decode_control_function,
                        buffers,
                        context_rows,
                    )?
                };
                if batched {
                    decode_batched_ms.push(elapsed);
                } else {
                    decode_batched_control_ms.push(elapsed);
                }
            }
            run_decode_control(
                stream,
                control_module,
                decode_control_function,
                buffers,
                context_rows,
            )?;
            run_batched_attention_decode(
                stream,
                batched_module,
                batched_functions,
                tensor_projection,
                buffers,
                context_rows,
                true,
            )?;
            let decode_batched_output = cuda.download_f32(&buffers.batched_output, VALUE_WIDTH)?;
            let decode_batched_quality = quality(&decode_control_output, &decode_batched_output);
            let decode_batched_control_mean = mean(&decode_batched_control_ms);
            let decode_batched_mean = mean(&decode_batched_ms);
            let decode_batched_speedup = decode_batched_control_mean / decode_batched_mean;
            let mut decode_resident_control_ms = Vec::new();
            let mut decode_resident_ms = Vec::new();
            for resident in [false, true, true, false, false, true, true, false] {
                let elapsed = if resident {
                    run_batched_attention_decode(
                        stream,
                        batched_module,
                        batched_functions,
                        tensor_projection,
                        buffers,
                        context_rows,
                        false,
                    )?
                } else {
                    run_decode_control(
                        stream,
                        control_module,
                        decode_control_function,
                        buffers,
                        context_rows,
                    )?
                };
                if resident {
                    decode_resident_ms.push(elapsed);
                } else {
                    decode_resident_control_ms.push(elapsed);
                }
            }
            let decode_resident_control_mean = mean(&decode_resident_control_ms);
            let decode_resident_mean = mean(&decode_resident_ms);
            let decode_resident_speedup = decode_resident_control_mean / decode_resident_mean;
            run_natural_attention_decode(
                stream,
                batched_module,
                batched_functions,
                tensor_projection,
                buffers,
                context_rows,
                true,
            )?;
            let mut decode_natural_control_ms = Vec::new();
            let mut decode_natural_ms = Vec::new();
            for natural in [false, true, true, false, false, true, true, false] {
                let elapsed = if natural {
                    run_natural_attention_decode(
                        stream,
                        batched_module,
                        batched_functions,
                        tensor_projection,
                        buffers,
                        context_rows,
                        false,
                    )?
                } else {
                    run_decode_control(
                        stream,
                        control_module,
                        decode_control_function,
                        buffers,
                        context_rows,
                    )?
                };
                if natural {
                    decode_natural_ms.push(elapsed);
                } else {
                    decode_natural_control_ms.push(elapsed);
                }
            }
            run_decode_control(
                stream,
                control_module,
                decode_control_function,
                buffers,
                context_rows,
            )?;
            run_natural_attention_decode(
                stream,
                batched_module,
                batched_functions,
                tensor_projection,
                buffers,
                context_rows,
                false,
            )?;
            let decode_natural_output = cuda.download_f32(&buffers.natural_output, VALUE_WIDTH)?;
            let decode_natural_control_output =
                cuda.download_f32(&buffers.control_output, VALUE_WIDTH)?;
            let decode_natural_quality =
                quality(&decode_natural_control_output, &decode_natural_output);
            let decode_natural_control_mean = mean(&decode_natural_control_ms);
            let decode_natural_mean = mean(&decode_natural_ms);
            let decode_natural_speedup = decode_natural_control_mean / decode_natural_mean;
            decode_results.push(json!({
                "context_rows": context_rows,
                "control": {
                    "path": "segmented_warp24_f32_online_softmax",
                    "samples_ms": decode_control_ms,
                    "mean_ms": decode_control_mean,
                },
                "tiled_bf16_gemm_with_full_cache_repack": {
                    "path": "four_serial_kv_heads_prepare_pack_qk_softmax_pv_scatter",
                    "samples_ms": decode_tiled_ms,
                    "mean_ms": decode_tiled_mean,
                    "speedup": decode_speedup,
                    "wall_reduction_pct":
                        (decode_control_mean - decode_tiled_mean) * 100.0 / decode_control_mean,
                    "performance_ok": decode_speedup > 1.05,
                },
                "tiled_quality": decode_quality,
                "batched_bf16_gemm_with_full_cache_repack": {
                    "path": "all_head_prepare_pack_strided_batched_qk_softmax_strided_batched_pv_scatter",
                    "control_samples_ms": decode_batched_control_ms,
                    "candidate_samples_ms": decode_batched_ms,
                    "control_mean_ms": decode_batched_control_mean,
                    "mean_ms": decode_batched_mean,
                    "speedup": decode_batched_speedup,
                    "wall_reduction_pct":
                        (decode_batched_control_mean - decode_batched_mean) * 100.0
                            / decode_batched_control_mean,
                    "performance_ok": decode_batched_speedup > 1.05,
                },
                "batched_quality": decode_batched_quality,
                "resident_bf16_cache_upper_bound": {
                    "scope": "prepacked_cache_timing_only_not_yet_appendable_v_transpose_layout",
                    "control_samples_ms": decode_resident_control_ms,
                    "candidate_samples_ms": decode_resident_ms,
                    "control_mean_ms": decode_resident_control_mean,
                    "mean_ms": decode_resident_mean,
                    "speedup": decode_resident_speedup,
                    "wall_reduction_pct":
                        (decode_resident_control_mean - decode_resident_mean) * 100.0
                            / decode_resident_control_mean,
                    "performance_ok": decode_resident_speedup > 1.05,
                    "quality": decode_batched_quality,
                    "claim_limit": "This excludes cache packing and establishes the target for an append-only natural-layout BF16 shadow cache.",
                },
                "append_only_natural_bf16_cache": {
                    "scope": "single_row_append_plus_batched_qk_softmax_right_oriented_batched_pv_scatter",
                    "control_samples_ms": decode_natural_control_ms,
                    "candidate_samples_ms": decode_natural_ms,
                    "control_mean_ms": decode_natural_control_mean,
                    "mean_ms": decode_natural_mean,
                    "speedup": decode_natural_speedup,
                    "wall_reduction_pct":
                        (decode_natural_control_mean - decode_natural_mean) * 100.0
                            / decode_natural_control_mean,
                    "performance_ok": decode_natural_speedup > 1.05,
                    "quality": decode_natural_quality,
                    "cache_layout": "kv_head_major_token_major_head_dim",
                    "append_values_per_layer_per_token": KV_HEADS * HEAD_DIM * 2,
                },
            }));
        }
        Ok(decode_results)
    }

    pub fn run() -> Result<(), String> {
        let architecture = std::env::args()
            .nth(1)
            .unwrap_or_else(|| "compute_86".into());
        let decode_only = std::env::args().nth(2).as_deref() == Some("--decode-only");
        let control_source = combined_source();
        let candidate_source = bf16_cache_source(&control_source)?;
        let control_identity = source_identity(CONTROL_LABEL, &architecture, &control_source)?;
        let candidate_identity =
            source_identity(CANDIDATE_LABEL, &architecture, &candidate_source)?;
        let tiled_identity = source_identity(
            "qwen35_gqa2_tiled_bf16_gemm_probe_v1",
            &architecture,
            TILED_GEMM_SOURCE,
        )?;
        let batched_decode_identity = source_identity(
            "qwen35_decode_batched_bf16_gemm_probe_v1",
            &architecture,
            BATCHED_DECODE_SOURCE,
        )?;
        let cuda = CudaRuntime::load()?;
        let stream = CudaSessionStream::create("qwen35_gqa2_bf16_kv_probe")?;
        let control_module = bind_bundled_cuda_module(
            CONTROL_LABEL,
            "qwen35_gqa2_f32_kv_probe.cu",
            &architecture,
            &control_source,
            CudaNvrtcMathMode::Strict,
        )?;
        let candidate_module = bind_bundled_cuda_module(
            CANDIDATE_LABEL,
            "qwen35_gqa2_bf16_kv_probe.cu",
            &architecture,
            &candidate_source,
            CudaNvrtcMathMode::Strict,
        )?;
        let fast_math_module = bind_bundled_cuda_module(
            FAST_MATH_LABEL,
            "qwen35_gqa2_f32_fast_math_probe.cu",
            &architecture,
            &control_source,
            CudaNvrtcMathMode::Fast,
        )?;
        let tiled_module = bind_bundled_cuda_module(
            "qwen35_gqa2_tiled_bf16_gemm_probe_v1",
            "qwen35_gqa2_tiled_bf16_gemm_probe.cu",
            &architecture,
            TILED_GEMM_SOURCE,
            CudaNvrtcMathMode::Strict,
        )?;
        let batched_decode_module = bind_bundled_cuda_module(
            "qwen35_decode_batched_bf16_gemm_probe_v1",
            "qwen3_5_full_attention_decode_batched_bf16_gemm.cu",
            &architecture,
            BATCHED_DECODE_SOURCE,
            CudaNvrtcMathMode::Strict,
        )?;
        let control_function = control_module.required_function(FUNCTION)?;
        let decode_control_function = control_module.required_function(DECODE_CONTROL_FUNCTION)?;
        let candidate_function = candidate_module.required_function(FUNCTION)?;
        let fast_math_function = fast_math_module.required_function(FUNCTION)?;
        let tiled_functions = TiledFunctions {
            prepare_q: tiled_module.required_function(TILED_PREPARE_Q)?,
            pack_k_v: tiled_module.required_function(TILED_PACK_K_V)?,
            softmax: tiled_module.required_function(TILED_SOFTMAX)?,
            gate_scatter: tiled_module.required_function(TILED_GATE_SCATTER)?,
        };
        let batched_decode_functions = BatchedDecodeFunctions {
            prepare_q: batched_decode_module.required_function(BATCHED_PREPARE_Q)?,
            pack_k_v: batched_decode_module.required_function(BATCHED_PACK_K_V)?,
            pack_k_v_natural: batched_decode_module.required_function(BATCHED_PACK_K_V_NATURAL)?,
            append_k_v_natural: batched_decode_module
                .required_function(BATCHED_APPEND_K_V_NATURAL)?,
            softmax: batched_decode_module.required_function(BATCHED_SOFTMAX)?,
            gate_scatter: batched_decode_module.required_function(BATCHED_GATE_SCATTER)?,
        };
        let control_resources =
            control_module.function_resource_snapshot(FUNCTION, THREADS as i32)?;
        let candidate_resources =
            candidate_module.function_resource_snapshot(FUNCTION, THREADS as i32)?;
        let fast_math_resources =
            fast_math_module.function_resource_snapshot(FUNCTION, THREADS as i32)?;
        let tiled_softmax_resources =
            tiled_module.function_resource_snapshot(TILED_SOFTMAX, THREADS as i32)?;
        let buffers = SweepBuffers::create(&cuda)?;
        let mut tensor_projection =
            CudaBf16ProjectionSession::create(stream.address(), "qwen35_gqa2_tensor_qk_probe")?;

        if decode_only {
            let decode_results = collect_decode_results(
                &cuda,
                &stream,
                &control_module,
                decode_control_function,
                &tiled_module,
                tiled_functions,
                &batched_decode_module,
                batched_decode_functions,
                &mut tensor_projection,
                &buffers,
            )?;
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "schema_version": "lokai.qwen35.decode_attention_probe.v1",
                    "ok": true,
                    "scope": "isolated_single_row_attention_not_product_admitted",
                    "architecture": architecture,
                    "geometry": {
                        "contexts": [3_200, ROWS],
                        "heads": HEADS,
                        "kv_heads": KV_HEADS,
                        "head_dim": HEAD_DIM,
                    },
                    "control_source_sha256": control_identity.source_sha256.iter().map(|byte| format!("{byte:02x}")).collect::<String>(),
                    "candidate_source_sha256": tiled_identity.source_sha256.iter().map(|byte| format!("{byte:02x}")).collect::<String>(),
                    "batched_candidate_source_sha256": batched_decode_identity.source_sha256.iter().map(|byte| format!("{byte:02x}")).collect::<String>(),
                    "contexts": decode_results,
                    "production_admission": false,
                    "qualified_path_modified": false,
                    "torch_or_python_used": false,
                }))
                .map_err(|error| error.to_string())?
            );
            return Ok(());
        }

        let execute = |candidate: bool| {
            run_sweep(
                &stream,
                SweepRequest {
                    module: if candidate {
                        &candidate_module
                    } else {
                        &control_module
                    },
                    function: if candidate {
                        candidate_function
                    } else {
                        control_function
                    },
                    projected_q: &buffers.projected_q,
                    q_norm: &buffers.q_norm,
                    k_cache: if candidate {
                        &buffers.k_bf16
                    } else {
                        &buffers.k_f32
                    },
                    v_cache: if candidate {
                        &buffers.v_bf16
                    } else {
                        &buffers.v_f32
                    },
                    output: if candidate {
                        &buffers.candidate_output
                    } else {
                        &buffers.control_output
                    },
                    stream_address: stream.address(),
                    label: if candidate {
                        "qwen35_gqa2_bf16_kv_probe_candidate"
                    } else {
                        "qwen35_gqa2_bf16_kv_probe_control"
                    },
                },
            )
        };

        execute(false)?;
        execute(true)?;
        let mut control_ms = Vec::new();
        let mut candidate_ms = Vec::new();
        for candidate in [false, true, true, false, false, true, true, false] {
            let elapsed = execute(candidate)?;
            if candidate {
                candidate_ms.push(elapsed);
            } else {
                control_ms.push(elapsed);
            }
        }

        let execute_fast_math = || {
            run_sweep(
                &stream,
                SweepRequest {
                    module: &fast_math_module,
                    function: fast_math_function,
                    projected_q: &buffers.projected_q,
                    q_norm: &buffers.q_norm,
                    k_cache: &buffers.k_f32,
                    v_cache: &buffers.v_f32,
                    output: &buffers.fast_math_output,
                    stream_address: stream.address(),
                    label: "qwen35_gqa2_f32_fast_math_probe_candidate",
                },
            )
        };
        execute_fast_math()?;
        let mut fast_control_ms = Vec::new();
        let mut fast_math_ms = Vec::new();
        for fast_math in [false, true, true, false, false, true, true, false] {
            let elapsed = if fast_math {
                execute_fast_math()?
            } else {
                execute(false)?
            };
            if fast_math {
                fast_math_ms.push(elapsed);
            } else {
                fast_control_ms.push(elapsed);
            }
        }

        run_tiled_attention_sweep(
            &stream,
            &tiled_module,
            tiled_functions,
            &mut tensor_projection,
            &buffers,
        )?;
        let mut tiled_control_ms = Vec::new();
        let mut tiled_candidate_ms = Vec::new();
        for tiled in [false, true, true, false, false, true, true, false] {
            let elapsed = if tiled {
                run_tiled_attention_sweep(
                    &stream,
                    &tiled_module,
                    tiled_functions,
                    &mut tensor_projection,
                    &buffers,
                )?
            } else {
                execute(false)?
            };
            if tiled {
                tiled_candidate_ms.push(elapsed);
            } else {
                tiled_control_ms.push(elapsed);
            }
        }

        execute(false)?;
        execute(true)?;
        execute_fast_math()?;
        run_tiled_attention_sweep(
            &stream,
            &tiled_module,
            tiled_functions,
            &mut tensor_projection,
            &buffers,
        )?;
        let final_rows = ROWS % TILE_ROWS;
        let compared_rows = if final_rows == 0 {
            TILE_ROWS
        } else {
            final_rows
        };
        let compared_values = compared_rows * VALUE_WIDTH;
        let control_output = cuda.download_f32(&buffers.control_output, compared_values)?;
        let candidate_output = cuda.download_f32(&buffers.candidate_output, compared_values)?;
        let fast_math_output = cuda.download_f32(&buffers.fast_math_output, compared_values)?;
        let tiled_output = cuda.download_f32(&buffers.tiled_output, compared_values)?;
        let bf16_quality = quality(&control_output, &candidate_output);
        let fast_math_quality = quality(&control_output, &fast_math_output);
        let tiled_quality = quality(&control_output, &tiled_output);
        let control_mean = mean(&control_ms);
        let candidate_mean = mean(&candidate_ms);
        let speedup = control_mean / candidate_mean;
        let reduction = (control_mean - candidate_mean) * 100.0 / control_mean;
        let bf16_quality_ok = bf16_quality["finite"].as_bool() == Some(true)
            && bf16_quality["cosine_similarity"].as_f64().unwrap_or(0.0) >= 0.999
            && bf16_quality["rmse"].as_f64().unwrap_or(f64::INFINITY) <= 0.01;
        let bf16_performance_ok = speedup > 1.02;
        let bf16_ok = bf16_quality_ok && bf16_performance_ok;
        let fast_control_mean = mean(&fast_control_ms);
        let fast_math_mean = mean(&fast_math_ms);
        let fast_math_speedup = fast_control_mean / fast_math_mean;
        let fast_math_reduction = (fast_control_mean - fast_math_mean) * 100.0 / fast_control_mean;
        let fast_math_quality_ok = fast_math_quality["finite"].as_bool() == Some(true)
            && fast_math_quality["cosine_similarity"]
                .as_f64()
                .unwrap_or(0.0)
                >= 0.999
            && fast_math_quality["rmse"].as_f64().unwrap_or(f64::INFINITY) <= 0.01;
        let fast_math_performance_ok = fast_math_speedup > 1.02;
        let fast_math_ok = fast_math_quality_ok && fast_math_performance_ok;
        let tiled_control_mean = mean(&tiled_control_ms);
        let tiled_candidate_mean = mean(&tiled_candidate_ms);
        let tiled_speedup = tiled_control_mean / tiled_candidate_mean;
        let tiled_reduction =
            (tiled_control_mean - tiled_candidate_mean) * 100.0 / tiled_control_mean;
        let tiled_quality_ok = tiled_quality["finite"].as_bool() == Some(true)
            && tiled_quality["cosine_similarity"].as_f64().unwrap_or(0.0) >= 0.999
            && tiled_quality["rmse"].as_f64().unwrap_or(f64::INFINITY) <= 0.01;
        let tiled_performance_ok = tiled_speedup > 1.2;
        let tiled_ok = tiled_quality_ok && tiled_performance_ok;
        run_tensor_qk_sweep(&stream, &mut tensor_projection, &buffers)?;
        let mut tensor_qk_ms = Vec::new();
        for _ in 0..4 {
            tensor_qk_ms.push(run_tensor_qk_sweep(
                &stream,
                &mut tensor_projection,
                &buffers,
            )?);
        }
        let tensor_qk_mean = mean(&tensor_qk_ms);
        let estimated_qk_pv_mean = tensor_qk_mean * 2.0;
        let tensor_core_direction_supported = estimated_qk_pv_mean < control_mean * 0.5;
        let decode_results = collect_decode_results(
            &cuda,
            &stream,
            &control_module,
            decode_control_function,
            &tiled_module,
            tiled_functions,
            &batched_decode_module,
            batched_decode_functions,
            &mut tensor_projection,
            &buffers,
        )?;
        let direct_candidate_admitted = bf16_ok || fast_math_ok || tiled_ok;
        let ok = true;

        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "schema_version": "lokai.qwen35.gqa2_attention_arithmetic_probe.v4",
                "ok": ok,
                "candidate_status": if direct_candidate_admitted { "at_least_one_direct_candidate_worth_product_integration" } else if tensor_core_direction_supported { "direct_candidates_rejected_tensor_core_rewrite_supported" } else { "direct_candidates_rejected_tensor_core_rewrite_not_yet_supported" },
                "scope": "isolated_attention_only_not_product_admitted",
                "architecture": architecture,
                "geometry": {
                    "rows": ROWS,
                    "tile_rows": TILE_ROWS,
                    "tiles": ROWS.div_ceil(TILE_ROWS),
                    "heads": HEADS,
                    "kv_heads": KV_HEADS,
                    "head_dim": HEAD_DIM,
                    "group_heads": GROUP_HEADS,
                    "threads": THREADS,
                },
                "control": {
                    "kv_scalar": "f32",
                    "cache_bytes": buffers.k_f32.bytes + buffers.v_f32.bytes,
                    "samples_ms": control_ms,
                    "mean_ms": control_mean,
                    "source_sha256": control_identity.source_sha256.iter().map(|byte| format!("{byte:02x}")).collect::<String>(),
                    "resources": control_resources,
                },
                "bf16_cache_candidate": {
                    "status": if bf16_ok { "worth_product_integration" } else { "rejected" },
                    "kv_scalar": "bf16",
                    "cache_bytes": buffers.k_bf16.bytes + buffers.v_bf16.bytes,
                    "samples_ms": candidate_ms,
                    "mean_ms": candidate_mean,
                    "source_sha256": candidate_identity.source_sha256.iter().map(|byte| format!("{byte:02x}")).collect::<String>(),
                    "resources": candidate_resources,
                },
                "bf16_cache_comparison": {
                    "speedup": speedup,
                    "wall_reduction_pct": reduction,
                    "cache_byte_reduction_pct": 50.0,
                    "estimated_16_layer_control_ms": control_mean * 16.0,
                    "estimated_16_layer_candidate_ms": candidate_mean * 16.0,
                    "estimated_16_layer_savings_ms": (control_mean - candidate_mean) * 16.0,
                },
                "bf16_cache_quality": bf16_quality,
                "bf16_cache_gates": {
                    "quality_ok": bf16_quality_ok,
                    "performance_ok": bf16_performance_ok,
                    "minimum_speedup": 1.02,
                    "minimum_cosine_similarity": 0.999,
                    "maximum_rmse": 0.01,
                },
                "fast_math_candidate": {
                    "status": if fast_math_ok { "worth_product_integration" } else { "rejected" },
                    "kv_scalar": "f32",
                    "math_mode": "cuda_fast_math",
                    "cache_bytes": buffers.k_f32.bytes + buffers.v_f32.bytes,
                    "control_samples_ms": fast_control_ms,
                    "candidate_samples_ms": fast_math_ms,
                    "control_mean_ms": fast_control_mean,
                    "candidate_mean_ms": fast_math_mean,
                    "speedup": fast_math_speedup,
                    "wall_reduction_pct": fast_math_reduction,
                    "estimated_16_layer_savings_ms": (fast_control_mean - fast_math_mean) * 16.0,
                    "source_sha256": control_identity.source_sha256.iter().map(|byte| format!("{byte:02x}")).collect::<String>(),
                    "resources": fast_math_resources,
                },
                "fast_math_quality": fast_math_quality,
                "fast_math_gates": {
                    "quality_ok": fast_math_quality_ok,
                    "performance_ok": fast_math_performance_ok,
                    "minimum_speedup": 1.02,
                    "minimum_cosine_similarity": 0.999,
                    "maximum_rmse": 0.01,
                },
                "tiled_bf16_gemm_candidate": {
                    "status": if tiled_ok { "worth_product_integration" } else { "rejected" },
                    "scope": "end_to_end_attention_core_synthetic_input_not_product_admitted",
                    "control_samples_ms": tiled_control_ms,
                    "candidate_samples_ms": tiled_candidate_ms,
                    "control_mean_ms": tiled_control_mean,
                    "candidate_mean_ms": tiled_candidate_mean,
                    "speedup": tiled_speedup,
                    "wall_reduction_pct": tiled_reduction,
                    "source_sha256": tiled_identity.source_sha256.iter().map(|byte| format!("{byte:02x}")).collect::<String>(),
                    "score_workspace_bytes": buffers.tensor_scores.bytes,
                    "probability_workspace_bytes": buffers.tiled_probabilities.bytes,
                    "softmax_resources": tiled_softmax_resources,
                },
                "tiled_bf16_gemm_quality": tiled_quality,
                "tiled_bf16_gemm_gates": {
                    "quality_ok": tiled_quality_ok,
                    "performance_ok": tiled_performance_ok,
                    "minimum_speedup": 1.2,
                    "minimum_cosine_similarity": 0.999,
                    "maximum_rmse": 0.01,
                },
                "tensor_core_qk_bound": {
                    "status": if tensor_core_direction_supported { "rewrite_supported" } else { "insufficient_headroom" },
                    "primitive": "CudaBf16ProjectionSession_cublasGemmEx",
                    "scope": "triangular_qk_workload_only_no_softmax_no_weighted_v_no_gating",
                    "samples_ms": tensor_qk_ms,
                    "mean_ms": tensor_qk_mean,
                    "estimated_qk_plus_pv_mean_ms": estimated_qk_pv_mean,
                    "online_control_mean_ms": control_mean,
                    "estimated_qk_plus_pv_reduction_vs_online_pct": (control_mean - estimated_qk_pv_mean) * 100.0 / control_mean,
                    "query_heads_per_kv": HEADS / KV_HEADS,
                    "gemm_launches_per_sweep": ROWS.div_ceil(TILE_ROWS) * KV_HEADS,
                    "materialized_score_workspace_bytes": buffers.tensor_scores.bytes,
                    "claim_limit": "This is a direction gate, not an end-to-end attention speed claim.",
                },
                "single_row_decode": {
                    "status": "measured_current_tensor_core_path_before_persistent_cache_rewrite",
                    "contexts": decode_results,
                    "claim_limit": "The tiled candidate includes full F32-to-BF16 K/V cache repacking and four serial KV-head loops on every token.",
                },
                "production_admission": false,
                "qualified_f32_path_modified": false,
                "torch_or_python_used": false,
            }))
            .map_err(|error| error.to_string())?
        );
        Ok(())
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
    eprintln!("probe_qwen35_gqa2_bf16_kv requires Linux CUDA");
    std::process::exit(2);
}
