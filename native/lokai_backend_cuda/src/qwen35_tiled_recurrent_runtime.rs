//! Tiled Qwen3.5/Qwen3.8 recurrent-state prefill execution.
//!
//! The raw kernel keeps each recurrent value column row-serial while spreading
//! independent columns across CTAs. A second grid applies the ordered RMS and
//! gate output after all recurrent rows have completed on the caller stream.

use crate::cuda_nvrtc_module::{
    bind_bundled_cuda_module, source_identity, CudaNvrtcMathMode, CudaNvrtcModule,
    CudaNvrtcModuleIdentity,
};
use crate::cuda_session_stream::{CudaSessionEvent, CudaSessionStream};
use crate::qwen35_block_tail_runtime::{allocate, synchronize_stream, DeviceAllocation};
use libc::c_void;
use std::mem::size_of;
use std::sync::Mutex;
use std::time::Instant;

const SOURCE: &str =
    include_str!("../experiments/qwen3_5_linear_recurrent_rows_tiled_key_slices.cu");
const CACHE_LABEL: &str = "qwen35_tiled_recurrent_rows_key_slices_v1";
const SOURCE_NAME: &str = "qwen3_5_linear_recurrent_rows_tiled_key_slices.cu";
const RAW_FUNCTION: &str = "lokai_qwen35_linear_recurrent_rows_raw_f32";
const REGISTER_WARP_FUNCTION: &str = "lokai_qwen35_linear_recurrent_rows_register_warp_f32";
const PRIVATE_GATES_FUNCTION: &str = "lokai_qwen35_linear_recurrent_rows_warp_private_gates_f32";
const KEYHEAD_FUNCTION: &str = "lokai_qwen35_linear_recurrent_rows_keyhead_f32";
const KEYHEAD_EXACT_FUNCTION: &str = "lokai_qwen35_linear_recurrent_rows_keyhead_exact_f32";
const VALUEHEAD_FUNCTION: &str = "lokai_qwen35_linear_recurrent_rows_valuehead_f32";
const OUTPUT_FUNCTION: &str = "lokai_qwen35_linear_recurrent_rows_output_f32";
const REQUIRED_K_HEADS: usize = 16;
const REQUIRED_V_HEADS: usize = 48;
const REQUIRED_HEAD_K_DIM: usize = 128;
const REQUIRED_HEAD_V_DIM: usize = 128;
const MAX_ROWS: usize = 65_536;

struct PreparedRecurrentGates {
    allocation: DeviceAllocation,
    completion: CudaSessionEvent,
    completion_recorded: bool,
    last_stream: u64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Qwen35TiledRecurrentRowsRequest<'a> {
    pub qkv_device_address: u64,
    pub z_device_address: u64,
    pub alpha_device_address: u64,
    pub beta_device_address: u64,
    pub recurrent_state_device_address: u64,
    pub a_state_device_address: u64,
    pub dt_bias_device_address: u64,
    pub linear_norm_device_address: u64,
    pub output_device_address: u64,
    pub rows: usize,
    pub num_k_heads: usize,
    pub num_v_heads: usize,
    pub head_k_dim: usize,
    pub head_v_dim: usize,
    pub direct_ssm_a: bool,
    pub kv_head_modulo_mapping: bool,
    pub epsilon: f32,
    pub numeric_policy: u64,
    pub tile_cols: usize,
    pub key_slices: usize,
    pub stream_address: u64,
    pub label: &'a str,
}

impl Qwen35TiledRecurrentRowsRequest<'_> {
    pub(crate) fn validate(&self) -> Result<(), String> {
        self.validate_register_geometry()?;
        if self.num_v_heads != REQUIRED_V_HEADS {
            return Err("qwen35_specialized_recurrent_requires_48_value_heads".into());
        }
        Ok(())
    }

    pub(crate) fn validate_register_geometry(&self) -> Result<(), String> {
        if [
            self.qkv_device_address,
            self.z_device_address,
            self.alpha_device_address,
            self.beta_device_address,
            self.recurrent_state_device_address,
            self.a_state_device_address,
            self.dt_bias_device_address,
            self.linear_norm_device_address,
            self.output_device_address,
        ]
        .contains(&0)
        {
            return Err("qwen35_tiled_recurrent_pointer_null".into());
        }
        let block_threads = self
            .tile_cols
            .checked_mul(self.key_slices)
            .ok_or_else(|| "qwen35_tiled_recurrent_block_overflow".to_string())?;
        if self.rows == 0
            || self.rows > MAX_ROWS
            || self.num_k_heads != REQUIRED_K_HEADS
            || !matches!(self.num_v_heads, 32 | 48)
            || self.head_k_dim != REQUIRED_HEAD_K_DIM
            || self.head_v_dim != REQUIRED_HEAD_V_DIM
            || self.tile_cols == 0
            || self.tile_cols > self.head_v_dim
            || self.key_slices == 0
            || self.key_slices > self.head_k_dim
            || block_threads > 1024
            || self.numeric_policy & !15 != 0
            || !self.epsilon.is_finite()
            || self.epsilon <= 0.0
            || self.label.trim().is_empty()
        {
            return Err(format!(
                "qwen35_tiled_recurrent_geometry_invalid:rows={}:k_heads={}:v_heads={}:k_dim={}:v_dim={}:tile_cols={}:key_slices={}",
                self.rows,
                self.num_k_heads,
                self.num_v_heads,
                self.head_k_dim,
                self.head_v_dim,
                self.tile_cols,
                self.key_slices
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen35TiledRecurrentRowsReceipt {
    pub rows: usize,
    pub tile_cols: usize,
    pub key_slices: usize,
    pub value_tiles: usize,
    pub raw_block_threads: usize,
    pub launch_count: u32,
    pub elapsed_us: u64,
    pub source_sha256: [u8; 32],
}

pub struct Qwen35TiledRecurrentRowsSession {
    identity: CudaNvrtcModuleIdentity,
    module: CudaNvrtcModule,
    raw_function: usize,
    register_warp_function: usize,
    private_gates_function: usize,
    prepared_warp_function: usize,
    prepare_gates_function: usize,
    prepared_gates: Mutex<Option<PreparedRecurrentGates>>,
    keyhead_function: usize,
    keyhead_exact_function: usize,
    valuehead_function: usize,
    output_function: usize,
    chunk_tensor: Option<crate::qwen35_chunk_delta_runtime::Qwen35ChunkDeltaSession>,
    chunk_tensor_min_rows: usize,
    chunk_tensor_wide: bool,
}

unsafe impl Send for Qwen35TiledRecurrentRowsSession {}

impl Qwen35TiledRecurrentRowsSession {
    pub fn bind(architecture: &str) -> Result<Self, String> {
        let identity = source_identity(CACHE_LABEL, architecture, SOURCE)?;
        let module = bind_bundled_cuda_module(
            CACHE_LABEL,
            SOURCE_NAME,
            architecture,
            SOURCE,
            CudaNvrtcMathMode::Strict,
        )?;
        let raw_function = module.required_function(RAW_FUNCTION)?;
        let register_warp_function = module.required_function(REGISTER_WARP_FUNCTION)?;
        let private_gates_function = module.required_function(PRIVATE_GATES_FUNCTION)?;
        let prepared_warp_function =
            module.required_function("lokai_qwen35_linear_recurrent_rows_prepared_warp_f32")?;
        let prepare_gates_function =
            module.required_function("lokai_qwen35_prepare_recurrent_gates_f32")?;
        let keyhead_function = module.required_function(KEYHEAD_FUNCTION)?;
        let keyhead_exact_function = module.required_function(KEYHEAD_EXACT_FUNCTION)?;
        let valuehead_function = module.required_function(VALUEHEAD_FUNCTION)?;
        let output_function = module.required_function(OUTPUT_FUNCTION)?;
        let chunk_tensor = if matches!(
            std::env::var("LOKAI_ENGINE_CUDA_LINEAR_RECURRENT_CHUNK_TF32X3").as_deref(),
            Ok("1" | "true" | "on")
        ) {
            if !architecture
                .strip_prefix("compute_")
                .and_then(|v| v.parse::<u32>().ok())
                .is_some_and(|v| v >= 80)
            {
                return Err("chunk_tensor_requires_sm80_or_newer".into());
            }
            Some(crate::qwen35_chunk_delta_runtime::Qwen35ChunkDeltaSession::bind(architecture)?)
        } else {
            None
        };
        let chunk_tensor_min_rows =
            match std::env::var("LOKAI_ENGINE_CUDA_LINEAR_RECURRENT_CHUNK_TF32X3_MIN_ROWS") {
                Ok(value) => value
                    .parse::<usize>()
                    .ok()
                    .filter(|v| *v > 0)
                    .ok_or("chunk_tensor_min_rows_invalid")?,
                Err(_) => 1024,
            };
        let chunk_tensor_wide = matches!(
            std::env::var("LOKAI_ENGINE_CUDA_LINEAR_RECURRENT_CHUNK_TF32X3_WIDE").as_deref(),
            Ok("1" | "true" | "on")
        );
        Ok(Self {
            identity,
            module,
            raw_function,
            register_warp_function,
            private_gates_function,
            prepared_warp_function,
            prepare_gates_function,
            prepared_gates: Mutex::new(None),
            keyhead_function,
            keyhead_exact_function,
            valuehead_function,
            output_function,
            chunk_tensor,
            chunk_tensor_min_rows,
            chunk_tensor_wide,
        })
    }

    pub fn identity(&self) -> &CudaNvrtcModuleIdentity {
        &self.identity
    }

    pub fn execute(
        &self,
        request: Qwen35TiledRecurrentRowsRequest<'_>,
    ) -> Result<Qwen35TiledRecurrentRowsReceipt, String> {
        self.execute_impl(request, false, false, false, false, false)
    }

    pub fn execute_register_warp(
        &self,
        request: Qwen35TiledRecurrentRowsRequest<'_>,
    ) -> Result<Qwen35TiledRecurrentRowsReceipt, String> {
        self.execute_impl(
            request,
            true,
            false,
            private_gates_enabled(),
            prepared_gates_enabled(),
            specialized_gates_enabled(),
        )
    }

    pub fn execute_register_warp_native_gates(
        &self,
        request: Qwen35TiledRecurrentRowsRequest<'_>,
    ) -> Result<Qwen35TiledRecurrentRowsReceipt, String> {
        self.execute_impl(
            request,
            true,
            true,
            private_gates_enabled(),
            prepared_gates_enabled(),
            specialized_gates_enabled(),
        )
    }

    fn execute_impl(
        &self,
        request: Qwen35TiledRecurrentRowsRequest<'_>,
        register_warp: bool,
        native_gates: bool,
        private_gates: bool,
        prepared_gates: bool,
        specialized_gates: bool,
    ) -> Result<Qwen35TiledRecurrentRowsReceipt, String> {
        request.validate_register_geometry()?;
        let started = Instant::now();
        if register_warp && native_gates && request.rows >= self.chunk_tensor_min_rows {
            if let Some(chunk) = &self.chunk_tensor {
                let receipt = chunk.execute_tensor_native_gates(request, self.chunk_tensor_wide)?;
                let columns = receipt.tensor_columns;
                return Ok(Qwen35TiledRecurrentRowsReceipt {
                    rows: request.rows,
                    tile_cols: columns,
                    key_slices: 256 / columns,
                    value_tiles: request.head_v_dim / columns,
                    raw_block_threads: 256,
                    launch_count: receipt.launch_count,
                    elapsed_us: started.elapsed().as_micros().min(u64::MAX as u128) as u64,
                    source_sha256: receipt.source_sha256,
                });
            }
        }
        let mut qkv = request.qkv_device_address as usize as *const f32;
        let mut z = request.z_device_address as usize as *const f32;
        let mut alpha = request.alpha_device_address as usize as *const f32;
        let mut beta = request.beta_device_address as usize as *const f32;
        let mut recurrent = request.recurrent_state_device_address as usize as *mut f32;
        let mut a_state = request.a_state_device_address as usize as *const f32;
        let mut dt_bias = request.dt_bias_device_address as usize as *const f32;
        let mut linear_norm = request.linear_norm_device_address as usize as *const f32;
        let mut output = request.output_device_address as usize as *mut f32;
        let mut rows = request.rows as u64;
        let mut num_k_heads = request.num_k_heads as u64;
        let mut num_v_heads = request.num_v_heads as u64;
        let mut head_k_dim = request.head_k_dim as u64;
        let mut head_v_dim = request.head_v_dim as u64;
        let mut direct_ssm_a = u64::from(request.direct_ssm_a);
        let mut kv_head_modulo_mapping = u64::from(request.kv_head_modulo_mapping);
        let mut epsilon = request.epsilon;
        let mut numeric_policy = if native_gates {
            request.numeric_policy & !1
        } else {
            request.numeric_policy
        };
        let output_blocks = request
            .rows
            .checked_mul(request.num_v_heads)
            .and_then(|value| u32::try_from(value).ok())
            .ok_or_else(|| "qwen35_tiled_recurrent_output_grid_overflow".to_string())?;
        // Keep the scratch locked through its last device consumer, not just preparation.
        let mut gates_owner = if register_warp && prepared_gates {
            Some(
                self.prepared_gates
                    .lock()
                    .map_err(|_| "recurrent_gates_poisoned")?,
            )
        } else {
            None
        };
        if let Some(owner) = gates_owner.as_mut() {
            let values = request
                .rows
                .checked_mul(request.num_v_heads)
                .ok_or("recurrent_gates_overflow")?;
            let bytes = values
                .checked_mul(8)
                .ok_or("recurrent_gates_bytes_overflow")?;
            if let Some(gates) = owner.as_ref() {
                if gates.allocation.bytes < bytes {
                    if gates.completion_recorded {
                        gates.completion.synchronize("recurrent_gates_grow")?;
                    }
                    **owner = None;
                } else if gates.completion_recorded && gates.last_stream != request.stream_address {
                    let stream = CudaSessionStream::borrow_address(
                        request.stream_address,
                        "recurrent_gates_reuse",
                    )?;
                    gates.completion.wait(&stream, "recurrent_gates_reuse")?;
                }
            }
            if owner.is_none() {
                **owner = Some(PreparedRecurrentGates {
                    allocation: allocate(bytes, "recurrent_gates")?,
                    completion: CudaSessionEvent::create("recurrent_gates_completion")?,
                    completion_recorded: false,
                    last_stream: request.stream_address,
                });
            }
            let gates = owner.as_mut().ok_or("recurrent_gates_missing")?;
            gates.last_stream = request.stream_address;
            let mut destination = gates.allocation.pointer;
            let mut args = [
                (&mut alpha as *mut *const f32).cast::<c_void>(),
                (&mut beta as *mut *const f32).cast::<c_void>(),
                (&mut a_state as *mut *const f32).cast::<c_void>(),
                (&mut dt_bias as *mut *const f32).cast::<c_void>(),
                (&mut destination as *mut *mut c_void).cast::<c_void>(),
                (&mut rows as *mut u64).cast::<c_void>(),
                (&mut num_v_heads as *mut u64).cast::<c_void>(),
                (&mut direct_ssm_a as *mut u64).cast::<c_void>(),
                (&mut numeric_policy as *mut u64).cast::<c_void>(),
            ];
            unsafe {
                self.module.launch_function(
                    self.prepare_gates_function,
                    [values.div_ceil(256) as u32, 1, 1],
                    [256, 1, 1],
                    0,
                    request.stream_address,
                    &mut args,
                )?;
            }
            beta = gates.allocation.pointer.cast();
            alpha = unsafe { gates.allocation.pointer.cast::<f32>().add(values) };
            numeric_policy |= 2;
        }
        let mut arguments = [
            (&mut qkv as *mut *const f32).cast::<c_void>(),
            (&mut z as *mut *const f32).cast::<c_void>(),
            (&mut alpha as *mut *const f32).cast::<c_void>(),
            (&mut beta as *mut *const f32).cast::<c_void>(),
            (&mut recurrent as *mut *mut f32).cast::<c_void>(),
            (&mut a_state as *mut *const f32).cast::<c_void>(),
            (&mut dt_bias as *mut *const f32).cast::<c_void>(),
            (&mut linear_norm as *mut *const f32).cast::<c_void>(),
            (&mut output as *mut *mut f32).cast::<c_void>(),
            (&mut rows as *mut u64).cast::<c_void>(),
            (&mut num_k_heads as *mut u64).cast::<c_void>(),
            (&mut num_v_heads as *mut u64).cast::<c_void>(),
            (&mut head_k_dim as *mut u64).cast::<c_void>(),
            (&mut head_v_dim as *mut u64).cast::<c_void>(),
            (&mut direct_ssm_a as *mut u64).cast::<c_void>(),
            (&mut kv_head_modulo_mapping as *mut u64).cast::<c_void>(),
            (&mut epsilon as *mut f32).cast::<c_void>(),
            (&mut numeric_policy as *mut u64).cast::<c_void>(),
        ];
        let tile_cols = if register_warp { 4 } else { request.tile_cols };
        let key_slices = if register_warp {
            32
        } else {
            request.key_slices
        };
        let value_tiles = request.head_v_dim.div_ceil(tile_cols);
        let raw_block_threads = tile_cols * key_slices;
        let raw_shared_values = request
            .head_v_dim
            .saturating_add(3)
            .max(raw_block_threads.saturating_add(2));
        let launches = (|| -> Result<(), String> {
            unsafe {
                self.module.launch_function(
                    if register_warp && prepared_gates && specialized_gates {
                        self.prepared_warp_function
                    } else if register_warp && (private_gates || prepared_gates) {
                        self.private_gates_function
                    } else if register_warp {
                        self.register_warp_function
                    } else {
                        self.raw_function
                    },
                    [request.num_v_heads as u32, value_tiles as u32, 1],
                    if register_warp {
                        [128, 1, 1]
                    } else {
                        [tile_cols as u32, key_slices as u32, 1]
                    },
                    raw_shared_values.saturating_mul(size_of::<f32>()) as u32,
                    request.stream_address,
                    &mut arguments,
                )?;
            }
            let mut output_numeric_policy = request.numeric_policy;
            arguments[17] = (&mut output_numeric_policy as *mut u64).cast::<c_void>();
            unsafe {
                self.module.launch_function(
                    self.output_function,
                    [output_blocks, 1, 1],
                    [request.head_v_dim as u32, 1, 1],
                    request
                        .head_v_dim
                        .saturating_add(3)
                        .saturating_mul(size_of::<f32>()) as u32,
                    request.stream_address,
                    &mut arguments,
                )?;
            }
            Ok(())
        })();
        if let Some(owner) = gates_owner.as_mut() {
            let gates = owner.as_mut().ok_or("recurrent_gates_missing")?;
            let stream = CudaSessionStream::borrow_address(
                request.stream_address,
                "recurrent_gates_completion",
            )?;
            if let Err(error) = gates.completion.record(&stream, "recurrent_gates_consumed") {
                // On an enqueue error, retire this request while its stream still exists.
                synchronize_stream(request.stream_address, "recurrent_gates_record_failed")?;
                gates.completion_recorded = false;
                return Err(error);
            }
            gates.completion_recorded = true;
        }
        launches?;
        Ok(Qwen35TiledRecurrentRowsReceipt {
            rows: request.rows,
            tile_cols,
            key_slices,
            value_tiles,
            raw_block_threads,
            launch_count: 2 + u32::from(register_warp && prepared_gates),
            elapsed_us: started.elapsed().as_micros().min(u64::MAX as u128) as u64,
            source_sha256: self.identity.source_sha256,
        })
    }

    pub fn execute_keyhead(
        &self,
        request: Qwen35TiledRecurrentRowsRequest<'_>,
    ) -> Result<Qwen35TiledRecurrentRowsReceipt, String> {
        request.validate()?;
        let started = Instant::now();
        let mut qkv = request.qkv_device_address as usize as *const f32;
        let mut z = request.z_device_address as usize as *const f32;
        let mut alpha = request.alpha_device_address as usize as *const f32;
        let mut beta = request.beta_device_address as usize as *const f32;
        let mut recurrent = request.recurrent_state_device_address as usize as *mut f32;
        let mut a_state = request.a_state_device_address as usize as *const f32;
        let mut dt_bias = request.dt_bias_device_address as usize as *const f32;
        let mut linear_norm = request.linear_norm_device_address as usize as *const f32;
        let mut output = request.output_device_address as usize as *mut f32;
        let mut rows = request.rows as u64;
        let mut num_k_heads = request.num_k_heads as u64;
        let mut num_v_heads = request.num_v_heads as u64;
        let mut head_k_dim = request.head_k_dim as u64;
        let mut head_v_dim = request.head_v_dim as u64;
        let mut direct_ssm_a = u64::from(request.direct_ssm_a);
        let mut kv_head_modulo_mapping = u64::from(request.kv_head_modulo_mapping);
        let mut epsilon = request.epsilon;
        let mut numeric_policy = request.numeric_policy;
        let mut arguments = [
            (&mut qkv as *mut *const f32).cast::<c_void>(),
            (&mut z as *mut *const f32).cast::<c_void>(),
            (&mut alpha as *mut *const f32).cast::<c_void>(),
            (&mut beta as *mut *const f32).cast::<c_void>(),
            (&mut recurrent as *mut *mut f32).cast::<c_void>(),
            (&mut a_state as *mut *const f32).cast::<c_void>(),
            (&mut dt_bias as *mut *const f32).cast::<c_void>(),
            (&mut linear_norm as *mut *const f32).cast::<c_void>(),
            (&mut output as *mut *mut f32).cast::<c_void>(),
            (&mut rows as *mut u64).cast::<c_void>(),
            (&mut num_k_heads as *mut u64).cast::<c_void>(),
            (&mut num_v_heads as *mut u64).cast::<c_void>(),
            (&mut head_k_dim as *mut u64).cast::<c_void>(),
            (&mut head_v_dim as *mut u64).cast::<c_void>(),
            (&mut direct_ssm_a as *mut u64).cast::<c_void>(),
            (&mut kv_head_modulo_mapping as *mut u64).cast::<c_void>(),
            (&mut epsilon as *mut f32).cast::<c_void>(),
            (&mut numeric_policy as *mut u64).cast::<c_void>(),
        ];
        const COLUMNS_PER_BLOCK: usize = 32;
        const KEY_SLICES: usize = 4;
        const VALUES_PER_KEY: usize = 3;
        const KEY_SIZE: usize = 128;
        let shared_values = KEY_SIZE * 2
            + VALUES_PER_KEY * KEY_SLICES * COLUMNS_PER_BLOCK
            + VALUES_PER_KEY * COLUMNS_PER_BLOCK
            + VALUES_PER_KEY * 2;
        unsafe {
            self.module.launch_function(
                self.keyhead_function,
                [request.num_k_heads as u32, 4, 1],
                [(COLUMNS_PER_BLOCK * KEY_SLICES) as u32, 1, 1],
                shared_values.saturating_mul(size_of::<f32>()) as u32,
                request.stream_address,
                &mut arguments,
            )?;
        }
        let output_blocks = request
            .rows
            .checked_mul(request.num_v_heads)
            .and_then(|value| u32::try_from(value).ok())
            .ok_or_else(|| "qwen35_keyhead_recurrent_output_grid_overflow".to_string())?;
        unsafe {
            self.module.launch_function(
                self.output_function,
                [output_blocks, 1, 1],
                [request.head_v_dim as u32, 1, 1],
                request
                    .head_v_dim
                    .saturating_add(3)
                    .saturating_mul(size_of::<f32>()) as u32,
                request.stream_address,
                &mut arguments,
            )?;
        }
        Ok(Qwen35TiledRecurrentRowsReceipt {
            rows: request.rows,
            tile_cols: COLUMNS_PER_BLOCK,
            key_slices: KEY_SLICES,
            value_tiles: 4,
            raw_block_threads: COLUMNS_PER_BLOCK * KEY_SLICES,
            launch_count: 2,
            elapsed_us: started.elapsed().as_micros().min(u64::MAX as u128) as u64,
            source_sha256: self.identity.source_sha256,
        })
    }

    pub fn execute_valuehead(
        &self,
        request: Qwen35TiledRecurrentRowsRequest<'_>,
    ) -> Result<Qwen35TiledRecurrentRowsReceipt, String> {
        request.validate()?;
        let started = Instant::now();
        let mut qkv = request.qkv_device_address as usize as *const f32;
        let mut z = request.z_device_address as usize as *const f32;
        let mut alpha = request.alpha_device_address as usize as *const f32;
        let mut beta = request.beta_device_address as usize as *const f32;
        let mut recurrent = request.recurrent_state_device_address as usize as *mut f32;
        let mut a_state = request.a_state_device_address as usize as *const f32;
        let mut dt_bias = request.dt_bias_device_address as usize as *const f32;
        let mut linear_norm = request.linear_norm_device_address as usize as *const f32;
        let mut output = request.output_device_address as usize as *mut f32;
        let mut rows = request.rows as u64;
        let mut num_k_heads = request.num_k_heads as u64;
        let mut num_v_heads = request.num_v_heads as u64;
        let mut head_k_dim = request.head_k_dim as u64;
        let mut head_v_dim = request.head_v_dim as u64;
        let mut direct_ssm_a = u64::from(request.direct_ssm_a);
        let mut kv_head_modulo_mapping = u64::from(request.kv_head_modulo_mapping);
        let mut epsilon = request.epsilon;
        let mut numeric_policy = request.numeric_policy;
        let mut arguments = [
            (&mut qkv as *mut *const f32).cast::<c_void>(),
            (&mut z as *mut *const f32).cast::<c_void>(),
            (&mut alpha as *mut *const f32).cast::<c_void>(),
            (&mut beta as *mut *const f32).cast::<c_void>(),
            (&mut recurrent as *mut *mut f32).cast::<c_void>(),
            (&mut a_state as *mut *const f32).cast::<c_void>(),
            (&mut dt_bias as *mut *const f32).cast::<c_void>(),
            (&mut linear_norm as *mut *const f32).cast::<c_void>(),
            (&mut output as *mut *mut f32).cast::<c_void>(),
            (&mut rows as *mut u64).cast::<c_void>(),
            (&mut num_k_heads as *mut u64).cast::<c_void>(),
            (&mut num_v_heads as *mut u64).cast::<c_void>(),
            (&mut head_k_dim as *mut u64).cast::<c_void>(),
            (&mut head_v_dim as *mut u64).cast::<c_void>(),
            (&mut direct_ssm_a as *mut u64).cast::<c_void>(),
            (&mut kv_head_modulo_mapping as *mut u64).cast::<c_void>(),
            (&mut epsilon as *mut f32).cast::<c_void>(),
            (&mut numeric_policy as *mut u64).cast::<c_void>(),
        ];
        const TILE_COLUMNS: usize = 32;
        const KEY_SIZE: usize = 128;
        let shared_values = KEY_SIZE * TILE_COLUMNS + KEY_SIZE * 2 + 2 + TILE_COLUMNS;
        unsafe {
            self.module.launch_function(
                self.valuehead_function,
                [request.num_v_heads as u32, 4, 1],
                [KEY_SIZE as u32, 1, 1],
                shared_values.saturating_mul(size_of::<f32>()) as u32,
                request.stream_address,
                &mut arguments,
            )?;
        }
        let output_blocks = request
            .rows
            .checked_mul(request.num_v_heads)
            .and_then(|value| u32::try_from(value).ok())
            .ok_or_else(|| "qwen35_valuehead_recurrent_output_grid_overflow".to_string())?;
        unsafe {
            self.module.launch_function(
                self.output_function,
                [output_blocks, 1, 1],
                [request.head_v_dim as u32, 1, 1],
                request
                    .head_v_dim
                    .saturating_add(3)
                    .saturating_mul(size_of::<f32>()) as u32,
                request.stream_address,
                &mut arguments,
            )?;
        }
        Ok(Qwen35TiledRecurrentRowsReceipt {
            rows: request.rows,
            tile_cols: TILE_COLUMNS,
            key_slices: 1,
            value_tiles: 4,
            raw_block_threads: KEY_SIZE,
            launch_count: 2,
            elapsed_us: started.elapsed().as_micros().min(u64::MAX as u128) as u64,
            source_sha256: self.identity.source_sha256,
        })
    }

    pub fn execute_keyhead_exact(
        &self,
        request: Qwen35TiledRecurrentRowsRequest<'_>,
    ) -> Result<Qwen35TiledRecurrentRowsReceipt, String> {
        request.validate()?;
        let started = Instant::now();
        let mut qkv = request.qkv_device_address as usize as *const f32;
        let mut z = request.z_device_address as usize as *const f32;
        let mut alpha = request.alpha_device_address as usize as *const f32;
        let mut beta = request.beta_device_address as usize as *const f32;
        let mut recurrent = request.recurrent_state_device_address as usize as *mut f32;
        let mut a_state = request.a_state_device_address as usize as *const f32;
        let mut dt_bias = request.dt_bias_device_address as usize as *const f32;
        let mut linear_norm = request.linear_norm_device_address as usize as *const f32;
        let mut output = request.output_device_address as usize as *mut f32;
        let mut rows = request.rows as u64;
        let mut num_k_heads = request.num_k_heads as u64;
        let mut num_v_heads = request.num_v_heads as u64;
        let mut head_k_dim = request.head_k_dim as u64;
        let mut head_v_dim = request.head_v_dim as u64;
        let mut direct_ssm_a = u64::from(request.direct_ssm_a);
        let mut kv_head_modulo_mapping = u64::from(request.kv_head_modulo_mapping);
        let mut epsilon = request.epsilon;
        let mut numeric_policy = request.numeric_policy;
        let mut arguments = [
            (&mut qkv as *mut *const f32).cast::<c_void>(),
            (&mut z as *mut *const f32).cast::<c_void>(),
            (&mut alpha as *mut *const f32).cast::<c_void>(),
            (&mut beta as *mut *const f32).cast::<c_void>(),
            (&mut recurrent as *mut *mut f32).cast::<c_void>(),
            (&mut a_state as *mut *const f32).cast::<c_void>(),
            (&mut dt_bias as *mut *const f32).cast::<c_void>(),
            (&mut linear_norm as *mut *const f32).cast::<c_void>(),
            (&mut output as *mut *mut f32).cast::<c_void>(),
            (&mut rows as *mut u64).cast::<c_void>(),
            (&mut num_k_heads as *mut u64).cast::<c_void>(),
            (&mut num_v_heads as *mut u64).cast::<c_void>(),
            (&mut head_k_dim as *mut u64).cast::<c_void>(),
            (&mut head_v_dim as *mut u64).cast::<c_void>(),
            (&mut direct_ssm_a as *mut u64).cast::<c_void>(),
            (&mut kv_head_modulo_mapping as *mut u64).cast::<c_void>(),
            (&mut epsilon as *mut f32).cast::<c_void>(),
            (&mut numeric_policy as *mut u64).cast::<c_void>(),
        ];
        const TILE_COLUMNS: usize = 16;
        const VALUES_PER_KEY: usize = 3;
        const KEY_SIZE: usize = 128;
        let shared_values = VALUES_PER_KEY * KEY_SIZE * TILE_COLUMNS
            + KEY_SIZE * 2
            + VALUES_PER_KEY * 2
            + VALUES_PER_KEY * TILE_COLUMNS;
        unsafe {
            self.module.launch_function(
                self.keyhead_exact_function,
                [request.num_k_heads as u32, 8, 1],
                [KEY_SIZE as u32, 1, 1],
                shared_values.saturating_mul(size_of::<f32>()) as u32,
                request.stream_address,
                &mut arguments,
            )?;
        }
        let output_blocks = request
            .rows
            .checked_mul(request.num_v_heads)
            .and_then(|value| u32::try_from(value).ok())
            .ok_or_else(|| "qwen35_keyhead_exact_output_grid_overflow".to_string())?;
        unsafe {
            self.module.launch_function(
                self.output_function,
                [output_blocks, 1, 1],
                [request.head_v_dim as u32, 1, 1],
                request
                    .head_v_dim
                    .saturating_add(3)
                    .saturating_mul(size_of::<f32>()) as u32,
                request.stream_address,
                &mut arguments,
            )?;
        }
        Ok(Qwen35TiledRecurrentRowsReceipt {
            rows: request.rows,
            tile_cols: TILE_COLUMNS,
            key_slices: 1,
            value_tiles: 8,
            raw_block_threads: KEY_SIZE,
            launch_count: 2,
            elapsed_us: started.elapsed().as_micros().min(u64::MAX as u128) as u64,
            source_sha256: self.identity.source_sha256,
        })
    }
}

fn private_gates_enabled() -> bool {
    matches!(
        std::env::var("LOKAI_ENGINE_CUDA_LINEAR_RECURRENT_WARP_PRIVATE_GATES").as_deref(),
        Ok("1" | "true" | "on")
    )
}

fn prepared_gates_enabled() -> bool {
    matches!(
        std::env::var("LOKAI_ENGINE_CUDA_LINEAR_RECURRENT_PREPARED_GATES").as_deref(),
        Ok("1" | "true" | "on")
    )
}

fn specialized_gates_enabled() -> bool {
    matches!(
        std::env::var("LOKAI_ENGINE_CUDA_LINEAR_RECURRENT_SPECIALIZED_GATES").as_deref(),
        Ok("1" | "true" | "on")
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg(target_os = "linux")]
    #[ignore = "requires exclusive CUDA device and NVRTC"]
    fn prepared_gates_survive_stream_retirement_and_workspace_growth() {
        use crate::qwen35_block_tail_runtime::{copy_device_to_host, copy_host_to_device};
        crate::cuda_session_stream::ensure_cuda_runtime_context(0).unwrap();
        fn upload(values: &[f32]) -> DeviceAllocation {
            let allocation =
                allocate(std::mem::size_of_val(values), "gates_lifetime_test").unwrap();
            copy_host_to_device(
                allocation.pointer,
                values.as_ptr().cast(),
                allocation.bytes,
                "gates_upload",
            )
            .unwrap();
            allocation
        }
        let session = Qwen35TiledRecurrentRowsSession::bind("compute_86").unwrap();
        let a = upload(&[-0.1; 48]);
        let dt = upload(&[0.0; 48]);
        let norm = upload(&[1.0; 128]);
        let initial = vec![0.001f32; 48 * 128 * 128];
        for rows in [1usize, 257, 64, 1] {
            let qkv = upload(
                &(0..rows * 10240)
                    .map(|i| (i % 37) as f32 * 0.001 - 0.018)
                    .collect::<Vec<_>>(),
            );
            let z = upload(&vec![0.7; rows * 6144]);
            let alpha = upload(&vec![0.1; rows * 48]);
            let beta = upload(&vec![0.3; rows * 48]);
            let mut results = Vec::new();
            for prepared in [false, true, true] {
                let stream = CudaSessionStream::create("gates_lifetime_test").unwrap();
                let state = upload(&initial);
                let output = upload(&vec![0.0; rows * 6144]);
                let request = Qwen35TiledRecurrentRowsRequest {
                    qkv_device_address: qkv.pointer as u64,
                    z_device_address: z.pointer as u64,
                    alpha_device_address: alpha.pointer as u64,
                    beta_device_address: beta.pointer as u64,
                    recurrent_state_device_address: state.pointer as u64,
                    a_state_device_address: a.pointer as u64,
                    dt_bias_device_address: dt.pointer as u64,
                    linear_norm_device_address: norm.pointer as u64,
                    output_device_address: output.pointer as u64,
                    rows,
                    num_k_heads: 16,
                    num_v_heads: 48,
                    head_k_dim: 128,
                    head_v_dim: 128,
                    direct_ssm_a: true,
                    kv_head_modulo_mapping: true,
                    epsilon: 1e-6,
                    numeric_policy: 9,
                    tile_cols: 64,
                    key_slices: 1,
                    stream_address: stream.address(),
                    label: "gates_lifetime_test",
                };
                let receipt = session
                    .execute_impl(request, true, true, true, prepared, true)
                    .unwrap();
                assert_eq!(receipt.launch_count, 2 + u32::from(prepared));
                // Destroy the actual producer stream while its scratch remains cached.
                drop(stream);
                let mut output_values = vec![0f32; rows * 6144];
                let mut state_values = vec![0f32; initial.len()];
                copy_device_to_host(
                    output_values.as_mut_ptr().cast(),
                    output.pointer,
                    output.bytes,
                    "gates_output",
                )
                .unwrap();
                copy_device_to_host(
                    state_values.as_mut_ptr().cast(),
                    state.pointer,
                    state.bytes,
                    "gates_state",
                )
                .unwrap();
                assert!(output_values
                    .iter()
                    .chain(&state_values)
                    .all(|v| v.is_finite()));
                results.push((output_values, state_values));
            }
            for candidate in &results[1..] {
                assert_eq!(
                    results[0].0.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    candidate.0.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                );
                assert_eq!(
                    results[0].1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    candidate.1.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                );
            }
        }
    }

    #[test]
    #[cfg(target_os = "linux")]
    #[ignore = "requires CUDA device and NVRTC"]
    fn register_warp_preserves_recurrence_with_bounded_reduction_error() {
        use crate::qwen35_block_tail_runtime::{
            allocate, copy_device_to_host, copy_host_to_device, synchronize_stream,
            DeviceAllocation,
        };
        fn upload(values: &[f32]) -> DeviceAllocation {
            let a = allocate(std::mem::size_of_val(values), "register_warp_test").unwrap();
            copy_host_to_device(a.pointer, values.as_ptr().cast(), a.bytes, "warp_upload").unwrap();
            a
        }
        let initial: Vec<f32> = (0..48 * 128 * 128)
            .map(|i| (i % 31) as f32 * 0.0001)
            .collect();
        let _seed = upload(&[0.0]);
        let baseline = bind_bundled_cuda_module(
            "warp_recurrent_oracle",
            "q1_q8_ffn_runtime.cu",
            "compute_86",
            include_str!("q1_q8_ffn_runtime.cu"),
            CudaNvrtcMathMode::Strict,
        )
        .unwrap();
        let function = baseline
            .required_function("q1_linear_recurrent_rows_f32")
            .unwrap();
        let candidate = Qwen35TiledRecurrentRowsSession::bind("compute_86").unwrap();
        let a = upload(&[-0.1; 48]);
        let dt = upload(&[0.0; 48]);
        let norm = upload(&[1.0; 128]);
        for rows in [1usize, 257, 4096, 8192] {
            let qkv = upload(
                &(0..rows * 10240)
                    .map(|i| (i % 37) as f32 * 0.001 - 0.018)
                    .collect::<Vec<_>>(),
            );
            let z = upload(&vec![0.7; rows * 6144]);
            let alpha = upload(&vec![0.1; rows * 48]);
            let beta = upload(&vec![0.3; rows * 48]);
            for modulo in [false, true] {
                let mut results = Vec::new();
                for variant in 0..9 {
                    let state = upload(&initial);
                    let output = upload(&vec![0.0; rows * 6144]);
                    let started = Instant::now();
                    if variant != 0 {
                        let request = Qwen35TiledRecurrentRowsRequest {
                            qkv_device_address: qkv.pointer as u64,
                            z_device_address: z.pointer as u64,
                            alpha_device_address: alpha.pointer as u64,
                            beta_device_address: beta.pointer as u64,
                            recurrent_state_device_address: state.pointer as u64,
                            a_state_device_address: a.pointer as u64,
                            dt_bias_device_address: dt.pointer as u64,
                            linear_norm_device_address: norm.pointer as u64,
                            output_device_address: output.pointer as u64,
                            rows,
                            num_k_heads: 16,
                            num_v_heads: 48,
                            head_k_dim: 128,
                            head_v_dim: 128,
                            direct_ssm_a: true,
                            kv_head_modulo_mapping: modulo,
                            epsilon: 1e-6,
                            numeric_policy: 9,
                            tile_cols: 64,
                            key_slices: 1,
                            stream_address: 0,
                            label: "register_warp_test",
                        };
                        candidate
                            .execute_impl(
                                request,
                                true,
                                matches!(variant, 2 | 4 | 6 | 8),
                                matches!(variant, 3 | 4),
                                variant >= 5,
                                variant >= 7,
                            )
                            .unwrap();
                    } else {
                        let mut values = [
                            qkv.pointer as u64,
                            z.pointer as u64,
                            alpha.pointer as u64,
                            beta.pointer as u64,
                            state.pointer as u64,
                            a.pointer as u64,
                            dt.pointer as u64,
                            norm.pointer as u64,
                            output.pointer as u64,
                            rows as u64,
                            16,
                            48,
                            128,
                            128,
                            1,
                            u64::from(modulo),
                            0,
                            9,
                        ];
                        let mut epsilon = 1e-6f32;
                        let mut args: [*mut c_void; 18] =
                            std::array::from_fn(|i| (&mut values[i] as *mut u64).cast());
                        args[16] = (&mut epsilon as *mut f32).cast();
                        unsafe {
                            baseline
                                .launch_function(
                                    function,
                                    [48, 1, 1],
                                    [1024, 1, 1],
                                    (515 * 4) as u32,
                                    0,
                                    &mut args,
                                )
                                .unwrap();
                        }
                    }
                    synchronize_stream(0, "register_warp_test").unwrap();
                    println!(
                        "rows={rows} modulo={modulo} variant={variant} kernel_boundary_us={}",
                        started.elapsed().as_micros()
                    );
                    let mut state_values = vec![0f32; initial.len()];
                    let mut outputs = vec![0f32; rows * 6144];
                    copy_device_to_host(
                        state_values.as_mut_ptr().cast(),
                        state.pointer,
                        state.bytes,
                        "warp_state",
                    )
                    .unwrap();
                    copy_device_to_host(
                        outputs.as_mut_ptr().cast(),
                        output.pointer,
                        output.bytes,
                        "warp_output",
                    )
                    .unwrap();
                    results.push((state_values, outputs));
                }
                for variant in 1..9 {
                    for (name, left, right) in [
                        ("state", &results[0].0, &results[variant].0),
                        ("output", &results[0].1, &results[variant].1),
                    ] {
                        assert!(left.iter().chain(right.iter()).all(|x| x.is_finite()));
                        let error = left
                            .iter()
                            .zip(right.iter())
                            .map(|(a, b)| (a - b).abs())
                            .fold(0f32, f32::max);
                        println!("rows={rows} modulo={modulo} variant={variant} {name}_max_abs_error={error}");
                        assert!(error < 1e-4, "{name} error={error}");
                    }
                }
                for (control, candidate) in [(1, 3), (2, 4), (1, 5), (2, 6), (5, 7), (6, 8)] {
                    for (left, right) in [
                        (&results[control].0, &results[candidate].0),
                        (&results[control].1, &results[candidate].1),
                    ] {
                        assert!(
                            left.iter()
                                .zip(right)
                                .all(|(a, b)| a.to_bits() == b.to_bits()),
                            "private gates changed recurrence: rows={rows} modulo={modulo}"
                        );
                    }
                }
            }
        }
    }

    fn request() -> Qwen35TiledRecurrentRowsRequest<'static> {
        Qwen35TiledRecurrentRowsRequest {
            qkv_device_address: 1,
            z_device_address: 2,
            alpha_device_address: 3,
            beta_device_address: 4,
            recurrent_state_device_address: 5,
            a_state_device_address: 6,
            dt_bias_device_address: 7,
            linear_norm_device_address: 8,
            output_device_address: 9,
            rows: 256,
            num_k_heads: 16,
            num_v_heads: 48,
            head_k_dim: 128,
            head_v_dim: 128,
            direct_ssm_a: false,
            kv_head_modulo_mapping: true,
            epsilon: 1.0e-6,
            numeric_policy: 1,
            tile_cols: 64,
            key_slices: 1,
            stream_address: 0,
            label: "test.tiled_recurrent",
        }
    }

    #[test]
    fn exact_qwen_geometry_is_admitted() {
        assert_eq!(request().validate(), Ok(()));
    }

    #[test]
    fn qwen4_register_geometry_does_not_admit_specialized_three_value_kernels() {
        let mut value = request();
        value.num_v_heads = 32;
        assert_eq!(value.validate_register_geometry(), Ok(()));
        assert!(value.validate().is_err());
        for invalid in [0, 16, 31, 33, usize::MAX] {
            value.num_v_heads = invalid;
            assert!(value.validate_register_geometry().is_err());
        }
    }

    #[test]
    fn oversized_block_or_other_geometry_fails_closed() {
        let mut value = request();
        value.key_slices = 32;
        assert!(value.validate().is_err());
        value = request();
        value.head_v_dim = 64;
        assert!(value.validate().is_err());
    }

    #[test]
    fn flash_next_sigmoid_gate_policy_remains_encoded() {
        assert!(SOURCE.contains("numeric_policy & 8ULL"));
        assert!(SOURCE.contains("1.0f / (1.0f + z_exp)"));
    }

    #[test]
    fn prompt_keyhead_kernel_keeps_state_across_rows() {
        assert!(SOURCE.contains("lokai_qwen35_linear_recurrent_rows_keyhead_f32"));
        assert!(SOURCE.contains("float local_state[values_per_key][columns_per_block]"));
        assert!(SOURCE.contains("for (unsigned long long row = 0ULL; row < rows; ++row)"));
    }

    #[test]
    fn prompt_valuehead_kernel_preserves_serial_key_reduction() {
        assert!(SOURCE.contains("lokai_qwen35_linear_recurrent_rows_valuehead_f32"));
        assert!(SOURCE.contains("float* state_tile = scratch"));
        assert!(SOURCE.contains("for (unsigned int item = 0U; item < key_size; ++item)"));
    }

    #[test]
    fn prompt_keyhead_exact_kernel_groups_three_value_heads() {
        assert!(SOURCE.contains("lokai_qwen35_linear_recurrent_rows_keyhead_exact_f32"));
        assert!(SOURCE.contains("constexpr unsigned int tile_columns = 16U"));
        assert!(SOURCE.contains("constexpr unsigned int values_per_key = 3U"));
    }
}
