//! Same-stream CUDA execution for packed-QKV noncausal attention.

use crate::cuda_nvrtc_module::{bind_bundled_cuda_module, CudaNvrtcMathMode, CudaNvrtcModule};
use crate::qwen35_block_tail_runtime::{open_first, symbol};
use libc::{c_int, c_uint, c_void};
use std::sync::OnceLock;
use std::time::Instant;

const KERNEL_SOURCE: &str = include_str!("noncausal_attention_kernels.cu");
const MAX_DYNAMIC_SHARED_BYTES: usize = 48 * 1024;
const KEY_TILE_ROWS: usize = 16;

type CudaFunction = *mut c_void;
type CudaStream = *mut c_void;
type CuLaunchKernel = unsafe extern "C" fn(
    CudaFunction,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    CudaStream,
    *mut *mut c_void,
    *mut *mut c_void,
) -> c_int;

#[derive(Clone, Copy)]
struct DriverApi {
    _handle: usize,
    launch_kernel: CuLaunchKernel,
}

unsafe impl Send for DriverApi {}
unsafe impl Sync for DriverApi {}

static DRIVER: OnceLock<Result<DriverApi, String>> = OnceLock::new();

fn driver_api() -> Result<DriverApi, String> {
    DRIVER
        .get_or_init(|| {
            let handle = open_first(&["libcuda.so.1", "libcuda.so"])?;
            unsafe {
                Ok(DriverApi {
                    _handle: handle,
                    launch_kernel: symbol(handle, "cuLaunchKernel")?,
                })
            }
        })
        .clone()
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CudaNoncausalAttentionRequest {
    pub packed_qkv_f32_device_address: u64,
    pub rotary_cos_f32_device_address: u64,
    pub rotary_sin_f32_device_address: u64,
    pub sequence_offsets_i32_device_address: u64,
    pub output_f32_device_address: u64,
    pub rows: usize,
    pub sequence_count: usize,
    pub head_count: usize,
    pub head_dim: usize,
    pub scale: f32,
    pub block_threads: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaNoncausalAttentionReceipt {
    pub elapsed_us: u64,
    pub launch_count: u64,
    pub dynamic_shared_bytes: u64,
    pub completion_deferred_to_caller: bool,
}

pub struct CudaNoncausalAttentionSession {
    _module: CudaNvrtcModule,
    function: usize,
    stream_address: u64,
}

unsafe impl Send for CudaNoncausalAttentionSession {}

impl CudaNoncausalAttentionSession {
    pub fn create(architecture: &str, stream_address: u64) -> Result<Self, String> {
        let module = bind_bundled_cuda_module(
            "noncausal_attention_tiled_online_v2",
            "lokai_noncausal_attention_tiled_online.cu",
            architecture,
            KERNEL_SOURCE,
            CudaNvrtcMathMode::Default,
        )?;
        let function = module.required_function("lokai_noncausal_attention_tiled_online_f32")?;
        Ok(Self {
            _module: module,
            function,
            stream_address,
        })
    }

    pub fn enqueue(
        &mut self,
        request: CudaNoncausalAttentionRequest,
    ) -> Result<CudaNoncausalAttentionReceipt, String> {
        validate_request(request)?;
        let shared_bytes = KEY_TILE_ROWS
            .checked_mul(request.head_dim)
            .and_then(|values| values.checked_mul(2))
            .and_then(|values| values.checked_mul(std::mem::size_of::<f32>()))
            .ok_or_else(|| "noncausal_attention_shared_bytes_overflow".to_string())?;
        if shared_bytes > MAX_DYNAMIC_SHARED_BYTES {
            return Err(format!(
                "noncausal_attention_shared_bytes_exceed_limit:{shared_bytes}>{MAX_DYNAMIC_SHARED_BYTES}"
            ));
        }

        let mut packed_qkv = request.packed_qkv_f32_device_address as usize as *const f32;
        let mut rotary_cos = request.rotary_cos_f32_device_address as usize as *const f32;
        let mut rotary_sin = request.rotary_sin_f32_device_address as usize as *const f32;
        let mut sequence_offsets =
            request.sequence_offsets_i32_device_address as usize as *const i32;
        let mut output = request.output_f32_device_address as usize as *mut f32;
        let mut rows = request.rows as u64;
        let mut sequence_count = request.sequence_count as u64;
        let mut head_count = request.head_count as u64;
        let mut head_dim = request.head_dim as u64;
        let mut scale = request.scale;
        let mut args = [
            arg(&mut packed_qkv),
            arg(&mut rotary_cos),
            arg(&mut rotary_sin),
            arg(&mut sequence_offsets),
            arg(&mut output),
            arg(&mut rows),
            arg(&mut sequence_count),
            arg(&mut head_count),
            arg(&mut head_dim),
            arg(&mut scale),
        ];
        let query_warps = (request.block_threads / 32) as usize;
        let query_blocks = request.rows.div_ceil(query_warps);
        let started = Instant::now();
        let status = unsafe {
            (driver_api()?.launch_kernel)(
                self.function as CudaFunction,
                query_blocks as u32,
                request.head_count as u32,
                1,
                request.block_threads,
                1,
                1,
                shared_bytes as u32,
                self.stream_address as usize as CudaStream,
                args.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        if status != 0 {
            return Err(format!("noncausal_attention_launch_failed:{status}"));
        }
        Ok(CudaNoncausalAttentionReceipt {
            elapsed_us: started.elapsed().as_micros().min(u64::MAX as u128) as u64,
            launch_count: 1,
            dynamic_shared_bytes: shared_bytes as u64,
            completion_deferred_to_caller: true,
        })
    }
}

fn validate_request(request: CudaNoncausalAttentionRequest) -> Result<(), String> {
    if request.packed_qkv_f32_device_address == 0
        || request.rotary_cos_f32_device_address == 0
        || request.rotary_sin_f32_device_address == 0
        || request.sequence_offsets_i32_device_address == 0
        || request.output_f32_device_address == 0
    {
        return Err("noncausal_attention_null_device_address".into());
    }
    if request.rows == 0
        || request.sequence_count != 1
        || request.head_count == 0
        || request.head_count > 256
        || request.head_dim < 2
        || request.head_dim > 256
        || request.head_dim % 2 != 0
        || !request.scale.is_finite()
        || request.scale <= 0.0
        || !matches!(request.block_threads, 64 | 128 | 256)
    {
        return Err("noncausal_attention_invalid_geometry".into());
    }
    u32::try_from(request.rows).map_err(|_| "noncausal_attention_rows_exceed_u32".to_string())?;
    u32::try_from(request.head_count)
        .map_err(|_| "noncausal_attention_heads_exceed_u32".to_string())?;
    Ok(())
}

fn arg<T>(value: &mut T) -> *mut c_void {
    (value as *mut T).cast()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_attention_geometry_before_cuda() {
        let request = CudaNoncausalAttentionRequest {
            packed_qkv_f32_device_address: 1,
            rotary_cos_f32_device_address: 2,
            rotary_sin_f32_device_address: 3,
            sequence_offsets_i32_device_address: 4,
            output_f32_device_address: 5,
            rows: 196,
            sequence_count: 1,
            head_count: 16,
            head_dim: 71,
            scale: 1.0,
            block_threads: 128,
        };
        assert_eq!(
            validate_request(request).unwrap_err(),
            "noncausal_attention_invalid_geometry"
        );

        let mut request = request;
        request.head_dim = 72;
        request.sequence_count = 2;
        assert_eq!(
            validate_request(request).unwrap_err(),
            "noncausal_attention_invalid_geometry"
        );
    }
}
