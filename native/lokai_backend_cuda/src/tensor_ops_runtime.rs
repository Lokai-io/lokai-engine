//! Same-stream CUDA execution for reusable tensor operations.

use crate::cuda_nvrtc_module::{bind_bundled_cuda_module, CudaNvrtcMathMode, CudaNvrtcModule};
use crate::qwen35_block_tail_runtime::{open_first, symbol};
use crate::tensor_ops_component_contract::*;
use libc::{c_int, c_uint, c_void};
use std::sync::OnceLock;
use std::time::Instant;

const KERNEL_SOURCE: &str = include_str!("tensor_ops_kernels.cu");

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
pub struct CudaTensorOpsRequest {
    pub operation: u32,
    pub block_threads: u32,
    pub input0_device_address: u64,
    pub input1_device_address: u64,
    pub input2_device_address: u64,
    pub output_device_address: u64,
    pub rows: usize,
    pub cols: usize,
    pub eps: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaTensorOpsReceipt {
    pub elapsed_us: u64,
    pub launch_count: u64,
    pub dynamic_shared_bytes: u64,
    pub completion_deferred_to_caller: bool,
}

pub struct CudaTensorOpsSession {
    _module: CudaNvrtcModule,
    functions: [usize; 6],
    stream_address: u64,
}

unsafe impl Send for CudaTensorOpsSession {}

impl CudaTensorOpsSession {
    pub fn create(architecture: &str, stream_address: u64) -> Result<Self, String> {
        let module = bind_bundled_cuda_module(
            "tensor_ops_v1",
            "lokai_tensor_ops.cu",
            architecture,
            KERNEL_SOURCE,
            CudaNvrtcMathMode::Default,
        )?;
        let functions = [
            module.required_function("lokai_tensor_f32_to_bf16")? as usize,
            module.required_function("lokai_tensor_bias_add_f32")? as usize,
            module.required_function("lokai_tensor_bias_residual_f32")? as usize,
            module.required_function("lokai_tensor_layer_norm_affine_f32_to_bf16")? as usize,
            module.required_function("lokai_tensor_bias_gelu_f32_to_bf16")? as usize,
            module.required_function("lokai_tensor_layer_norm_affine_f32_to_bf16_serial_moments")?
                as usize,
        ];
        Ok(Self {
            _module: module,
            functions,
            stream_address,
        })
    }

    pub fn enqueue(
        &mut self,
        request: CudaTensorOpsRequest,
    ) -> Result<CudaTensorOpsReceipt, String> {
        if request.rows.checked_mul(request.cols)
            .is_some_and(|values| values <= TENSOR_OPS_MAX_VALUES_V1 as usize)
        {
            return self.enqueue_chunk(request);
        }
        let started = Instant::now();
        let mut receipt = CudaTensorOpsReceipt {
            elapsed_us: 0,
            launch_count: 0,
            dynamic_shared_bytes: 0,
            completion_deferred_to_caller: true,
        };
        for chunk in request_chunks(request)? {
            let result = self.enqueue_chunk(chunk)?;
            receipt.launch_count += result.launch_count;
            receipt.dynamic_shared_bytes = receipt.dynamic_shared_bytes.max(result.dynamic_shared_bytes);
        }
        receipt.elapsed_us = started.elapsed().as_micros().min(u64::MAX as u128) as u64;
        Ok(receipt)
    }

    fn enqueue_chunk(
        &mut self,
        request: CudaTensorOpsRequest,
    ) -> Result<CudaTensorOpsReceipt, String> {
        validate_request(request)?;
        let values = request
            .rows
            .checked_mul(request.cols)
            .ok_or_else(|| "tensor_ops_values_overflow".to_string())?;
        let mut input0 = request.input0_device_address as usize as *const c_void;
        let mut input1 = request.input1_device_address as usize as *const c_void;
        let mut input2 = request.input2_device_address as usize as *const c_void;
        let mut output = request.output_device_address as usize as *mut c_void;
        let mut rows = request.rows as u64;
        let mut cols = request.cols as u64;
        let mut eps = request.eps;
        let mut value_count = values as u64;
        let (function, grid_x, shared_bytes, mut args) = match request.operation {
            TENSOR_OP_F32_TO_BF16 => (
                self.functions[0],
                values.div_ceil(request.block_threads as usize),
                0usize,
                vec![arg(&mut input0), arg(&mut output), arg(&mut value_count)],
            ),
            TENSOR_OP_BIAS_ADD_F32 | TENSOR_OP_BIAS_GELU_F32_TO_BF16 => (
                self.functions[if request.operation == TENSOR_OP_BIAS_ADD_F32 {
                    1
                } else {
                    4
                }],
                values.div_ceil(request.block_threads as usize),
                0usize,
                vec![
                    arg(&mut input0),
                    arg(&mut input1),
                    arg(&mut output),
                    arg(&mut rows),
                    arg(&mut cols),
                ],
            ),
            TENSOR_OP_BIAS_RESIDUAL_F32 => (
                self.functions[2],
                values.div_ceil(request.block_threads as usize),
                0usize,
                vec![
                    arg(&mut input0),
                    arg(&mut input1),
                    arg(&mut input2),
                    arg(&mut output),
                    arg(&mut rows),
                    arg(&mut cols),
                ],
            ),
            TENSOR_OP_LAYER_NORM_AFFINE_F32_TO_BF16 => (
                self.functions[layer_norm_function_index(request.block_threads)],
                request.rows,
                request.block_threads as usize * std::mem::size_of::<f32>(),
                vec![
                    arg(&mut input0),
                    arg(&mut input1),
                    arg(&mut input2),
                    arg(&mut output),
                    arg(&mut rows),
                    arg(&mut cols),
                    arg(&mut eps),
                ],
            ),
            _ => return Err("tensor_ops_operation_invalid".into()),
        };
        let started = Instant::now();
        let status = unsafe {
            (driver_api()?.launch_kernel)(
                function as CudaFunction,
                u32::try_from(grid_x).map_err(|_| "tensor_ops_grid_exceeds_u32")?,
                1,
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
            return Err(format!("tensor_ops_launch_failed:{status}"));
        }
        Ok(CudaTensorOpsReceipt {
            elapsed_us: started.elapsed().as_micros().min(u64::MAX as u128) as u64,
            launch_count: 1,
            dynamic_shared_bytes: shared_bytes as u64,
            completion_deferred_to_caller: true,
        })
    }
}

fn request_chunks(request: CudaTensorOpsRequest) -> Result<impl Iterator<Item = CudaTensorOpsRequest>, String> {
    let values = request.rows.checked_mul(request.cols)
        .ok_or_else(|| "tensor_ops_values_overflow".to_string())?;
    let rows_per_launch = (TENSOR_OPS_MAX_VALUES_V1 as usize)
        .checked_div(request.cols)
        .filter(|rows| *rows > 0)
        .ok_or_else(|| "tensor_ops_columns_exceed_launch_contract".to_string())?;
    validate_request(CudaTensorOpsRequest { rows: request.rows.min(rows_per_launch), ..request })?;
    let output_element_bytes = if matches!(request.operation, TENSOR_OP_BIAS_ADD_F32 | TENSOR_OP_BIAS_RESIDUAL_F32) {
        4usize
    } else {
        2usize
    };
    // Validate the complete address arithmetic before submitting any chunk.
    // Allocations remain owned/validated by the caller; this ABI owns launch geometry.
    // Bias-residual uses input1 for the row-varying F32 residual and input2
    // for the per-column BF16 bias. Affine/bias operands never advance by row.
    for (address, count, element_bytes) in [
        (request.input0_device_address, values, 4usize),
        (request.output_device_address, values, output_element_bytes),
        (request.input1_device_address,
            if request.operation == TENSOR_OP_BIAS_RESIDUAL_F32 { values } else { request.cols },
            if request.operation == TENSOR_OP_BIAS_RESIDUAL_F32 { 4 } else { 2 }),
        (request.input2_device_address, request.cols, 2usize),
    ] {
        if address != 0 {
            let span = count.checked_mul(element_bytes)
                .ok_or_else(|| "tensor_ops_byte_span_overflow".to_string())?;
            address.checked_add(span as u64)
                .ok_or_else(|| "tensor_ops_address_span_overflow".to_string())?;
        }
    }
    Ok((0..request.rows).step_by(rows_per_launch).map(move |start| {
        let offset = (start * request.cols) as u64;
        CudaTensorOpsRequest {
            input0_device_address: request.input0_device_address + offset * 4,
            output_device_address: request.output_device_address + offset * output_element_bytes as u64,
            input1_device_address: if request.operation == TENSOR_OP_BIAS_RESIDUAL_F32 {
                request.input1_device_address + offset * 4
            } else {
                request.input1_device_address
            },
            rows: rows_per_launch.min(request.rows - start),
            ..request
        }
    }))
}

fn layer_norm_function_index(block_threads: u32) -> usize {
    if block_threads == 64 {
        5
    } else {
        3
    }
}

fn validate_request(request: CudaTensorOpsRequest) -> Result<(), String> {
    let abi = TensorOpsExecuteV1 {
        abi_version: TENSOR_OPS_ABI_V1,
        struct_size: std::mem::size_of::<TensorOpsExecuteV1>() as u32,
        operation: request.operation,
        block_threads: request.block_threads,
        input0_device_address: request.input0_device_address,
        input1_device_address: request.input1_device_address,
        input2_device_address: request.input2_device_address,
        output_device_address: request.output_device_address,
        rows: request.rows as u64,
        cols: request.cols as u64,
        eps: request.eps,
        reserved_u32: 0,
        reserved: [0; 8],
    };
    if !abi.is_well_formed() {
        return Err("tensor_ops_invalid_request".into());
    }
    Ok(())
}

fn arg<T>(value: &mut T) -> *mut c_void {
    (value as *mut T).cast()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_request_before_cuda() {
        let request = CudaTensorOpsRequest {
            operation: TENSOR_OP_F32_TO_BF16,
            block_threads: 256,
            input0_device_address: 1,
            input1_device_address: 2,
            input2_device_address: 0,
            output_device_address: 3,
            rows: 1,
            cols: 16,
            eps: 0.0,
        };
        assert_eq!(
            validate_request(request).unwrap_err(),
            "tensor_ops_invalid_request"
        );
    }

    #[test]
    fn selects_serial_moments_only_for_the_64_thread_layer_norm_route() {
        assert_eq!(layer_norm_function_index(64), 5);
        assert_eq!(layer_norm_function_index(128), 3);
        assert_eq!(layer_norm_function_index(256), 3);
    }

    fn large_request(operation: u32) -> CudaTensorOpsRequest {
        CudaTensorOpsRequest {
            operation, block_threads: 256,
            input0_device_address: 4096,
            input1_device_address: if operation == TENSOR_OP_F32_TO_BF16 { 0 } else { 8192 },
            input2_device_address: if matches!(operation, TENSOR_OP_BIAS_RESIDUAL_F32 | TENSOR_OP_LAYER_NORM_AFFINE_F32_TO_BF16) { 12288 } else { 0 },
            output_device_address: 16384,
            rows: 16_384, cols: 10_240,
            eps: if operation == TENSOR_OP_LAYER_NORM_AFFINE_F32_TO_BF16 { 1e-6 } else { 0.0 },
        }
    }

    #[test]
    fn tiles_large_rows_without_changing_bias_or_affine_parameters() {
        for operation in 1..=5 {
            let request = large_request(operation);
            let chunks: Vec<_> = request_chunks(request).unwrap().collect();
            assert_eq!(chunks.len(), 2);
            assert_eq!(chunks.iter().map(|chunk| chunk.rows).sum::<usize>(), request.rows);
            for chunk in &chunks { validate_request(*chunk).unwrap(); }
            let offset = (chunks[0].rows * request.cols) as u64;
            assert_eq!(chunks[1].input0_device_address, request.input0_device_address + offset * 4);
            assert_eq!(chunks[1].input1_device_address, request.input1_device_address + if operation == TENSOR_OP_BIAS_RESIDUAL_F32 { offset * 4 } else { 0 });
            assert_eq!(chunks[1].input2_device_address, request.input2_device_address);
            let output_bytes = if matches!(operation, TENSOR_OP_BIAS_ADD_F32 | TENSOR_OP_BIAS_RESIDUAL_F32) { 4 } else { 2 };
            assert_eq!(chunks[1].output_device_address, request.output_device_address + offset * output_bytes);
        }
    }

    #[test]
    fn rejects_overflow_before_producing_any_launch() {
        let mut request = large_request(TENSOR_OP_F32_TO_BF16);
        request.rows = usize::MAX;
        assert!(request_chunks(request).is_err());
        request = large_request(TENSOR_OP_F32_TO_BF16);
        request.output_device_address = u64::MAX - 1;
        assert!(request_chunks(request).is_err());
        request = large_request(TENSOR_OP_F32_TO_BF16);
        request.input1_device_address = 1;
        assert!(request_chunks(request).is_err());
    }

    #[test]
    fn small_requests_keep_the_original_single_launch() {
        let mut request = large_request(TENSOR_OP_F32_TO_BF16);
        request.rows = 8192;
        assert_eq!(request_chunks(request).unwrap().collect::<Vec<_>>(), vec![request]);
    }

    #[test]
    #[ignore = "requires CUDA device and about 1 GiB VRAM"]
    fn converts_beyond_the_single_launch_limit_on_cuda() {
        use crate::qwen35_block_tail_runtime::{allocate, copy_device_to_host, copy_host_to_device, synchronize_stream};
        let mut request = large_request(TENSOR_OP_F32_TO_BF16);
        let values = request.rows * request.cols;
        let data: Vec<f32> = (0..values).map(|i| (i % 997) as f32 * 0.03125 - 10.0).collect();
        let input = allocate(values * 4, "large_tensor_ops_input").unwrap();
        let output = allocate(values * 2, "large_tensor_ops_output").unwrap();
        copy_host_to_device(input.pointer, data.as_ptr().cast(), input.bytes, "large_tensor_ops_upload").unwrap();
        request.input0_device_address = input.pointer as u64;
        request.output_device_address = output.pointer as u64;
        let mut session = CudaTensorOpsSession::create("compute_86", 0).unwrap();
        let receipt = session.enqueue(request).unwrap();
        synchronize_stream(0, "large_tensor_ops_completion").unwrap();
        assert_eq!(receipt.launch_count, 2);
        let split = (TENSOR_OPS_MAX_VALUES_V1 as usize / request.cols) * request.cols;
        for index in [0, split - 1, split, split + 1, values - 1] {
            let mut actual = 0u16;
            copy_device_to_host((&mut actual as *mut u16).cast(),
                unsafe { output.pointer.cast::<u16>().add(index) }.cast(), 2,
                "large_tensor_ops_sample").unwrap();
            let bits = data[index].to_bits();
            let expected = (bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) >> 16) as u16;
            assert_eq!(actual, expected, "index={index}");
        }
    }
}
