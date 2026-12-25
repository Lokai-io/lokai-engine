#[cfg(target_os = "linux")]
mod linux {
    use libloading::{Library, Symbol};
    use serde_json::json;
    use std::ffi::c_void;

    const CUDA_SUCCESS: i32 = 0;
    const CUDA_MEMCPY_DEVICE_TO_HOST: i32 = 2;
    const CUDA_STREAM_NON_BLOCKING: u32 = 1;
    const CU_MEMCPY_SRC_ACCESS_ORDER_ANY: i32 = 3;

    type CudaMalloc = unsafe extern "C" fn(*mut *mut c_void, usize) -> i32;
    type CudaFree = unsafe extern "C" fn(*mut c_void) -> i32;
    type CudaStreamCreateWithFlags = unsafe extern "C" fn(*mut *mut c_void, u32) -> i32;
    type CudaStreamDestroy = unsafe extern "C" fn(*mut c_void) -> i32;
    type CudaStreamSynchronize = unsafe extern "C" fn(*mut c_void) -> i32;
    type CudaMemcpyAsync =
        unsafe extern "C" fn(*mut c_void, *const c_void, usize, i32, *mut c_void) -> i32;
    type CuMemcpyBatchAsync = unsafe extern "C" fn(
        *mut u64,
        *mut u64,
        *mut usize,
        usize,
        *mut CuMemcpyAttributes,
        *mut usize,
        usize,
        *mut c_void,
    ) -> i32;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct CuMemLocation {
        location_type: i32,
        id: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct CuMemcpyAttributes {
        src_access_order: i32,
        src_location_hint: CuMemLocation,
        dst_location_hint: CuMemLocation,
        flags: u32,
    }

    struct DeviceAllocation {
        pointer: *mut c_void,
        free: CudaFree,
    }

    impl Drop for DeviceAllocation {
        fn drop(&mut self) {
            if !self.pointer.is_null() {
                unsafe {
                    (self.free)(self.pointer);
                }
            }
        }
    }

    struct Stream {
        pointer: *mut c_void,
        destroy: CudaStreamDestroy,
    }

    impl Drop for Stream {
        fn drop(&mut self) {
            if !self.pointer.is_null() {
                unsafe {
                    (self.destroy)(self.pointer);
                }
            }
        }
    }

    fn check(status: i32, operation: &str) -> Result<(), String> {
        if status == CUDA_SUCCESS {
            Ok(())
        } else {
            Err(format!("{operation}_failed:{status}"))
        }
    }

    unsafe fn load<T: Copy>(library: &Library, name: &[u8]) -> Result<T, String> {
        let symbol: Symbol<'_, T> = library.get(name).map_err(|error| error.to_string())?;
        Ok(*symbol)
    }

    pub fn run() -> Result<(), String> {
        let cudart = unsafe { Library::new("libcudart.so.13") }
            .or_else(|_| unsafe { Library::new("libcudart.so.12") })
            .or_else(|_| unsafe { Library::new("libcudart.so") })
            .map_err(|error| error.to_string())?;
        let driver = unsafe { Library::new("libcuda.so.1") }
            .or_else(|_| unsafe { Library::new("libcuda.so") })
            .map_err(|error| error.to_string())?;
        let malloc: CudaMalloc = unsafe { load(&cudart, b"cudaMalloc\0")? };
        let free: CudaFree = unsafe { load(&cudart, b"cudaFree\0")? };
        let stream_create: CudaStreamCreateWithFlags =
            unsafe { load(&cudart, b"cudaStreamCreateWithFlags\0")? };
        let stream_destroy: CudaStreamDestroy = unsafe { load(&cudart, b"cudaStreamDestroy\0")? };
        let stream_synchronize: CudaStreamSynchronize =
            unsafe { load(&cudart, b"cudaStreamSynchronize\0")? };
        let memcpy_async: CudaMemcpyAsync = unsafe { load(&cudart, b"cudaMemcpyAsync\0")? };
        let memcpy_batch_async: CuMemcpyBatchAsync =
            unsafe { load(&driver, b"cuMemcpyBatchAsync_v2\0")? };

        let sources = [
            (0..73)
                .map(|value| (value * 3 + 1) as u8)
                .collect::<Vec<_>>(),
            (0..509)
                .map(|value| (value * 5 + 7) as u8)
                .collect::<Vec<_>>(),
            (0..4099)
                .map(|value| (value * 11 + 13) as u8)
                .collect::<Vec<_>>(),
        ];
        let offsets = [17usize, 211usize, 2048usize];
        let allocation_bytes = offsets[2] + sources[2].len() + 31;

        let mut device_pointer = std::ptr::null_mut();
        check(
            unsafe { malloc(&mut device_pointer, allocation_bytes) },
            "cuda_malloc",
        )?;
        let allocation = DeviceAllocation {
            pointer: device_pointer,
            free,
        };
        let mut stream_pointer = std::ptr::null_mut();
        check(
            unsafe { stream_create(&mut stream_pointer, CUDA_STREAM_NON_BLOCKING) },
            "cuda_stream_create",
        )?;
        let stream = Stream {
            pointer: stream_pointer,
            destroy: stream_destroy,
        };

        let mut destinations = offsets
            .iter()
            .map(|offset| unsafe { allocation.pointer.cast::<u8>().add(*offset) as u64 })
            .collect::<Vec<_>>();
        let mut source_pointers = sources
            .iter()
            .map(|source| source.as_ptr() as u64)
            .collect::<Vec<_>>();
        let mut sizes = sources.iter().map(Vec::len).collect::<Vec<_>>();
        let mut attributes = [CuMemcpyAttributes {
            src_access_order: CU_MEMCPY_SRC_ACCESS_ORDER_ANY,
            ..CuMemcpyAttributes::default()
        }];
        let mut attribute_indices = [0usize];
        check(
            unsafe {
                memcpy_batch_async(
                    destinations.as_mut_ptr(),
                    source_pointers.as_mut_ptr(),
                    sizes.as_mut_ptr(),
                    sources.len(),
                    attributes.as_mut_ptr(),
                    attribute_indices.as_mut_ptr(),
                    attributes.len(),
                    stream.pointer,
                )
            },
            "cu_memcpy_batch_async",
        )?;

        let mut round_trip = vec![0u8; allocation_bytes];
        check(
            unsafe {
                memcpy_async(
                    round_trip.as_mut_ptr().cast(),
                    allocation.pointer,
                    allocation_bytes,
                    CUDA_MEMCPY_DEVICE_TO_HOST,
                    stream.pointer,
                )
            },
            "cuda_memcpy_device_to_host_async",
        )?;
        check(
            unsafe { stream_synchronize(stream.pointer) },
            "cuda_stream_synchronize",
        )?;

        for (source, offset) in sources.iter().zip(offsets) {
            let end = offset + source.len();
            if round_trip[offset..end] != source[..] {
                return Err(format!("round_trip_mismatch:{offset}:{end}"));
            }
        }
        println!(
            "{}",
            json!({
                "schema": "lokai.cuda_batch_memcpy_probe.v1",
                "copy_items": sources.len(),
                "copy_bytes": sizes.iter().sum::<usize>(),
                "driver_submissions": 1,
                "exact_round_trip": true,
                "source_access_order": "any",
                "symbol": "cuMemcpyBatchAsync_v2"
            })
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
    eprintln!("probe_cuda_batch_memcpy_requires_linux");
    std::process::exit(2);
}
