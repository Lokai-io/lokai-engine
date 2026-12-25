//! Content-addressed NVRTC module ownership shared by backend components.

use sha2::{Digest, Sha256};

#[cfg(target_os = "linux")]
use crate::qwen35_block_tail_runtime::{cuda_library_search_directories, open_first, symbol};
#[cfg(target_os = "linux")]
use libc::{c_char, c_int, c_void};
#[cfg(target_os = "linux")]
use std::ffi::CString;
#[cfg(target_os = "linux")]
use std::sync::OnceLock;
#[cfg(target_os = "linux")]
use std::{collections::HashSet, path::PathBuf};

#[cfg(any(target_os = "linux", test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CudaNvrtcMathMode {
    Default,
    Strict,
    Fast,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CudaNvrtcModuleIdentity {
    pub architecture: String,
    pub source_sha256: [u8; 32],
    pub source_bytes: u64,
    pub cache_label: String,
}

pub struct CudaNvrtcModule {
    #[cfg(target_os = "linux")]
    module: CudaModule,
    #[cfg(target_os = "linux")]
    module_unload: CuModuleUnload,
}

unsafe impl Send for CudaNvrtcModule {}

impl CudaNvrtcModule {
    #[cfg(all(target_os = "linux", feature = "vision-rows"))]
    pub(crate) fn set_image_layout(&self, stream: u64, shape: [usize; 3]) -> Result<(), String> {
        let [first, height, width] = shape;
        if shape != [0; 3] && (height == 0 || width == 0 ||
            height.checked_mul(width).and_then(|n| first.checked_add(n)).is_none()) {
            return Err("image_rotary_invalid_layout".into());
        }
        let function = self.required_function("lokai_set_image_layout")?;
        let mut dimensions = shape.map(|value| value as u64);
        let mut args = dimensions.each_mut().map(|value| (value as *mut u64).cast());
        unsafe { self.launch_function(function, [1; 3], [1; 3], 0, stream, &mut args) }
    }

    #[cfg(target_os = "linux")]
    pub fn handle(&self) -> usize {
        self.module as usize
    }

    #[cfg(target_os = "linux")]
    pub fn required_function(&self, name: &str) -> Result<usize, String> {
        self.optional_function(name)?
            .ok_or_else(|| format!("cuda_nvrtc_module_required_symbol_missing:{name}"))
    }

    #[cfg(target_os = "linux")]
    pub fn optional_function(&self, name: &str) -> Result<Option<usize>, String> {
        let driver = driver_api()?;
        let name = CString::new(name).map_err(|error| error.to_string())?;
        let mut function = std::ptr::null_mut();
        let status =
            unsafe { (driver.module_get_function)(&mut function, self.module, name.as_ptr()) };
        if status == 0 && !function.is_null() {
            Ok(Some(function as usize))
        } else {
            Ok(None)
        }
    }

    #[cfg(target_os = "linux")]
    pub fn set_function_max_dynamic_shared_bytes(
        &self,
        function: usize,
        bytes: i32,
    ) -> Result<(), String> {
        const CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: c_int = 8;
        if function == 0 || bytes <= 0 {
            return Err(format!(
                "cuda_function_dynamic_shared_invalid:{function}:{bytes}"
            ));
        }
        let driver = driver_api()?;
        let status = unsafe {
            (driver.func_set_attribute)(
                function as CudaFunction,
                CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                bytes,
            )
        };
        if status != 0 {
            return Err(format!(
                "cuda_function_dynamic_shared_attribute_failed:{function}:{bytes}:{status}"
            ));
        }
        Ok(())
    }

    #[cfg(target_os = "linux")]
    pub fn function_persistent_grid_blocks(
        &self,
        function: usize,
        block_size: i32,
        dynamic_shared_bytes: usize,
    ) -> Result<u32, String> {
        const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
        if function == 0 || block_size <= 0 || block_size % 32 != 0 {
            return Err(format!(
                "cuda_function_persistent_grid_invalid:{function}:{block_size}"
            ));
        }
        let driver = driver_api()?;
        let mut device = 0;
        let status = unsafe { (driver.ctx_get_device)(&mut device) };
        if status != 0 {
            return Err(format!("cuda_function_persistent_grid_device:{status}"));
        }
        let mut multiprocessors = 0;
        let status = unsafe {
            (driver.device_get_attribute)(
                &mut multiprocessors,
                CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
                device,
            )
        };
        if status != 0 || multiprocessors <= 0 {
            return Err(format!(
                "cuda_function_persistent_grid_multiprocessors:{status}:{multiprocessors}"
            ));
        }
        let mut active_blocks = 0;
        let status = unsafe {
            (driver.occupancy_max_active_blocks_per_multiprocessor)(
                &mut active_blocks,
                function as CudaFunction,
                block_size,
                dynamic_shared_bytes,
            )
        };
        if status != 0 || active_blocks <= 0 {
            return Err(format!(
                "cuda_function_persistent_grid_occupancy:{status}:{active_blocks}"
            ));
        }
        active_blocks
            .checked_mul(multiprocessors)
            .and_then(|blocks| u32::try_from(blocks).ok())
            .ok_or_else(|| "cuda_function_persistent_grid_overflow".to_string())
    }

    /// Enqueue a function bound from this module on the caller-owned stream.
    ///
    /// The caller owns argument storage until `cuLaunchKernel` returns. Device
    /// completion remains asynchronous and is deliberately left to the stream
    /// owner so this boundary does not introduce an implicit synchronization.
    #[cfg(target_os = "linux")]
    pub unsafe fn launch_function(
        &self,
        function: usize,
        grid: [u32; 3],
        block: [u32; 3],
        dynamic_shared_bytes: u32,
        stream_address: u64,
        arguments: &mut [*mut c_void],
    ) -> Result<(), String> {
        if function == 0 {
            return Err("cuda_nvrtc_module_launch_null_function".into());
        }
        if grid.contains(&0) || block.contains(&0) {
            return Err("cuda_nvrtc_module_launch_zero_geometry".into());
        }
        let driver = driver_api()?;
        let status = (driver.launch_kernel)(
            function as CudaFunction,
            grid[0],
            grid[1],
            grid[2],
            block[0],
            block[1],
            block[2],
            dynamic_shared_bytes,
            stream_address as usize as *mut c_void,
            arguments.as_mut_ptr(),
            std::ptr::null_mut(),
        );
        if status != 0 {
            return Err(format!("cuda_nvrtc_module_launch_failed:{status}"));
        }
        Ok(())
    }

    #[cfg(target_os = "linux")]
    pub fn function_resource_snapshot(
        &self,
        name: &str,
        block_size: i32,
    ) -> Result<serde_json::Value, String> {
        const CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK: c_int = 0;
        const CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES: c_int = 1;
        const CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES: c_int = 3;
        const CU_FUNC_ATTRIBUTE_NUM_REGS: c_int = 4;

        if block_size <= 0 || block_size % 32 != 0 {
            return Err(format!(
                "cuda_function_resource_block_size_invalid:{block_size}"
            ));
        }
        let function = self.required_function(name)? as CudaFunction;
        let driver = driver_api()?;
        let query = |attribute: c_int, label: &str| -> Result<c_int, String> {
            let mut value = 0;
            let status = unsafe { (driver.func_get_attribute)(&mut value, attribute, function) };
            if status != 0 {
                return Err(format!(
                    "cuda_function_resource_attribute_failed:{name}:{label}:{status}"
                ));
            }
            Ok(value)
        };
        let max_threads = query(CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, "max_threads")?;
        let shared_bytes = query(CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, "shared_bytes")?;
        let local_bytes = query(CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, "local_bytes")?;
        let registers = query(CU_FUNC_ATTRIBUTE_NUM_REGS, "registers")?;
        let mut active_blocks_per_sm = 0;
        let status = unsafe {
            (driver.occupancy_max_active_blocks_per_multiprocessor)(
                &mut active_blocks_per_sm,
                function,
                block_size,
                0,
            )
        };
        if status != 0 {
            return Err(format!(
                "cuda_function_resource_occupancy_failed:{name}:{block_size}:{status}"
            ));
        }
        Ok(serde_json::json!({
            "kernel": name,
            "block_size": block_size,
            "max_threads_per_block": max_threads,
            "registers_per_thread": registers,
            "registers_per_block": i64::from(registers) * i64::from(block_size),
            "local_bytes_per_thread": local_bytes,
            "static_shared_bytes": shared_bytes,
            "active_blocks_per_sm": active_blocks_per_sm,
            "active_warps_per_sm": active_blocks_per_sm * (block_size / 32),
        }))
    }
}

#[cfg(target_os = "linux")]
impl Drop for CudaNvrtcModule {
    fn drop(&mut self) {
        if !self.module.is_null() {
            unsafe {
                let _ = (self.module_unload)(self.module);
            }
            self.module = std::ptr::null_mut();
        }
    }
}

pub fn source_identity(
    cache_label: &str,
    architecture: &str,
    source: &str,
) -> Result<CudaNvrtcModuleIdentity, String> {
    validate_architecture(architecture)?;
    if cache_label.trim().is_empty() {
        return Err("cuda_nvrtc_module_cache_label_empty".into());
    }
    if source.trim().is_empty() {
        return Err("cuda_nvrtc_module_source_empty".into());
    }
    Ok(CudaNvrtcModuleIdentity {
        architecture: architecture.to_owned(),
        source_sha256: Sha256::digest(source.as_bytes()).into(),
        source_bytes: source.len() as u64,
        cache_label: cache_label.to_owned(),
    })
}

#[cfg(target_os = "linux")]
pub fn bind_bundled_cuda_module(
    cache_label: &str,
    source_name: &str,
    architecture: &str,
    source: &str,
    math_mode: CudaNvrtcMathMode,
) -> Result<CudaNvrtcModule, String> {
    source_identity(cache_label, architecture, source)?;
    let mut option_strings = nvrtc_option_strings(architecture, math_mode)?;
    if source.contains("#include") {
        option_strings.extend(nvrtc_cuda_include_options());
    }
    let options = option_strings
        .into_iter()
        .map(|option| CString::new(option).map_err(|error| error.to_string()))
        .collect::<Result<Vec<_>, _>>()?;
    let option_bytes = options
        .iter()
        .map(|option| option.as_bytes())
        .collect::<Vec<_>>();
    let ptx = if let Some(ptx) =
        crate::nvrtc_ptx_cache::read(cache_label, source.as_bytes(), &option_bytes)?
    {
        ptx
    } else {
        let ptx = compile_ptx(source_name, source, &options)?;
        crate::nvrtc_ptx_cache::write(cache_label, source.as_bytes(), &option_bytes, &ptx)?;
        ptx
    };
    let driver = driver_api()?;
    let mut module = std::ptr::null_mut();
    let status = unsafe { (driver.module_load_data)(&mut module, ptx.as_ptr().cast()) };
    if status != 0 || module.is_null() {
        return Err(format!(
            "cuda_nvrtc_module_load_failed:{cache_label}:{status}"
        ));
    }
    Ok(CudaNvrtcModule {
        module,
        module_unload: driver.module_unload,
    })
}

#[cfg(target_os = "linux")]
fn nvrtc_cuda_include_options() -> Vec<String> {
    let mut directories = Vec::new();
    if let Some(value) = std::env::var_os("LOKAI_CUDA_INCLUDE_PATH") {
        directories.extend(std::env::split_paths(&value));
    }

    let target = match std::env::consts::ARCH {
        "x86_64" => "x86_64-linux",
        "aarch64" => "aarch64-linux",
        other => other,
    };
    let mut roots = vec![PathBuf::from("/usr/local/cuda")];
    for variable in ["CUDA_HOME", "CUDA_PATH"] {
        if let Some(value) = std::env::var_os(variable) {
            roots.push(PathBuf::from(value));
        }
    }
    if let Ok(entries) = std::fs::read_dir("/usr/local") {
        for entry in entries.flatten() {
            if entry.file_name().to_string_lossy().starts_with("cuda-") {
                roots.push(entry.path());
            }
        }
    }
    for root in roots {
        directories.push(root.join("include"));
        directories.push(root.join("targets").join(target).join("include"));
    }

    // A pip CUDA install separates NVRTC and runtime packages. Derive each
    // package's sibling include directory from the proven library search roots.
    for library_directory in cuda_library_search_directories() {
        if let Some(package_root) = library_directory.parent() {
            directories.push(package_root.join("include"));
        }
    }

    let mut seen = HashSet::new();
    directories
        .into_iter()
        .filter(|directory| directory.is_dir() && seen.insert(directory.clone()))
        .map(|directory| format!("--include-path={}", directory.display()))
        .collect()
}

#[cfg(any(target_os = "linux", test))]
fn nvrtc_option_strings(
    architecture: &str,
    math_mode: CudaNvrtcMathMode,
) -> Result<Vec<String>, String> {
    validate_architecture(architecture)?;
    let mut options = vec![
        "--std=c++14".to_owned(),
        format!("--gpu-architecture={architecture}"),
    ];
    match math_mode {
        CudaNvrtcMathMode::Default => {}
        CudaNvrtcMathMode::Strict => options.extend([
            "--fmad=false".to_owned(),
            "--prec-div=true".to_owned(),
            "--prec-sqrt=true".to_owned(),
        ]),
        CudaNvrtcMathMode::Fast => options.push("--use_fast_math".to_owned()),
    }
    Ok(options)
}

fn validate_architecture(value: &str) -> Result<(), String> {
    let Some(digits) = value.strip_prefix("compute_") else {
        return Err("cuda_nvrtc_module_architecture_prefix".into());
    };
    if !(2..=3).contains(&digits.len()) || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err("cuda_nvrtc_module_architecture_digits".into());
    }
    Ok(())
}

#[cfg(target_os = "linux")]
type CudaModule = *mut c_void;
#[cfg(target_os = "linux")]
type CudaFunction = *mut c_void;
#[cfg(target_os = "linux")]
type NvrtcProgram = *mut c_void;
#[cfg(target_os = "linux")]
type CuModuleLoadData = unsafe extern "C" fn(*mut CudaModule, *const c_void) -> c_int;
#[cfg(target_os = "linux")]
type CuModuleGetFunction =
    unsafe extern "C" fn(*mut CudaFunction, CudaModule, *const c_char) -> c_int;
#[cfg(target_os = "linux")]
type CuModuleUnload = unsafe extern "C" fn(CudaModule) -> c_int;
#[cfg(target_os = "linux")]
type CuLaunchKernel = unsafe extern "C" fn(
    CudaFunction,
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
#[cfg(target_os = "linux")]
type CuFuncGetAttribute = unsafe extern "C" fn(*mut c_int, c_int, CudaFunction) -> c_int;
#[cfg(target_os = "linux")]
type CuFuncSetAttribute = unsafe extern "C" fn(CudaFunction, c_int, c_int) -> c_int;
#[cfg(target_os = "linux")]
type CuCtxGetDevice = unsafe extern "C" fn(*mut c_int) -> c_int;
#[cfg(target_os = "linux")]
type CuDeviceGetAttribute = unsafe extern "C" fn(*mut c_int, c_int, c_int) -> c_int;
#[cfg(target_os = "linux")]
type CuOccupancyMaxActiveBlocksPerMultiprocessor =
    unsafe extern "C" fn(*mut c_int, CudaFunction, c_int, usize) -> c_int;

#[cfg(target_os = "linux")]
type NvrtcCreateProgram = unsafe extern "C" fn(
    *mut NvrtcProgram,
    *const c_char,
    *const c_char,
    c_int,
    *const *const c_char,
    *const *const c_char,
) -> c_int;
#[cfg(target_os = "linux")]
type NvrtcCompileProgram = unsafe extern "C" fn(NvrtcProgram, c_int, *const *const c_char) -> c_int;
#[cfg(target_os = "linux")]
type NvrtcGetSize = unsafe extern "C" fn(NvrtcProgram, *mut usize) -> c_int;
#[cfg(target_os = "linux")]
type NvrtcGetBytes = unsafe extern "C" fn(NvrtcProgram, *mut c_char) -> c_int;
#[cfg(target_os = "linux")]
type NvrtcDestroyProgram = unsafe extern "C" fn(*mut NvrtcProgram) -> c_int;

#[cfg(target_os = "linux")]
#[derive(Clone, Copy)]
struct DriverApi {
    _handle: usize,
    module_load_data: CuModuleLoadData,
    module_get_function: CuModuleGetFunction,
    module_unload: CuModuleUnload,
    launch_kernel: CuLaunchKernel,
    func_get_attribute: CuFuncGetAttribute,
    func_set_attribute: CuFuncSetAttribute,
    ctx_get_device: CuCtxGetDevice,
    device_get_attribute: CuDeviceGetAttribute,
    occupancy_max_active_blocks_per_multiprocessor: CuOccupancyMaxActiveBlocksPerMultiprocessor,
}

#[cfg(target_os = "linux")]
#[derive(Clone, Copy)]
struct NvrtcApi {
    _handle: usize,
    create_program: NvrtcCreateProgram,
    compile_program: NvrtcCompileProgram,
    get_ptx_size: NvrtcGetSize,
    get_ptx: NvrtcGetBytes,
    get_log_size: NvrtcGetSize,
    get_log: NvrtcGetBytes,
    destroy_program: NvrtcDestroyProgram,
}

#[cfg(target_os = "linux")]
unsafe impl Send for DriverApi {}
#[cfg(target_os = "linux")]
unsafe impl Sync for DriverApi {}
#[cfg(target_os = "linux")]
unsafe impl Send for NvrtcApi {}
#[cfg(target_os = "linux")]
unsafe impl Sync for NvrtcApi {}

#[cfg(target_os = "linux")]
static DRIVER: OnceLock<Result<DriverApi, String>> = OnceLock::new();
#[cfg(target_os = "linux")]
static NVRTC: OnceLock<Result<NvrtcApi, String>> = OnceLock::new();

#[cfg(target_os = "linux")]
fn driver_api() -> Result<DriverApi, String> {
    DRIVER
        .get_or_init(|| {
            let handle = open_first(&["libcuda.so.1", "libcuda.so"])?;
            unsafe {
                Ok(DriverApi {
                    _handle: handle,
                    module_load_data: symbol(handle, "cuModuleLoadData")?,
                    module_get_function: symbol(handle, "cuModuleGetFunction")?,
                    module_unload: symbol(handle, "cuModuleUnload")?,
                    launch_kernel: symbol(handle, "cuLaunchKernel")?,
                    func_get_attribute: symbol(handle, "cuFuncGetAttribute")?,
                    func_set_attribute: symbol(handle, "cuFuncSetAttribute")?,
                    ctx_get_device: symbol(handle, "cuCtxGetDevice")?,
                    device_get_attribute: symbol(handle, "cuDeviceGetAttribute")?,
                    occupancy_max_active_blocks_per_multiprocessor: symbol(
                        handle,
                        "cuOccupancyMaxActiveBlocksPerMultiprocessor",
                    )?,
                })
            }
        })
        .clone()
}

#[cfg(target_os = "linux")]
fn nvrtc_api() -> Result<NvrtcApi, String> {
    NVRTC
        .get_or_init(|| {
            let handle = open_first(&["libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so"])?;
            unsafe {
                Ok(NvrtcApi {
                    _handle: handle,
                    create_program: symbol(handle, "nvrtcCreateProgram")?,
                    compile_program: symbol(handle, "nvrtcCompileProgram")?,
                    get_ptx_size: symbol(handle, "nvrtcGetPTXSize")?,
                    get_ptx: symbol(handle, "nvrtcGetPTX")?,
                    get_log_size: symbol(handle, "nvrtcGetProgramLogSize")?,
                    get_log: symbol(handle, "nvrtcGetProgramLog")?,
                    destroy_program: symbol(handle, "nvrtcDestroyProgram")?,
                })
            }
        })
        .clone()
}

#[cfg(target_os = "linux")]
fn compile_ptx(source_name: &str, source: &str, options: &[CString]) -> Result<Vec<u8>, String> {
    let api = nvrtc_api()?;
    let source = CString::new(source).map_err(|error| error.to_string())?;
    let name = CString::new(source_name).map_err(|error| error.to_string())?;
    let mut program = std::ptr::null_mut();
    let status = unsafe {
        (api.create_program)(
            &mut program,
            source.as_ptr(),
            name.as_ptr(),
            0,
            std::ptr::null(),
            std::ptr::null(),
        )
    };
    if status != 0 || program.is_null() {
        return Err(format!("cuda_nvrtc_module_create:{status}"));
    }
    let pointers = options
        .iter()
        .map(|option| option.as_ptr())
        .collect::<Vec<_>>();
    let status =
        unsafe { (api.compile_program)(program, pointers.len() as c_int, pointers.as_ptr()) };
    if status != 0 {
        let log = nvrtc_log(api, program);
        unsafe {
            let _ = (api.destroy_program)(&mut program);
        }
        return Err(format!("cuda_nvrtc_module_compile:{status}:{log}"));
    }
    let mut bytes = 0usize;
    let status = unsafe { (api.get_ptx_size)(program, &mut bytes) };
    if status != 0 || bytes == 0 {
        unsafe {
            let _ = (api.destroy_program)(&mut program);
        }
        return Err(format!("cuda_nvrtc_module_ptx_size:{status}:{bytes}"));
    }
    let mut ptx = vec![0u8; bytes];
    let status = unsafe { (api.get_ptx)(program, ptx.as_mut_ptr().cast()) };
    unsafe {
        let _ = (api.destroy_program)(&mut program);
    }
    if status != 0 {
        return Err(format!("cuda_nvrtc_module_ptx:{status}"));
    }
    Ok(ptx)
}

#[cfg(target_os = "linux")]
fn nvrtc_log(api: NvrtcApi, program: NvrtcProgram) -> String {
    let mut bytes = 0usize;
    if unsafe { (api.get_log_size)(program, &mut bytes) } != 0 || bytes == 0 {
        return String::new();
    }
    let mut log = vec![0u8; bytes];
    if unsafe { (api.get_log)(program, log.as_mut_ptr().cast()) } != 0 {
        return String::new();
    }
    String::from_utf8_lossy(&log)
        .trim_end_matches('\0')
        .to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_is_bound_to_source_architecture_and_cache_role() {
        let source = "extern \"C\" __global__ void x() {}";
        let a = source_identity("role_a", "compute_86", source).unwrap();
        let b = source_identity("role_b", "compute_86", source).unwrap();
        let c = source_identity("role_a", "compute_75", source).unwrap();
        assert_eq!(a.source_sha256, b.source_sha256);
        assert_ne!(a.cache_label, b.cache_label);
        assert_ne!(a.architecture, c.architecture);
    }

    #[test]
    fn invalid_identity_inputs_fail_closed() {
        assert!(source_identity("", "compute_86", "x").is_err());
        assert!(source_identity("role", "sm_86", "x").is_err());
        assert!(source_identity("role", "compute_86", " ").is_err());
    }

    #[test]
    fn math_modes_emit_distinct_auditable_nvrtc_options() {
        let default = nvrtc_option_strings("compute_86", CudaNvrtcMathMode::Default).unwrap();
        let strict = nvrtc_option_strings("compute_86", CudaNvrtcMathMode::Strict).unwrap();
        let fast = nvrtc_option_strings("compute_86", CudaNvrtcMathMode::Fast).unwrap();

        assert!(!default.iter().any(|option| option == "--use_fast_math"));
        assert!(!default.iter().any(|option| option == "--fmad=false"));
        assert!(strict.iter().any(|option| option == "--fmad=false"));
        assert!(strict.iter().any(|option| option == "--prec-div=true"));
        assert!(strict.iter().any(|option| option == "--prec-sqrt=true"));
        assert!(!strict.iter().any(|option| option == "--use_fast_math"));
        assert!(fast.iter().any(|option| option == "--use_fast_math"));
        assert!(!fast.iter().any(|option| option == "--fmad=false"));
        assert_ne!(default, strict);
        assert_ne!(default, fast);
    }
}
