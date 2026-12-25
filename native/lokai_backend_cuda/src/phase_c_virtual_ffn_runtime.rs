//! Backend-owned CUDA module and launch lifecycle for Phase C virtual FFN.
//!
//! Protected TSE selection policy, Torch tensor adaptation, synchronization,
//! and repair authority remain above this boundary. This module owns source
//! identity validation, NVRTC compilation/cache reuse, symbol binding, and raw
//! CUDA launch dispatch for the admitted operation.

use crate::cuda_nvrtc_module::{source_identity, CudaNvrtcModuleIdentity};

#[cfg(target_os = "linux")]
use crate::cuda_nvrtc_module::{bind_bundled_cuda_module, CudaNvrtcMathMode, CudaNvrtcModule};
#[cfg(target_os = "linux")]
use libc::c_void;
#[cfg(target_os = "linux")]
use std::sync::OnceLock;

pub const PHASE_C_VIRTUAL_FFN_RUNTIME_SCHEMA_V1: &str = "lokai.cuda.phase_c.virtual_ffn.runtime.v1";
pub const PHASE_C_VIRTUAL_FFN_CACHE_LABEL_V1: &str = "phase_c_virtual_ffn_runtime_v1";
pub const PHASE_C_VIRTUAL_FFN_SOURCE_NAME: &str = "lokai_phase_c_virtual_ffn.cu";
pub const PHASE_C_VIRTUAL_FFN_KERNEL_SOURCE: &str = include_str!("phase_c_virtual_ffn_runtime.cu");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum PhaseCVirtualFfnKernel {
    MidMask = 0,
    FusedDownSubtractDropped = 1,
    FusedDownSelected = 2,
    FusedDownSelectedUniformWarp = 3,
    FusedDownSelectedRangesWarp = 4,
    PackMidSelectedColumns = 5,
    PackDownSelectedColumns = 6,
    PackRowsSelected = 7,
    CompactActivationMultiply = 8,
    SelectedGateUpCompactMid = 9,
    SelectedGateUpCompactMidBlockReduce = 10,
    PackedDownDirectMid = 11,
    PackedDownDirectMidIndexed = 12,
    ExactRepairCopyDense = 13,
    ExactRepairAddResidual = 14,
    ExactRepairAddResidualF64 = 15,
    ExactRepairComputeResidual = 16,
    ExactRepairAddExternalResidualF64 = 17,
    ExactRepairAddExternalResidualIndexedF64 = 18,
    ExactRepairComputeResidualHiLo = 19,
    ExactRepairAddExternalResidualHiLoF64 = 20,
    ExactRepairAddExternalResidualHiLoIndexedF64 = 21,
    FusedDownHiLoRepair = 22,
    FusedDownHiLoRepairIndexed = 23,
}

impl PhaseCVirtualFfnKernel {
    pub const ALL: [Self; 24] = [
        Self::MidMask,
        Self::FusedDownSubtractDropped,
        Self::FusedDownSelected,
        Self::FusedDownSelectedUniformWarp,
        Self::FusedDownSelectedRangesWarp,
        Self::PackMidSelectedColumns,
        Self::PackDownSelectedColumns,
        Self::PackRowsSelected,
        Self::CompactActivationMultiply,
        Self::SelectedGateUpCompactMid,
        Self::SelectedGateUpCompactMidBlockReduce,
        Self::PackedDownDirectMid,
        Self::PackedDownDirectMidIndexed,
        Self::ExactRepairCopyDense,
        Self::ExactRepairAddResidual,
        Self::ExactRepairAddResidualF64,
        Self::ExactRepairComputeResidual,
        Self::ExactRepairAddExternalResidualF64,
        Self::ExactRepairAddExternalResidualIndexedF64,
        Self::ExactRepairComputeResidualHiLo,
        Self::ExactRepairAddExternalResidualHiLoF64,
        Self::ExactRepairAddExternalResidualHiLoIndexedF64,
        Self::FusedDownHiLoRepair,
        Self::FusedDownHiLoRepairIndexed,
    ];

    pub const fn symbol(self) -> &'static str {
        match self {
            Self::MidMask => "lokai_phase_c_virtual_ffn_mid_mask_f32",
            Self::FusedDownSubtractDropped => {
                "lokai_phase_c_virtual_ffn_fused_down_subtract_dropped_f32"
            }
            Self::FusedDownSelected => "lokai_phase_c_virtual_ffn_fused_down_selected_f32",
            Self::FusedDownSelectedUniformWarp => {
                "lokai_phase_c_virtual_ffn_fused_down_selected_uniform_warp_f32"
            }
            Self::FusedDownSelectedRangesWarp => {
                "lokai_phase_c_virtual_ffn_fused_down_selected_ranges_warp_f32"
            }
            Self::PackMidSelectedColumns => {
                "lokai_phase_c_virtual_ffn_pack_mid_selected_cols_f32"
            }
            Self::PackDownSelectedColumns => {
                "lokai_phase_c_virtual_ffn_pack_down_selected_cols_f32"
            }
            Self::PackRowsSelected => "lokai_phase_c_virtual_ffn_pack_rows_selected_f32",
            Self::CompactActivationMultiply => {
                "lokai_phase_c_virtual_ffn_compact_act_mul_f32"
            }
            Self::SelectedGateUpCompactMid => {
                "lokai_phase_c_virtual_ffn_selected_gate_up_compact_mid_f32"
            }
            Self::SelectedGateUpCompactMidBlockReduce => {
                "lokai_phase_c_virtual_ffn_selected_gate_up_compact_mid_block_reduce_f32"
            }
            Self::PackedDownDirectMid => {
                "lokai_phase_c_virtual_ffn_packed_down_direct_mid_f32"
            }
            Self::PackedDownDirectMidIndexed => {
                "lokai_phase_c_virtual_ffn_packed_down_direct_mid_indexed_f32"
            }
            Self::ExactRepairCopyDense => {
                "lokai_phase_c_virtual_ffn_exact_repair_copy_dense_f32"
            }
            Self::ExactRepairAddResidual => {
                "lokai_phase_c_virtual_ffn_exact_repair_add_residual_f32"
            }
            Self::ExactRepairAddResidualF64 => {
                "lokai_phase_c_virtual_ffn_exact_repair_add_residual_f64accum_f32"
            }
            Self::ExactRepairComputeResidual => {
                "lokai_phase_c_virtual_ffn_exact_repair_compute_residual_f32"
            }
            Self::ExactRepairAddExternalResidualF64 => {
                "lokai_phase_c_virtual_ffn_exact_repair_add_external_residual_f64accum_f32"
            }
            Self::ExactRepairAddExternalResidualIndexedF64 => {
                "lokai_phase_c_virtual_ffn_exact_repair_add_external_residual_indexed_f64accum_f32"
            }
            Self::ExactRepairComputeResidualHiLo => {
                "lokai_phase_c_virtual_ffn_exact_repair_compute_residual_hilo_f32"
            }
            Self::ExactRepairAddExternalResidualHiLoF64 => {
                "lokai_phase_c_virtual_ffn_exact_repair_add_external_residual_hilo_f64accum_f32"
            }
            Self::ExactRepairAddExternalResidualHiLoIndexedF64 => {
                "lokai_phase_c_virtual_ffn_exact_repair_add_external_residual_hilo_indexed_f64accum_f32"
            }
            Self::FusedDownHiLoRepair => {
                "lokai_phase_c_virtual_ffn_fused_down_hilo_repair_f64accum_f32"
            }
            Self::FusedDownHiLoRepairIndexed => {
                "lokai_phase_c_virtual_ffn_fused_down_hilo_repair_indexed_f64accum_f32"
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhaseCVirtualFfnLaunchConfig {
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub dynamic_shared_bytes: u32,
    pub stream_address: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PhaseCVirtualFfnModuleReceipt {
    pub schema_version: &'static str,
    pub identity: CudaNvrtcModuleIdentity,
    pub kernel_count: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PhaseCVirtualFfnLaunchReceipt {
    pub schema_version: &'static str,
    pub kernel: PhaseCVirtualFfnKernel,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub dynamic_shared_bytes: u32,
    pub argument_count: usize,
    pub completion_deferred_to_caller: bool,
}

pub fn phase_c_virtual_ffn_source_identity(
    source: &str,
    architecture: &str,
) -> Result<CudaNvrtcModuleIdentity, String> {
    validate_source_contract(source)?;
    source_identity(PHASE_C_VIRTUAL_FFN_CACHE_LABEL_V1, architecture, source)
}

pub fn bundled_phase_c_virtual_ffn_source_identity(
    architecture: &str,
) -> Result<CudaNvrtcModuleIdentity, String> {
    phase_c_virtual_ffn_source_identity(PHASE_C_VIRTUAL_FFN_KERNEL_SOURCE, architecture)
}

fn validate_source_contract(source: &str) -> Result<(), String> {
    if source.trim().is_empty() {
        return Err("phase_c_virtual_ffn_source_empty".into());
    }
    for kernel in PhaseCVirtualFfnKernel::ALL {
        let symbol = kernel.symbol();
        if source.matches(symbol).count() != 1 {
            return Err(format!(
                "phase_c_virtual_ffn_source_symbol_cardinality:{symbol}"
            ));
        }
    }
    Ok(())
}

#[cfg(any(target_os = "linux", test))]
fn validate_launch_config(config: PhaseCVirtualFfnLaunchConfig) -> Result<(), String> {
    if config.grid.contains(&0) || config.block.contains(&0) {
        return Err("phase_c_virtual_ffn_launch_zero_geometry".into());
    }
    let threads = u64::from(config.block[0])
        .checked_mul(u64::from(config.block[1]))
        .and_then(|value| value.checked_mul(u64::from(config.block[2])))
        .ok_or_else(|| "phase_c_virtual_ffn_launch_block_overflow".to_string())?;
    if threads > 1_024 {
        return Err(format!(
            "phase_c_virtual_ffn_launch_threads_exceed_limit:{threads}"
        ));
    }
    Ok(())
}

#[cfg(target_os = "linux")]
struct PhaseCVirtualFfnSession {
    module: CudaNvrtcModule,
    identity: CudaNvrtcModuleIdentity,
    functions: [usize; 24],
}

// The module and function handles are immutable after construction. CUDA
// permits enqueueing one module's functions concurrently on caller streams;
// module unload occurs only when the process-lifetime session is dropped.
#[cfg(target_os = "linux")]
unsafe impl Sync for PhaseCVirtualFfnSession {}

#[cfg(target_os = "linux")]
impl PhaseCVirtualFfnSession {
    fn create(source: &str, architecture: &str) -> Result<Self, String> {
        let identity = phase_c_virtual_ffn_source_identity(source, architecture)?;
        let module = bind_bundled_cuda_module(
            PHASE_C_VIRTUAL_FFN_CACHE_LABEL_V1,
            PHASE_C_VIRTUAL_FFN_SOURCE_NAME,
            architecture,
            source,
            CudaNvrtcMathMode::Default,
        )?;
        let mut functions = [0usize; 24];
        for kernel in PhaseCVirtualFfnKernel::ALL {
            functions[kernel as usize] = module.required_function(kernel.symbol())?;
        }
        Ok(Self {
            module,
            identity,
            functions,
        })
    }

    unsafe fn launch(
        &self,
        kernel: PhaseCVirtualFfnKernel,
        config: PhaseCVirtualFfnLaunchConfig,
        arguments: &mut [*mut c_void],
    ) -> Result<PhaseCVirtualFfnLaunchReceipt, String> {
        validate_launch_config(config)?;
        if arguments.is_empty() {
            return Err("phase_c_virtual_ffn_launch_arguments_empty".into());
        }
        self.module.launch_function(
            self.functions[kernel as usize],
            config.grid,
            config.block,
            config.dynamic_shared_bytes,
            config.stream_address,
            arguments,
        )?;
        Ok(PhaseCVirtualFfnLaunchReceipt {
            schema_version: PHASE_C_VIRTUAL_FFN_RUNTIME_SCHEMA_V1,
            kernel,
            grid: config.grid,
            block: config.block,
            dynamic_shared_bytes: config.dynamic_shared_bytes,
            argument_count: arguments.len(),
            completion_deferred_to_caller: true,
        })
    }
}

#[cfg(target_os = "linux")]
static PHASE_C_VIRTUAL_FFN_SESSION: OnceLock<Result<PhaseCVirtualFfnSession, String>> =
    OnceLock::new();

#[cfg(target_os = "linux")]
fn configured_architecture() -> String {
    std::env::var("LOKAI_ENGINE_CUDA_NVRTC_ARCH")
        .ok()
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| "compute_70".to_owned())
}

#[cfg(target_os = "linux")]
fn session(source: &str) -> Result<&'static PhaseCVirtualFfnSession, String> {
    let architecture = configured_architecture();
    let expected = phase_c_virtual_ffn_source_identity(source, &architecture)?;
    let result = PHASE_C_VIRTUAL_FFN_SESSION
        .get_or_init(|| PhaseCVirtualFfnSession::create(source, &architecture));
    let runtime = result.as_ref().map_err(Clone::clone)?;
    if runtime.identity != expected {
        return Err("phase_c_virtual_ffn_process_source_identity_mismatch".into());
    }
    Ok(runtime)
}

#[cfg(target_os = "linux")]
pub fn prepare_phase_c_virtual_ffn_module() -> Result<PhaseCVirtualFfnModuleReceipt, String> {
    let runtime = session(PHASE_C_VIRTUAL_FFN_KERNEL_SOURCE)?;
    Ok(PhaseCVirtualFfnModuleReceipt {
        schema_version: PHASE_C_VIRTUAL_FFN_RUNTIME_SCHEMA_V1,
        identity: runtime.identity.clone(),
        kernel_count: runtime.functions.len(),
    })
}

/// Enqueue one admitted Phase C operation without synchronizing its stream.
///
/// # Safety
/// Every device address referenced by `arguments` must be valid for the active
/// CUDA context and remain alive until caller-owned stream completion.
#[cfg(target_os = "linux")]
pub unsafe fn launch_phase_c_virtual_ffn(
    kernel: PhaseCVirtualFfnKernel,
    config: PhaseCVirtualFfnLaunchConfig,
    arguments: &mut [*mut c_void],
) -> Result<PhaseCVirtualFfnLaunchReceipt, String> {
    session(PHASE_C_VIRTUAL_FFN_KERNEL_SOURCE)?.launch(kernel, config, arguments)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_os = "linux")]
    use crate::qwen35_block_tail_runtime::{open_first, symbol};

    fn complete_symbol_source() -> String {
        PhaseCVirtualFfnKernel::ALL
            .iter()
            .map(|kernel| format!("extern void {}();", kernel.symbol()))
            .collect::<Vec<_>>()
            .join("\n")
    }

    #[test]
    fn phase_c_kernel_symbols_are_unique_and_complete() {
        let symbols = PhaseCVirtualFfnKernel::ALL
            .iter()
            .map(|kernel| kernel.symbol())
            .collect::<std::collections::BTreeSet<_>>();
        assert_eq!(symbols.len(), 24);
        let identity =
            phase_c_virtual_ffn_source_identity(&complete_symbol_source(), "compute_86").unwrap();
        assert_eq!(identity.cache_label, PHASE_C_VIRTUAL_FFN_CACHE_LABEL_V1);
        assert_eq!(identity.architecture, "compute_86");
    }

    #[test]
    fn bundled_source_satisfies_the_complete_kernel_contract() {
        let identity = bundled_phase_c_virtual_ffn_source_identity("compute_86").unwrap();
        assert_eq!(
            identity.source_bytes,
            PHASE_C_VIRTUAL_FFN_KERNEL_SOURCE.len() as u64
        );
        assert!(identity.source_bytes > 30_000);
    }

    #[test]
    fn source_contract_rejects_a_missing_or_duplicate_kernel() {
        let source = complete_symbol_source();
        let missing = source.replace(PhaseCVirtualFfnKernel::MidMask.symbol(), "missing");
        assert!(phase_c_virtual_ffn_source_identity(&missing, "compute_86").is_err());
        let duplicate = format!(
            "{source}\nextern void {}();",
            PhaseCVirtualFfnKernel::MidMask.symbol()
        );
        assert!(phase_c_virtual_ffn_source_identity(&duplicate, "compute_86").is_err());
    }

    #[test]
    fn launch_contract_rejects_zero_and_oversized_blocks() {
        let zero = PhaseCVirtualFfnLaunchConfig {
            grid: [0, 1, 1],
            block: [256, 1, 1],
            dynamic_shared_bytes: 0,
            stream_address: 0,
        };
        assert_eq!(
            validate_launch_config(zero).unwrap_err(),
            "phase_c_virtual_ffn_launch_zero_geometry"
        );
        let oversized = PhaseCVirtualFfnLaunchConfig {
            grid: [1, 1, 1],
            block: [1_025, 1, 1],
            dynamic_shared_bytes: 0,
            stream_address: 0,
        };
        assert_eq!(
            validate_launch_config(oversized).unwrap_err(),
            "phase_c_virtual_ffn_launch_threads_exceed_limit:1025"
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires a CUDA device and driver"]
    fn bundled_module_launches_mid_mask_on_cuda() {
        type CudaSetDevice = unsafe extern "C" fn(i32) -> i32;
        type CudaMalloc = unsafe extern "C" fn(*mut *mut libc::c_void, usize) -> i32;
        type CudaMemcpy =
            unsafe extern "C" fn(*mut libc::c_void, *const libc::c_void, usize, i32) -> i32;
        type CudaDeviceSynchronize = unsafe extern "C" fn() -> i32;
        type CudaFree = unsafe extern "C" fn(*mut libc::c_void) -> i32;

        let handle = open_first(&["libcudart.so.12", "libcudart.so.11.0", "libcudart.so"]).unwrap();
        let set_device: CudaSetDevice = unsafe { symbol(handle, "cudaSetDevice") }.unwrap();
        let malloc: CudaMalloc = unsafe { symbol(handle, "cudaMalloc") }.unwrap();
        let memcpy: CudaMemcpy = unsafe { symbol(handle, "cudaMemcpy") }.unwrap();
        let synchronize: CudaDeviceSynchronize =
            unsafe { symbol(handle, "cudaDeviceSynchronize") }.unwrap();
        let free: CudaFree = unsafe { symbol(handle, "cudaFree") }.unwrap();
        assert_eq!(unsafe { set_device(0) }, 0);

        let mid = [1.0f32, 2.0, 3.0, 4.0];
        let row_offsets = [0u64, 1];
        let starts = [1u64];
        let ends = [3u64];
        let mut output = [f32::NAN; 4];
        let mut mid_device = std::ptr::null_mut();
        let mut output_device = std::ptr::null_mut();
        let mut offsets_device = std::ptr::null_mut();
        let mut starts_device = std::ptr::null_mut();
        let mut ends_device = std::ptr::null_mut();
        for (slot, bytes) in [
            (&mut mid_device, std::mem::size_of_val(&mid)),
            (&mut output_device, std::mem::size_of_val(&output)),
            (&mut offsets_device, std::mem::size_of_val(&row_offsets)),
            (&mut starts_device, std::mem::size_of_val(&starts)),
            (&mut ends_device, std::mem::size_of_val(&ends)),
        ] {
            assert_eq!(unsafe { malloc(slot, bytes) }, 0);
        }
        const HOST_TO_DEVICE: i32 = 1;
        const DEVICE_TO_HOST: i32 = 2;
        for (device, host, bytes) in [
            (
                mid_device,
                mid.as_ptr().cast::<libc::c_void>(),
                std::mem::size_of_val(&mid),
            ),
            (
                offsets_device,
                row_offsets.as_ptr().cast::<libc::c_void>(),
                std::mem::size_of_val(&row_offsets),
            ),
            (
                starts_device,
                starts.as_ptr().cast::<libc::c_void>(),
                std::mem::size_of_val(&starts),
            ),
            (
                ends_device,
                ends.as_ptr().cast::<libc::c_void>(),
                std::mem::size_of_val(&ends),
            ),
        ] {
            assert_eq!(unsafe { memcpy(device, host, bytes, HOST_TO_DEVICE) }, 0);
        }

        let receipt = prepare_phase_c_virtual_ffn_module().unwrap();
        assert_eq!(receipt.kernel_count, 24);
        let mut mid_arg = mid_device as *const f32;
        let mut output_arg = output_device as *mut f32;
        let mut offsets_arg = offsets_device as *const u64;
        let mut starts_arg = starts_device as *const u64;
        let mut ends_arg = ends_device as *const u64;
        let mut rows_arg = 1u64;
        let mut columns_arg = 4u64;
        let mut arguments = [
            (&mut mid_arg as *mut *const f32).cast::<libc::c_void>(),
            (&mut output_arg as *mut *mut f32).cast::<libc::c_void>(),
            (&mut offsets_arg as *mut *const u64).cast::<libc::c_void>(),
            (&mut starts_arg as *mut *const u64).cast::<libc::c_void>(),
            (&mut ends_arg as *mut *const u64).cast::<libc::c_void>(),
            (&mut rows_arg as *mut u64).cast::<libc::c_void>(),
            (&mut columns_arg as *mut u64).cast::<libc::c_void>(),
        ];
        let launch = unsafe {
            launch_phase_c_virtual_ffn(
                PhaseCVirtualFfnKernel::MidMask,
                PhaseCVirtualFfnLaunchConfig {
                    grid: [1, 1, 1],
                    block: [32, 1, 1],
                    dynamic_shared_bytes: 0,
                    stream_address: 0,
                },
                &mut arguments,
            )
        }
        .unwrap();
        assert_eq!(launch.argument_count, 7);
        assert!(launch.completion_deferred_to_caller);
        assert_eq!(unsafe { synchronize() }, 0);
        assert_eq!(
            unsafe {
                memcpy(
                    output.as_mut_ptr().cast::<libc::c_void>(),
                    output_device,
                    std::mem::size_of_val(&output),
                    DEVICE_TO_HOST,
                )
            },
            0
        );
        assert_eq!(output, [0.0, 2.0, 3.0, 0.0]);
        for device in [
            mid_device,
            output_device,
            offsets_device,
            starts_device,
            ends_device,
        ] {
            assert_eq!(unsafe { free(device) }, 0);
        }
    }
}
