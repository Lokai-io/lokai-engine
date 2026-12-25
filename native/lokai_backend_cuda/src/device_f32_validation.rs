//! Validate a device tensor without transferring its unused contents to the CPU.
use crate::cuda_nvrtc_module::{bind_bundled_cuda_module, CudaNvrtcMathMode, CudaNvrtcModule};
use crate::qwen35_block_tail_runtime::{allocate, copy_device_to_host, synchronize_stream, DeviceAllocation};
use libc::c_void;

pub struct DeviceF32Validator {
    module: CudaNvrtcModule,
    function: usize,
    flags: DeviceAllocation,
}

impl DeviceF32Validator {
    pub fn bind(architecture: &str) -> Result<Self, String> {
        let module = bind_bundled_cuda_module("device_f32_validation_v1", "device_f32_validation.cu",
            architecture, include_str!("../kernels/device_f32_validation.cu"), CudaNvrtcMathMode::Strict)?;
        let function = module.required_function("lokai_validate_device_f32")?;
        Ok(Self { module, function, flags: allocate(4096 * 4, "device_f32_validation_flags")? })
    }

    pub fn validate(&self, address: u64, values: usize, stream: u64) -> Result<(), String> {
        if address == 0 || values == 0 { return Err("device_f32_validation_empty".into()); }
        let blocks = values.div_ceil(256).min(4096);
        let mut input = address as usize as *const f32;
        let mut count = values as u64;
        let mut flags = self.flags.pointer;
        let mut args = [(&mut input as *mut *const f32).cast::<c_void>(),
            (&mut count as *mut u64).cast::<c_void>(),
            (&mut flags as *mut *mut c_void).cast::<c_void>()];
        unsafe { self.module.launch_function(self.function, [blocks as u32, 1, 1],
            [256, 1, 1], 0, stream, &mut args)?; }
        synchronize_stream(stream, "device_f32_validation_complete")?;
        let mut observed = vec![0u32; blocks];
        copy_device_to_host(observed.as_mut_ptr().cast(), self.flags.pointer, blocks * 4,
            "device_f32_validation_flags")?;
        if observed.iter().any(|v| *v != 0) { return Err("device_f32_validation_non_finite".into()); }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen35_block_tail_runtime::copy_host_to_device;

    #[test]
    #[ignore = "requires exclusive CUDA ownership"]
    fn validates_every_value_including_partial_tiles_and_reused_flags() {
        let input = allocate((1_048_579usize) * 4, "finite_test").unwrap();
        let validator = DeviceF32Validator::bind("compute_86").unwrap();
        for rows in [1usize, 257, 1_048_579] {
            for bad_at in [None, Some(0), Some(rows - 1), None] {
                let mut values = vec![0.25f32; rows];
                if let Some(i) = bad_at { values[i] = if i == 0 { f32::NAN } else { f32::INFINITY }; }
                copy_host_to_device(input.pointer, values.as_ptr().cast(), rows * 4, "finite_input").unwrap();
                let result = validator.validate(input.pointer as usize as u64, rows, 0);
                assert_eq!(result.is_ok(), bad_at.is_none());
            }
        }
    }
}
