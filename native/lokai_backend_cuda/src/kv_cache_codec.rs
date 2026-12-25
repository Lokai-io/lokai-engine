//! Page-sized BF16 transport. Conversion runs on the owning stream, not on the host.

use crate::cuda_nvrtc_module::{bind_bundled_cuda_module, CudaNvrtcMathMode, CudaNvrtcModule};
use crate::cuda_session_stream::CudaSessionStream;
use crate::qwen35_block_tail_runtime::{
    allocate, copy_device_to_host, copy_host_to_device, DeviceAllocation,
};
use libc::c_void;
use std::sync::Arc;

const SOURCE: &str = include_str!("../kernels/kv_cache_bf16_codec.cu");

pub(crate) struct KvCacheBf16Codec {
    // The drop boundary completes work even after a failed copy/launch.
    stream: Arc<CudaSessionStream>,
    module: CudaNvrtcModule,
    scratch: DeviceAllocation,
    pack: usize,
    unpack: usize,
}

impl KvCacheBf16Codec {
    pub(crate) fn bind(
        architecture: &str,
        stream: Arc<CudaSessionStream>,
        page_values: usize,
    ) -> Result<Self, String> {
        if page_values == 0 || page_values.div_ceil(256) > u32::MAX as usize {
            return Err("kv_bf16_codec_page_values_invalid".into());
        }
        let bytes = page_values
            .checked_mul(2)
            .ok_or_else(|| "kv_bf16_codec_page_bytes_overflow".to_string())?;
        let module = bind_bundled_cuda_module(
            "kv_cache_bf16_codec_v1",
            "kv_cache_bf16_codec.cu",
            architecture,
            SOURCE,
            CudaNvrtcMathMode::Strict,
        )?;
        let pack = module.required_function("lokai_kv_pack_bf16")?;
        let unpack = module.required_function("lokai_kv_unpack_bf16")?;
        Ok(Self {
            stream,
            module,
            scratch: allocate(bytes, "kv_bf16_codec.page")?,
            pack,
            unpack,
        })
    }

    fn launch(
        &self,
        function: usize,
        source: u64,
        target: u64,
        values: usize,
    ) -> Result<(), String> {
        if source == 0 || target == 0 || values == 0 || values > self.scratch.bytes / 2 {
            return Err("kv_bf16_codec_launch_geometry".into());
        }
        let mut source = source as usize as *mut c_void;
        let mut target = target as usize as *mut c_void;
        let mut count = values as u64;
        let mut args = [
            (&mut source as *mut *mut c_void).cast(),
            (&mut target as *mut *mut c_void).cast(),
            (&mut count as *mut u64).cast(),
        ];
        unsafe {
            self.module.launch_function(
                function,
                [values.div_ceil(256) as u32, 1, 1],
                [256, 1, 1],
                0,
                self.stream.address(),
                &mut args,
            )
        }
    }

    pub(crate) fn capture(&self, source_f32: u64, host_bf16: &mut [u8]) -> Result<(), String> {
        if host_bf16.len() % 2 != 0 {
            return Err("kv_bf16_codec_unaligned_payload".into());
        }
        self.launch(
            self.pack,
            source_f32,
            self.scratch.pointer as usize as u64,
            host_bf16.len() / 2,
        )?;
        self.stream.synchronize("kv_bf16_codec.capture")?;
        copy_device_to_host(
            host_bf16.as_mut_ptr().cast(),
            self.scratch.pointer,
            host_bf16.len(),
            "kv_bf16_codec.capture",
        )
    }

    pub(crate) fn restore(&self, host_bf16: &[u8], target_f32: u64) -> Result<(), String> {
        if host_bf16.is_empty() || host_bf16.len() % 2 != 0 || host_bf16.len() > self.scratch.bytes
        {
            return Err("kv_bf16_codec_restore_geometry".into());
        }
        copy_host_to_device(
            self.scratch.pointer,
            host_bf16.as_ptr().cast(),
            host_bf16.len(),
            "kv_bf16_codec.restore",
        )?;
        self.launch(
            self.unpack,
            self.scratch.pointer as usize as u64,
            target_f32,
            host_bf16.len() / 2,
        )?;
        self.stream.synchronize("kv_bf16_codec.restore")
    }
}

impl Drop for KvCacheBf16Codec {
    fn drop(&mut self) {
        let _ = self.stream.synchronize("kv_bf16_codec.release");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires an operator-selected CUDA device and NVRTC"]
    fn gpu_codec_matches_rne_and_preserves_special_values() {
        let stream = Arc::new(CudaSessionStream::create("kv_bf16_codec_test").unwrap());
        let mut bits = Vec::new();
        for high in 0..=u16::MAX {
            for low in [0u32, 0x7fff, 0x8000, 0xffff] {
                bits.push((u32::from(high) << 16) | low);
            }
        }
        let input = allocate(bits.len() * 4, "kv_codec_test.input").unwrap();
        let output = allocate(bits.len() * 4, "kv_codec_test.output").unwrap();
        copy_host_to_device(
            input.pointer,
            bits.as_ptr().cast(),
            bits.len() * 4,
            "test.input",
        )
        .unwrap();
        let codec = KvCacheBf16Codec::bind("compute_80", stream, bits.len()).unwrap();
        let mut packed = vec![0u8; bits.len() * 2];
        codec
            .capture(input.pointer as usize as u64, &mut packed)
            .unwrap();
        let expected = bits
            .iter()
            .map(|bits| {
                if bits & 0x7fff_ffff > 0x7f80_0000 {
                    ((bits >> 16) as u16) | 0x40
                } else {
                    (bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) >> 16) as u16
                }
            })
            .collect::<Vec<_>>();
        assert!(packed
            .chunks_exact(2)
            .zip(&expected)
            .all(|(bytes, value)| u16::from_le_bytes([bytes[0], bytes[1]]) == *value));
        codec
            .restore(&packed, output.pointer as usize as u64)
            .unwrap();
        let mut restored = vec![0u32; bits.len()];
        copy_device_to_host(
            restored.as_mut_ptr().cast(),
            output.pointer,
            restored.len() * 4,
            "test.output",
        )
        .unwrap();
        assert!(restored
            .iter()
            .zip(expected)
            .all(|(bits, value)| *bits == u32::from(value) << 16));
        assert!(codec
            .restore(&packed[..3], output.pointer as usize as u64)
            .is_err());
    }
}
