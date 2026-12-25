//! Session-owned reusable projection scratch for Qwen3.5/Qwen3.6 PB1 bodies.

use crate::qwen35_block_tail_runtime::{allocate, copy_device_to_host, DeviceAllocation};
use serde_json::{json, Value};
use std::mem::size_of;

const LINEAR_QKV_VALUES: usize = 10_240;
const LINEAR_Z_VALUES: usize = 6_144;
const LINEAR_ALPHA_VALUES: usize = 48;
const LINEAR_BETA_VALUES: usize = 48;
const FULL_QKV_VALUES: usize = 12_288 + 1_024 + 1_024;
const TOTAL_VALUES: usize =
    LINEAR_QKV_VALUES + LINEAR_Z_VALUES + LINEAR_ALPHA_VALUES + LINEAR_BETA_VALUES;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Qwen35LinearProjectionScratch {
    pub qkv_device_address: u64,
    pub z_device_address: u64,
    pub alpha_device_address: u64,
    pub beta_device_address: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Qwen35FullProjectionScratch {
    pub qkv_device_address: u64,
}

pub struct Qwen35ProjectionScratchArena {
    allocation: DeviceAllocation,
}

unsafe impl Send for Qwen35ProjectionScratchArena {}

impl Qwen35ProjectionScratchArena {
    pub fn allocate(label: &str) -> Result<Self, String> {
        let bytes = TOTAL_VALUES
            .checked_mul(size_of::<f32>())
            .ok_or_else(|| "qwen35_projection_scratch_bytes_overflow".to_string())?;
        Ok(Self {
            allocation: allocate(bytes, &format!("{label}.attention_projection"))?,
        })
    }

    pub fn linear(&self) -> Result<Qwen35LinearProjectionScratch, String> {
        let base = self.base_address()?;
        Ok(Qwen35LinearProjectionScratch {
            qkv_device_address: base,
            z_device_address: offset_address(base, LINEAR_QKV_VALUES)?,
            alpha_device_address: offset_address(base, LINEAR_QKV_VALUES + LINEAR_Z_VALUES)?,
            beta_device_address: offset_address(
                base,
                LINEAR_QKV_VALUES + LINEAR_Z_VALUES + LINEAR_ALPHA_VALUES,
            )?,
        })
    }

    pub fn full(&self) -> Result<Qwen35FullProjectionScratch, String> {
        if FULL_QKV_VALUES > TOTAL_VALUES {
            return Err("qwen35_projection_scratch_full_shape_overflow".into());
        }
        Ok(Qwen35FullProjectionScratch {
            qkv_device_address: self.base_address()?,
        })
    }

    pub fn receipt(&self) -> Value {
        json!({
            "schema_version": "lokai.qwen35.projection_scratch.v1",
            "owner": "lokai_backend_cuda::qwen35_projection_scratch",
            "allocation_count": 1,
            "allocation_bytes": self.allocation.bytes,
            "linear_values": TOTAL_VALUES,
            "full_values": FULL_QKV_VALUES,
            "reused_across_blocks": true,
            "process_local_addresses_serialized": false,
        })
    }

    /// Validation-only bounded readback for one projection stage. Production
    /// execution retains this shared scratch on the device.
    #[doc(hidden)]
    pub fn materialize_f32_values_for_validation(
        &self,
        device_address: u64,
        value_count: usize,
        label: &str,
    ) -> Result<Vec<f32>, String> {
        if device_address == 0 || value_count == 0 {
            return Err(format!(
                "qwen35_projection_validation_values_invalid:{label}"
            ));
        }
        let bytes = value_count
            .checked_mul(size_of::<f32>())
            .ok_or_else(|| format!("qwen35_projection_validation_bytes_overflow:{label}"))?;
        let base = self.base_address()?;
        let end = device_address
            .checked_add(bytes as u64)
            .ok_or_else(|| format!("qwen35_projection_validation_range_overflow:{label}"))?;
        let allocation_end = base
            .checked_add(self.allocation.bytes as u64)
            .ok_or_else(|| format!("qwen35_projection_allocation_range_overflow:{label}"))?;
        if device_address < base || end > allocation_end {
            return Err(format!(
                "qwen35_projection_validation_range_outside_arena:{label}"
            ));
        }
        let mut values = vec![0.0f32; value_count];
        copy_device_to_host(
            values.as_mut_ptr().cast(),
            device_address as usize as *const _,
            bytes,
            label,
        )?;
        Ok(values)
    }

    fn base_address(&self) -> Result<u64, String> {
        if self.allocation.pointer.is_null() {
            return Err("qwen35_projection_scratch_pointer_missing".into());
        }
        Ok(self.allocation.pointer as usize as u64)
    }
}

fn offset_address(base: u64, values: usize) -> Result<u64, String> {
    let bytes = values
        .checked_mul(size_of::<f32>())
        .ok_or_else(|| "qwen35_projection_scratch_offset_overflow".to_string())?;
    base.checked_add(bytes as u64)
        .ok_or_else(|| "qwen35_projection_scratch_address_overflow".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_arena_covers_both_exact_projection_shapes() {
        assert_eq!(TOTAL_VALUES, 16_480);
        assert_eq!(FULL_QKV_VALUES, 14_336);
        let base = 0x1000u64;
        assert_eq!(offset_address(base, LINEAR_QKV_VALUES).unwrap(), 0xb000);
        assert_eq!(
            offset_address(base, LINEAR_QKV_VALUES + LINEAR_Z_VALUES).unwrap(),
            0x11000
        );
        assert_eq!(
            offset_address(
                base,
                LINEAR_QKV_VALUES + LINEAR_Z_VALUES + LINEAR_ALPHA_VALUES,
            )
            .unwrap(),
            0x110c0
        );
    }
}
