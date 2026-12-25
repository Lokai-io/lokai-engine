//! Storage precision is independent of attention accumulation precision.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum KvCacheDtype {
    F32 = 1,
    Bf16 = 2,
}

impl KvCacheDtype {
    pub fn from_code(code: u32) -> Result<Self, String> {
        match code {
            1 => Ok(Self::F32),
            2 => Ok(Self::Bf16),
            _ => Err(format!("kv_cache_dtype_unsupported:{code}")),
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::Bf16 => "bf16",
        }
    }

    pub const fn element_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::Bf16 => 2,
        }
    }

    pub fn row_bytes(self, values: u64) -> Result<u64, String> {
        if values == 0 {
            return Err("kv_cache_empty_row".into());
        }
        values
            .checked_mul(self.element_bytes() as u64)
            .ok_or_else(|| "kv_cache_row_bytes_overflow".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn storage_is_explicit_and_checked() {
        assert_eq!(KvCacheDtype::Bf16.row_bytes(1024).unwrap(), 2048);
        assert_eq!(KvCacheDtype::F32.row_bytes(1024).unwrap(), 4096);
        assert!(KvCacheDtype::Bf16.row_bytes(0).is_err());
        assert!(KvCacheDtype::F32.row_bytes(u64::MAX).is_err());
        assert!(KvCacheDtype::from_code(0).is_err());
        assert!(KvCacheDtype::from_code(3).is_err());
        assert_eq!(KvCacheDtype::from_code(2).unwrap(), KvCacheDtype::Bf16);
    }
}
