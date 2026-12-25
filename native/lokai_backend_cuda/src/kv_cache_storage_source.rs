//! Compile-time specialization of cache pointers, not attention accumulators.
use crate::kv_cache_dtype::KvCacheDtype;
use std::borrow::Cow;

const BF16_STORAGE: &str = r#"
// One 16-bit cache element. Arithmetic conversion always produces F32.
struct LokaiKvStorage {
    unsigned short bits;
    __device__ __forceinline__ operator float() const {
        return __uint_as_float((unsigned int)bits << 16U);
    }
    __device__ __forceinline__ LokaiKvStorage& operator=(float value) {
        unsigned int raw = __float_as_uint(value);
        bits = ((raw & 0x7f800000U) == 0x7f800000U && (raw & 0x007fffffU))
            ? (unsigned short)((raw >> 16U) | 0x40U)
            : (unsigned short)((raw + 0x7fffU + ((raw >> 16U) & 1U)) >> 16U);
        return *this;
    }
};
static_assert(sizeof(LokaiKvStorage) == 2, "primary BF16 KV element size");
"#;

pub fn specialize_kv_storage(source: &str, dtype: KvCacheDtype) -> Cow<'_, str> {
    if dtype == KvCacheDtype::F32 {
        return Cow::Borrowed(source);
    }
    let mut specialized = source.to_owned();
    for name in ["k_cache", "v_cache"] {
        for qualifier in ["", "__restrict__ "] {
            specialized = specialized.replace(
                &format!("float* {qualifier}{name}"),
                &format!("LokaiKvStorage* {qualifier}{name}"),
            );
        }
    }
    Cow::Owned(format!("{BF16_STORAGE}\n{specialized}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_cache_storage_changes_and_f32_is_borrowed() {
        let source = "const float* q, const float* k_cache, float* __restrict__ v_cache";
        assert!(matches!(
            specialize_kv_storage(source, KvCacheDtype::F32),
            Cow::Borrowed(_)
        ));
        let bf16 = specialize_kv_storage(source, KvCacheDtype::Bf16);
        assert!(bf16.contains("const float* q"));
        assert!(bf16.contains("const LokaiKvStorage* k_cache"));
        assert!(bf16.contains("LokaiKvStorage* __restrict__ v_cache"));
        assert!(!bf16.contains("float* k_cache"));
    }
}
