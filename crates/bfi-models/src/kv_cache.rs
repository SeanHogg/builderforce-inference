//! The KV cache's storage type: `f32` (default) | `f16` | `q8_0`.
//!
//! A model's cache type travels in its [`crate::StateLayout`] (`kv_dtype`). A load picks
//! it (`bfi-engine`'s `LoadOptions.kvDtype`), otherwise the process default
//! [`kv_dtype`] applies: `BFI_KV_TYPE`, parsed here once (an unknown value warns and
//! keeps f32). [`crate::kv_plan`] sizes the served context from the same type, so a
//! smaller cache buys context.
//!
//! `f16` halves and `q8_0` (ggml `block_q8_0` per (position, head) row) quarters the
//! cache's memory and the bytes attention streams per token; the backend's
//! `kv_store` / `attention_cached` read and write each format. F32 keeps the exact
//! numerics; the other two round K and V to their precision.

use std::sync::OnceLock;

use bfi_core::{Backend, CpuBackend, DType, Tensor};

/// The process default: `BFI_KV_TYPE`, F32 when unset (or unknown, with a warning).
pub fn kv_dtype() -> DType {
    static KV: OnceLock<DType> = OnceLock::new();
    *KV.get_or_init(|| match std::env::var("BFI_KV_TYPE") {
        Ok(v) => parse_kv_type(&v).unwrap_or_else(|| {
            eprintln!("bfi: BFI_KV_TYPE={v:?} is not f32, f16 or q8_0; using f32");
            DType::F32
        }),
        Err(_) => DType::F32,
    })
}

/// `f32` | `f16` | `q8_0` (also `q8`), any case; `None` for anything else.
pub fn parse_kv_type(v: &str) -> Option<DType> {
    match v.trim().to_ascii_lowercase().as_str() {
        "f32" => Some(DType::F32),
        "f16" => Some(DType::F16),
        "q8_0" | "q8" => Some(DType::Q8_0),
        _ => None,
    }
}

/// The type a cache of `head_dim`-wide rows really uses: `dtype`, or F32 when a row is
/// not whole blocks of it (each (position, head) row is packed on its own).
pub fn effective(dtype: DType, head_dim: usize) -> DType {
    match bfi_gguf::lookup_type(dtype.ggml_id()) {
        Some(ty) if head_dim.is_multiple_of(ty.block_elems) => dtype,
        _ => DType::F32,
    }
}

/// Bytes of one (position) row of `n_head_kv · head_dim` values in the cache type
/// [`effective`] gives `dtype`.
pub fn row_bytes(dtype: DType, n_head_kv: usize, head_dim: usize) -> u64 {
    let n = (n_head_kv * head_dim) as u64;
    bfi_gguf::lookup_type(effective(dtype, head_dim).ggml_id())
        .and_then(|ty| ty.bytes_for_elems(n))
        .unwrap_or(4 * n)
}

/// A zeroed cache `[n_ctx, n_head_kv, head_dim]` in [`effective`]`(dtype, head_dim)`.
pub fn zeroed(shape: [usize; 3], dtype: DType) -> Tensor {
    let t = CpuBackend
        .alloc(&shape, effective(dtype, shape[2]))
        .expect("a KV cache of whole blocks allocates");
    #[cfg(target_os = "linux")]
    huge(&t);
    t
}

/// Throwaway switch: ask Linux for huge pages over the cache (`PROF_KV_HUGE`).
#[cfg(target_os = "linux")]
fn huge(t: &Tensor) {
    extern "C" {
        fn madvise(at: *mut u8, len: usize, advice: i32) -> i32;
    }
    if std::env::var_os("PROF_KV_HUGE").is_none() {
        return;
    }
    let (at, len) = match &t.storage {
        bfi_core::Storage::F32(v) => (v.as_ptr() as usize, v.len() * 4),
        bfi_core::Storage::Quant { bytes, .. } => (bytes.as_ptr() as usize, bytes.len()),
    };
    // Rounded outwards to 4 KB pages, so neighbouring mappings stay one mapping.
    let (from, to) = (at & !4095, (at + len + 4095) & !4095);
    // SAFETY: MADV_HUGEPAGE (14) changes no contents; the range is mapped heap memory.
    let r = unsafe { madvise(from as *mut u8, to - from, 14) };
    assert_eq!(r, 0, "madvise");
}

#[cfg(test)]
mod tests {
    use super::*;
    use bfi_core::Storage;

    #[test]
    fn kv_type_parses_the_three_names_and_refuses_others() {
        assert_eq!(parse_kv_type("f32"), Some(DType::F32));
        assert_eq!(parse_kv_type("F16"), Some(DType::F16));
        assert_eq!(parse_kv_type(" q8_0 "), Some(DType::Q8_0));
        assert_eq!(parse_kv_type("q4"), None);
    }

    #[test]
    fn caches_are_sized_for_their_format() {
        let bytes = |t: &Tensor| match &t.storage {
            Storage::Quant { bytes, .. } => bytes.len() as u64,
            Storage::F32(v) => v.len() as u64 * 4,
        };
        for dtype in [DType::F32, DType::F16, DType::Q8_0] {
            assert_eq!(bytes(&zeroed([4, 2, 64], dtype)), 4 * row_bytes(dtype, 2, 64), "{dtype:?}");
        }
        assert_eq!(row_bytes(DType::F16, 2, 64), 2 * 64 * 2);
        assert_eq!(row_bytes(DType::Q8_0, 2, 64), 2 * 2 * 34);
        assert_eq!(zeroed([4, 2, 48], DType::Q8_0).dtype, DType::F32, "48 is not whole blocks");
        assert_eq!(row_bytes(DType::Q8_0, 2, 48), 2 * 48 * 4);
    }
}
