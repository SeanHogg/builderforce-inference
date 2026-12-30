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
    requested_kv_dtype().unwrap_or(DType::F32)
}

/// What `BFI_KV_TYPE` asks for, read once; `None` when unset. An unknown value warns and is F32.
pub fn requested_kv_dtype() -> Option<DType> {
    static KV: OnceLock<Option<DType>> = OnceLock::new();
    *KV.get_or_init(|| {
        let v = std::env::var("BFI_KV_TYPE").ok()?;
        Some(parse_kv_type(&v).unwrap_or_else(|| {
            eprintln!("bfi: BFI_KV_TYPE={v:?} is not f32, f16 or q8_0; using f32");
            DType::F32
        }))
    })
}

/// Whether a GPU cache is stored as f16 (else f32): as `requested`, or f16 wherever the
/// adapter has `shader-f16` (half the bytes, so twice the context). A type the GPU cannot
/// store is an error, never another type.
pub fn gpu_kv_f16(requested: Option<DType>, shader_f16: bool) -> anyhow::Result<bool> {
    match requested {
        None => Ok(shader_f16),
        Some(DType::F32) => Ok(false),
        Some(DType::F16) if shader_f16 => Ok(true),
        Some(DType::F16) => anyhow::bail!("BFI_KV_TYPE=f16: this GPU has no 16-bit floats in shaders; use f32"),
        Some(other) => anyhow::bail!("BFI_KV_TYPE asks for a {other:?} cache; the GPU stores f16 or f32"),
    }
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
    try_zeroed(shape, dtype).expect("a KV cache of whole blocks allocates")
}

/// [`zeroed`], or an error when the memory cannot be had.
pub fn try_zeroed(shape: [usize; 3], dtype: DType) -> anyhow::Result<Tensor> {
    CpuBackend.alloc(&shape, effective(dtype, shape[2]))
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
    fn the_gpu_cache_type_is_the_request_or_what_the_adapter_has() {
        for shader_f16 in [true, false] {
            assert_eq!(gpu_kv_f16(None, shader_f16).unwrap(), shader_f16);
            assert!(!gpu_kv_f16(Some(DType::F32), shader_f16).unwrap());
            let e = gpu_kv_f16(Some(DType::Q8_0), shader_f16).unwrap_err().to_string();
            assert!(e.contains("BFI_KV_TYPE") && e.contains("Q8_0"), "{e}");
        }
        assert!(gpu_kv_f16(Some(DType::F16), true).unwrap());
        let e = gpu_kv_f16(Some(DType::F16), false).unwrap_err().to_string();
        assert!(e.starts_with("BFI_KV_TYPE=f16: "), "{e}");
    }

    #[test]
    fn caches_are_sized_for_their_format() {
        let bytes = |t: &Tensor| match &t.storage {
            Storage::Quant { bytes, .. } => bytes.len() as u64,
            Storage::F32(v) => v.len() as u64 * 4,
            Storage::Interleaved(_) => panic!("a cache is never interleaved"),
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
