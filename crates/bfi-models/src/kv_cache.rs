//! The KV cache's storage type, `BFI_KV_TYPE` = `f32` (default) | `f16` | `q8_0`, read
//! once per process.
//!
//! `f16` halves and `q8_0` (ggml `block_q8_0` per (position, head) row) quarters the
//! cache's memory and the bytes attention streams per token; the backend's
//! `kv_store` / `attention_cached` read and write each format. F32 keeps the exact
//! numerics; the other two round K and V to their precision.

use std::sync::OnceLock;

use bfi_core::{DType, Pin, Storage, Tensor};

/// The dtype `BFI_KV_TYPE` names, F32 when unset or unrecognised.
pub fn kv_dtype() -> DType {
    static KV: OnceLock<DType> = OnceLock::new();
    *KV.get_or_init(|| parse_kv_type(std::env::var("BFI_KV_TYPE").ok().as_deref()))
}

fn parse_kv_type(v: Option<&str>) -> DType {
    match v.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("f16") => DType::F16,
        Some("q8_0" | "q8") => DType::Q8_0,
        _ => DType::F32,
    }
}

/// A zeroed cache `[n_ctx, n_head_kv, head_dim]` in `dtype` (F32 when the head dim is
/// not whole `Q8_0` blocks).
pub fn zeroed(shape: [usize; 3], dtype: DType) -> Tensor {
    let n: usize = shape.iter().product();
    let bytes = match dtype {
        DType::F16 => 2 * n,
        DType::Q8_0 if shape[2].is_multiple_of(32) => n / 32 * 34,
        _ => return Tensor::f32(shape.to_vec(), vec![0.0; n]),
    };
    Tensor { shape: shape.to_vec(), dtype, storage: Storage::Quant { ggml_id: dtype.ggml_id(), pin: Pin::NONE, bytes: vec![0; bytes] } }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kv_type_parses_the_three_names_and_defaults_to_f32() {
        assert_eq!(parse_kv_type(None), DType::F32);
        assert_eq!(parse_kv_type(Some("F16")), DType::F16);
        assert_eq!(parse_kv_type(Some(" q8_0 ")), DType::Q8_0);
        assert_eq!(parse_kv_type(Some("q4")), DType::F32);
    }

    #[test]
    fn caches_are_sized_for_their_format() {
        let bytes = |t: &Tensor| match &t.storage {
            Storage::Quant { bytes, .. } => bytes.len(),
            Storage::F32(v) => v.len() * 4,
        };
        assert_eq!(bytes(&zeroed([4, 2, 64], DType::F32)), 4 * 2 * 64 * 4);
        assert_eq!(bytes(&zeroed([4, 2, 64], DType::F16)), 4 * 2 * 64 * 2);
        assert_eq!(bytes(&zeroed([4, 2, 64], DType::Q8_0)), 4 * 2 * 2 * 34);
        assert_eq!(zeroed([4, 2, 48], DType::Q8_0).dtype, DType::F32, "48 is not whole blocks");
    }
}
