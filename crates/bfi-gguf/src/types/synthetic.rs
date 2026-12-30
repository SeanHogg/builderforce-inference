//! Deterministic synthetic tensors for kernel tests and benches (`bfi bench-kernel`):
//! the format crate knows where each block keeps its f16 scales, so it is the one
//! place that can fill a block with random bits and still keep it finite.

use crate::f16::f32_to_f16;

use super::{
    lookup_type, TYPE_PQ2_0, TYPE_PTQ1_0, TYPE_Q1_0, TYPE_Q4_0, TYPE_Q4_K, TYPE_Q5_0, TYPE_Q5_K,
    TYPE_Q6_K, TYPE_Q8_0,
};

/// Deterministic xorshift32 stream.
fn xorshift(seed: u32) -> impl FnMut() -> u32 {
    let mut s = seed.wrapping_mul(2_654_435_761).max(1);
    move || {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        s
    }
}

/// `n` deterministic pseudo-random floats in [-1, 1).
pub fn synthetic_floats(n: usize, seed: u32) -> Vec<f32> {
    let mut next = xorshift(seed);
    (0..n)
        .map(|_| (next() as f32 / u32::MAX as f32) * 2.0 - 1.0)
        .collect()
}

/// Byte offsets of a block's f16 fields (`d`, and `dmin` for Q4_K / Q5_K).
fn f16_fields(type_id: u32) -> Option<&'static [usize]> {
    Some(match type_id {
        TYPE_Q4_0 | TYPE_Q5_0 | TYPE_Q8_0 | TYPE_Q1_0 | TYPE_PQ2_0 => &[0],
        TYPE_Q4_K | TYPE_Q5_K => &[0, 2],
        TYPE_Q6_K => &[208],
        TYPE_PTQ1_0 => &[26],
        _ => return None,
    })
}

/// `n_blocks` deterministic blocks of GGML type `type_id`: random packed bits, with
/// every f16 scale a small finite value (so dequantized weights are finite). `None`
/// for the plain float types (F32 / F16 / BF16), where random bits can be NaN.
pub fn synthetic_blocks(type_id: u32, n_blocks: usize, seed: u32) -> Option<Vec<u8>> {
    let fields = f16_fields(type_id)?;
    let block_bytes = lookup_type(type_id)?.block_bytes;
    let mut next = xorshift(seed ^ 0x9E37_79B9);
    let mut bytes: Vec<u8> = (0..n_blocks * block_bytes).map(|_| next() as u8).collect();
    for (b, blk) in bytes.chunks_exact_mut(block_bytes).enumerate() {
        for (i, &off) in fields.iter().enumerate() {
            let v = 0.0123 * (1.0 + i as f32) * (1.0 + ((seed as usize + b) % 7) as f32 / 7.0);
            blk[off..off + 2].copy_from_slice(&f32_to_f16(v).to_le_bytes());
        }
    }
    Some(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{dequant_tensor, TYPES};

    #[test]
    fn every_block_type_gets_finite_deterministic_weights() {
        for ty in TYPES.iter().filter(|t| t.block_elems > 1) {
            let a = synthetic_blocks(ty.id, 3, 5).unwrap_or_else(|| panic!("{}", ty.name));
            assert_eq!(a, synthetic_blocks(ty.id, 3, 5).unwrap(), "{}", ty.name);
            assert_eq!(a.len(), 3 * ty.block_bytes);
            let mut out = vec![0.0f32; 3 * ty.block_elems];
            dequant_tensor(ty, &a, &mut out).unwrap();
            assert!(out.iter().all(|v| v.is_finite()), "{}", ty.name);
        }
        assert!(synthetic_blocks(crate::types::TYPE_F16, 1, 1).is_none());
        assert_eq!(synthetic_floats(4, 9), synthetic_floats(4, 9));
        assert!(synthetic_floats(1000, 3)
            .iter()
            .all(|v| (-1.0..1.0).contains(v)));
    }
}
