//! Quantized activations for the integer dot kernels.
//!
//! Each f32 activation row is quantized ONCE per matmul, then every weight row dots it
//! in integers: [`BlockQ8K`] (256 wide, with per-16 sums) for the K-quants, [`BlockQ8_0`]
//! (32 wide) for `Q8_0` and `Q1_0`. The layouts and rounding follow ggml's
//! `block_q8_K` / `block_q8_0` and `quantize_row_q8_K_ref` / `quantize_row_q8_0_ref`
//! (`ggml-quants.c`), except that the scale stays f32 (no f16 rounding) and the range is
//! the symmetric ±127. MIT:
//!
//! Copyright (c) 2023-2026 The ggml authors.
//! Permission is hereby granted, free of charge, to any person obtaining a copy
//! of this software and associated documentation files (the "Software"), to deal
//! in the Software without restriction, including without limitation the rights
//! to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
//! copies of the Software, and to permit persons to whom the Software is
//! furnished to do so, subject to the following conditions:
//! The above copyright notice and this permission notice shall be included in
//! all copies or substantial portions of the Software.
//!
//! This code is shared by every SIMD level: one quantizer, so a token's quantized row
//! (and therefore its logits) is the same whatever kernel or batch consumes it.

use crate::par;

/// Elements per K-quant super-block (and per [`BlockQ8K`]).
pub const QK_K: usize = 256;
/// Elements per [`BlockQ8_0`].
pub const QK8_0: usize = 32;

/// 256 activations as `d · qs[i]`, plus `bsums[j] = Σ qs[16j..16j+16]` (the K-quant
/// kernels fold their per-sub-block offsets into these sums).
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct BlockQ8K {
    pub d: f32,
    pub qs: [i8; QK_K],
    pub bsums: [i16; QK_K / 16],
}

/// 32 activations as `d · qs[i]`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct BlockQ8_0 {
    pub d: f32,
    pub qs: [i8; QK8_0],
}

/// One quantized activation block format.
pub trait ActBlock: Copy + Send + Sync + 'static {
    /// Activations per block.
    const ELEMS: usize;
    /// The all-zero block (a row of zeros).
    const ZERO: Self;
    /// Quantize exactly [`Self::ELEMS`] floats.
    fn quantize(x: &[f32]) -> Self;
    /// The block's values `d · qs[i]` (tests and references).
    #[cfg(test)]
    fn dequant(&self) -> Vec<f32>;
}

/// `round(v)` (ties to even) for `|v| < 2^22`, without a libm call: ggml's
/// `nearest_int` (adds 1.5·2^23 so the integer lands in the mantissa).
#[inline]
fn nearest_int(v: f32) -> i32 {
    let bits = (v + 12_582_912.0).to_bits();
    (bits & 0x007F_FFFF) as i32 - 0x0040_0000
}

/// `(d, qs)` with `|x[i] − d·qs[i]| ≤ d/2`: `d = max|x| / 127`, zero for a zero block.
#[inline]
fn quantize_into(x: &[f32], qs: &mut [i8]) -> f32 {
    let amax = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    if amax == 0.0 {
        qs.fill(0);
        return 0.0;
    }
    let iscale = 127.0 / amax;
    for (q, &v) in qs.iter_mut().zip(x) {
        *q = nearest_int(iscale * v).clamp(-127, 127) as i8;
    }
    1.0 / iscale
}

impl ActBlock for BlockQ8K {
    const ELEMS: usize = QK_K;
    const ZERO: Self = BlockQ8K {
        d: 0.0,
        qs: [0; QK_K],
        bsums: [0; QK_K / 16],
    };

    fn quantize(x: &[f32]) -> Self {
        debug_assert_eq!(x.len(), QK_K);
        let mut b = Self::ZERO;
        b.d = quantize_into(x, &mut b.qs);
        for (s, q) in b.bsums.iter_mut().zip(b.qs.chunks_exact(16)) {
            *s = q.iter().map(|&v| v as i16).sum();
        }
        b
    }

    #[cfg(test)]
    fn dequant(&self) -> Vec<f32> {
        self.qs.iter().map(|&q| self.d * q as f32).collect()
    }
}

impl ActBlock for BlockQ8_0 {
    const ELEMS: usize = QK8_0;
    const ZERO: Self = BlockQ8_0 {
        d: 0.0,
        qs: [0; QK8_0],
    };

    fn quantize(x: &[f32]) -> Self {
        debug_assert_eq!(x.len(), QK8_0);
        let mut b = Self::ZERO;
        b.d = quantize_into(x, &mut b.qs);
        b
    }

    #[cfg(test)]
    fn dequant(&self) -> Vec<f32> {
        self.qs.iter().map(|&q| self.d * q as f32).collect()
    }
}

/// Quantize `n_rows` rows of `row_len` activations (`row_len` a multiple of
/// `B::ELEMS`): row `t` becomes blocks `[t·k, (t+1)·k)` of the result, `k = row_len /
/// B::ELEMS`. Rows run in parallel; each row's blocks are the same whatever the row count.
pub fn quantize_rows<B: ActBlock>(x: &[f32], n_rows: usize, row_len: usize) -> Vec<B> {
    assert!(
        row_len.is_multiple_of(B::ELEMS) && x.len() >= n_rows * row_len,
        "quantize_rows: {n_rows} rows of {row_len} need whole {}-blocks",
        B::ELEMS
    );
    let per_row = row_len / B::ELEMS;
    let mut out = vec![B::ZERO; n_rows * per_row];
    if per_row == 0 {
        return out;
    }
    par::for_each_chunk_indexed(&mut out, per_row, |t, blocks| {
        let xr = &x[t * row_len..(t + 1) * row_len];
        for (b, xs) in blocks.iter_mut().zip(xr.chunks_exact(B::ELEMS)) {
            *b = B::quantize(xs);
        }
    });
    out
}

/// What the active CPU matmul multiplies weight type `type_id` by for the activation
/// rows `x` (`row_len` each): `x` itself on the f32 path, the dequantized 8-bit rows on
/// the integer path. References computed over these differ from the matmul by float
/// rounding only, on every SIMD level.
#[cfg(test)]
pub(crate) fn effective_activations(type_id: u32, x: &[f32], row_len: usize) -> Vec<f32> {
    fn round_trip<B: ActBlock>(x: &[f32], row_len: usize) -> Vec<f32> {
        quantize_rows::<B>(x, x.len() / row_len, row_len)
            .iter()
            .flat_map(|b| b.dequant())
            .collect()
    }
    match super::quant_dot(type_id).map(|q| q.tile) {
        Some(super::QuantTile::Q8K(_)) => round_trip::<BlockQ8K>(x, row_len),
        Some(super::QuantTile::Q8_0(..)) => round_trip::<BlockQ8_0>(x, row_len),
        None => x.to_vec(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bfi_gguf::synthetic_floats;

    #[test]
    fn nearest_int_rounds_half_to_even_like_ggml() {
        for (v, want) in [
            (0.0, 0),
            (0.49, 0),
            (0.5, 0),
            (1.5, 2),
            (2.5, 2),
            (-0.5, 0),
            (-1.5, -2),
            (126.7, 127),
            (-127.0, -127),
        ] {
            assert_eq!(nearest_int(v), want, "{v}");
        }
    }

    #[test]
    fn q8_k_round_trips_within_half_a_step_and_sums_its_sixteens() {
        let x: Vec<f32> = synthetic_floats(QK_K, 3).iter().map(|v| v * 7.0).collect();
        let b = BlockQ8K::quantize(&x);
        let amax = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        assert!((b.d - amax / 127.0).abs() <= 1e-6 * amax);
        for (v, back) in x.iter().zip(b.dequant()) {
            assert!((v - back).abs() <= b.d * 0.5 + 1e-6, "{v} vs {back}");
        }
        for (j, s) in b.bsums.iter().enumerate() {
            let want: i16 = b.qs[16 * j..16 * j + 16].iter().map(|&q| q as i16).sum();
            assert_eq!(*s, want);
        }
        assert!(b.qs.iter().any(|&q| q.abs() == 127), "max maps to ±127");
    }

    #[test]
    fn q8_0_round_trips_and_zero_rows_stay_zero() {
        let x: Vec<f32> = synthetic_floats(QK8_0, 5);
        let b = BlockQ8_0::quantize(&x);
        for (v, back) in x.iter().zip(b.dequant()) {
            assert!((v - back).abs() <= b.d * 0.5 + 1e-6);
        }
        assert_eq!(BlockQ8_0::quantize(&[0.0; QK8_0]), BlockQ8_0::ZERO);
        assert_eq!(BlockQ8K::quantize(&[0.0; QK_K]), BlockQ8K::ZERO);
    }

    #[test]
    fn rows_quantize_independently_of_how_many_are_batched() {
        let (n_rows, len) = (5, 2 * QK_K);
        let x = synthetic_floats(n_rows * len, 9);
        let all = quantize_rows::<BlockQ8K>(&x, n_rows, len);
        assert_eq!(all.len(), n_rows * 2);
        for t in 0..n_rows {
            let one = quantize_rows::<BlockQ8K>(&x[t * len..(t + 1) * len], 1, len);
            assert_eq!(&all[2 * t..2 * t + 2], &one[..], "row {t}");
        }
        let q0 = quantize_rows::<BlockQ8_0>(&x, n_rows, len);
        assert_eq!(q0.len(), n_rows * len / QK8_0);
    }
}
