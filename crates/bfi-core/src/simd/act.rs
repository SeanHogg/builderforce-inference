//! Quantized activations for the integer dot kernels.
//!
//! Each f32 activation row is quantized ONCE per matmul, then every weight row dots it
//! in integers: [`BlockQ8K`] (256 wide, with per-16 sums) for the K-quants, [`BlockQ8_0`]
//! (32 wide) for `Q8_0` and `Q1_0`. The layouts and rounding follow ggml's
//! `block_q8_K` / `block_q8_0` and `quantize_row_q8_K_ref` / `quantize_row_q8_0_ref`
//! (`ggml-quants.c`), except that the scale stays f32 (no f16 rounding) and the range is
//! the symmetric ±127.
//!
//! Ported from ggml (MIT); the full copyright and permission notices, with
//! the warranty disclaimer, are in `THIRD_PARTY_NOTICES` at the repository root.
//!
//! This code is shared by every SIMD level: one quantizer, so a token's quantized row
//! (and therefore its logits) is the same whatever kernel or batch consumes it.

use std::cell::Cell;

use crate::par;
use crate::scratch::Slot;

/// Elements per [`BlockQ8K`] (a K-quant super-block) and per [`BlockQ8_0`]: the
/// weight formats' own block sizes, from `bfi_gguf`.
pub use bfi_gguf::{QK8_0, QK_K};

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
    /// This format's per-thread activation buffer (`crate::scratch`).
    fn scratch() -> &'static Slot<Self>;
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
/// A block holding a NaN or ±inf gets `d = NaN`, so the non-finite value propagates into
/// every dot it feeds (as it would on the f32 path) instead of silently quantizing to 0.
#[inline]
pub(super) fn quantize_into(x: &[f32], qs: &mut [i8]) -> f32 {
    if x.iter().any(|v| !v.is_finite()) {
        qs.fill(0);
        return f32::NAN;
    }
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

/// A level's two vector loops under [`quantize_by`], both over whole `STEP`s of floats.
/// SAFETY (both functions, caller): the level's features are enabled in the calling body.
#[cfg_attr(not(any(target_arch = "x86_64", target_arch = "aarch64")), allow(dead_code))]
pub(super) trait QuantizeLanes {
    const STEP: usize;
    /// `max |x|`, or a non-finite value when `x` holds one.
    unsafe fn maximum(x: &[f32]) -> f32;
    /// `qs[i] = round(iscale · x[i])`, ties to even, in ±127.
    unsafe fn codes(x: &[f32], iscale: f32, qs: &mut [i8]);
}

/// [`quantize_into`] over a level's vector loops. What they do not cover is the scalar's: a
/// length that is not whole steps, and a block with nothing to scale by a finite factor
/// (zeros, a non-finite value, a maximum so small that `127 / max` overflows).
/// SAFETY (caller): `L`'s.
#[cfg_attr(not(any(target_arch = "x86_64", target_arch = "aarch64")), allow(dead_code))]
#[inline(always)]
pub(super) unsafe fn quantize_by<L: QuantizeLanes>(x: &[f32], qs: &mut [i8]) -> f32 {
    assert_eq!(x.len(), qs.len(), "quantize: floats vs codes");
    // SAFETY (both calls): the caller's.
    let amax = unsafe { L::maximum(x) };
    let iscale = 127.0 / amax;
    if !x.len().is_multiple_of(L::STEP) || !amax.is_finite() || !iscale.is_finite() {
        return quantize_into(x, qs);
    }
    unsafe { L::codes(x, iscale, qs) };
    1.0 / iscale
}

/// [`quantize_into`] through the level's own kernel where it has one (the same bits).
#[inline]
fn quantize_active(x: &[f32], qs: &mut [i8]) -> f32 {
    match super::prefill::active().quantize {
        Some(f) => f(x, qs),
        None => quantize_into(x, qs),
    }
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
        b.d = quantize_active(x, &mut b.qs);
        for (s, q) in b.bsums.iter_mut().zip(b.qs.chunks_exact(16)) {
            *s = q.iter().map(|&v| v as i16).sum();
        }
        b
    }

    fn scratch() -> &'static Slot<Self> {
        thread_local! {
            static XS: Cell<Vec<BlockQ8K>> = const { Cell::new(Vec::new()) };
        }
        &XS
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
        b.d = quantize_active(x, &mut b.qs);
        b
    }

    fn scratch() -> &'static Slot<Self> {
        thread_local! {
            static XS: Cell<Vec<BlockQ8_0>> = const { Cell::new(Vec::new()) };
        }
        &XS
    }

    #[cfg(test)]
    fn dequant(&self) -> Vec<f32> {
        self.qs.iter().map(|&q| self.d * q as f32).collect()
    }
}

/// Quantize `n_rows` rows of `row_len` activations (`row_len` a multiple of
/// `B::ELEMS`) into `out` (exactly `n_rows · k` blocks, `k = row_len / B::ELEMS`): row `t`
/// becomes blocks `[t·k, (t+1)·k)`. Rows run in parallel on the pool of an `n_rows`-token
/// step (`par::Pool::for_tokens`); each row's blocks are the same whatever the row count.
pub fn quantize_rows_into<B: ActBlock>(x: &[f32], n_rows: usize, row_len: usize, out: &mut [B]) {
    assert!(
        row_len.is_multiple_of(B::ELEMS)
            && x.len() >= n_rows * row_len
            && out.len() == n_rows * (row_len / B::ELEMS),
        "quantize_rows: {n_rows} rows of {row_len} need whole {}-blocks",
        B::ELEMS
    );
    let per_row = row_len / B::ELEMS;
    if per_row == 0 {
        return;
    }
    par::for_each_chunk_indexed(par::Pool::for_tokens(n_rows), out, per_row, |t, blocks| {
        quantize_blocks(&x[t * row_len..(t + 1) * row_len], blocks);
    });
}

/// `out[b]` = the block of `x[b · B::ELEMS..][..B::ELEMS]`.
pub(crate) fn quantize_blocks<B: ActBlock>(x: &[f32], out: &mut [B]) {
    debug_assert_eq!(x.len(), out.len() * B::ELEMS);
    for (b, xs) in out.iter_mut().zip(x.chunks_exact(B::ELEMS)) {
        *b = B::quantize(xs);
    }
}

/// [`quantize_rows_into`] a fresh Vec (tests and references).
#[cfg(test)]
pub fn quantize_rows<B: ActBlock>(x: &[f32], n_rows: usize, row_len: usize) -> Vec<B> {
    let mut out = vec![B::ZERO; n_rows * (row_len / B::ELEMS)];
    quantize_rows_into(x, n_rows, row_len, &mut out);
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
        Some(super::QuantTile::Q8K(..)) => round_trip::<BlockQ8K>(x, row_len),
        Some(super::QuantTile::Q8_0(..)) => round_trip::<BlockQ8_0>(x, row_len),
        None => x.to_vec(),
    }
}

/// Half the quantization step of one activation block (`d / 2`; the block's max maps
/// to ±127, so its dequantized max is `127·d`).
#[cfg(test)]
pub(crate) fn half_step<B: ActBlock>(b: &B) -> f32 {
    let amax = b.dequant().iter().fold(0.0f32, |m, x| m.max(x.abs()));
    amax / 127.0 * 0.5
}

/// `Σ |w_i| · d_i / 2`: how far the integer path's 8-bit copy of the activation row `x`
/// can move `w · x` away from the f32 dot, for weight type `type_id` (0 on the f32 path).
#[cfg(test)]
pub(crate) fn activation_error_bound(type_id: u32, w: &[f32], x: &[f32]) -> f32 {
    fn bound<B: ActBlock>(w: &[f32], x: &[f32]) -> f32 {
        let blocks = quantize_rows::<B>(x, 1, x.len());
        let steps = blocks
            .iter()
            .flat_map(|b| std::iter::repeat_n(half_step(b), B::ELEMS));
        w.iter().zip(steps).map(|(a, h)| a.abs() * h).sum()
    }
    match super::quant_dot(type_id).map(|q| q.tile) {
        Some(super::QuantTile::Q8K(..)) => bound::<BlockQ8K>(w, x),
        Some(super::QuantTile::Q8_0(..)) => bound::<BlockQ8_0>(w, x),
        None => 0.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bfi_gguf::synthetic_floats;

    #[test]
    fn a_non_finite_activation_propagates_as_nan() {
        // regression: a NaN used to be skipped by the max and quantized to 0.
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut x = synthetic_floats(QK8_0, 4);
            x[5] = bad;
            assert!(BlockQ8_0::quantize(&x).d.is_nan(), "{bad}");
            let mut xk = synthetic_floats(QK_K, 4);
            xk[200] = bad;
            assert!(BlockQ8K::quantize(&xk).d.is_nan(), "{bad}");
        }
    }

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
