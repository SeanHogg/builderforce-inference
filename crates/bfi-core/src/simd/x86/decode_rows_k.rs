//! x86 K-quant passes of the decode kernel ([`crate::simd::decode_rows`]): eight rows ·
//! one `Q8_K` activation row, for `Q4_K` / `Q5_K` ([`Q45K`]) and `Q6_K` ([`Q6K`]).
//! [`KLoop`] is the one loop, compiled under a feature set ([`Avx2K`]: AVX2; the VNNI
//! sets in `super::vnni_k`); each format supplies only one row's exact integer sums of
//! one super-block ([`KRowSums`]), built from the very helpers the 1-row tile runs
//! (`super::kquant`: `q45_values` / `q45_dot`, `q6_values` / `q6_dot`, the mins and
//! `bsums` products) through a scaled byte dot ([`KDot`]: [`Maddubs`], or VNNI's
//! `super::vnni_k::Dp`, the same exact integers).
//!
//! Per super-block the pass loads the activation block once for all eight rows, reduces
//! the rows' `S` (and `M`) lane sums in one `hadd` tree each (`super::decode_rows::
//! row_lanes`), and folds them into eight f64 accumulators (two `__m256d`): per lane
//! `acc = fma(d·d_y, S, acc)`, then `acc = fma(m·d_y, M, acc)` with `m = −dmin`
//! (`Q4_K`, `Q5_K`), or one `fma` over `S + M` (`Q6_K`, `tile::k_fold_merged`). These are
//! `tile::k_fold`'s IEEE operations, in its order, per row, so every row equals the
//! 1-row tile (and the group kernel) bit for bit; the integers are exact either way.

use core::arch::x86_64::*;
use core::marker::PhantomData;

use bfi_gguf::unpack_scale_min_k4;

use super::decode_rows::{row_lanes, row_scales, Avx2Fma};
use super::group::{wide_epi32, wide_ps};
use super::kquant::{bsums, q45_dot, q45_mins, q45_scales, q45_values, q6_dot, q6_scale_pairs, q6_scales16, q6_values};
use super::load32;
use crate::simd::act::{BlockQ8K, QK_K};
use crate::simd::decode_rows::{self as dr, Body, Format, On, PassArgs, PASS_ROWS};

/// One K-quant format's exact integer sums of one row's super-block, in 8 i32 lanes.
pub(super) trait KRowSums {
    const FORMAT: &'static Format;
    /// The lanes summing to the block's `S` (`.0`) and `M` (`.1`) with `y` (for a format
    /// without mins, `FORMAT.min == None`, `.0` already holds `S + M` and `.1` is unused).
    /// SAFETY (caller): the calling body has AVX2 and the sums' own features on; a whole
    /// block of `FORMAT` at `blk`.
    unsafe fn sums(blk: *const u8, y: &BlockQ8K) -> (__m256i, __m256i);
}

/// The scaled byte dot of a K-quant row's unsigned values with the activations: lanes
/// summing to the exact integer the 1-row tile forms, added to `acc`.
pub(super) trait KDot {
    /// `acc` + group `g`'s `a_lo·Σ lo·y + a_hi·Σ hi·y` (`Q4_K` / `Q5_K`, `v` from
    /// `kquant::q45_values`, `sc` the block's 6-bit scales).
    /// SAFETY (caller): the calling body has the dot's features; `g < 4`.
    unsafe fn q45(acc: __m256i, v: (__m256i, __m256i), sc: &[u8; 8], y: &BlockQ8K, g: usize) -> __m256i;
    /// `acc` + half `n`'s `Σ_j sc_j · Σ q·y` over its eight 16-weight sub-blocks (`Q6_K`,
    /// unsigned 6-bit `q`; the `−32` is in `M`).
    /// SAFETY (caller): the calling body has the dot's features; a whole `Q6_K` block at
    /// `blk`; `n < 2`.
    unsafe fn q6(acc: __m256i, blk: *const u8, y: &BlockQ8K, n: usize) -> __m256i;
}

/// AVX2's scaled byte dot, the 1-row tile's own: `maddubs` then `madd` by the scale.
pub(super) struct Maddubs;

impl KDot for Maddubs {
    #[inline(always)]
    unsafe fn q45(acc: __m256i, v: (__m256i, __m256i), sc: &[u8; 8], y: &BlockQ8K, g: usize) -> __m256i {
        // SAFETY: the caller's body has AVX2; `g < 4`.
        unsafe { _mm256_add_epi32(acc, q45_dot(v, q45_scales(sc, g), y, g)) }
    }

    #[inline(always)]
    unsafe fn q6(acc: __m256i, blk: *const u8, y: &BlockQ8K, n: usize) -> __m256i {
        // SAFETY: the caller's body has AVX2 and the whole block; `n < 2`.
        unsafe { _mm256_add_epi32(acc, q6_dot(&q6_values(blk, n), &q6_scale_pairs(blk, n), y, n)) }
    }
}

/// The x86 K-quant pass loop of format `R`, for every feature set.
pub(super) struct KLoop<R>(PhantomData<R>);

/// The AVX2 K-quant pass of format `R`, as the table registers it (`decode_rows::entry`).
pub(super) type Avx2K<R> = On<Avx2Fma, KLoop<R>>;

/// Two rows' (or row groups') `(S, M)` lane sums, pairwise added (`hadd`).
/// SAFETY (caller): AVX2 present.
#[inline(always)]
unsafe fn hadd2(a: (__m256i, __m256i), b: (__m256i, __m256i)) -> (__m256i, __m256i) {
    // SAFETY: the caller guarantees AVX2.
    unsafe { (_mm256_hadd_epi32(a.0, b.0), _mm256_hadd_epi32(a.1, b.1)) }
}

/// `acc = fma(w · d_y, v, acc)` per row lane in f64 (rows 0..4 in `acc[0]`): `w` (f32)
/// and `v` (i32) widen exactly (the group kernel's `wide_ps` / `wide_epi32`), so each
/// lane is `tile::k_fold`'s operation.
/// SAFETY (caller): AVX2 + FMA present.
#[inline(always)]
unsafe fn fold(acc: &mut [__m256d; 2], w: __m256, dy: __m256d, v: __m256i) {
    // SAFETY: the caller guarantees AVX2 + FMA.
    unsafe {
        for (acc, (w, v)) in acc.iter_mut().zip(wide_ps(w).into_iter().zip(wide_epi32(v))) {
            *acc = _mm256_fmadd_pd(_mm256_mul_pd(w, dy), v, *acc);
        }
    }
}

impl<R: KRowSums> Body for KLoop<R> {
    const FORMAT: &'static Format = R::FORMAT;
    type Act = BlockQ8K;
    /// SAFETY (caller): the calling body has AVX2 + FMA + F16C and `R`'s features on;
    /// each row is `xs.len()` whole blocks of `R::FORMAT` (one `Q8_K` block per weight
    /// block).
    #[inline(always)]
    unsafe fn body(PassArgs { rows, xs, ahead, .. }: PassArgs<'_, BlockQ8K>) -> [f32; PASS_ROWS] {
        let f = R::FORMAT;
        let nb = xs.len();
        debug_assert!(f.subs == 1 && rows.iter().all(|r| r.len() == nb * f.block_bytes));
        let ptr: [*const u8; PASS_ROWS] = core::array::from_fn(|r| rows[r].as_ptr());
        // SAFETY: the caller's body has the features; block `b` is inside every row and
        // `b < xs.len()` (caller); the scale offsets are inside the block (`Format`);
        // `out` is 8 floats.
        unsafe {
            let sign = _mm256_set1_ps(-0.0);
            let mut acc = [_mm256_setzero_pd(); 2];
            for b in 0..nb {
                ahead.fetch(b * f.pass_step(), f.pass_step());
                let off = b * f.block_bytes;
                let y = xs.get_unchecked(b);
                // Row r's lane sums. A macro, not a closure: the helpers inline into this body.
                macro_rules! r {
                    ($r:expr) => {
                        R::sums(ptr[$r].add(off), y)
                    };
                }
                let lo = hadd2(hadd2(r!(0), r!(1)), hadd2(r!(2), r!(3)));
                let hi = hadd2(hadd2(r!(4), r!(5)), hadd2(r!(6), r!(7)));
                let dy = _mm256_set1_pd(f64::from(y.d));
                fold(&mut acc, row_scales(&ptr, off + f.scale), dy, row_lanes(lo.0, hi.0));
                if let Some(min) = f.min {
                    // m = −dmin: the sign flip is exact (as the tile's `-f16_at`).
                    let m = _mm256_xor_ps(row_scales(&ptr, off + min), sign);
                    fold(&mut acc, m, dy, row_lanes(lo.1, hi.1));
                }
            }
            // Each lane rounded to f32 once (`tile::k_round`).
            let v = _mm256_set_m128(_mm256_cvtpd_ps(acc[1]), _mm256_cvtpd_ps(acc[0]));
            let mut out = [0.0f32; PASS_ROWS];
            _mm256_storeu_ps(out.as_mut_ptr(), v);
            out
        }
    }
}

/// `Q4_K` (`HIGH = false`) and `Q5_K` (`HIGH`: the fifth bits from the 32 `qh` bytes that
/// open its codes): `S = Σ_g a·Σ u·y` over the four 64-weight groups through the dot `K`,
/// `M = Σ_j min_{j/2} · bsum_j`.
pub(super) struct Q45K<const HIGH: bool, K = Maddubs>(PhantomData<K>);

/// `Q4_K` on the dot `K`.
pub(super) type Q4K<K = Maddubs> = Q45K<false, K>;
/// `Q5_K` on the dot `K`.
pub(super) type Q5K<K = Maddubs> = Q45K<true, K>;

impl<const HIGH: bool, K: KDot> KRowSums for Q45K<HIGH, K> {
    const FORMAT: &'static Format = if HIGH { &dr::Q5_K } else { &dr::Q4_K };
    #[inline(always)]
    unsafe fn sums(blk: *const u8, y: &BlockQ8K) -> (__m256i, __m256i) {
        let f = Self::FORMAT;
        // SAFETY: the caller's body has AVX2 and `K`'s features, and the whole block:
        // scales at 4..16, codes from `f.codes` (`Q5_K`: 32 `qh` bytes, then the 128 `qs`).
        unsafe {
            let (sc, mn) = unpack_scale_min_k4(core::slice::from_raw_parts(blk.add(4), 12));
            let qs = blk.add(f.codes + if HIGH { QK_K / 8 } else { 0 });
            let mut qh = if HIGH { load32(blk.add(f.codes)) } else { _mm256_setzero_si256() };
            let mut s = _mm256_setzero_si256();
            for g in 0..4 {
                s = K::q45(s, q45_values::<HIGH>(qs, &mut qh, g), &sc, y, g);
            }
            (s, _mm256_madd_epi16(q45_mins(mn), bsums(y)))
        }
    }
}

/// `Q6_K`: `S + M = Σ sc·q·y − 32 · Σ sc · bsum` as one integer (the tile's merge), `S`
/// through the dot `K`.
pub(super) struct Q6K<K = Maddubs>(PhantomData<K>);

impl<K: KDot> KRowSums for Q6K<K> {
    const FORMAT: &'static Format = &dr::Q6_K;
    #[inline(always)]
    unsafe fn sums(blk: *const u8, y: &BlockQ8K) -> (__m256i, __m256i) {
        // SAFETY: the caller's body has AVX2 and `K`'s features, and the whole 210-byte
        // block.
        unsafe {
            let mut s = _mm256_setzero_si256();
            for n in 0..2 {
                s = K::q6(s, blk, y, n);
            }
            let mm = _mm256_madd_epi16(q6_scales16(blk), bsums(y));
            (_mm256_sub_epi32(s, _mm256_slli_epi32::<5>(mm)), _mm256_setzero_si256())
        }
    }
}
