//! AVX2 K-quant passes of the decode kernel ([`crate::simd::decode_rows`]): eight rows ·
//! one `Q8_K` activation row, for `Q4_K` ([`Q4K`]) and `Q6_K` ([`Q6K`]). [`pass`] is the
//! one loop; each format supplies only one row's exact integer sums of one super-block
//! ([`KRowSums`]), built from the very helpers the 1-row tile runs (`super::kquant`:
//! `q45_values` / `q45_dot`, `q6_values` / `q6_dot`, the mins and `bsums` products).
//!
//! Per super-block the pass loads the activation block once for all eight rows, reduces
//! the rows' `S` (and `M`) lane sums in one `hadd` tree each (`super::decode_rows::
//! row_lanes`), and folds them into eight f64 accumulators (two `__m256d`): per lane
//! `acc = fma(d·d_y, S, acc)`, then `acc = fma(m·d_y, M, acc)` with `m = −dmin`
//! (`Q4_K`), or one `fma` over `S + M` (`Q6_K`, `tile::k_fold_merged`). These are
//! `tile::k_fold`'s IEEE operations, in its order, per row, so every row equals the
//! 1-row tile (and the group kernel) bit for bit; the integers are exact either way.

use core::arch::x86_64::*;
use core::marker::PhantomData;

use bfi_gguf::unpack_scale_min_k4;

use super::decode_rows::{row_lanes, row_scales};
use super::kquant::{bsums, q45_dot, q45_mins, q45_scales, q45_values, q6_dot, q6_scale_pairs, q6_scales16, q6_values};
use crate::simd::act::BlockQ8K;
use crate::simd::decode_rows::{self as dr, Format, Pass, PASS_ROWS};

/// One K-quant format's exact integer sums of one row's super-block, in 8 i32 lanes.
pub(super) trait KRowSums {
    const FORMAT: &'static Format;
    /// The lanes summing to the block's `S` (`.0`) and `M` (`.1`) with `y` (for a format
    /// without mins, `FORMAT.min == None`, `.0` already holds `S + M` and `.1` is unused).
    /// SAFETY (caller): AVX2 present; a whole block of `FORMAT` at `blk`.
    unsafe fn sums(blk: *const u8, y: &BlockQ8K) -> (__m256i, __m256i);
}

/// The AVX2 K-quant pass of format `R`, as the table registers it (`decode_rows::entry`).
pub(super) struct Avx2K<R>(PhantomData<R>);

impl<R: KRowSums> Pass for Avx2K<R> {
    const FORMAT: &'static Format = R::FORMAT;
    type Act = BlockQ8K;
    /// SAFETY (caller): AVX2 + FMA + F16C present (the table is installed only after
    /// `available()`), plus [`Pass::pass`]'s shape.
    unsafe fn pass(rows: &[&[u8]; PASS_ROWS], _ysum: &[i32], xs: &[BlockQ8K]) -> [f32; PASS_ROWS] {
        // SAFETY: forwarded from the caller.
        unsafe { pass::<R>(rows, xs) }
    }
}

/// Two rows' (or row groups') `(S, M)` lane sums, pairwise added (`hadd`).
/// SAFETY (caller): AVX2 present.
#[inline(always)]
unsafe fn hadd2(a: (__m256i, __m256i), b: (__m256i, __m256i)) -> (__m256i, __m256i) {
    // SAFETY: the caller guarantees AVX2.
    unsafe { (_mm256_hadd_epi32(a.0, b.0), _mm256_hadd_epi32(a.1, b.1)) }
}

/// `acc = fma(w · d_y, v, acc)` per row lane in f64 (rows 0..4 in `acc[0]`): `w` (f32)
/// and `v` (i32) widen exactly, so each lane is `tile::k_fold`'s operation.
/// SAFETY (caller): AVX2 + FMA present.
#[inline(always)]
unsafe fn fold(acc: &mut [__m256d; 2], w: __m256, dy: __m256d, v: __m256i) {
    // SAFETY: the caller guarantees AVX2 + FMA.
    unsafe {
        let w = [_mm256_cvtps_pd(_mm256_castps256_ps128(w)), _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(w))];
        let v = [_mm256_cvtepi32_pd(_mm256_castsi256_si128(v)), _mm256_cvtepi32_pd(_mm256_extracti128_si256::<1>(v))];
        for (acc, (w, v)) in acc.iter_mut().zip(w.into_iter().zip(v)) {
            *acc = _mm256_fmadd_pd(_mm256_mul_pd(w, dy), v, *acc);
        }
    }
}

/// SAFETY (caller): AVX2 + FMA + F16C present; each row is `xs.len()` whole blocks of
/// `P::FORMAT` (one `Q8_K` block per weight block).
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn pass<P: KRowSums>(rows: &[&[u8]; PASS_ROWS], xs: &[BlockQ8K]) -> [f32; PASS_ROWS] {
    let f = P::FORMAT;
    let nb = xs.len();
    debug_assert!(f.subs == 1 && rows.iter().all(|r| r.len() == nb * f.block_bytes));
    let ptr: [*const u8; PASS_ROWS] = core::array::from_fn(|r| rows[r].as_ptr());
    let sign = _mm256_set1_ps(-0.0);
    let mut acc = [_mm256_setzero_pd(); 2];
    for b in 0..nb {
        let off = b * f.block_bytes;
        // SAFETY: block `b` is inside every row and `b < xs.len()` (caller); the scale
        // offsets are inside the block (`Format`).
        unsafe {
            let y = xs.get_unchecked(b);
            // Row r's lane sums. A macro, not a closure: the helpers inline into this body.
            macro_rules! r {
                ($r:expr) => {
                    P::sums(ptr[$r].add(off), y)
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
    }
    // Each lane rounded to f32 once (`tile::k_round`).
    let v = _mm256_set_m128(_mm256_cvtpd_ps(acc[1]), _mm256_cvtpd_ps(acc[0]));
    let mut out = [0.0f32; PASS_ROWS];
    // SAFETY: `out` is 8 floats.
    unsafe { _mm256_storeu_ps(out.as_mut_ptr(), v) };
    out
}

/// `Q4_K`: `S = Σ_g a·Σ u·y` over the four 64-weight groups, `M = Σ_j min_{j/2} · bsum_j`.
pub(super) struct Q4K;

impl KRowSums for Q4K {
    const FORMAT: &'static Format = &dr::Q4_K;
    #[inline(always)]
    unsafe fn sums(blk: *const u8, y: &BlockQ8K) -> (__m256i, __m256i) {
        // SAFETY: the caller guarantees AVX2 and the whole 144-byte block: scales at
        // 4..16, codes at 16..144.
        unsafe {
            let (sc, mn) = unpack_scale_min_k4(core::slice::from_raw_parts(blk.add(4), 12));
            let qs = blk.add(dr::Q4_K.codes);
            let mut qh = _mm256_setzero_si256();
            let mut s = _mm256_setzero_si256();
            for g in 0..4 {
                s = _mm256_add_epi32(s, q45_dot(q45_values::<false>(qs, &mut qh, g), q45_scales(&sc, g), y, g));
            }
            (s, _mm256_madd_epi16(q45_mins(mn), bsums(y)))
        }
    }
}

/// `Q6_K`: `S + M = Σ sc·q·y − 32 · Σ sc · bsum` as one integer (the tile's merge).
pub(super) struct Q6K;

impl KRowSums for Q6K {
    const FORMAT: &'static Format = &dr::Q6_K;
    #[inline(always)]
    unsafe fn sums(blk: *const u8, y: &BlockQ8K) -> (__m256i, __m256i) {
        // SAFETY: the caller guarantees AVX2 and the whole 210-byte block.
        unsafe {
            let mut s = _mm256_setzero_si256();
            for n in 0..2 {
                s = _mm256_add_epi32(s, q6_dot(&q6_values(blk, n), &q6_scale_pairs(blk, n), y, n));
            }
            let mm = _mm256_madd_epi16(q6_scales16(blk), bsums(y));
            (_mm256_sub_epi32(s, _mm256_slli_epi32::<5>(mm)), _mm256_setzero_si256())
        }
    }
}
