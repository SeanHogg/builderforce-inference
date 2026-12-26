//! One-token kernels over interleaved 16-row groups (`crate::simd::layout`) on AVX2, for the
//! 4- and 6-bit K-quants. (A `Q8_0` pass already runs as fast as two cores read memory on the
//! AVX2 CPU measured, an EPYC 7763, and has no kernel here.)
//!
//! Without VNNI a dot is `vpmaddubsw` (u8 code × i8 activation, two products per i16 lane) and
//! `vpmaddwd`. The groups keep a row's four codes in one 32-bit lane, so the i16 pair sums of
//! several steps add up before the one `vpmaddwd` that widens them, and that one multiplies by
//! the sub-block's scale, in both halves of the lane, at the same time: a 32-weight sub-block
//! costs one multiply per 8 rows on top of its `vpmaddubsw`s.
//!
//! The i16 sums hold for every activation byte: 8 steps of 4-bit pairs are at most
//! 8 · 2 · 15 · 128 = 30720, 2 steps of 6-bit pairs 2 · 2 · 63 · 128 = 32256.
//!
//! Every lane is its row's exact integer and the folds are `tile::k_fold`'s in the same order:
//! the 1-row tile's bits.

use core::arch::x86_64::*;

use super::group::{bcast4, wide_epi32, wide_ps};
use super::{layout_avx2_pack, load32};
use crate::simd::act::BlockQ8K;
use crate::simd::ahead::{Near, Off, StreamHint};
use crate::simd::layout::{
    self as fmt, LayoutDot, LayoutKernel, LAYOUT_ROWS, Q4_K_CODES, Q4_K_MINS, Q4_K_SCALES, Q6_K_CODES, Q6_K_SCALES, Q6_K_STEP,
};

/// SAFETY of the table: `simd::layout` takes it only when `super::available()` detected AVX2,
/// FMA and F16C.
pub(super) static LAYOUTS: [LayoutKernel; 2] = [
    LayoutKernel {
        layout: &fmt::Q4_K,
        // SAFETY (all): see above.
        write: |rows, b, out| unsafe { layout_avx2_pack::write_q4_k(rows, b, out) },
        dot: LayoutDot::Q8K(|g, x, out| unsafe { q4_k::<Off>(g, x, out) }),
        dot_ahead: LayoutDot::Q8K(|g, x, out| unsafe { q4_k::<Near>(g, x, out) }),
    },
    LayoutKernel {
        layout: &fmt::Q6_K,
        write: |rows, b, out| unsafe { layout_avx2_pack::write_q6_k(rows, b, out) },
        dot: LayoutDot::Q8K(|g, x, out| unsafe { q6_k::<Off>(g, x, out) }),
        dot_ahead: LayoutDot::Q8K(|g, x, out| unsafe { q6_k::<Near>(g, x, out) }),
    },
];

/// One vector for rows 0..8, one for rows 8..16.
pub(super) type Rows16 = [__m256i; 2];

/// The four 6-bit vectors `layout` packs in 48 bytes, two in each. SAFETY (caller): 48 bytes
/// at `p`.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn six_pairs(p: *const u8) -> Rows16 {
    // SAFETY: the caller guarantees the 48 bytes.
    let (ab, c) = unsafe { (load32(p), load16(p.add(32))) };
    let (m6, m2) = (_mm256_set1_epi8(63), _mm256_set1_epi8(3));
    // The fourth's bits: 0..2 in the top of the first, then 2..4 and 4..6.
    let t = _mm256_and_si256(_mm256_srli_epi16::<6>(ab), m2);
    let low = _mm_or_si128(_mm256_castsi256_si128(t), _mm_slli_epi16::<2>(_mm256_extracti128_si256::<1>(t)));
    let d = _mm_or_si128(low, _mm_and_si128(_mm_srli_epi16::<2>(c), _mm_set1_epi8(0x30)));
    [_mm256_and_si256(ab, m6), _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(_mm_and_si128(c, _mm256_castsi256_si128(m6))), d)]
}

/// 16 bytes at `p`. SAFETY (caller): they are readable.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn load16(p: *const u8) -> __m128i {
    // SAFETY: the caller's.
    unsafe { _mm_loadu_si128(p.cast()) }
}

/// The signed bytes `a[r]`, `b[r]` as row `r`'s i16 pair.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) fn pairs(a: __m128i, b: __m128i) -> Rows16 {
    [_mm256_cvtepi8_epi16(_mm_unpacklo_epi8(a, b)), _mm256_cvtepi8_epi16(_mm_unpackhi_epi8(a, b))]
}

/// 16 rows' f16 at `p`, widened exactly. SAFETY (caller): 32 bytes at `p`.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn scales(p: *const u8) -> [__m256; 2] {
    // SAFETY: the caller's.
    unsafe { [_mm256_cvtph_ps(load16(p)), _mm256_cvtph_ps(load16(p.add(16)))] }
}

/// 16 rows' f64 accumulators.
type Acc = [[__m256d; 2]; 2];

/// `tile::k_fold`'s one step per row: `acc = fma(d · dy, s, acc)` in f64.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn fold(acc: &mut Acc, d: [__m256; 2], dy: __m256d, s: Rows16) {
    for ((acc, d), s) in acc.iter_mut().zip(d).zip(s) {
        for ((acc, d), s) in acc.iter_mut().zip(wide_ps(d)).zip(wide_epi32(s)) {
            *acc = _mm256_fmadd_pd(_mm256_mul_pd(d, dy), s, *acc);
        }
    }
}

/// The accumulators rounded once to f32 (`tile::k_round`).
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn round(acc: &Acc, out: &mut [f32; LAYOUT_ROWS]) {
    for (a, o) in acc.as_flattened().iter().zip(out.chunks_exact_mut(4)) {
        // SAFETY: `o` is 4 floats.
        unsafe { _mm_storeu_ps(o.as_mut_ptr(), _mm256_cvtpd_ps(*a)) };
    }
}

/// `sum[i] += a[i] · b[i]` over i16 pairs.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn madd(sum: &mut Rows16, a: Rows16, b: Rows16) {
    for ((s, a), b) in sum.iter_mut().zip(a).zip(b) {
        *s = _mm256_add_epi32(*s, _mm256_madd_epi16(a, b));
    }
}

/// SAFETY (caller): `super::available()` held.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q4_k<H: StreamHint>(g: &[u8], x: &[BlockQ8K], out: &mut [f32; LAYOUT_ROWS]) {
    fmt::Q4_K.check(g, x);
    let (zero, m4) = (_mm256_setzero_si256(), _mm256_set1_epi8(15));
    let mut acc = [[_mm256_setzero_pd(); 2]; 2];
    for (g, x) in g.chunks_exact(fmt::Q4_K.group_bytes()).zip(x) {
        H::hint(g.as_ptr(), g.len());
        let (g, y) = (g.as_ptr(), x.qs.as_ptr());
        // SAFETY (whole block): `check` gives a whole 2304-byte block per activation block,
        // and every offset below is inside it; `y` is 256 bytes.
        unsafe {
            let mut s = [zero; 2];
            for h in 0..2 {
                let sc = six_pairs(g.add(Q4_K_SCALES + 48 * h));
                for j in 0..4 {
                    let (q, y) = (g.add(Q4_K_CODES + 256 * (4 * h + j)), y.add(32 * (4 * h + j)));
                    let (mut low, mut high) = (zero, zero);
                    for k in 0..8 {
                        let (v, y) = (load32(q.add(32 * k)), bcast4(y.add(4 * k)));
                        low = _mm256_add_epi16(low, _mm256_maddubs_epi16(_mm256_and_si256(v, m4), y));
                        high = _mm256_add_epi16(high, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16::<4>(v), m4), y));
                    }
                    // Sub-block `j`'s 16 scales, under 64: a half of `sc`.
                    let a = if j % 2 == 0 { _mm256_castsi256_si128(sc[j / 2]) } else { _mm256_extracti128_si256::<1>(sc[j / 2]) };
                    madd(&mut s, [low, high], pairs(a, a));
                }
            }
            let m = q4_k_mins(g.add(Q4_K_MINS), x);
            let dy = _mm256_set1_pd(f64::from(x.d));
            fold(&mut acc, scales(g), dy, s);
            let sign = _mm256_set1_ps(-0.0);
            fold(&mut acc, scales(g.add(2 * LAYOUT_ROWS)).map(|m| _mm256_xor_ps(m, sign)), dy, m);
        }
    }
    round(&acc, out);
}

/// `Σ_j min_j · Σ y` over the 8 sub-blocks. The mins are bytes, four sub-blocks to a lane, so
/// each activation sum goes in as `128 · hi + lo`, `lo` in 0..128, both an i8.
/// SAFETY (caller): 96 bytes at `p`.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q4_k_mins(p: *const u8, x: &BlockQ8K) -> Rows16 {
    let one = _mm256_set1_epi16(1);
    let mut part = [[0i8; 8]; 2];
    for (j, b) in x.bsums.chunks_exact(2).enumerate() {
        let y = b[0] + b[1];
        part[0][j] = (y & 127) as i8;
        part[1][j] = (y >> 7) as i8;
    }
    // SAFETY: the caller's 96 bytes; `part` is 2 × 8.
    unsafe {
        let mins = [six_pairs(p), six_pairs(p.add(48))];
        // Two products of at most 63 · 127 to a pair, two pairs: at most 32004.
        let sum = |part: &[i8; 8]| -> Rows16 {
            let y = [bcast4(part.as_ptr()), bcast4(part.as_ptr().add(4))];
            core::array::from_fn(|r| {
                let v = _mm256_add_epi16(_mm256_maddubs_epi16(mins[0][r], y[0]), _mm256_maddubs_epi16(mins[1][r], y[1]));
                _mm256_madd_epi16(v, one)
            })
        };
        let (lo, hi) = (sum(&part[0]), sum(&part[1]));
        core::array::from_fn(|r| _mm256_add_epi32(lo[r], _mm256_slli_epi32::<7>(hi[r])))
    }
}

/// SAFETY (caller): `super::available()` held.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q6_k<H: StreamHint>(g: &[u8], x: &[BlockQ8K], out: &mut [f32; LAYOUT_ROWS]) {
    fmt::Q6_K.check(g, x);
    let zero = _mm256_setzero_si256();
    let mut acc = [[_mm256_setzero_pd(); 2]; 2];
    for (g, x) in g.chunks_exact(fmt::Q6_K.group_bytes()).zip(x) {
        H::hint(g.as_ptr(), g.len());
        let (g, y) = (g.as_ptr(), x.qs.as_ptr());
        // SAFETY (whole block): `check` gives a whole 3360-byte block per activation block,
        // and every offset below is inside it; `y` is 256 bytes, `bsums` 16 i16.
        unsafe {
            let (mut s, mut offset) = ([zero; 2], [zero; 2]);
            for j in 0..8 {
                let sc = [0, 16].map(|at| load16(g.add(Q6_K_SCALES + 32 * j + at)));
                for (i, &a) in sc.iter().enumerate() {
                    let a = pairs(a, a);
                    for half in 0..2 {
                        let step = 8 * j + 4 * i + 2 * half;
                        let mut t = [zero; 2];
                        for k in step..step + 2 {
                            let (v, y) = (six_pairs(g.add(Q6_K_CODES + Q6_K_STEP * k)), bcast4(y.add(4 * k)));
                            for (t, v) in t.iter_mut().zip(v) {
                                *t = _mm256_add_epi16(*t, _mm256_maddubs_epi16(v, y));
                            }
                        }
                        madd(&mut s, t, a);
                    }
                }
                let sums = bcast4(x.bsums.as_ptr().add(2 * j).cast());
                madd(&mut offset, [sums; 2], pairs(sc[0], sc[1]));
            }
            // The code is `u − 32`: `Σ a·(Σ u·y) − 32 · Σ a·(Σ y)`.
            let s = core::array::from_fn(|r| _mm256_sub_epi32(s[r], _mm256_slli_epi32::<5>(offset[r])));
            fold(&mut acc, scales(g), _mm256_set1_pd(f64::from(x.d)), s);
        }
    }
    round(&acc, out);
}
