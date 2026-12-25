//! AVX2 group kernels: 8 repacked weight rows (`simd::repack`) × `T` tokens, the
//! prefill GEMM's register tile (ik_llama.cpp's `q8_0_r8` / `q8_k_r8` kernels: 4
//! activation bytes broadcast against 8 rows × 4 weights per `maddubs`). Each weight
//! vector is loaded once per tile and reused for every token; each lane is one row.
//!
//! - [`q8_group`] (q8 layout, `Q8_0` activations): per 32-weight sub-block the exact
//!   `Σ w·y` of each row, `acc = fma(d_w · d_y, Σ, acc)` — the [`super::q8`] tiles'
//!   operations. `SMALL` (codes within ±2: `Q1_0`, `PQ2_0`, `PTQ1_0`) keeps the eight
//!   `maddubs` sums in i16 (|Σ| ≤ 8·2·2·127) and widens once.
//! - [`k_group`] (k layout, `Q8_K` activations): the exact `S` and `M` of each row,
//!   folded in f64 as [`super::kquant`] does (`tile::k_fold`). `SUM4` (values below 32:
//!   `Q4_K`, `Q5_K`) sums a 16-weight sub-block's four `maddubs` in i16 (≤ 4·2·31·127)
//!   before one `madd` by its scale; `Q6_K` (values below 64) widens every two.
//!   `MERGE` (`Q6_K`, `m = d`) adds `S + M` as integers first (`tile::k_fold_merged`),
//!   as the `Q6_K` tile does.
//!
//! Ported from ik_llama.cpp (MIT); the full copyright and permission notices, with the
//! warranty disclaimer, are in `THIRD_PARTY_NOTICES` at the repository root.

use core::arch::x86_64::*;

use super::load32;
use crate::simd::act::{BlockQ8K, BlockQ8_0};
use crate::simd::repack::{
    GROUP_BLOCK_BYTES, GROUP_ROWS, K_A, K_B, K_D, K_GROUP_BYTES, K_M, K_Q,
};
use crate::simd::tile::kernel_blocks;

/// 4 bytes at `p` broadcast to every 32-bit lane. SAFETY (caller): 4 readable bytes.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn bcast4(p: *const i8) -> __m256i {
    // SAFETY: the caller guarantees 4 readable bytes at `p`.
    _mm256_set1_epi32(unsafe { (p as *const i32).read_unaligned() })
}

#[target_feature(enable = "avx2,fma,f16c")]
pub(super) fn q8_group<const SMALL: bool, const T: usize>(
    packed: &[u8],
    xs: &[BlockQ8_0],
    stride: usize,
    out: &mut [[f32; GROUP_ROWS]],
) {
    let nb = kernel_blocks("group", packed, GROUP_BLOCK_BYTES, 1, xs, stride, T);
    let ones = _mm256_set1_epi16(1);
    let mut acc = [_mm256_setzero_ps(); T];
    for b in 0..nb {
        let p = packed[b * GROUP_BLOCK_BYTES..].as_ptr();
        let mut sum = [_mm256_setzero_si256(); T];
        for k in 0..8 {
            // SAFETY: bytes [32 + 32k, 64 + 32k) of the 288-byte group block.
            let w = unsafe { load32(p.add(GROUP_ROWS * 4 + 32 * k)) };
            let aw = _mm256_sign_epi8(w, w);
            for (t, sum) in sum.iter_mut().enumerate() {
                // SAFETY: activation bytes [4k, 4k + 4) of 32.
                let y = unsafe { bcast4(xs[t * stride + b].qs.as_ptr().add(4 * k)) };
                let prod = _mm256_maddubs_epi16(aw, _mm256_sign_epi8(y, w));
                *sum = if SMALL {
                    _mm256_add_epi16(*sum, prod)
                } else {
                    _mm256_add_epi32(*sum, _mm256_madd_epi16(prod, ones))
                };
            }
        }
        if SMALL {
            for s in &mut sum {
                *s = _mm256_madd_epi16(*s, ones);
            }
        }
        // SAFETY: AVX2 + FMA are on; `p` is block b's group block (8 f32 scales first).
        unsafe { q8_fold(p, core::array::from_fn(|t| xs[t * stride + b].d), &sum, &mut acc) };
    }
    // SAFETY: AVX is on.
    unsafe { q8_store(&acc, 0, out) };
}

/// A block's q8 group epilogue, shared by the ymm kernels: per token `t`,
/// `acc[t] = fma(d_w · dy[t], Σ, acc[t])` lane by lane, `s[t]` the rows' exact `Σ w·y`.
/// SAFETY (caller): AVX2 + FMA enabled in the calling body; `p` is the block's group
/// block (its 8 f32 scales first).
#[inline(always)]
pub(super) unsafe fn q8_fold<const T: usize>(
    p: *const u8,
    dy: [f32; T],
    s: &[__m256i; T],
    acc: &mut [__m256; T],
) {
    // SAFETY: the caller guarantees the features and the 8 scales at `p`.
    unsafe {
        let d = _mm256_loadu_ps(p as *const f32);
        for ((acc, &s), dy) in acc.iter_mut().zip(s).zip(dy) {
            let scale = _mm256_mul_ps(d, _mm256_set1_ps(dy));
            *acc = _mm256_fmadd_ps(scale, _mm256_cvtepi32_ps(s), *acc);
        }
    }
}

/// The q8 group accumulators to `out` (token `t`'s eight rows, from column `row`).
/// SAFETY (caller): AVX enabled in the calling body.
#[inline(always)]
pub(super) unsafe fn q8_store<const T: usize, const R: usize>(acc: &[__m256; T], row: usize, out: &mut [[f32; R]]) {
    for (o, a) in out.iter_mut().zip(acc) {
        // SAFETY: the slice is 8 floats; the caller guarantees AVX.
        unsafe { _mm256_storeu_ps(o[row..row + GROUP_ROWS].as_mut_ptr(), *a) };
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
pub(super) fn k_group<const SUM4: bool, const MERGE: bool, const T: usize>(
    packed: &[u8],
    xs: &[BlockQ8K],
    stride: usize,
    out: &mut [[f32; GROUP_ROWS]],
) {
    let nb = kernel_blocks("group", packed, K_GROUP_BYTES, 1, xs, stride, T);
    // Each row's accumulator in f64 (`tile::k_fold`): rows 0..4, 4..8.
    let mut acc = [[_mm256_setzero_pd(); 2]; T];
    for b in 0..nb {
        let g = packed[b * K_GROUP_BYTES..].as_ptr();
        let mut s = [_mm256_setzero_si256(); T];
        for j in 0..16 {
            // SAFETY: sub-block j's scales at K_A + 32j and its four weight steps at
            // K_Q + 128j.. are inside the 2880-byte group block.
            let (a, w) = unsafe {
                let q = g.add(K_Q + 128 * j);
                (
                    load32(g.add(K_A + 32 * j)),
                    [load32(q), load32(q.add(32)), load32(q.add(64)), load32(q.add(96))],
                )
            };
            for (t, s) in s.iter_mut().enumerate() {
                let y = xs[t * stride + b].qs.as_ptr();
                // SAFETY: activation bytes [16j, 16j + 16) of 256.
                let p: [__m256i; 4] = core::array::from_fn(|i| unsafe {
                    _mm256_maddubs_epi16(w[i], bcast4(y.add(16 * j + 4 * i)))
                });
                let lo = _mm256_add_epi16(p[0], p[1]);
                let hi = _mm256_add_epi16(p[2], p[3]);
                let v = if SUM4 {
                    _mm256_madd_epi16(_mm256_add_epi16(lo, hi), a)
                } else {
                    _mm256_add_epi32(_mm256_madd_epi16(lo, a), _mm256_madd_epi16(hi, a))
                };
                *s = _mm256_add_epi32(*s, v);
            }
        }
        // SAFETY: AVX2 + FMA are on; `g` is block b's group block.
        unsafe {
            let m = k_mins::<T>(g, |pr, t| xs[t * stride + b].bsums.as_ptr().add(2 * pr).cast());
            k_fold_block::<MERGE, T>(g, core::array::from_fn(|t| xs[t * stride + b].d), &s, &m, &mut acc);
        }
    }
    // SAFETY: AVX is on.
    unsafe { k_store(&acc, 0, out) };
}

/// A block's exact offset sums `M` per token, shared by the ymm kernels: lane `r` =
/// `Σ_q b_q · bsums_q` of row `r`; `sums(pr, t)` points at token `t`'s `bsums[2pr..2pr + 2]`.
/// SAFETY (caller): AVX2 enabled in the calling body; `g` is the block's k group block and
/// `sums` gives 4 readable bytes.
#[inline(always)]
pub(super) unsafe fn k_mins<const T: usize>(g: *const u8, sums: impl Fn(usize, usize) -> *const i8) -> [__m256i; T] {
    // SAFETY: pair pr's offsets at K_B + 32pr are inside the group block; the rest is the
    // caller's.
    unsafe {
        let mut m = [_mm256_setzero_si256(); T];
        for pr in 0..8 {
            let bv = load32(g.add(K_B + 32 * pr));
            for (t, m) in m.iter_mut().enumerate() {
                *m = _mm256_add_epi32(*m, _mm256_madd_epi16(bv, bcast4(sums(pr, t))));
            }
        }
        m
    }
}

/// A block's k group epilogue, shared by the ymm kernels: the per-lane operations of
/// `tile::k_fold` (or `k_fold_merged` when `MERGE`) on the exact `s`, `m`, with the tokens'
/// scales `dy`.
/// SAFETY (caller): AVX2 + FMA enabled in the calling body; `g` is the block's k group
/// block (d[8] then m[8], f32).
#[inline(always)]
pub(super) unsafe fn k_fold_block<const MERGE: bool, const T: usize>(
    g: *const u8,
    dy: [f32; T],
    s: &[__m256i; T],
    m: &[__m256i; T],
    acc: &mut [[__m256d; 2]; T],
) {
    // SAFETY: the caller guarantees the features and the scales at `g`.
    unsafe {
        let (d, mv) = (_mm256_loadu_ps(g.add(K_D) as *const f32), _mm256_loadu_ps(g.add(K_M) as *const f32));
        let (d, mv) = (wide_ps(d), wide_ps(mv));
        for t in 0..T {
            let dy = _mm256_set1_pd(f64::from(dy[t]));
            if MERGE {
                let sm = wide_epi32(_mm256_add_epi32(s[t], m[t]));
                for h in 0..2 {
                    acc[t][h] = _mm256_fmadd_pd(_mm256_mul_pd(d[h], dy), sm[h], acc[t][h]);
                }
            } else {
                let (sv, m2) = (wide_epi32(s[t]), wide_epi32(m[t]));
                for h in 0..2 {
                    acc[t][h] = _mm256_fmadd_pd(_mm256_mul_pd(d[h], dy), sv[h], acc[t][h]);
                    acc[t][h] = _mm256_fmadd_pd(_mm256_mul_pd(mv[h], dy), m2[h], acc[t][h]);
                }
            }
        }
    }
}

/// The k group's f64 accumulators, rounded once, to `out` (token `t`'s eight rows,
/// from column `row`). SAFETY (caller): AVX enabled in the calling body.
#[inline(always)]
pub(super) unsafe fn k_store<const T: usize, const R: usize>(acc: &[[__m256d; 2]; T], row: usize, out: &mut [[f32; R]]) {
    for (o, a) in out.iter_mut().zip(acc) {
        // SAFETY: the slice is 8 floats; the caller guarantees AVX.
        unsafe {
            let v = _mm256_set_m128(_mm256_cvtpd_ps(a[1]), _mm256_cvtpd_ps(a[0]));
            _mm256_storeu_ps(o[row..row + GROUP_ROWS].as_mut_ptr(), v);
        }
    }
}

/// 8 f32 lanes as two f64 vectors (lanes 0..4, 4..8), exactly.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn wide_ps(v: __m256) -> [__m256d; 2] {
    [_mm256_cvtps_pd(_mm256_castps256_ps128(v)), _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(v))]
}

/// 8 i32 lanes as two f64 vectors (lanes 0..4, 4..8), exactly.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn wide_epi32(v: __m256i) -> [__m256d; 2] {
    [_mm256_cvtepi32_pd(_mm256_castsi256_si128(v)), _mm256_cvtepi32_pd(_mm256_extracti128_si256::<1>(v))]
}
