//! The K-quant decode passes on VNNI ([`Dp`]): the AVX2 K pass loop
//! (`super::decode_rows_k::KLoop`, the same `Q4_K` / `Q5_K` / `Q6_K` row sums) compiled
//! under the [`Vex`] / [`Evex`] feature sets, with `vpdpbusd` in place of `maddubs` and
//! `vpdpwssd` in place of the scale `madd` and the add after it.
//!
//! # Why the integers are the AVX2 pass's exactly
//!
//! A K-quant row's values are unsigned — `Q4_K` 0..=15, `Q5_K` 0..=31, `Q6_K` 0..=63
//! (its `−32` is folded into `M` through the `bsums`) — and the `Q8_K` activations are
//! int8, `|y| ≤ 128` (the quantizer keeps them in `±127`; `−128` is covered anyway). So:
//! - `vpdpbusd(0, u, y)` is exact by definition (u8 × s8, four products summed into an
//!   i32 lane, no intermediate saturation): lane `j` = `Σ_{k=4j..4j+4} u_k·y_k`, and
//!   `|lane| ≤ 4 · 63 · 128 = 32256 ≤ 32767`;
//! - so `packs_epi32` (signed saturation to i16) of two such vectors loses nothing;
//! - `vpdpwssd(acc, p, s)` (i16 × i16, pairs summed into i32, no saturation: the `s`-less
//!   form) adds `Σ_pair p·s` exactly: `|p·s| ≤ 32256 · 128`, and a super-block's whole
//!   `S` stays below `256 · 63 · 128 · 128 < 2³¹`.
//!
//! Every lane groups weights of ONE sub-block (4 adjacent weights; sub-blocks are 32
//! (`Q4_K`, `Q5_K`) or 16 (`Q6_K`) weights, aligned), so scaling each lane by its own
//! sub-block's scale and summing gives `S = Σ_j a_j · Σ u·y` — the exact integer the
//! AVX2 `maddubs` (pairs ≤ 2·63·128, also exact) + `madd` path forms, only distributed
//! over other lanes. The pass reduces the lanes with the same exact i32 `hadd` tree, so
//! each row's `S` (and `M`, computed as before) is identical, and the f64 fold after it
//! is the same IEEE operations: the VNNI K pass equals the AVX2 K pass, the tile and the
//! group kernel bit for bit, on every input.
//!
//! The lane layout: `packs_epi32(a, b)` puts, per 128-bit lane, `a`'s four i32 then `b`'s
//! four as i16, so the scale vector holds, per 128-bit lane, `a`'s sub-block scale four
//! times then `b`'s ([`scales2`]). Per two code vectors this is two `vpdpbusd`, one
//! `vpackssdw` and one `vpdpwssd`, against two `vpmaddubsw`, two `vpmaddwd` and two
//! `vpaddd`.

use core::arch::x86_64::*;
use core::marker::PhantomData;

use super::decode_rows_k::KDot;
use super::kquant::{act32, q6_values};
use super::vnni::Dpbusd;
use crate::simd::act::BlockQ8K;

/// The VNNI scaled byte dot on encoding `D` (a [`KDot`] of the K row sums).
pub(super) struct Dp<D>(PhantomData<D>);

/// The i16 scale vector of `packs_epi32(a, b)`: per 128-bit lane, the scale of that
/// lane's `a` sub-block four times, then its `b` sub-block's; `lo` / `hi` are the low /
/// high 128-bit lanes' `(a, b)` scales.
/// SAFETY (caller): AVX2 present.
#[inline(always)]
unsafe fn scales2(lo: (i16, i16), hi: (i16, i16)) -> __m256i {
    // SAFETY: the caller guarantees AVX2.
    unsafe {
        let lane = |(a, b): (i16, i16)| _mm_unpacklo_epi64(_mm_set1_epi16(a), _mm_set1_epi16(b));
        _mm256_set_m128i(lane(hi), lane(lo))
    }
}

/// `acc + Σ lanes of (dpbusd(u_a, y_a), dpbusd(u_b, y_b)) · s` (see the module doc).
/// SAFETY (caller): the calling body has `D`'s features.
#[inline(always)]
unsafe fn dot2<D: Dpbusd>(acc: __m256i, (ua, ya): (__m256i, __m256i), (ub, yb): (__m256i, __m256i), s: __m256i) -> __m256i {
    // SAFETY: the caller guarantees `D`'s features (AVX2 included).
    unsafe {
        let zero = _mm256_setzero_si256();
        let p = _mm256_packs_epi32(D::dpbusd(zero, ua, ya), D::dpbusd(zero, ub, yb));
        D::dpwssd(acc, p, s)
    }
}

impl<D: Dpbusd> KDot for Dp<D> {
    #[inline(always)]
    unsafe fn q45(acc: __m256i, v: (__m256i, __m256i), sc: &[u8; 8], y: &BlockQ8K, g: usize) -> __m256i {
        // `v.0` is sub-block 2g (weights 64g..+32), `v.1` sub-block 2g + 1: one scale per
        // vector, the same in both 128-bit lanes.
        let s = (i16::from(sc[2 * g]), i16::from(sc[2 * g + 1]));
        // SAFETY: the caller's body has `D`'s features; 64g + 64 <= 256 for g < 4.
        unsafe { dot2::<D>(acc, (v.0, act32(y, 64 * g)), (v.1, act32(y, 64 * g + 32)), scales2(s, s)) }
    }

    #[inline(always)]
    unsafe fn q6(mut acc: __m256i, blk: *const u8, y: &BlockQ8K, n: usize) -> __m256i {
        // SAFETY: the caller's body has `D`'s features and the whole block (`n < 2`):
        // values from `q6_values`, scale bytes 192 + 8n + k < 208, activations
        // 128n + 32k + 32 <= 256.
        unsafe {
            let q = q6_values(blk, n);
            let sc = |j: usize| i16::from(*blk.add(192 + 8 * n + j) as i8);
            for k in [0, 2] {
                // Vector k: sub-blocks 8n + 2k (low 128-bit lane) and 8n + 2k + 1 (high).
                let s = scales2((sc(2 * k), sc(2 * k + 2)), (sc(2 * k + 1), sc(2 * k + 3)));
                acc = dot2::<D>(acc, (q[k], act32(y, 128 * n + 32 * k)), (q[k + 1], act32(y, 128 * n + 32 * k + 32)), s);
            }
            acc
        }
    }
}

#[cfg(test)]
#[path = "vnni_k_tests.rs"]
mod tests;
