//! NEON group kernels: 8 repacked weight rows (`simd::repack`) × `T` tokens, generic
//! over the byte dot ([`I8Dot`], whose lane `i` sums bytes `4i..4i+4` — one row of a
//! 4-weight step). Each weight vector is loaded once per tile and reused for every
//! token; lanes `0..4` / `4..8` of a row pair of vectors are rows `0..4` / `4..8`.
//! After ik_llama.cpp's `q8_0_r8` / `q8_k_r8` kernels.
//!
//! - [`q8_group`] (q8 layout): per 32-weight sub-block each row's exact `Σ w·y`, then
//!   `acc = fma(d_w · d_y, Σ, acc)` — the [`super::q8`] tiles' operations.
//! - [`k_group`] (k layout): each row's exact `S` and `M`, folded in f64 as
//!   [`super::kquant`] does (`tile::k_fold`; with `MERGE`, `Q6_K`, one fold of `S + M`).
//!
//! Ported from ik_llama.cpp (MIT); the full copyright and permission notices, with the
//! warranty disclaimer, are in `THIRD_PARTY_NOTICES` at the repository root.

use core::arch::aarch64::*;

use super::idot::I8Dot;
use super::q8::ld;
use crate::simd::act::{BlockQ8K, BlockQ8_0};
use crate::simd::repack::{
    GROUP_BLOCK_BYTES, GROUP_ROWS, K_A, K_B, K_D, K_GROUP_BYTES, K_M, K_Q,
};
use crate::simd::tile::{kernel_blocks, MAX_TILE_TOKENS};

/// 4 bytes at `p` in every 32-bit lane. SAFETY (caller): 4 readable bytes at `p`.
#[inline(always)]
unsafe fn bcast4(p: *const i8) -> int8x16_t {
    // SAFETY: the caller guarantees 4 readable bytes at `p`.
    unsafe { vreinterpretq_s8_s32(vdupq_n_s32((p as *const i32).read_unaligned())) }
}

/// 4 f32 at `p` (any alignment). SAFETY (caller): 16 readable bytes at `p`.
#[inline(always)]
unsafe fn ldf(p: *const u8) -> float32x4_t {
    // SAFETY: the caller guarantees 16 readable bytes at `p`.
    unsafe { vreinterpretq_f32_u8(vld1q_u8(p)) }
}

/// Store a tile's two 4-row halves per token.
#[inline(always)]
fn store(out: &mut [[f32; GROUP_ROWS]], lo: &[float32x4_t], hi: &[float32x4_t]) {
    for ((o, &l), &h) in out.iter_mut().zip(lo).zip(hi) {
        // SAFETY: `o` is 8 floats.
        unsafe {
            vst1q_f32(o.as_mut_ptr(), l);
            vst1q_f32(o.as_mut_ptr().add(4), h);
        }
    }
}

/// SAFETY (caller): the CPU supports `D`.
#[inline(always)]
pub(super) unsafe fn q8_group<D: I8Dot, const T: usize>(
    packed: &[u8],
    xs: &[BlockQ8_0],
    stride: usize,
    out: &mut [[f32; GROUP_ROWS]],
) {
    let nb = kernel_blocks("group", packed, GROUP_BLOCK_BYTES, 1, xs, stride, T);
    let (mut lo, mut hi) = ([vdupq_n_f32(0.0); T], [vdupq_n_f32(0.0); T]);
    // SAFETY (whole body): every offset is inside its 288-byte group block or 32-byte
    // activation block (noted); the caller guarantees `D`.
    unsafe {
        for b in 0..nb {
            let p = packed[b * GROUP_BLOCK_BYTES..].as_ptr();
            let (mut s0, mut s1) = ([vdupq_n_s32(0); T], [vdupq_n_s32(0); T]);
            for k in 0..8 {
                // Bytes [32 + 32k, 64 + 32k) of the group block.
                let w = p.add(GROUP_ROWS * 4 + 32 * k) as *const i8;
                let (w0, w1) = (ld(w), ld(w.add(16)));
                for t in 0..T {
                    // Activation bytes [4k, 4k + 4) of 32.
                    let yb = bcast4(xs[t * stride + b].qs.as_ptr().add(4 * k));
                    s0[t] = D::dot(s0[t], w0, yb);
                    s1[t] = D::dot(s1[t], w1, yb);
                }
            }
            // The group block starts with its 8 f32 scales.
            let (d0, d1) = (ldf(p), ldf(p.add(16)));
            for t in 0..T {
                let yd = vdupq_n_f32(xs[t * stride + b].d);
                lo[t] = vfmaq_f32(lo[t], vmulq_f32(d0, yd), vcvtq_f32_s32(s0[t]));
                hi[t] = vfmaq_f32(hi[t], vmulq_f32(d1, yd), vcvtq_f32_s32(s1[t]));
            }
        }
    }
    store(out, &lo, &hi);
}

/// Each row's i16 scale from the k layout's doubled lanes (`a | a << 16`).
#[inline(always)]
fn low_i16(v: int32x4_t) -> int32x4_t {
    // SAFETY: baseline NEON.
    unsafe { vshrq_n_s32::<16>(vshlq_n_s32::<16>(v)) }
}

/// `Σ` over a pair's two lanes for 4 rows: `b` holds rows' `(b_2p, b_2p+1)` i16 pairs,
/// `bs` the activation's `(bsum_2p, bsum_2p+1)` in every pair.
#[inline(always)]
fn pair_dot(b: int16x8_t, bs: int16x8_t) -> int32x4_t {
    // SAFETY: baseline NEON.
    unsafe {
        vpaddq_s32(
            vmull_s16(vget_low_s16(b), vget_low_s16(bs)),
            vmull_high_s16(b, bs),
        )
    }
}

/// SAFETY (caller): the CPU supports `D`.
#[inline(always)]
pub(super) unsafe fn k_group<D: I8Dot, const MERGE: bool, const T: usize>(
    packed: &[u8],
    xs: &[BlockQ8K],
    stride: usize,
    out: &mut [[f32; GROUP_ROWS]],
) {
    let nb = kernel_blocks("group", packed, K_GROUP_BYTES, 1, xs, stride, T);
    // Each row's accumulator in f64 (`tile::k_fold`): rows 2q, 2q + 1 in `acc[t][q]`.
    let mut acc = [[vdupq_n_f64(0.0); 4]; T];
    // SAFETY (whole body): every offset is inside its 2880-byte group block, 256-byte
    // `qs` or 32-byte `bsums` (noted); the caller guarantees `D`.
    unsafe {
        for b in 0..nb {
            let g = packed[b * K_GROUP_BYTES..].as_ptr();
            let (mut s0, mut s1) = ([vdupq_n_s32(0); T], [vdupq_n_s32(0); T]);
            for j in 0..16 {
                // Sub-block j's scales at K_A + 32j, its 4 steps at K_Q + 128j.
                let a = g.add(K_A + 32 * j) as *const i32;
                let (a0, a1) = (low_i16(vld1q_s32(a)), low_i16(vld1q_s32(a.add(4))));
                let q = g.add(K_Q + 128 * j) as *const i8;
                let w: [(int8x16_t, int8x16_t); 4] =
                    core::array::from_fn(|i| (ld(q.add(32 * i)), ld(q.add(32 * i + 16))));
                for t in 0..T {
                    // Activation bytes [16j, 16j + 16) of 256.
                    let y = xs[t * stride + b].qs.as_ptr().add(16 * j);
                    let (mut p0, mut p1) = (vdupq_n_s32(0), vdupq_n_s32(0));
                    for (i, &(w0, w1)) in w.iter().enumerate() {
                        let yb = bcast4(y.add(4 * i));
                        p0 = D::dot(p0, w0, yb);
                        p1 = D::dot(p1, w1, yb);
                    }
                    s0[t] = vmlaq_s32(s0[t], p0, a0);
                    s1[t] = vmlaq_s32(s1[t], p1, a1);
                }
            }
            let (mut m0, mut m1) = ([vdupq_n_s32(0); T], [vdupq_n_s32(0); T]);
            for pr in 0..8 {
                // Pair pr's offsets at K_B + 32pr.
                let bp = g.add(K_B + 32 * pr) as *const i16;
                let (b0, b1) = (vld1q_s16(bp), vld1q_s16(bp.add(8)));
                for t in 0..T {
                    // `bsums[2pr..2pr + 2]`.
                    let bs = vreinterpretq_s16_s8(bcast4(xs[t * stride + b].bsums.as_ptr().add(2 * pr) as *const i8));
                    m0[t] = vaddq_s32(m0[t], pair_dot(b0, bs));
                    m1[t] = vaddq_s32(m1[t], pair_dot(b1, bs));
                }
            }
            // The group block starts with d[8] then m[8] (f32).
            let d = wide_f32(ldf(g.add(K_D)), ldf(g.add(K_D + 16)));
            let n = wide_f32(ldf(g.add(K_M)), ldf(g.add(K_M + 16)));
            for t in 0..T {
                // The per-lane operations of `tile::k_fold` / `k_fold_merged`.
                let yd = vdupq_n_f64(f64::from(xs[t * stride + b].d));
                if MERGE {
                    let sm = wide_i32(vaddq_s32(s0[t], m0[t]), vaddq_s32(s1[t], m1[t]));
                    for q in 0..4 {
                        acc[t][q] = vfmaq_f64(acc[t][q], vmulq_f64(d[q], yd), sm[q]);
                    }
                } else {
                    let (sv, mv) = (wide_i32(s0[t], s1[t]), wide_i32(m0[t], m1[t]));
                    for q in 0..4 {
                        acc[t][q] = vfmaq_f64(acc[t][q], vmulq_f64(d[q], yd), sv[q]);
                        acc[t][q] = vfmaq_f64(acc[t][q], vmulq_f64(n[q], yd), mv[q]);
                    }
                }
            }
        }
    }
    narrow_store(out, &acc);
}

/// 8 f32 lanes (`lo` rows 0..4, `hi` 4..8) as four f64 pairs, exactly (the K decode
/// pass, `super::decode_rows_k`, widens through it too).
#[inline(always)]
pub(super) fn wide_f32(lo: float32x4_t, hi: float32x4_t) -> [float64x2_t; 4] {
    // SAFETY: baseline NEON.
    unsafe {
        [
            vcvt_f64_f32(vget_low_f32(lo)),
            vcvt_high_f64_f32(lo),
            vcvt_f64_f32(vget_low_f32(hi)),
            vcvt_high_f64_f32(hi),
        ]
    }
}

/// 8 i32 lanes (`lo` rows 0..4, `hi` 4..8) as four f64 pairs, exactly (shared as `wide_f32`).
#[inline(always)]
pub(super) fn wide_i32(lo: int32x4_t, hi: int32x4_t) -> [float64x2_t; 4] {
    // SAFETY: baseline NEON.
    unsafe {
        [
            vcvtq_f64_s64(vmovl_s32(vget_low_s32(lo))),
            vcvtq_f64_s64(vmovl_high_s32(lo)),
            vcvtq_f64_s64(vmovl_s32(vget_low_s32(hi))),
            vcvtq_f64_s64(vmovl_high_s32(hi)),
        ]
    }
}

/// Round each token's eight f64 row accumulators to f32 once and store them.
#[inline(always)]
fn narrow_store(out: &mut [[f32; GROUP_ROWS]], acc: &[[float64x2_t; 4]]) {
    // SAFETY: baseline NEON.
    let (lo, hi): ([float32x4_t; MAX_TILE_TOKENS], [float32x4_t; MAX_TILE_TOKENS]) = unsafe {
        let mut lo = [vdupq_n_f32(0.0); MAX_TILE_TOKENS];
        let mut hi = lo;
        for (t, a) in acc.iter().enumerate() {
            lo[t] = vcvt_high_f32_f64(vcvt_f32_f64(a[0]), a[1]);
            hi[t] = vcvt_high_f32_f64(vcvt_f32_f64(a[2]), a[3]);
        }
        (lo, hi)
    };
    store(out, &lo[..acc.len()], &hi[..acc.len()]);
}
