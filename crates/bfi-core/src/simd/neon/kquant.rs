//! NEON integer tiles over `Q8_K` activations: `Q4_K`, `Q5_K` and `Q6_K` weights,
//! generic over the byte dot ([`I8Dot`]). Each weight block is unpacked once (unsigned
//! 4- / 5- / 6-bit values in bytes) and dotted against every token of the tile. Per
//! block and token the kernel forms the exact integers `S = Σ_j a_j·Σ u·y` and
//! `M = Σ_j b_j·Σ y` (`bfi_gguf::KBlock`), then `acc = fma(d·d_y, S, acc)`,
//! `acc = fma(m·d_y, M, acc)` (`Q6_K`, whose offset shares `d`: one
//! `fma(d·d_y, S + M, acc)`) — the same operations as the 8-row group kernel
//! (`super::group`), so the two agree bit for bit. Scheme from ggml's
//! `ggml_vec_dot_q4_K_q8_K` / `ggml_vec_dot_q5_K_q8_K` / `ggml_vec_dot_q6_K_q8_K`
//! (NEON, `ggml-cpu/arch/arm/quants.c`) and ik_llama.cpp's multi-row
//! `mul_mat_qX_K_q8_K_T`.
//!
//! Ported from ggml and ik_llama.cpp (MIT); the full copyright and permission notices, with
//! the warranty disclaimer, are in `THIRD_PARTY_NOTICES` at the repository root.

use core::arch::aarch64::*;

use bfi_gguf::unpack_scale_min_k4;

use super::f16_at;
use super::idot::I8Dot;
use crate::simd::act::BlockQ8K;
use crate::simd::tile::tile_blocks;

use bfi_gguf::{BLOCK_Q4_K_BYTES, BLOCK_Q5_K_BYTES, BLOCK_Q6_K_BYTES};

/// 16 bytes at `p`. SAFETY (caller): `p..p+16` is in bounds.
#[inline(always)]
unsafe fn ld(p: *const u8) -> uint8x16_t {
    // SAFETY: the caller guarantees 16 readable bytes at `p`.
    unsafe { vld1q_u8(p) }
}

/// 16 activation bytes of `y` from `off`. SAFETY (caller): `off + 16 <= 256`.
#[inline(always)]
unsafe fn act16(y: &BlockQ8K, off: usize) -> int8x16_t {
    // SAFETY: the caller keeps `off + 16` within the 256 `qs`.
    unsafe { vld1q_s8(y.qs.as_ptr().add(off)) }
}

/// The 16 `bsums` of `y` as two i16 vectors.
#[inline(always)]
fn bsums(y: &BlockQ8K) -> (int16x8_t, int16x8_t) {
    // SAFETY: `bsums` is 16 × i16.
    unsafe {
        (
            vld1q_s16(y.bsums.as_ptr()),
            vld1q_s16(y.bsums.as_ptr().add(8)),
        )
    }
}

/// `Σ a·b` lane-wise widened: the i32x4 sum of `a[i]·b[i]` over 8 i16 lanes.
#[inline(always)]
fn mul_sum_i16(a: int16x8_t, b: int16x8_t) -> int32x4_t {
    // SAFETY: baseline NEON.
    unsafe {
        vaddq_s32(
            vmull_s16(vget_low_s16(a), vget_low_s16(b)),
            vmull_high_s16(a, b),
        )
    }
}

/// `acc + scale · (a · b)` for 16 unsigned weight bytes and 16 activations.
/// SAFETY (caller): the CPU supports `D`.
#[inline(always)]
unsafe fn dot16<D: I8Dot>(acc: int32x4_t, w: uint8x16_t, y: int8x16_t, scale: i32) -> int32x4_t {
    // SAFETY: the caller guarantees `D`.
    let p = unsafe { D::dot(vdupq_n_s32(0), vreinterpretq_s8_u8(w), y) };
    // SAFETY: baseline NEON.
    unsafe { vmlaq_n_s32(acc, p, scale) }
}

/// Fold one block's exact `S` and `M` into a token's accumulator (the shared epilogue).
#[inline(always)]
fn fold(acc: &mut f32, d: f32, m: f32, dy: f32, s: i32, mm: i32) {
    *acc = (d * dy).mul_add(s as f32, *acc);
    *acc = (m * dy).mul_add(mm as f32, *acc);
}

/// `Q4_K` and `Q5_K` (`HIGH`: the fifth bits from the 32 `qh` bytes at offset 16).
/// SAFETY (caller): the CPU supports `D`.
#[inline(always)]
unsafe fn q45_tile<D: I8Dot, const HIGH: bool, const T: usize>(
    row: &[u8],
    xs: &[BlockQ8K],
    stride: usize,
    out: &mut [f32],
    block_bytes: usize,
) {
    let nb = tile_blocks(row, block_bytes, 1, xs, stride, T);
    let qs_off = if HIGH { 48 } else { 16 };
    // SAFETY (whole body): every load is inside the block / activation (offsets noted);
    // the caller guarantees `D`.
    unsafe {
        let m4 = vdupq_n_u8(0x0F);
        let mut acc = [0.0f32; T];
        for b in 0..nb {
            let blk = &row[b * block_bytes..(b + 1) * block_bytes];
            let (d, m) = (f16_at(blk, 0), -f16_at(blk, 2));
            let (sc, mn) = unpack_scale_min_k4(&blk[4..16]);
            let mins = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(mn.as_ptr())));
            let qs = blk[qs_off..].as_ptr();
            let mut qh = if HIGH {
                [ld(blk.as_ptr().add(16)), ld(blk.as_ptr().add(32))]
            } else {
                [vdupq_n_u8(0); 2]
            };
            let mut sumi = [vdupq_n_s32(0); T];
            for g in 0..4 {
                // 32g + 32 <= 128 `qs` bytes.
                let (q0, q1) = (ld(qs.add(32 * g)), ld(qs.add(32 * g + 16)));
                let mut lo = [vandq_u8(q0, m4), vandq_u8(q1, m4)];
                let mut hi = [vshrq_n_u8::<4>(q0), vshrq_n_u8::<4>(q1)];
                if HIGH {
                    let one = vdupq_n_u8(1);
                    for h in 0..2 {
                        lo[h] = vorrq_u8(lo[h], vshlq_n_u8::<4>(vandq_u8(qh[h], one)));
                        hi[h] = vorrq_u8(hi[h], vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<1>(qh[h]), one)));
                        qh[h] = vshrq_n_u8::<2>(qh[h]);
                    }
                }
                let (s_lo, s_hi) = (sc[2 * g] as i32, sc[2 * g + 1] as i32);
                for (t, sumi) in sumi.iter_mut().enumerate() {
                    let y = &xs[t * stride + b];
                    for h in 0..2 {
                        // 64g + 48 + 16 <= 256.
                        *sumi = dot16::<D>(*sumi, lo[h], act16(y, 64 * g + 16 * h), s_lo);
                        *sumi = dot16::<D>(*sumi, hi[h], act16(y, 64 * g + 32 + 16 * h), s_hi);
                    }
                }
            }
            for (t, (acc, sumi)) in acc.iter_mut().zip(sumi).enumerate() {
                let y = &xs[t * stride + b];
                let (b0, b1) = bsums(y);
                // Lane j of the pairwise sums is 32-weight sub-block j's Σ y.
                let mm = vaddvq_s32(mul_sum_i16(mins, vpaddq_s16(b0, b1)));
                fold(acc, d, m, y.d, vaddvq_s32(sumi), mm);
            }
        }
        out.copy_from_slice(&acc);
    }
}

/// SAFETY (caller): the CPU supports `D`.
#[inline(always)]
pub(super) unsafe fn q4_k_tile<D: I8Dot, const T: usize>(row: &[u8], xs: &[BlockQ8K], stride: usize, out: &mut [f32]) {
    // SAFETY: forwarded from the caller.
    unsafe { q45_tile::<D, false, T>(row, xs, stride, out, BLOCK_Q4_K_BYTES) }
}

/// SAFETY (caller): the CPU supports `D`.
#[inline(always)]
pub(super) unsafe fn q5_k_tile<D: I8Dot, const T: usize>(row: &[u8], xs: &[BlockQ8K], stride: usize, out: &mut [f32]) {
    // SAFETY: forwarded from the caller.
    unsafe { q45_tile::<D, true, T>(row, xs, stride, out, BLOCK_Q5_K_BYTES) }
}

/// SAFETY (caller): the CPU supports `D`.
#[inline(always)]
pub(super) unsafe fn q6_k_tile<D: I8Dot, const T: usize>(
    row: &[u8],
    xs: &[BlockQ8K],
    stride: usize,
    out: &mut [f32],
) {
    let nb = tile_blocks(row, BLOCK_Q6_K_BYTES, 1, xs, stride, T);
    // SAFETY (whole body): loads inside the block / activation (offsets noted); the
    // caller guarantees `D`.
    unsafe {
        let (m4, m2) = (vdupq_n_u8(0x0F), vdupq_n_u8(0x03));
        let mut acc = [0.0f32; T];
        for b in 0..nb {
            let blk = &row[b * BLOCK_Q6_K_BYTES..(b + 1) * BLOCK_Q6_K_BYTES];
            let d = f16_at(blk, 208);
            let sc: [i8; 16] = core::array::from_fn(|i| blk[192 + i] as i8);
            let (sc_lo, sc_hi) = (vmovl_s8(vld1_s8(sc.as_ptr())), vmovl_s8(vld1_s8(sc.as_ptr().add(8))));
            let mut sumi = [vdupq_n_s32(0); T];
            for n in 0..2 {
                let p = blk.as_ptr();
                for h in 0..2 {
                    // ql [64n + 16h, +16) and [64n + 32 + 16h, +16) of 128; qh
                    // [128 + 32n + 16h, +16) of the block's 192.
                    let (l0, l1, qh) = (
                        ld(p.add(64 * n + 16 * h)),
                        ld(p.add(64 * n + 32 + 16 * h)),
                        ld(p.add(128 + 32 * n + 16 * h)),
                    );
                    // Weights 32k + 16h.. of this half, unsigned 6-bit (the −32 is in `M`).
                    let q = [
                        vorrq_u8(vandq_u8(l0, m4), vshlq_n_u8::<4>(vandq_u8(qh, m2))),
                        vorrq_u8(vandq_u8(l1, m4), vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<2>(qh), m2))),
                        vorrq_u8(vshrq_n_u8::<4>(l0), vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<4>(qh), m2))),
                        vorrq_u8(vshrq_n_u8::<4>(l1), vshlq_n_u8::<4>(vshrq_n_u8::<6>(qh))),
                    ];
                    for (t, sumi) in sumi.iter_mut().enumerate() {
                        let y = &xs[t * stride + b];
                        for (k, &q) in q.iter().enumerate() {
                            let s = sc[8 * n + 2 * k + h] as i32;
                            // 128n + 32k + 16h + 16 <= 256.
                            *sumi = dot16::<D>(*sumi, q, act16(y, 128 * n + 32 * k + 16 * h), s);
                        }
                    }
                }
            }
            for (t, (acc, sumi)) in acc.iter_mut().zip(sumi).enumerate() {
                let y = &xs[t * stride + b];
                let (b0, b1) = bsums(y);
                // w = d·sc·(q − 32): Σ sc·(q − 32)·y = S − 32 · Σ sc · bsum, exact.
                let mm = vaddvq_s32(vaddq_s32(mul_sum_i16(sc_lo, b0), mul_sum_i16(sc_hi, b1)));
                *acc = (d * y.d).mul_add((vaddvq_s32(sumi) - 32 * mm) as f32, *acc);
            }
        }
        out.copy_from_slice(&acc);
    }
}
