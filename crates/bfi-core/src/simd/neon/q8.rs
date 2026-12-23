//! NEON integer kernels over `Q8_0` activations: `Q8_0` and `Q1_0` weights, generic
//! over the byte dot ([`I8Dot`]: `sdot` or `smull`).
//!
//! Every (row, token) accumulates, per 32-weight sub-block in order, one f32
//! `acc = fma(d_w · d_y, Σ w·y, acc)` with the exact i32 sum `Σ w·y` — the 1-row tiles
//! and the 8-row group kernel over repacked rows ([`q8_group`], `simd::repack`) both, so
//! their results are bit-identical. Scheme from ggml's `ggml_vec_dot_q8_0_q8_0` (NEON,
//! `ggml-cpu/arch/arm/quants.c`), the PrismML `Q1_0` fork and ik_llama.cpp's `q8_0_r8`
//! (4 activation bytes broadcast against 4 rows × 4 weights per `sdot`). MIT:
//!
//! Copyright (c) 2023-2026 The ggml authors; Copyright (c) 2024-2026 Iwan Kawrakow.
//! Permission is hereby granted, free of charge, to any person obtaining a copy
//! of this software and associated documentation files (the "Software"), to deal
//! in the Software without restriction, including without limitation the rights
//! to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
//! copies of the Software, and to permit persons to whom the Software is
//! furnished to do so, subject to the following conditions:
//! The above copyright notice and this permission notice shall be included in
//! all copies or substantial portions of the Software.

use core::arch::aarch64::*;

use super::f16_at;
use super::idot::I8Dot;
use crate::simd::act::BlockQ8_0;
use crate::simd::repack::{GROUP_BLOCK_BYTES, GROUP_ROWS};
use crate::simd::tile::tile_blocks;

const Q8_0_BYTES: usize = 34;
const Q1_0_BYTES: usize = 18;
/// `Q8_0` activation blocks per `Q1_0` weight block (128 / 32).
const Q1_PER_BLOCK: usize = 4;

/// 16 signed bytes at `p`. SAFETY (caller): `p..p+16` is in bounds.
#[inline(always)]
unsafe fn ld(p: *const i8) -> int8x16_t {
    // SAFETY: the caller guarantees 16 readable bytes at `p`.
    unsafe { vld1q_s8(p) }
}

/// The exact `Σ w·y` of 32 weights (`w0`, `w1`) and an activation block.
/// SAFETY (caller): the CPU supports `D`.
#[inline(always)]
unsafe fn dot32<D: I8Dot>(w0: int8x16_t, w1: int8x16_t, y: &BlockQ8_0) -> i32 {
    // SAFETY: `y.qs` is 32 bytes; the caller guarantees `D`.
    unsafe {
        let (y0, y1) = (ld(y.qs.as_ptr()), ld(y.qs.as_ptr().add(16)));
        vaddvq_s32(D::dot(D::dot(vdupq_n_s32(0), w0, y0), w1, y1))
    }
}

/// SAFETY (caller): the CPU supports `D`.
#[inline(always)]
pub(super) unsafe fn q8_0_tile<D: I8Dot, const T: usize>(
    row: &[u8],
    xs: &[BlockQ8_0],
    stride: usize,
    out: &mut [f32],
) {
    let nb = tile_blocks(row, Q8_0_BYTES, 1, xs, stride, T);
    let mut acc = [0.0f32; T];
    for b in 0..nb {
        let blk = &row[b * Q8_0_BYTES..(b + 1) * Q8_0_BYTES];
        let dw = f16_at(blk, 0);
        // SAFETY: the block's 32 `qs` bytes follow its 2-byte scale.
        let (w0, w1) = unsafe {
            let q = blk.as_ptr().add(2) as *const i8;
            (ld(q), ld(q.add(16)))
        };
        for (t, acc) in acc.iter_mut().enumerate() {
            let y = &xs[t * stride + b];
            // SAFETY: the caller guarantees `D`.
            let s = unsafe { dot32::<D>(w0, w1, y) };
            *acc = (dw * y.d).mul_add(s as f32, *acc);
        }
    }
    out.copy_from_slice(&acc);
}

/// Sign bytes of 16 weights (bits of `lo` then `hi`, LSB first): `+1` set, `-1` clear.
#[inline(always)]
unsafe fn q1_signs(lo: u8, hi: u8, bit: uint8x16_t) -> int8x16_t {
    let set = vtstq_u8(vcombine_u8(vdup_n_u8(lo), vdup_n_u8(hi)), bit);
    vorrq_s8(vreinterpretq_s8_u8(vmvnq_u8(set)), vdupq_n_s8(1))
}

/// SAFETY (caller): the CPU supports `D`.
#[inline(always)]
pub(super) unsafe fn q1_0_tile<D: I8Dot, const T: usize>(
    row: &[u8],
    xs: &[BlockQ8_0],
    stride: usize,
    out: &mut [f32],
) {
    let nb = tile_blocks(row, Q1_0_BYTES, Q1_PER_BLOCK, xs, stride, T);
    const BITS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    // SAFETY: `BITS` is 16 bytes.
    let bit = unsafe { vld1q_u8(BITS.as_ptr()) };
    let mut acc = [0.0f32; T];
    for b in 0..nb {
        let blk = &row[b * Q1_0_BYTES..(b + 1) * Q1_0_BYTES];
        let dw = f16_at(blk, 0);
        for s in 0..Q1_PER_BLOCK {
            let o = 2 + 4 * s;
            // SAFETY: baseline NEON.
            let (s0, s1) = unsafe {
                (
                    q1_signs(blk[o], blk[o + 1], bit),
                    q1_signs(blk[o + 2], blk[o + 3], bit),
                )
            };
            for (t, acc) in acc.iter_mut().enumerate() {
                let y = &xs[t * stride + Q1_PER_BLOCK * b + s];
                // SAFETY: the caller guarantees `D`.
                let v = unsafe { dot32::<D>(s0, s1, y) };
                *acc = (dw * y.d).mul_add(v as f32, *acc);
            }
        }
    }
    out.copy_from_slice(&acc);
}

/// One token against a repacked group of 8 rows (`simd::repack` layout): lane `i` of
/// `lo` / `hi` is row `i` / `4 + i`'s exact sub-block sum, FMA'd with its own `d_w · d_y`.
/// SAFETY (caller): the CPU supports `D`.
#[inline(always)]
pub(super) unsafe fn q8_group<D: I8Dot>(
    packed: &[u8],
    xs: &[BlockQ8_0],
    out: &mut [f32; GROUP_ROWS],
) {
    let n = packed.len() / GROUP_BLOCK_BYTES;
    assert!(
        packed.len() == n * GROUP_BLOCK_BYTES && xs.len() >= n,
        "group: {} B packed, {} act blocks",
        packed.len(),
        xs.len()
    );
    let (mut lo, mut hi) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
    for (g, y) in packed.chunks_exact(GROUP_BLOCK_BYTES).zip(xs) {
        let p = g.as_ptr();
        let (mut s0, mut s1) = (vdupq_n_s32(0), vdupq_n_s32(0));
        for k in 0..8 {
            // SAFETY: bytes [32 + 32k, 64 + 32k) of the 288-byte group block; activation
            // bytes [4k, 4k + 4) of 32; the caller guarantees `D`.
            unsafe {
                let y4 = (y.qs.as_ptr().add(4 * k) as *const i32).read_unaligned();
                let yb = vreinterpretq_s8_s32(vdupq_n_s32(y4));
                let w = p.add(GROUP_ROWS * 4 + 32 * k) as *const i8;
                s0 = D::dot(s0, ld(w), yb);
                s1 = D::dot(s1, ld(w.add(16)), yb);
            }
        }
        // SAFETY: the group block starts with its 8 f32 scales (read as bytes: any
        // alignment).
        let (d0, d1) = unsafe {
            (
                vreinterpretq_f32_u8(vld1q_u8(p)),
                vreinterpretq_f32_u8(vld1q_u8(p.add(16))),
            )
        };
        let yd = vdupq_n_f32(y.d);
        lo = vfmaq_f32(lo, vmulq_f32(d0, yd), vcvtq_f32_s32(s0));
        hi = vfmaq_f32(hi, vmulq_f32(d1, yd), vcvtq_f32_s32(s1));
    }
    // SAFETY: `out` is 8 floats.
    unsafe {
        vst1q_f32(out.as_mut_ptr(), lo);
        vst1q_f32(out.as_mut_ptr().add(4), hi);
    }
}
