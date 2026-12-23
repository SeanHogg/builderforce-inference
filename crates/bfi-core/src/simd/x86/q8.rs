//! AVX2 integer kernels over `Q8_0` activations: `Q8_0` and `Q1_0` weights.
//!
//! Every (row, token) accumulates, per 32-weight sub-block in order, one f32
//! `acc = fma(d_w · d_y, Σ w·y, acc)` with the exact i32 sum `Σ w·y` — the 1-row tiles
//! ([`q8_0_tile`], [`q1_0_tile`]) and the 8-row group kernel over repacked rows
//! ([`q8_group`], `simd::repack`) both, so their results are bit-identical. The byte
//! dot is ggml's `|w| · sign(y, w)` through `maddubs` then `madd`
//! (`mul_sum_i8_pairs_float`, `ggml_vec_dot_q8_0_q8_0`, AVX2,
//! `ggml-cpu/arch/x86/quants.c`); the group kernel follows ik_llama.cpp's `q8_0_r8`
//! (4 activation bytes broadcast against 8 rows × 4 weights). MIT:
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

use core::arch::x86_64::*;

use super::f16_at;
use crate::simd::act::BlockQ8_0;
use crate::simd::repack::{GROUP_BLOCK_BYTES, GROUP_ROWS};
use crate::simd::tile::tile_blocks;

const Q8_0_BYTES: usize = 34;
const Q1_0_BYTES: usize = 18;
/// `Q8_0` activation blocks per `Q1_0` weight block (128 / 32).
const Q1_PER_BLOCK: usize = 4;

/// 32 bytes at `p`. SAFETY (caller): `p..p+32` is in bounds.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn load32(p: *const u8) -> __m256i {
    // SAFETY: the caller guarantees 32 readable bytes at `p`.
    unsafe { _mm256_loadu_si256(p as *const __m256i) }
}

/// The exact `Σ |w| · sy` of 32 byte pairs (`sy` = `y` with `w`'s signs).
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn dot32(abs_w: __m256i, sy: __m256i) -> i32 {
    let p = _mm256_madd_epi16(_mm256_maddubs_epi16(abs_w, sy), _mm256_set1_epi16(1));
    let s = _mm_add_epi32(_mm256_castsi256_si128(p), _mm256_extracti128_si256::<1>(p));
    let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b01_00_11_10>(s));
    let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b10_11_00_01>(s));
    _mm_cvtsi128_si32(s)
}

/// The activation block's 32 bytes.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn act32(y: &BlockQ8_0) -> __m256i {
    // SAFETY: `y.qs` is 32 bytes.
    unsafe { load32(y.qs.as_ptr() as *const u8) }
}

#[target_feature(enable = "avx2,fma,f16c")]
pub(super) fn q8_0_tile<const T: usize>(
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
        let w = unsafe { load32(blk.as_ptr().add(2)) };
        let abs_w = _mm256_sign_epi8(w, w);
        for (t, acc) in acc.iter_mut().enumerate() {
            let y = &xs[t * stride + b];
            let s = dot32(abs_w, _mm256_sign_epi8(act32(y), w));
            *acc = (dw * y.d).mul_add(s as f32, *acc);
        }
    }
    out.copy_from_slice(&acc);
}

/// The 32 sign bits `bits` (LSB first) as bytes: `+1` where set, `-1` where clear.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn q1_signs(bits: u32) -> __m256i {
    // Byte k of lane-half h holds source byte 2h + k/8 (`_mm256_shuffle_epi8` works per
    // 128-bit lane, and both lanes hold all four bytes).
    let spread = _mm256_shuffle_epi8(
        _mm256_set1_epi32(bits as i32),
        _mm256_setr_epi8(
            0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3,
            3, 3, 3,
        ),
    );
    let bit = _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
    let clear = _mm256_cmpeq_epi8(_mm256_and_si256(spread, bit), _mm256_setzero_si256());
    _mm256_or_si256(clear, _mm256_set1_epi8(1))
}

#[target_feature(enable = "avx2,fma,f16c")]
pub(super) fn q1_0_tile<const T: usize>(
    row: &[u8],
    xs: &[BlockQ8_0],
    stride: usize,
    out: &mut [f32],
) {
    let nb = tile_blocks(row, Q1_0_BYTES, Q1_PER_BLOCK, xs, stride, T);
    let ones = _mm256_set1_epi8(1);
    let mut acc = [0.0f32; T];
    for b in 0..nb {
        let blk = &row[b * Q1_0_BYTES..(b + 1) * Q1_0_BYTES];
        let dw = f16_at(blk, 0);
        for s in 0..Q1_PER_BLOCK {
            let o = 2 + 4 * s;
            let signs = q1_signs(u32::from_le_bytes([
                blk[o],
                blk[o + 1],
                blk[o + 2],
                blk[o + 3],
            ]));
            for (t, acc) in acc.iter_mut().enumerate() {
                let y = &xs[t * stride + Q1_PER_BLOCK * b + s];
                let v = dot32(ones, _mm256_sign_epi8(act32(y), signs));
                *acc = (dw * y.d).mul_add(v as f32, *acc);
            }
        }
    }
    out.copy_from_slice(&acc);
}

/// One token against a repacked group of 8 rows (`simd::repack` layout): lane `r` of
/// each step is row `r`'s exact sub-block sum, FMA'd with its own `d_w · d_y`.
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) fn q8_group(packed: &[u8], xs: &[BlockQ8_0], out: &mut [f32; GROUP_ROWS]) {
    let n = packed.len() / GROUP_BLOCK_BYTES;
    assert!(
        packed.len() == n * GROUP_BLOCK_BYTES && xs.len() >= n,
        "group: {} B packed, {} act blocks",
        packed.len(),
        xs.len()
    );
    let ones = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_ps();
    for (g, y) in packed.chunks_exact(GROUP_BLOCK_BYTES).zip(xs) {
        let p = g.as_ptr();
        let mut sum = _mm256_setzero_si256();
        for k in 0..8 {
            // SAFETY: bytes [32 + 32k, 64 + 32k) of the 288-byte group block; activation
            // bytes [4k, 4k + 4) of 32.
            let (w, y4) = unsafe {
                (
                    load32(p.add(GROUP_ROWS * 4 + 32 * k)),
                    (y.qs.as_ptr().add(4 * k) as *const i32).read_unaligned(),
                )
            };
            let yb = _mm256_set1_epi32(y4);
            let prod = _mm256_maddubs_epi16(_mm256_sign_epi8(w, w), _mm256_sign_epi8(yb, w));
            sum = _mm256_add_epi32(sum, _mm256_madd_epi16(prod, ones));
        }
        // SAFETY: the group block starts with its 8 f32 scales.
        let d = unsafe { _mm256_loadu_ps(p as *const f32) };
        let scale = _mm256_mul_ps(d, _mm256_set1_ps(y.d));
        acc = _mm256_fmadd_ps(scale, _mm256_cvtepi32_ps(sum), acc);
    }
    // SAFETY: `out` is 8 floats.
    unsafe { _mm256_storeu_ps(out.as_mut_ptr(), acc) };
}
