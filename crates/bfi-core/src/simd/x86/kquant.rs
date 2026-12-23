//! AVX2 integer tiles over `Q8_K` activations: `Q4_K` and `Q6_K` weights.
//!
//! Each weight block is unpacked once (nibbles / 6-bit values as unsigned bytes, the
//! sub-block scales as i16 lanes) and dotted against every token of the tile with
//! `maddubs` (u8 weight × i8 activation) then `madd` by the scale. The per-sub-block
//! offsets (`Q4_K`'s mins, `Q6_K`'s −32) fold into the activations' 16-wide sums
//! (`bsums`). Integer sums are exact; each token converts once per block and FMAs into
//! its own 8-lane accumulator. Scheme from ggml's `ggml_vec_dot_q4_K_q8_K` /
//! `ggml_vec_dot_q6_K_q8_K` (AVX2, `ggml-cpu/arch/x86/quants.c`) and ik_llama.cpp's
//! multi-row `mul_mat_qX_K_q8_K_T`. MIT:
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

use bfi_gguf::unpack_scale_min_k4;

use super::{f16_at, hsum};
use crate::simd::act::BlockQ8K;
use crate::simd::tile::tile_blocks;

const Q4_K_BYTES: usize = 144;
const Q6_K_BYTES: usize = 210;

/// 32 bytes at `p`. SAFETY (caller): `p..p+32` is in bounds.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn load32(p: *const u8) -> __m256i {
    // SAFETY: the caller guarantees 32 readable bytes at `p`.
    unsafe { _mm256_loadu_si256(p as *const __m256i) }
}

/// 32 activation bytes of `y` from `off`. SAFETY (caller): `off + 32 <= 256`.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn act32(y: &BlockQ8K, off: usize) -> __m256i {
    // SAFETY: the caller keeps `off + 32` within the 256 `qs`.
    unsafe { load32(y.qs.as_ptr().add(off) as *const u8) }
}

/// The 16 `bsums` of `y` as i16 lanes.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn bsums(y: &BlockQ8K) -> __m256i {
    // SAFETY: `bsums` is 16 × i16 = 32 bytes.
    unsafe { load32(y.bsums.as_ptr() as *const u8) }
}

/// `Σ (scale_lane · Σ_pair u·s)` in 8 i32 lanes: `maddubs` then `madd` by `scale`.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn dot_scaled(u: __m256i, s: __m256i, scale: __m256i) -> __m256i {
    _mm256_madd_epi16(_mm256_maddubs_epi16(u, s), scale)
}

#[target_feature(enable = "avx2,fma,f16c")]
pub(super) fn q4_k_tile<const T: usize>(
    row: &[u8],
    xs: &[BlockQ8K],
    stride: usize,
    out: &mut [f32],
) {
    let nb = tile_blocks(row, Q4_K_BYTES, 1, xs, stride, T);
    let m4 = _mm256_set1_epi8(0x0F);
    let mut acc = [_mm256_setzero_ps(); T];
    for b in 0..nb {
        let blk = &row[b * Q4_K_BYTES..(b + 1) * Q4_K_BYTES];
        let (d, dmin) = (f16_at(blk, 0), f16_at(blk, 2));
        let (sc, mn) = unpack_scale_min_k4(&blk[4..16]);
        // Lane j of the 16 bsums belongs to 32-weight sub-block j / 2: each min twice.
        let mins = _mm256_cvtepu8_epi16(_mm_shuffle_epi8(
            _mm_cvtsi64_si128(i64::from_le_bytes(mn)),
            _mm_setr_epi8(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7),
        ));
        let qs = blk[16..].as_ptr();
        let mut sumi = [_mm256_setzero_si256(); T];
        for g in 0..4 {
            // SAFETY: 32g + 32 <= 128 `qs` bytes.
            let bits = unsafe { load32(qs.add(32 * g)) };
            let lo = _mm256_and_si256(bits, m4);
            let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(bits), m4);
            let (s_lo, s_hi) = (
                _mm256_set1_epi16(sc[2 * g] as i16),
                _mm256_set1_epi16(sc[2 * g + 1] as i16),
            );
            for (t, sumi) in sumi.iter_mut().enumerate() {
                let y = &xs[t * stride + b];
                // SAFETY: 64g + 64 <= 256.
                let (ql, qh) = unsafe { (act32(y, 64 * g), act32(y, 64 * g + 32)) };
                let p = _mm256_add_epi32(dot_scaled(lo, ql, s_lo), dot_scaled(hi, qh, s_hi));
                *sumi = _mm256_add_epi32(*sumi, p);
            }
        }
        for (t, (acc, sumi)) in acc.iter_mut().zip(sumi).enumerate() {
            let y = &xs[t * stride + b];
            let m = _mm256_madd_epi16(mins, bsums(y));
            *acc = _mm256_fmadd_ps(_mm256_set1_ps(d * y.d), _mm256_cvtepi32_ps(sumi), *acc);
            *acc = _mm256_fmadd_ps(_mm256_set1_ps(-dmin * y.d), _mm256_cvtepi32_ps(m), *acc);
        }
    }
    for (o, a) in out.iter_mut().zip(acc) {
        *o = hsum(a);
    }
}

/// `[lo × 8, hi × 8]` as i16 lanes: the scales of two 16-weight sub-blocks.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn scale_pair(lo: i8, hi: i8) -> __m256i {
    _mm256_set_m128i(_mm_set1_epi16(hi as i16), _mm_set1_epi16(lo as i16))
}

#[target_feature(enable = "avx2,fma,f16c")]
pub(super) fn q6_k_tile<const T: usize>(
    row: &[u8],
    xs: &[BlockQ8K],
    stride: usize,
    out: &mut [f32],
) {
    let nb = tile_blocks(row, Q6_K_BYTES, 1, xs, stride, T);
    let m4 = _mm256_set1_epi8(0x0F);
    let m2 = _mm256_set1_epi8(0x03);
    let mut acc = [_mm256_setzero_ps(); T];
    for b in 0..nb {
        let blk = &row[b * Q6_K_BYTES..(b + 1) * Q6_K_BYTES];
        let d = f16_at(blk, 208);
        let sc = &blk[192..208];
        // SAFETY: the block's 16 scale bytes.
        let sc16 = _mm256_cvtepi8_epi16(unsafe { _mm_loadu_si128(sc.as_ptr() as *const __m128i) });
        let mut sumi = [_mm256_setzero_si256(); T];
        for n in 0..2 {
            // SAFETY: ql reads [64n, 64n + 64) of 128, qh [32n, 32n + 32) of 64.
            let (l0, l1, h) = unsafe {
                (
                    load32(blk.as_ptr().add(64 * n)),
                    load32(blk.as_ptr().add(64 * n + 32)),
                    load32(blk.as_ptr().add(128 + 32 * n)),
                )
            };
            // Weights 32k..32k+32 of this half, unsigned 6-bit (the −32 is in `bsums`).
            let q = [
                _mm256_or_si256(
                    _mm256_and_si256(l0, m4),
                    _mm256_slli_epi16::<4>(_mm256_and_si256(h, m2)),
                ),
                _mm256_or_si256(
                    _mm256_and_si256(l1, m4),
                    _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<2>(h), m2)),
                ),
                _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16::<4>(l0), m4),
                    _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<4>(h), m2)),
                ),
                _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16::<4>(l1), m4),
                    _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<6>(h), m2)),
                ),
            ];
            let s: [__m256i; 4] = core::array::from_fn(|k| {
                scale_pair(sc[8 * n + 2 * k] as i8, sc[8 * n + 2 * k + 1] as i8)
            });
            for (t, sumi) in sumi.iter_mut().enumerate() {
                let y = &xs[t * stride + b];
                for k in 0..4 {
                    // SAFETY: 128n + 32k + 32 <= 256.
                    let qy = unsafe { act32(y, 128 * n + 32 * k) };
                    *sumi = _mm256_add_epi32(*sumi, dot_scaled(q[k], qy, s[k]));
                }
            }
        }
        for (t, (acc, sumi)) in acc.iter_mut().zip(sumi).enumerate() {
            let y = &xs[t * stride + b];
            // Σ sc·(q − 32)·y = Σ sc·q·y − 32 · Σ_sub sc · bsum.
            let bias = _mm256_slli_epi32::<5>(_mm256_madd_epi16(sc16, bsums(y)));
            let s = _mm256_sub_epi32(sumi, bias);
            *acc = _mm256_fmadd_ps(_mm256_set1_ps(d * y.d), _mm256_cvtepi32_ps(s), *acc);
        }
    }
    for (o, a) in out.iter_mut().zip(acc) {
        *o = hsum(a);
    }
}
