//! AVX2 integer tiles over `Q8_K` activations: `Q4_K`, `Q5_K` and `Q6_K` weights.
//!
//! Each weight block is unpacked once (4- / 5- / 6-bit values as unsigned bytes, the
//! sub-block scales as i16 lanes) and dotted against every token of the tile with
//! `maddubs` (u8 weight × i8 activation) then `madd` by the scale. Per block and token
//! the kernel forms two EXACT integers, `S = Σ_j a_j·Σ u·y` and `M = Σ_j b_j·Σ y`
//! (`bfi_gguf::KBlock`: `Q4_K`/`Q5_K` mins; `Q6_K`'s −32 as `b = −32·sc`, through the
//! activations' 16-wide `bsums`), then `acc = fma(d·d_y, S, acc)`,
//! `acc = fma(m·d_y, M, acc)`. `Q6_K`'s offset shares `d` (`m = d`), so it adds the two
//! as integers first, `acc = fma(d·d_y, S + M, acc)`: no f32 cancellation, as ggml.
//! The 8-row group kernel over the repacked k layout (`super::group`) runs the same
//! FMAs on the same integers, so the two paths agree bit for bit. Scheme from ggml's
//! `ggml_vec_dot_q4_K_q8_K` / `ggml_vec_dot_q5_K_q8_K` /
//! `ggml_vec_dot_q6_K_q8_K` (AVX2, `ggml-cpu/arch/x86/quants.c`) and ik_llama.cpp's
//! multi-row `mul_mat_qX_K_q8_K_T`.
//!
//! Ported from ggml and ik_llama.cpp (MIT); the full copyright and permission notices, with
//! the warranty disclaimer, are in `THIRD_PARTY_NOTICES` at the repository root.

use core::arch::x86_64::*;

use bfi_gguf::unpack_scale_min_k4;

use super::q8::hsum_i32;
use super::{f16_at, load32};
use crate::simd::act::BlockQ8K;
use crate::simd::tile::tile_blocks;

use bfi_gguf::{BLOCK_Q4_K_BYTES, BLOCK_Q5_K_BYTES, BLOCK_Q6_K_BYTES};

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

/// Fold one block's exact `S` and `M` into a token's accumulator (the shared epilogue).
#[inline(always)]
fn fold(acc: &mut f32, d: f32, m: f32, dy: f32, s: i32, mm: i32) {
    *acc = (d * dy).mul_add(s as f32, *acc);
    *acc = (m * dy).mul_add(mm as f32, *acc);
}

/// `Q4_K` and `Q5_K`: 32-weight sub-blocks with 6-bit scales and mins, `m = −dmin`;
/// `HIGH` adds the fifth bits from the block's 32 `qh` bytes at offset 16.
#[inline(always)]
fn q45_tile<const HIGH: bool, const T: usize>(
    row: &[u8],
    xs: &[BlockQ8K],
    stride: usize,
    out: &mut [f32],
    block_bytes: usize,
) {
    let nb = tile_blocks(row, block_bytes, 1, xs, stride, T);
    let qs_off = if HIGH { 48 } else { 16 };
    // SAFETY (whole body): the callers below are `avx2,fma,f16c` functions.
    unsafe {
        let m4 = _mm256_set1_epi8(0x0F);
        let mut acc = [0.0f32; T];
        for b in 0..nb {
            let blk = &row[b * block_bytes..(b + 1) * block_bytes];
            let (d, m) = (f16_at(blk, 0), -f16_at(blk, 2));
            let (sc, mn) = unpack_scale_min_k4(&blk[4..16]);
            // Lane j of the 16 bsums belongs to 32-weight sub-block j / 2: each min twice.
            let mins = _mm256_cvtepu8_epi16(_mm_shuffle_epi8(
                _mm_cvtsi64_si128(i64::from_le_bytes(mn)),
                _mm_setr_epi8(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7),
            ));
            let qs = blk[qs_off..].as_ptr();
            // The fifth bits: bit 2g of qh byte l is weight 64g + l's, bit 2g+1 weight
            // 64g + 32 + l's; shifted down 2 per group.
            let mut qh = if HIGH { load32(blk.as_ptr().add(16)) } else { _mm256_setzero_si256() };
            let mut sumi = [_mm256_setzero_si256(); T];
            for g in 0..4 {
                let bits = load32(qs.add(32 * g));
                let mut lo = _mm256_and_si256(bits, m4);
                let mut hi = _mm256_and_si256(_mm256_srli_epi16::<4>(bits), m4);
                if HIGH {
                    let one = _mm256_set1_epi8(1);
                    lo = _mm256_or_si256(lo, _mm256_slli_epi16::<4>(_mm256_and_si256(qh, one)));
                    let h = _mm256_and_si256(_mm256_srli_epi16::<1>(qh), one);
                    hi = _mm256_or_si256(hi, _mm256_slli_epi16::<4>(h));
                    qh = _mm256_srli_epi16::<2>(qh);
                }
                let (s_lo, s_hi) = (
                    _mm256_set1_epi16(sc[2 * g] as i16),
                    _mm256_set1_epi16(sc[2 * g + 1] as i16),
                );
                for (t, sumi) in sumi.iter_mut().enumerate() {
                    let y = &xs[t * stride + b];
                    let (ql, qh) = (act32(y, 64 * g), act32(y, 64 * g + 32));
                    let p = _mm256_add_epi32(dot_scaled(lo, ql, s_lo), dot_scaled(hi, qh, s_hi));
                    *sumi = _mm256_add_epi32(*sumi, p);
                }
            }
            for (t, (acc, sumi)) in acc.iter_mut().zip(sumi).enumerate() {
                let y = &xs[t * stride + b];
                let mm = hsum_i32(_mm256_madd_epi16(mins, bsums(y)));
                fold(acc, d, m, y.d, hsum_i32(sumi), mm);
            }
        }
        out.copy_from_slice(&acc);
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
pub(super) fn q4_k_tile<const T: usize>(row: &[u8], xs: &[BlockQ8K], stride: usize, out: &mut [f32]) {
    q45_tile::<false, T>(row, xs, stride, out, BLOCK_Q4_K_BYTES)
}

#[target_feature(enable = "avx2,fma,f16c")]
pub(super) fn q5_k_tile<const T: usize>(row: &[u8], xs: &[BlockQ8K], stride: usize, out: &mut [f32]) {
    q45_tile::<true, T>(row, xs, stride, out, BLOCK_Q5_K_BYTES)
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
    let nb = tile_blocks(row, BLOCK_Q6_K_BYTES, 1, xs, stride, T);
    let m4 = _mm256_set1_epi8(0x0F);
    let m2 = _mm256_set1_epi8(0x03);
    let mut acc = [0.0f32; T];
    for b in 0..nb {
        let blk = &row[b * BLOCK_Q6_K_BYTES..(b + 1) * BLOCK_Q6_K_BYTES];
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
            // Weights 32k..32k+32 of this half, unsigned 6-bit (the −32 is in `M`).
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
            // w = d·sc·(q − 32): Σ sc·(q − 32)·y = S − 32 · Σ sc · bsum, exact.
            let mm = hsum_i32(_mm256_madd_epi16(sc16, bsums(y)));
            *acc = (d * y.d).mul_add((hsum_i32(sumi) - 32 * mm) as f32, *acc);
        }
    }
    out.copy_from_slice(&acc);
}
