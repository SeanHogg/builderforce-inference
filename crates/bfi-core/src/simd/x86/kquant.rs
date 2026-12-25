//! AVX2 integer tiles over `Q8_K` activations: `Q4_K`, `Q5_K` and `Q6_K` weights.
//!
//! Each weight block is unpacked once (4- / 5- / 6-bit values as unsigned bytes, the
//! sub-block scales as i16 lanes) and dotted against every token of the tile with
//! `maddubs` (u8 weight × i8 activation) then `madd` by the scale. Per block and token
//! the kernel forms two EXACT integers, `S = Σ_j a_j·Σ u·y` and `M = Σ_j b_j·Σ y`
//! (`bfi_gguf::KBlock`: `Q4_K`/`Q5_K` mins; `Q6_K`'s −32 as `b = −32·sc`, through the
//! activations' 16-wide `bsums`), then folds them into a per-(row, token) f64
//! accumulator, `acc += d·d_y·S + m·d_y·M` (`tile::k_fold`; `Q6_K`, whose offset
//! shares `d`, adds `S + M` as integers first), rounded to f32 once at the end: the
//! large, nearly cancelling mins terms lose nothing to f32. The 8-row group kernel over
//! the repacked k layout (`super::group`) runs the same operations per lane, so the two
//! paths agree bit for bit. Scheme from ggml's
//! `ggml_vec_dot_q4_K_q8_K` / `ggml_vec_dot_q5_K_q8_K` /
//! `ggml_vec_dot_q6_K_q8_K` (AVX2, `ggml-cpu/arch/x86/quants.c`) and ik_llama.cpp's
//! multi-row `mul_mat_qX_K_q8_K_T`.
//!
//! The per-block unpack and integer dots (`q45_values` / `q45_dot`, `q6_values` /
//! `q6_dot`, the mins and scale vectors) are shared with the 8-row decode pass
//! (`super::decode_rows_k`), so its integers are the tile's.
//!
//! Ported from ggml and ik_llama.cpp (MIT); the full copyright and permission notices, with
//! the warranty disclaimer, are in `THIRD_PARTY_NOTICES` at the repository root.

use core::arch::x86_64::*;

use bfi_gguf::unpack_scale_min_k4;

use super::q8::hsum_i32;
use super::{f16_at, load32};
use crate::simd::act::BlockQ8K;
use crate::simd::tile::{k_fold, k_fold_merged, k_round, kernel_blocks};

use bfi_gguf::{BLOCK_Q4_K_BYTES, BLOCK_Q5_K_BYTES, BLOCK_Q6_K_BYTES};

/// 32 activation bytes of `y` from `off`. SAFETY (caller): `off + 32 <= 256`.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn act32(y: &BlockQ8K, off: usize) -> __m256i {
    // SAFETY: the caller keeps `off + 32` within the 256 `qs`.
    unsafe { load32(y.qs.as_ptr().add(off) as *const u8) }
}

/// The 16 `bsums` of `y` as i16 lanes.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) fn bsums(y: &BlockQ8K) -> __m256i {
    // SAFETY: `bsums` is 16 × i16 = 32 bytes.
    unsafe { load32(y.bsums.as_ptr() as *const u8) }
}

/// `Σ (scale_lane · Σ_pair u·s)` in 8 i32 lanes: `maddubs` then `madd` by `scale`.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn dot_scaled(u: __m256i, s: __m256i, scale: __m256i) -> __m256i {
    _mm256_madd_epi16(_mm256_maddubs_epi16(u, s), scale)
}

/// `Q4_K` and `Q5_K`: 32-weight sub-blocks with 6-bit scales and mins, `m = −dmin`;
/// `HIGH` adds the fifth bits from the block's 32 `qh` bytes at offset 16.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn q45_tile<const HIGH: bool, const T: usize>(
    row: &[u8],
    xs: &[BlockQ8K],
    stride: usize,
    out: &mut [f32],
    block_bytes: usize,
) {
    let nb = kernel_blocks("tile", row, block_bytes, 1, xs, stride, T);
    let qs_off = if HIGH { 48 } else { 16 };
    // SAFETY (whole body): every load is inside the block / activation (offsets noted);
    // the CPU features are this function's own `target_feature`.
    unsafe {
        let mut acc = [0.0f64; T];
        for b in 0..nb {
            let blk = &row[b * block_bytes..(b + 1) * block_bytes];
            let (d, m) = (f16_at(blk, 0), -f16_at(blk, 2));
            let (sc, mn) = unpack_scale_min_k4(&blk[4..16]);
            let mins = q45_mins(mn);
            let qs = blk[qs_off..].as_ptr();
            let mut qh = if HIGH { load32(blk.as_ptr().add(16)) } else { _mm256_setzero_si256() };
            let mut sumi = [_mm256_setzero_si256(); T];
            for g in 0..4 {
                // 32g + 32 <= the block's 128 `qs` bytes.
                let v = q45_values::<HIGH>(qs, &mut qh, g);
                let s = q45_scales(&sc, g);
                for (t, sumi) in sumi.iter_mut().enumerate() {
                    *sumi = _mm256_add_epi32(*sumi, q45_dot(v, s, &xs[t * stride + b], g));
                }
            }
            for (t, (acc, sumi)) in acc.iter_mut().zip(sumi).enumerate() {
                let y = &xs[t * stride + b];
                let mm = hsum_i32(_mm256_madd_epi16(mins, bsums(y)));
                *acc = k_fold(*acc, d, m, y.d, hsum_i32(sumi), mm);
            }
        }
        k_round(&acc, out);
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
    let nb = kernel_blocks("tile", row, BLOCK_Q6_K_BYTES, 1, xs, stride, T);
    let mut acc = [0.0f64; T];
    for b in 0..nb {
        let blk = &row[b * BLOCK_Q6_K_BYTES..(b + 1) * BLOCK_Q6_K_BYTES];
        let d = f16_at(blk, 208);
        // SAFETY: the whole 210-byte block is in `blk`.
        let sc16 = unsafe { q6_scales16(blk.as_ptr()) };
        let mut sumi = [_mm256_setzero_si256(); T];
        for n in 0..2 {
            // SAFETY: as above.
            let (q, s) = unsafe { (q6_values(blk.as_ptr(), n), q6_scale_pairs(blk.as_ptr(), n)) };
            for (t, sumi) in sumi.iter_mut().enumerate() {
                *sumi = _mm256_add_epi32(*sumi, q6_dot(&q, &s, &xs[t * stride + b], n));
            }
        }
        for (t, (acc, sumi)) in acc.iter_mut().zip(sumi).enumerate() {
            let y = &xs[t * stride + b];
            // w = d·sc·(q − 32): Σ sc·(q − 32)·y = S − 32 · Σ sc · bsum, exact.
            let mm = hsum_i32(_mm256_madd_epi16(sc16, bsums(y)));
            *acc = k_fold_merged(*acc, d, y.d, hsum_i32(sumi) - 32 * mm);
        }
    }
    k_round(&acc, out);
}

/// `Q6_K`'s 16 signed sub-block scales (bytes 192..208) as i16 lanes, the lanes the
/// `bsums` pair with. SAFETY (caller): a whole `Q6_K` block at `blk`.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn q6_scales16(blk: *const u8) -> __m256i {
    // SAFETY: the block's 16 scale bytes (caller).
    _mm256_cvtepi8_epi16(unsafe { _mm_loadu_si128(blk.add(192) as *const __m128i) })
}

/// `Q6_K` half `n`'s unsigned 6-bit values (the `−32` is in `M`): vector `k` is weights
/// `128n + 32k..+32`. SAFETY (caller): a whole `Q6_K` block at `blk`, `n < 2`.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn q6_values(blk: *const u8, n: usize) -> [__m256i; 4] {
    let (m4, m2) = (_mm256_set1_epi8(0x0F), _mm256_set1_epi8(0x03));
    // SAFETY: ql reads [64n, 64n + 64) of 128, qh [32n, 32n + 32) of 64 (caller).
    let (l0, l1, h) = unsafe { (load32(blk.add(64 * n)), load32(blk.add(64 * n + 32)), load32(blk.add(128 + 32 * n))) };
    let hi2 = |h: __m256i| _mm256_slli_epi16::<4>(_mm256_and_si256(h, m2));
    [
        _mm256_or_si256(_mm256_and_si256(l0, m4), hi2(h)),
        _mm256_or_si256(_mm256_and_si256(l1, m4), hi2(_mm256_srli_epi16::<2>(h))),
        _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16::<4>(l0), m4), hi2(_mm256_srli_epi16::<4>(h))),
        _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16::<4>(l1), m4), hi2(_mm256_srli_epi16::<6>(h))),
    ]
}

/// `Q6_K` half `n`'s scales: vector `k` is [`scale_pair`] of sub-blocks `8n + 2k`, `+1`.
/// SAFETY (caller): a whole `Q6_K` block at `blk`, `n < 2`.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn q6_scale_pairs(blk: *const u8, n: usize) -> [__m256i; 4] {
    // SAFETY: scale bytes 192 + 8n + 2k + 1 < 208 (caller).
    let sc = |j: usize| unsafe { *blk.add(192 + j) as i8 };
    core::array::from_fn(|k| scale_pair(sc(8 * n + 2 * k), sc(8 * n + 2 * k + 1)))
}

/// `Σ_k scale_k · Σ q_k·y` of half `n` ([`q6_values`], [`q6_scale_pairs`]) in 8 exact i32
/// lanes: the 1-row tile and the decode pass (`super::decode_rows_k`) share it.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) fn q6_dot(q: &[__m256i; 4], s: &[__m256i; 4], y: &BlockQ8K, n: usize) -> __m256i {
    // SAFETY: 128n + 32k + 32 <= 256 for n < 2, k < 4.
    let p = |k: usize| dot_scaled(q[k], unsafe { act32(y, 128 * n + 32 * k) }, s[k]);
    _mm256_add_epi32(_mm256_add_epi32(p(0), p(1)), _mm256_add_epi32(p(2), p(3)))
}

/// `Q4_K` / `Q5_K` mins as the 16 i16 lanes the `bsums` pair with: lane `j` belongs to
/// 32-weight sub-block `j / 2`, so each min twice.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) fn q45_mins(mn: [u8; 8]) -> __m256i {
    _mm256_cvtepu8_epi16(_mm_shuffle_epi8(
        _mm_cvtsi64_si128(i64::from_le_bytes(mn)),
        _mm_setr_epi8(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7),
    ))
}

/// `Q4_K` / `Q5_K` group `g`'s unsigned values: weights `64g..+32` (`.0`) and
/// `64g + 32..+32` (`.1`). `HIGH` ORs in the fifth bits from `qh` (bit 2g of qh byte
/// `l` is weight `64g + l`'s, bit 2g+1 weight `64g + 32 + l`'s), shifted down 2 for the
/// next group. SAFETY (caller): 32 readable bytes at `qs + 32g`.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn q45_values<const HIGH: bool>(qs: *const u8, qh: &mut __m256i, g: usize) -> (__m256i, __m256i) {
    let m4 = _mm256_set1_epi8(0x0F);
    // SAFETY: the caller guarantees the 32 bytes.
    let bits = unsafe { load32(qs.add(32 * g)) };
    let mut lo = _mm256_and_si256(bits, m4);
    let mut hi = _mm256_and_si256(_mm256_srli_epi16::<4>(bits), m4);
    if HIGH {
        let one = _mm256_set1_epi8(1);
        lo = _mm256_or_si256(lo, _mm256_slli_epi16::<4>(_mm256_and_si256(*qh, one)));
        let h = _mm256_and_si256(_mm256_srli_epi16::<1>(*qh), one);
        hi = _mm256_or_si256(hi, _mm256_slli_epi16::<4>(h));
        *qh = _mm256_srli_epi16::<2>(*qh);
    }
    (lo, hi)
}

/// Group `g`'s two 32-weight scales as i16 broadcasts.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) fn q45_scales(sc: &[u8; 8], g: usize) -> (__m256i, __m256i) {
    (_mm256_set1_epi16(sc[2 * g] as i16), _mm256_set1_epi16(sc[2 * g + 1] as i16))
}

/// Group `g`'s `a_lo·Σ lo·y + a_hi·Σ hi·y` ([`q45_values`], [`q45_scales`]) in 8 exact
/// i32 lanes: the 1-row tile and the decode pass (`super::decode_rows_k`) share it.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) fn q45_dot(v: (__m256i, __m256i), s: (__m256i, __m256i), y: &BlockQ8K, g: usize) -> __m256i {
    // SAFETY: 64g + 64 <= 256 for g < 4.
    let (ql, qh) = unsafe { (act32(y, 64 * g), act32(y, 64 * g + 32)) };
    _mm256_add_epi32(dot_scaled(v.0, ql, s.0), dot_scaled(v.1, qh, s.1))
}
