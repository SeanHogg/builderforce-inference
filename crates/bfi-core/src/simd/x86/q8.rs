//! AVX2 integer tiles over `Q8_0` activations for every "scale × small code" weight
//! format: `Q8_0`, `Q1_0`, `PQ2_0` and `PTQ1_0` ([`Codes`]).
//!
//! Every (row, token) accumulates, per 32-weight sub-block in order, one f32
//! `acc = fma(d_w · d_y, Σ w·y, acc)` with the exact i32 sum `Σ w·y` — these 1-row
//! tiles and the 8-row group kernel over repacked rows (`super::group`) both, so their
//! results are bit-identical. The byte dot is ggml's `|w| · sign(y, w)` through
//! `maddubs` then `madd` (`mul_sum_i8_pairs_float`, `ggml_vec_dot_q8_0_q8_0`, AVX2,
//! `ggml-cpu/arch/x86/quants.c`). Each format only decodes its block into 32-byte code
//! vectors; the dot loop is shared.
//!
//! Ported from ggml (MIT); the full copyright and permission notices, with the warranty
//! disclaimer, are in `THIRD_PARTY_NOTICES` at the repository root.

use core::arch::x86_64::*;

use super::{f16_at, load32};
use crate::simd::act::BlockQ8_0;
use crate::simd::tile::kernel_blocks;

use bfi_gguf::{
    BLOCK_PQ2_0_BYTES, BLOCK_PTQ1_0_BYTES, BLOCK_Q1_0_BYTES, BLOCK_Q8_0_BYTES, QK8_0,
};

/// Sub-blocks of 32 codes in the largest block (128 weights).
const MAX_SUBS: usize = 4;

/// A weight format whose block is a scale and 32-weight groups of signed byte codes.
pub(super) trait Codes {
    const BLOCK_BYTES: usize;
    /// 32-weight sub-blocks per block (one `Q8_0` activation block each).
    const SUBS: usize;
    /// The block's scale; its codes in `w[..SUBS]`, natural weight order.
    /// SAFETY (caller): AVX2 + FMA + F16C are present.
    unsafe fn decode(blk: &[u8], w: &mut [__m256i; MAX_SUBS]) -> f32;
}

/// The exact `Σ |w| · sy` of 32 byte pairs (`sy` = `y` with `w`'s signs).
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) fn dot32(abs_w: __m256i, sy: __m256i) -> i32 {
    hsum_i32(pair_sums(abs_w, sy))
}

/// [`dot32`]'s eight i32 lane sums before the horizontal sum: the integer ops the 1-row
/// tile and the decode pass (`super::decode_rows`) share, so both get the same i32.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) fn pair_sums(abs_w: __m256i, sy: __m256i) -> __m256i {
    _mm256_madd_epi16(_mm256_maddubs_epi16(abs_w, sy), _mm256_set1_epi16(1))
}

/// The sum of 8 i32 lanes.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) fn hsum_i32(p: __m256i) -> i32 {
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

/// The tile every [`Codes`] format runs: decode each block once, dot it per token.
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) fn codes_tile<C: Codes, const T: usize>(
    row: &[u8],
    xs: &[BlockQ8_0],
    stride: usize,
    out: &mut [f32],
) {
    let nb = kernel_blocks("tile", row, C::BLOCK_BYTES, C::SUBS, xs, stride, T);
    let mut acc = [0.0f32; T];
    let mut w = [_mm256_setzero_si256(); MAX_SUBS];
    for b in 0..nb {
        // SAFETY: AVX2 + FMA + F16C are enabled here.
        let dw = unsafe { C::decode(&row[b * C::BLOCK_BYTES..(b + 1) * C::BLOCK_BYTES], &mut w) };
        for (s, &ws) in w.iter().enumerate().take(C::SUBS) {
            let abs_w = _mm256_sign_epi8(ws, ws);
            for (t, acc) in acc.iter_mut().enumerate() {
                let y = &xs[t * stride + C::SUBS * b + s];
                let v = dot32(abs_w, _mm256_sign_epi8(act32(y), ws));
                *acc = (dw * y.d).mul_add(v as f32, *acc);
            }
        }
    }
    out.copy_from_slice(&acc);
}

pub(super) struct Q8_0;
impl Codes for Q8_0 {
    const BLOCK_BYTES: usize = BLOCK_Q8_0_BYTES;
    const SUBS: usize = 1;
    #[inline(always)]
    unsafe fn decode(blk: &[u8], w: &mut [__m256i; MAX_SUBS]) -> f32 {
        // SAFETY: the block's 32 `qs` bytes follow its 2-byte scale; AVX2 per caller.
        unsafe {
            w[0] = load32(blk.as_ptr().add(2));
            f16_at(blk, 0)
        }
    }
}

/// The 32 bits `bits` (LSB first) one per byte, in place: byte `k` is nonzero exactly
/// when bit `k` is set. The 1-row tile ([`q1_signs`]) and the decode pass
/// (`super::decode_rows`) both expand `Q1_0` bits through it.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) fn q1_lane_bits(bits: u32) -> __m256i {
    // Byte k of lane-half h holds source byte 2h + k/8 (`_mm256_shuffle_epi8` works per
    // 128-bit lane, and both lanes hold all four bytes).
    let spread = _mm256_shuffle_epi8(
        _mm256_set1_epi32(bits as i32),
        _mm256_setr_epi8(
            0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3,
            3, 3, 3,
        ),
    );
    _mm256_and_si256(spread, _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64))
}

/// The 32 sign bits `bits` (LSB first) as bytes: `+1` where set, `-1` where clear.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn q1_signs(bits: u32) -> __m256i {
    let clear = _mm256_cmpeq_epi8(q1_lane_bits(bits), _mm256_setzero_si256());
    _mm256_or_si256(clear, _mm256_set1_epi8(1))
}

pub(super) struct Q1_0;
impl Codes for Q1_0 {
    const BLOCK_BYTES: usize = BLOCK_Q1_0_BYTES;
    const SUBS: usize = bfi_gguf::QK1_0 / QK8_0;
    #[inline(always)]
    unsafe fn decode(blk: &[u8], w: &mut [__m256i; MAX_SUBS]) -> f32 {
        for (s, w) in w.iter_mut().enumerate() {
            let o = 2 + 4 * s;
            let bits = u32::from_le_bytes([blk[o], blk[o + 1], blk[o + 2], blk[o + 3]]);
            // SAFETY: AVX2 per caller.
            *w = unsafe { q1_signs(bits) };
        }
        // SAFETY: AVX2 + F16C per caller.
        unsafe { f16_at(blk, 0) }
    }
}

/// 8 bytes of 2-bit codes (LSB first) as 32 bytes `code − 1`.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn pq2_codes(bytes: u64) -> __m256i {
    // Lane m holds byte m; OR-ing it shifted by 6, 12 and 18 puts bits 2k..2k+1 at the
    // bottom of byte k, so masking each byte to 2 bits leaves the four codes in order.
    let b = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(bytes as i64));
    let x = _mm256_or_si256(
        _mm256_or_si256(b, _mm256_slli_epi32::<6>(b)),
        _mm256_or_si256(_mm256_slli_epi32::<12>(b), _mm256_slli_epi32::<18>(b)),
    );
    _mm256_sub_epi8(_mm256_and_si256(x, _mm256_set1_epi8(3)), _mm256_set1_epi8(1))
}

pub(super) struct Pq2_0;
impl Codes for Pq2_0 {
    const BLOCK_BYTES: usize = BLOCK_PQ2_0_BYTES;
    const SUBS: usize = bfi_gguf::QK_PQ2_0 / QK8_0;
    #[inline(always)]
    unsafe fn decode(blk: &[u8], w: &mut [__m256i; MAX_SUBS]) -> f32 {
        for (s, w) in w.iter_mut().enumerate() {
            let q: [u8; 8] = blk[2 + 8 * s..10 + 8 * s].try_into().expect("8 bytes");
            // SAFETY: AVX2 per caller.
            *w = unsafe { pq2_codes(u64::from_le_bytes(q)) };
        }
        // SAFETY: AVX2 + F16C per caller.
        unsafe { f16_at(blk, 0) }
    }
}

/// `trit(x, n) − 1` for 16 bytes `x` (as u16 lanes): ((x·3ⁿ mod 256)·3) >> 8, minus 1.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn trits16(x: __m256i, pow3: i16) -> __m128i {
    let wrapped = _mm256_and_si256(_mm256_mullo_epi16(x, _mm256_set1_epi16(pow3)), _mm256_set1_epi16(0xFF));
    let t = _mm256_srli_epi16::<8>(_mm256_mullo_epi16(wrapped, _mm256_set1_epi16(3)));
    let packed = _mm_packus_epi16(_mm256_castsi256_si128(t), _mm256_extracti128_si256::<1>(t));
    _mm_sub_epi8(packed, _mm_set1_epi8(1))
}

pub(super) struct Ptq1_0;
impl Codes for Ptq1_0 {
    const BLOCK_BYTES: usize = BLOCK_PTQ1_0_BYTES;
    const SUBS: usize = bfi_gguf::QK_PTQ1_0 / QK8_0;
    #[inline(always)]
    unsafe fn decode(blk: &[u8], w: &mut [__m256i; MAX_SUBS]) -> f32 {
        const POW3: [i16; 5] = [1, 3, 9, 27, 81];
        // Weights 16n..16n+16 are trit n of qs[0..16]; 80 + 8n.. are trit n of qs[16..24];
        // 120 + 2n.. are trit n of qh[0..2] (the fork's stage order, `bfi_gguf::ptq1_0`).
        let mut c = [0i8; 128];
        // SAFETY: AVX2 per caller; every load / store below is within `blk` / `c`.
        unsafe {
            let a = _mm256_cvtepu8_epi16(_mm_loadu_si128(blk.as_ptr() as *const __m128i));
            let mut lo8 = [0u8; 16];
            lo8[..8].copy_from_slice(&blk[16..24]);
            let b = _mm256_cvtepu8_epi16(_mm_loadu_si128(lo8.as_ptr() as *const __m128i));
            for (n, &p) in POW3.iter().enumerate() {
                _mm_storeu_si128(c.as_mut_ptr().add(16 * n) as *mut __m128i, trits16(a, p));
                let t = trits16(b, p);
                _mm_storel_epi64(c.as_mut_ptr().add(80 + 8 * n) as *mut __m128i, t);
            }
        }
        let mut qh = [0u8; 16];
        qh[..2].copy_from_slice(&blk[24..26]);
        // SAFETY: AVX2 per caller; `qh` is 16 bytes.
        let h = unsafe { _mm256_cvtepu8_epi16(_mm_loadu_si128(qh.as_ptr() as *const __m128i)) };
        for (n, &p) in POW3[..4].iter().enumerate() {
            // SAFETY: AVX2 per caller.
            let t = unsafe { trits16(h, p) };
            let pair = (_mm_cvtsi128_si32(t) as u32).to_le_bytes();
            c[120 + 2 * n] = pair[0] as i8;
            c[121 + 2 * n] = pair[1] as i8;
        }
        for (s, w) in w.iter_mut().enumerate() {
            // SAFETY: `c` holds 4 × 32 bytes; AVX2 per caller.
            *w = unsafe { load32(c.as_ptr().add(32 * s) as *const u8) };
        }
        // SAFETY: AVX2 + F16C per caller.
        unsafe { f16_at(blk, 26) }
    }
}
