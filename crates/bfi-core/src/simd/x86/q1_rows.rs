//! AVX2 pass of the `Q1_0` decode kernel ([`crate::simd::q1_rows`]): eight rows · one
//! `Q8_0` activation row.
//!
//! Per row and 32-weight sub-block: broadcast the sub-block's 4 bit bytes, spread each
//! byte over 8 lanes (`vpshufb`), keep its own bit per lane (`and`, then `min(·, 1)`
//! gives a 0/1 byte), and `maddubs` the 0/1 bytes with the activations: 16 pair sums
//! of `S = Σ_set y`. The eight rows' pair sums then reduce in one `hadd` tree to the
//! rows' eight `S` (exact in i16: `|S| ≤ 32 · 128`), `Σ w·y = 2S − Σy` in i32, and one
//! `fma` per sub-block updates all eight row accumulators (lane `r` = row `r`).

use core::arch::x86_64::*;

use super::load32;
use crate::simd::act::BlockQ8_0;
use crate::simd::q1_rows::{drive, PASS_ROWS, SUBS};
use crate::simd::Q1_0_BLOCK_BYTES;

/// The table's `Q1_0` decode entry ([`crate::simd::q1_rows::RowsFn`]).
pub(super) fn rows_q1_0(rows: &[u8], xs: &[BlockQ8_0], out: &mut [f32]) {
    // SAFETY: this table is installed only after `available()` confirmed AVX2 + FMA +
    // F16C; `drive` hands `pass` rows of `xs.len() / SUBS` whole blocks and one sum per
    // activation block.
    drive(rows, xs, out, &|r, ysum, xs| unsafe { pass(r, ysum, xs) })
}

/// The 0/1 byte of each of the 32 weights at `bits` (4 bytes, LSB first) under the
/// activations `y`, as 16 i16 pair sums.
/// SAFETY (caller): 4 readable bytes at `bits`; AVX2 present.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn set_pairs(bits: *const u8, y: __m256i, spread: __m256i, bit: __m256i) -> __m256i {
    // SAFETY: the caller guarantees 4 bytes at `bits`.
    let b = _mm256_set1_epi32(unsafe { bits.cast::<i32>().read_unaligned() });
    let on = _mm256_min_epu8(_mm256_and_si256(_mm256_shuffle_epi8(b, spread), bit), _mm256_set1_epi8(1));
    _mm256_maddubs_epi16(on, y)
}

/// Block `b`'s eight f16 row scales, widened exactly (F16C).
/// SAFETY (caller): every row holds block `b`; F16C present.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn scales(rows: &[&[u8]; PASS_ROWS], b: usize) -> __m256 {
    let mut h = [0u16; PASS_ROWS];
    for (h, row) in h.iter_mut().zip(rows) {
        // SAFETY: the caller guarantees block `b` (its 2 scale bytes) is in every row.
        *h = unsafe { row.as_ptr().add(b * Q1_0_BLOCK_BYTES).cast::<u16>().read_unaligned() };
    }
    // SAFETY: `h` is 16 bytes.
    _mm256_cvtph_ps(unsafe { _mm_loadu_si128(h.as_ptr().cast()) })
}

/// SAFETY (caller): AVX2 + FMA + F16C present; each row is `xs.len() / SUBS` whole
/// blocks; `ysum.len() == xs.len()`.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn pass(rows: &[&[u8]; PASS_ROWS], ysum: &[i32], xs: &[BlockQ8_0]) -> [f32; PASS_ROWS] {
    let nb = xs.len() / SUBS;
    debug_assert!(ysum.len() == xs.len() && rows.iter().all(|r| r.len() == nb * Q1_0_BLOCK_BYTES));
    // Byte k of each 128-bit lane takes source byte 2·lane + k/8 (the 4 bytes are in
    // both lanes), then its own bit k % 8.
    let spread = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3,
        3, 3,
    );
    let bit = _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
    let ptr: [*const u8; PASS_ROWS] = core::array::from_fn(|r| rows[r].as_ptr());
    let mut acc = _mm256_setzero_ps();
    for b in 0..nb {
        // SAFETY: block `b` is in every row (caller).
        let dw = unsafe { scales(rows, b) };
        for s in 0..SUBS {
            let i = SUBS * b + s;
            // SAFETY: `i < xs.len() == ysum.len()`; each row's bit bytes `2 + 4s ..+4` of
            // block `b` are inside its block (caller).
            unsafe {
                let y = xs.get_unchecked(i);
                let ya = load32(y.qs.as_ptr().cast());
                let off = b * Q1_0_BLOCK_BYTES + 2 + 4 * s;
                // A macro, not a closure: the calls must inline with AVX2 on.
                macro_rules! p {
                    ($r:expr) => {
                        set_pairs(ptr[$r].add(off), ya, spread, bit)
                    };
                }
                let h0 = _mm256_hadd_epi16(_mm256_hadd_epi16(p!(0), p!(1)), _mm256_hadd_epi16(p!(2), p!(3)));
                let h1 = _mm256_hadd_epi16(_mm256_hadd_epi16(p!(4), p!(5)), _mm256_hadd_epi16(p!(6), p!(7)));
                // Each 128-bit lane holds rows 0..8's half sums in order; add the halves.
                let h = _mm256_hadd_epi16(h0, h1);
                let set = _mm256_cvtepi16_epi32(_mm_add_epi16(_mm256_castsi256_si128(h), _mm256_extracti128_si256::<1>(h)));
                let v = _mm256_sub_epi32(_mm256_slli_epi32::<1>(set), _mm256_set1_epi32(*ysum.get_unchecked(i)));
                let scale = _mm256_mul_ps(dw, _mm256_set1_ps(y.d));
                acc = _mm256_fmadd_ps(scale, _mm256_cvtepi32_ps(v), acc);
            }
        }
    }
    let mut out = [0.0f32; PASS_ROWS];
    // SAFETY: `out` is 8 floats.
    unsafe { _mm256_storeu_ps(out.as_mut_ptr(), acc) };
    out
}
