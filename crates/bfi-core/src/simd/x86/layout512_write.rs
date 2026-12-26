//! AVX-512 writers of the interleaved 16-row groups (`crate::simd::layout`): the bytes of the
//! scalar `Layout::write`, which stays the reference. A model load runs them over every
//! weight, so they bound its time where the cores are few. The rows' columns meet as in the
//! repacks of ik_llama.cpp's `_r8` layout.
//!
//! [`steps`] turns 32 packed bytes of each row into the 8 steps they hold, row `r` in dword
//! `r`; the nibbles and high bits are then moved 64 codes at a time.

use core::arch::x86_64::*;

use super::repack512::{dwords, steps};
use crate::simd::layout::{GroupRows, LAYOUT_ROWS, Q4_K_CODES, Q4_K_MINS, Q4_K_SCALES, Q6_K_CODES, Q6_K_SCALES, Q6_K_STEP};
use bfi_gguf::{BLOCK_Q4_K_BYTES, BLOCK_Q6_K_BYTES};

/// Block `b` of every row, checked to lie inside it.
#[inline(always)]
fn blocks(rows: &GroupRows<'_>, b: usize, bytes: usize) -> [*const u8; LAYOUT_ROWS] {
    rows.map(|r| r[b * bytes..][..bytes].as_ptr())
}

/// `layout::put_six`: four 16-byte vectors of 6-bit values (the 128-bit lanes of `v`) into 48
/// bytes, the fourth's bits in the top two of the others.
#[inline]
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
fn put_six(v: __m512i, out: &mut [u8]) {
    let fourth = _mm512_shuffle_i64x2::<0xFF>(v, v);
    let bits = _mm512_srlv_epi32(fourth, _mm512_setr_epi32(0, 0, 0, 0, 2, 2, 2, 2, 4, 4, 4, 4, 0, 0, 0, 0));
    let top = _mm512_slli_epi32::<6>(_mm512_and_si512(bits, _mm512_set1_epi8(3)));
    let packed = _mm512_or_si512(v, top);
    let (low, high) = out[..48].split_at_mut(32);
    // SAFETY: 32 and 16 bytes, checked by the slice.
    unsafe {
        _mm256_storeu_si256(low.as_mut_ptr().cast(), _mm512_castsi512_si256(packed));
        _mm_storeu_si128(high.as_mut_ptr().cast(), _mm512_extracti32x4_epi32::<2>(packed));
    }
}

/// Byte `c` of dword `r` to byte `r` of 128-bit lane `c`.
#[inline]
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
fn columns(v: __m512i) -> __m512i {
    let by_byte = _mm512_broadcast_i32x4(_mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15));
    let by_lane = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    _mm512_permutexvar_epi32(by_lane, _mm512_shuffle_epi8(v, by_byte))
}

/// Bytes `at..at + 2` of every block in row order.
/// SAFETY (caller): 2 readable bytes there in each.
#[inline(always)]
unsafe fn halves(blk: &[*const u8; LAYOUT_ROWS], at: usize, out: &mut [u8]) {
    for (p, o) in blk.iter().zip(out.chunks_exact_mut(2)) {
        // SAFETY: the caller's.
        o.copy_from_slice(&unsafe { p.add(at).cast::<[u8; 2]>().read() });
    }
}

#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
pub(super) fn q4_k(rows: &GroupRows<'_>, b: usize, out: &mut [u8]) {
    let blk = blocks(rows, b, BLOCK_Q4_K_BYTES);
    let keep = |v, bits| _mm512_and_si512(v, _mm512_set1_epi8(bits));
    // SAFETY (whole block): every offset is inside the 144 bytes of each block.
    unsafe {
        halves(&blk, 0, &mut out[..2 * LAYOUT_ROWS]);
        halves(&blk, 2, &mut out[2 * LAYOUT_ROWS..Q4_K_SCALES]);
        // `unpack_scale_min_k4`: 6 bits of the first four, 4 + 2 bits of the others.
        let (sc, mn, rest) = (dwords(&blk, 4), dwords(&blk, 8), dwords(&blk, 12));
        let second = |low, first| _mm512_or_si512(keep(low, 15), keep(_mm512_srli_epi32::<2>(first), 0x30));
        let scales = [keep(sc, 63), second(rest, sc)];
        let mins = [keep(mn, 63), second(_mm512_srli_epi32::<4>(rest), mn)];
        for h in 0..2 {
            put_six(columns(scales[h]), &mut out[Q4_K_SCALES + 48 * h..]);
            put_six(mins[h], &mut out[Q4_K_MINS + 48 * h..]);
        }
        let low = _mm256_set1_epi8(15);
        for (g, out) in out[Q4_K_CODES..].chunks_exact_mut(512).enumerate() {
            // Weights 64g..64g + 32 are the low nibbles, the next 32 the high ones.
            let (first, second) = out.split_at_mut(256);
            let stores = first.chunks_exact_mut(32).zip(second.chunks_exact_mut(32));
            for (v, (o0, o1)) in steps(&blk, 16 + 32 * g).into_iter().zip(stores) {
                let (a, b) = (_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64::<1>(v));
                let lows = _mm256_or_si256(_mm256_and_si256(a, low), _mm256_slli_epi32::<4>(_mm256_and_si256(b, low)));
                let highs = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32::<4>(a), low), _mm256_andnot_si256(low, b));
                _mm256_storeu_si256(o0.as_mut_ptr().cast(), lows);
                _mm256_storeu_si256(o1.as_mut_ptr().cast(), highs);
            }
        }
    }
}

#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
pub(super) fn q6_k(rows: &GroupRows<'_>, b: usize, out: &mut [u8]) {
    let blk = blocks(rows, b, BLOCK_Q6_K_BYTES);
    let keep = |v, bits| _mm512_and_si512(v, _mm512_set1_epi8(bits));
    // SAFETY (whole block): every offset is inside the 210 bytes of each block, and a store is
    // checked by its slice.
    unsafe {
        halves(&blk, 208, &mut out[..Q6_K_SCALES]);
        for (c, o) in out[Q6_K_SCALES..Q6_K_CODES].chunks_exact_mut(64).enumerate() {
            _mm512_storeu_si512(o.as_mut_ptr().cast(), columns(dwords(&blk, 192 + 4 * c)));
        }
        for (half, out) in out[Q6_K_CODES..].chunks_exact_mut(32 * Q6_K_STEP).enumerate() {
            let low = [steps(&blk, 64 * half), steps(&blk, 64 * half + 32)];
            let high = steps(&blk, 128 + 32 * half);
            for (s, o) in out.chunks_exact_mut(Q6_K_STEP).enumerate() {
                let (k, i) = (s / 8, s % 8);
                let nibble = keep(_mm512_srl_epi32(low[k % 2][i], _mm_cvtsi32_si128(4 * (k as i32 / 2))), 15);
                let top = keep(_mm512_srl_epi32(high[i], _mm_cvtsi32_si128(2 * k as i32)), 3);
                put_six(_mm512_or_si512(nibble, _mm512_slli_epi32::<4>(top)), o);
            }
        }
    }
}
