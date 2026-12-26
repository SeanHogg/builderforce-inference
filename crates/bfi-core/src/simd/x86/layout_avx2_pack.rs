//! Interleaved 16-row groups (`crate::simd::layout`) on AVX2, written and read back:
//!
//! - [`write_q4_k`], [`write_q6_k`]: the bytes of the scalar `Layout::write`, which stays the
//!   reference. A model load runs them over every weight.
//! - [`expand_q4_k`], [`expand_q6_k`]: a stored group into the two 8-row prefill groups
//!   (`crate::simd::repack`) of its rows 0..8 and 8..16, without the rows in between.
//!
//! Both keep a row in one 32-bit lane; 8 dwords of 8 rows are transposed ([`steps`]), and
//! nibbles and high bits then move 32 codes at a time.

use core::arch::x86_64::*;

use super::layout_avx2::{load16, pairs, scales, six_pairs, Rows16};
use super::load32;
use crate::simd::layout::{
    self as fmt, q4_k_head, q6_k_head, GroupRows, Layout, LAYOUT_ROWS, Q4_K_CODES, Q4_K_MINS, Q4_K_SCALES, Q6_K_CODES, Q6_K_SCALES, Q6_K_STEP,
};
use crate::simd::repack::{GROUP_ROWS, K_A, K_B, K_D, K_GROUP_BYTES, K_M, K_Q};
use crate::simd::wide::expand_blocks;
use bfi_gguf::{BLOCK_Q4_K_BYTES, BLOCK_Q6_K_BYTES, QK_K};

/// Store `v` at byte `at` of `o`.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn put(o: &mut [u8], at: usize, v: __m256i) {
    // SAFETY: the 32 bytes are checked by the slice.
    unsafe { _mm256_storeu_si256(o[at..at + 32].as_mut_ptr().cast(), v) }
}

/// Bytes `at..at + 32` of 8 rows' block `b` as 8 steps: dword `r` of step `k` is row `r`'s
/// dword `k`. The slices check the bytes.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn steps(rows: &[&[u8]], at: usize) -> [__m256i; 8] {
    // SAFETY: 32 bytes, checked by the slice.
    let v: [__m256i; 8] = core::array::from_fn(|r| unsafe { load32(rows[r][at..at + 32].as_ptr()) });
    let p: [__m256i; 8] = core::array::from_fn(|i| {
        let (a, b) = (v[i / 2 * 2], v[i / 2 * 2 + 1]);
        if i % 2 == 0 { _mm256_unpacklo_epi32(a, b) } else { _mm256_unpackhi_epi32(a, b) }
    });
    // `q[4h + c]`: rows 4h..4h + 4, dword c in the low lane and c + 4 in the high one.
    let q: [__m256i; 8] = core::array::from_fn(|i| {
        let (h, c) = (i / 4 * 4, i % 4);
        let (a, b) = (p[h + c / 2], p[h + 2 + c / 2]);
        if c % 2 == 0 { _mm256_unpacklo_epi64(a, b) } else { _mm256_unpackhi_epi64(a, b) }
    });
    core::array::from_fn(|k| {
        let (a, b) = (q[k % 4], q[4 + k % 4]);
        if k < 4 { _mm256_permute2x128_si256::<0x20>(a, b) } else { _mm256_permute2x128_si256::<0x31>(a, b) }
    })
}

/// [`steps`] of rows 0..8 beside those of rows 8..16.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn steps16(rows: &GroupRows<'_>, at: usize) -> [Rows16; 8] {
    let (a, b) = (steps(&rows[..GROUP_ROWS], at), steps(&rows[GROUP_ROWS..], at));
    core::array::from_fn(|k| [a[k], b[k]])
}

/// Every byte's bits `at..`, those of `mask`.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn bits(v: Rows16, at: usize, mask: i8) -> Rows16 {
    v.map(|v| _mm256_and_si256(_mm256_srl_epi16(v, _mm_cvtsi32_si128(at as i32)), _mm256_set1_epi8(mask)))
}

#[target_feature(enable = "avx2,fma,f16c")]
pub(super) fn write_q4_k(rows: &GroupRows<'_>, b: usize, out: &mut [u8]) {
    q4_k_head(rows, b, out);
    let out = &mut out[Q4_K_CODES..];
    for g in 0..4 {
        // Weights 64g..64g + 32 are the low nibbles, the next 32 the high ones.
        for (k, v) in steps16(rows, b * BLOCK_Q4_K_BYTES + 16 + 32 * g).into_iter().enumerate() {
            for hi in 0..2 {
                let [first, second] = bits(v, 4 * hi, 15);
                put(out, 32 * (16 * g + 8 * hi + k), _mm256_or_si256(first, _mm256_slli_epi16::<4>(second)));
            }
        }
    }
}

/// `layout::put_six` of the four 16-byte halves of `v`, at the start of `out`.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn put_six(v: Rows16, out: &mut [u8]) {
    let (third, fourth) = (_mm256_castsi256_si128(v[1]), _mm256_permute4x64_epi64::<0b11_10_11_10>(v[1]));
    let two = _mm256_set1_epi8(3);
    let tops = _mm256_and_si256(_mm256_srlv_epi32(fourth, _mm256_setr_epi32(0, 0, 0, 0, 2, 2, 2, 2)), two);
    let top = _mm_and_si128(_mm_srli_epi16::<4>(_mm256_castsi256_si128(fourth)), _mm256_castsi256_si128(two));
    put(out, 0, _mm256_or_si256(v[0], _mm256_slli_epi16::<6>(tops)));
    // SAFETY: 16 bytes, checked by the slice.
    unsafe { _mm_storeu_si128(out[32..48].as_mut_ptr().cast(), _mm_or_si128(third, _mm_slli_epi16::<6>(top))) }
}

#[target_feature(enable = "avx2,fma,f16c")]
pub(super) fn write_q6_k(rows: &GroupRows<'_>, b: usize, out: &mut [u8]) {
    q6_k_head(rows, b, out);
    let base = b * BLOCK_Q6_K_BYTES;
    for (half, out) in out[Q6_K_CODES..].chunks_exact_mut(32 * Q6_K_STEP).enumerate() {
        let low = [steps16(rows, base + 64 * half), steps16(rows, base + 64 * half + 32)];
        let high = steps16(rows, base + 128 + 32 * half);
        for (s, o) in out.chunks_exact_mut(Q6_K_STEP).enumerate() {
            let (k, i) = (s / 8, s % 8);
            let (nibble, top) = (bits(low[k % 2][i], 4 * (k / 2), 15), bits(high[i], 2 * k, 3));
            put_six(core::array::from_fn(|r| _mm256_or_si256(nibble[r], _mm256_slli_epi16::<4>(top[r]))), o);
        }
    }
}

/// `f(stored block, its blocks in the groups of rows 0..8 and 8..16)` for every block.
#[inline(always)]
fn each_block(layout: &Layout, group: &[u8], out: &mut [u8], f: impl Fn(*const u8, [&mut [u8]; 2])) {
    let blocks = expand_blocks(layout, group, 2 * K_GROUP_BYTES, out);
    let (first, second) = out.split_at_mut(blocks * K_GROUP_BYTES);
    let halves = first.chunks_exact_mut(K_GROUP_BYTES).zip(second.chunks_exact_mut(K_GROUP_BYTES));
    for (g, (a, b)) in group.chunks_exact(layout.group_bytes()).zip(halves) {
        f(g.as_ptr(), [a, b]);
    }
}

/// `v[0]` and `v[1]` at byte `at` of the two group blocks.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn put_both(o: &mut [&mut [u8]; 2], at: usize, v: Rows16) {
    for (o, v) in o.iter_mut().zip(v) {
        put(o, at, v);
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
pub(super) fn expand_q4_k(group: &[u8], out: &mut [u8]) {
    each_block(&fmt::Q4_K, group, out, |g, mut o| {
        // SAFETY (whole block): `g` is a whole stored block, and every offset is inside it.
        unsafe {
            put_both(&mut o, K_D, scales(g).map(|v| _mm256_castps_si256(v)));
            let sign = _mm256_set1_ps(-0.0);
            put_both(&mut o, K_M, scales(g.add(2 * LAYOUT_ROWS)).map(|v| _mm256_castps_si256(_mm256_xor_ps(v, sign))));
            for h in 0..2 {
                let (sc, mn) = (six_pairs(g.add(Q4_K_SCALES + 48 * h)), six_pairs(g.add(Q4_K_MINS + 48 * h)));
                for j in 0..4 {
                    let s = if j % 2 == 0 { _mm256_castsi256_si128(sc[j / 2]) } else { _mm256_extracti128_si256::<1>(sc[j / 2]) };
                    let (at, a) = (4 * h + j, pairs(s, s));
                    put_both(&mut o, K_A + 64 * at, a);
                    put_both(&mut o, K_A + 64 * at + 32, a);
                    // Byte `j` of each lane, in both of its i16 halves.
                    let byte = _mm256_set1_epi32(0xFF);
                    let m = mn.map(|m| _mm256_and_si256(_mm256_srl_epi32(m, _mm_cvtsi32_si128(8 * j as i32)), byte));
                    put_both(&mut o, K_B + 32 * at, m.map(|m| _mm256_or_si256(m, _mm256_slli_epi32::<16>(m))));
                }
            }
            for s in 0..QK_K / 4 {
                let v = load32(g.add(Q4_K_CODES + 32 * s));
                put_both(&mut o, K_Q + 32 * s, [bits([v; 2], 0, 15)[0], bits([v; 2], 4, 15)[0]]);
            }
        }
    });
}

#[target_feature(enable = "avx2,fma,f16c")]
pub(super) fn expand_q6_k(group: &[u8], out: &mut [u8]) {
    each_block(&fmt::Q6_K, group, out, |g, mut o| {
        // SAFETY (whole block): as in `expand_q4_k`.
        unsafe {
            let d = scales(g).map(|v| _mm256_castps_si256(v));
            put_both(&mut o, K_D, d);
            put_both(&mut o, K_M, d);
            for p in 0..8 {
                let a = [0, 16].map(|at| load16(g.add(Q6_K_SCALES + 32 * p + at)));
                put_both(&mut o, K_A + 64 * p, pairs(a[0], a[0]));
                put_both(&mut o, K_A + 64 * p + 32, pairs(a[1], a[1]));
                let offset = pairs(a[0], a[1]).map(|a| _mm256_sub_epi16(_mm256_setzero_si256(), _mm256_slli_epi16::<5>(a)));
                put_both(&mut o, K_B + 32 * p, offset);
            }
            for s in 0..QK_K / 4 {
                put_both(&mut o, K_Q + 32 * s, six_pairs(g.add(Q6_K_CODES + Q6_K_STEP * s)));
            }
        }
    });
}
