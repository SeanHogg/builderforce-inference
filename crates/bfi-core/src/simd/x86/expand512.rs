//! Stored 16-row groups (`simd::layout`) straight into the prefill groups of
//! [`super::vnni_wide`]: the bytes [`super::repack512`] makes of their GGUF rows, without the
//! rows. Both forms keep 4 columns of 16 rows in one 64-byte step, so nothing moves between
//! rows; the packed codes only part into bytes.

use core::arch::x86_64::*;

use super::layout512::{scales16, six, six_joined};
use super::load32;
use super::repack512::{byte, put, put_d_dmin, put_sub32, put_subs16, K_BYTES, Q8_BYTES};
use crate::simd::layout::{self as fmt, Layout, LAYOUT_ROWS, Q4_K_CODES, Q4_K_MINS, Q4_K_SCALES, Q6_K_CODES, Q6_K_SCALES, Q6_K_STEP, Q8_0_CODES};
use crate::simd::repack::{k_m, k_q};
use crate::simd::wide::{expand_blocks, WIDE_ROWS};
use bfi_gguf::{QK8_0, QK_K};

/// `f(stored block, group block)` for every block of `group`.
#[inline(always)]
fn each_block(layout: &Layout, group: &[u8], out_block: usize, out: &mut [u8], f: impl Fn(*const u8, &mut [u8])) {
    expand_blocks(layout, group, out_block, out);
    static AT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let at = *AT.get_or_init(|| std::env::var("BFI_EXPAND").map_or(0, |v| v.parse().unwrap()));
    for (g, o) in group.chunks_exact(layout.group_bytes()).zip(out.chunks_exact_mut(out_block)) {
        if at > 0 {
            for l in (0..g.len()).step_by(64) {
                crate::simd::ahead::prefetch_line(g.as_ptr().wrapping_add(at + l));
            }
        }
        f(g.as_ptr(), o);
    }
}

#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
pub(super) fn q8_0(group: &[u8], out: &mut [u8]) {
    let top = _mm512_set1_epi8(i8::MIN);
    each_block(&fmt::Q8_0, group, Q8_BYTES, out, |g, o| {
        // SAFETY (whole block): `g` is a whole stored block, and every offset is inside it.
        unsafe {
            put(o, 0, _mm512_castps_si512(scales16(g)));
            for s in 0..QK8_0 / 4 {
                let w = _mm512_loadu_si512(g.add(Q8_0_CODES + 64 * s).cast());
                put(o, 4 * WIDE_ROWS + 64 * s, _mm512_xor_si512(w, top));
            }
        }
    });
}

#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
pub(super) fn q4_k(group: &[u8], out: &mut [u8]) {
    let low = _mm512_set1_epi8(15);
    each_block(&fmt::Q4_K, group, K_BYTES, out, |g, o| {
        // SAFETY (whole block): as in `q8_0`.
        unsafe {
            put_d_dmin(o, scales16(g), scales16(g.add(2 * LAYOUT_ROWS)));
            for h in 0..2 {
                let (scales, mins) = (six(g.add(Q4_K_SCALES + 48 * h)), six_joined(g.add(Q4_K_MINS + 48 * h)));
                for (j, a) in scales.into_iter().enumerate() {
                    put_sub32(o, 4 * h + j, _mm512_cvtepu8_epi32(a), byte(mins, j));
                }
            }
            // Rows 0..8 are the low nibbles of a step's 32 bytes, rows 8..16 the high ones.
            for s in 0..QK_K / 4 {
                let v = load32(g.add(Q4_K_CODES + 32 * s));
                let both = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(v), _mm256_srli_epi16::<4>(v));
                put(o, k_q(WIDE_ROWS) + 64 * s, _mm512_and_si512(both, low));
            }
        }
    });
}

#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
pub(super) fn q6_k(group: &[u8], out: &mut [u8]) {
    each_block(&fmt::Q6_K, group, K_BYTES, out, |g, o| {
        // SAFETY (whole block): as in `q8_0`.
        unsafe {
            let d = _mm512_castps_si512(scales16(g));
            put(o, 0, d);
            put(o, k_m(WIDE_ROWS), d);
            let scale = |j: usize| _mm512_cvtepi8_epi32(_mm_loadu_si128(g.add(Q6_K_SCALES + LAYOUT_ROWS * j).cast()));
            for p in 0..8 {
                put_subs16(o, p, scale(2 * p), scale(2 * p + 1));
            }
            for s in 0..QK_K / 4 {
                put(o, k_q(WIDE_ROWS) + 64 * s, six_joined(g.add(Q6_K_CODES + Q6_K_STEP * s)));
            }
        }
    });
}
