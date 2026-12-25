//! Stored 16-row groups (`simd::layout`) straight into the `smmla` prefill groups
//! ([`super::mm_wide`]): the bytes the repack of their GGUF rows gives, without the rows.
//!
//! Both forms keep a few neighbouring columns of all 16 rows together, so nothing is
//! gathered: two stored steps (4 columns, one 32-bit lane a row) zip into the 8-column
//! chunks of two row pairs, and rows `r` and `r + 8`, which share a byte, part into the two
//! 8-row halves.

use core::arch::aarch64::*;

use super::i8mm_group::PAIRS;
use super::layout::{scales4, six, six_bit_codes};
use super::mm_wide::KBytes;
use crate::simd::layout::{self as fmt, Layout, LAYOUT_ROWS, Q4_K_CODES, Q4_K_MINS, Q4_K_SCALES, Q6_K_CODES, Q6_K_SCALES, Q6_K_STEP2, Q8_0_CODES};
use crate::simd::repack::{GROUP_BLOCK_BYTES, GROUP_ROWS, MM_CHUNK};
use bfi_gguf::{QK8_0, QK_K};

/// Vectors of one 32-bit lane per row.
const LANES: usize = LAYOUT_ROWS / 4;

/// `f(stored block, [its block in either 8-row half])` for every block of `group`, a half's
/// block `half_block` bytes. Panics unless `out` is exactly the two halves.
#[inline(always)]
fn each_block(layout: &Layout, group: &[u8], half_block: usize, out: &mut [u8], f: impl Fn(*const u8, [*mut u8; 2])) {
    let blocks = group.len() / layout.group_bytes();
    assert!(
        group.len() == blocks * layout.group_bytes() && out.len() == 2 * blocks * half_block,
        "expand: a group of {} B into {} B",
        group.len(),
        out.len()
    );
    let (a, b) = out.split_at_mut(blocks * half_block);
    for ((g, a), b) in group.chunks_exact(layout.group_bytes()).zip(a.chunks_exact_mut(half_block)).zip(b.chunks_exact_mut(half_block)) {
        f(g.as_ptr(), [a.as_mut_ptr(), b.as_mut_ptr()]);
    }
}

/// Two steps of rows `4i..4i + 4` as the `smmla` operands of row pairs `2i` and `2i + 1`.
#[inline(always)]
fn chunks(step0: uint8x16_t, step1: uint8x16_t) -> [uint8x16_t; 2] {
    // SAFETY: baseline NEON.
    unsafe {
        let (a, b) = (vreinterpretq_u32_u8(step0), vreinterpretq_u32_u8(step1));
        [vreinterpretq_u8_u32(vzip1q_u32(a, b)), vreinterpretq_u8_u32(vzip2q_u32(a, b))]
    }
}

/// Two vectors, one after the other. SAFETY (caller): 32 writable bytes at `p`.
#[inline(always)]
unsafe fn store2(p: *mut u8, v: [uint8x16_t; 2]) {
    // SAFETY: the caller's.
    unsafe {
        vst1q_u8(p, v[0]);
        vst1q_u8(p.add(16), v[1]);
    }
}

/// The 16 f16 at `p` as f32, eight at `at` of each half, negated with `NEG`.
/// SAFETY (caller): 32 readable bytes at `p`, 32 writable ones at `at` of both halves.
#[inline(always)]
unsafe fn row_scales<const NEG: bool>(p: *const u8, out: [*mut u8; 2], at: usize) {
    for i in 0..LANES {
        // SAFETY: the caller's.
        unsafe {
            let d = scales4(p.add(8 * i));
            vst1q_f32(out[i / 2].add(at + 16 * (i % 2)).cast(), if NEG { vnegq_f32(d) } else { d });
        }
    }
}

/// `tbl` indices that put rows `2q` and `2q + 1` of 16 bytes in the top byte of the i32
/// lanes `[a, a, a', a']` (255 gives 0).
static PAIR_SCALES: [[u8; 16]; LAYOUT_ROWS / 2] = {
    let mut t = [[255u8; 16]; LAYOUT_ROWS / 2];
    let mut lane = 0;
    while lane < 4 * t.len() {
        t[lane / 4][4 * (lane % 4) + 3] = (lane / 2) as u8;
        lane += 1;
    }
    t
};

/// Sub-block `j`'s 16 signed byte scales into [`KBytes::A`] of both halves.
/// SAFETY (caller): both halves hold a k block of more than `j` sub-blocks.
#[inline(always)]
unsafe fn pair_scales(a: uint8x16_t, j: usize, out: [*mut u8; 2]) {
    for (q, t) in PAIR_SCALES.iter().enumerate() {
        // SAFETY: the caller's; `t` is 16 bytes.
        unsafe {
            let v = vshrq_n_s32::<24>(vreinterpretq_s32_u8(vqtbl1q_u8(a, vld1q_u8(t.as_ptr()))));
            vst1q_s32(out[q / PAIRS].add(KBytes::A + (j * PAIRS + q % PAIRS) * 16).cast(), v);
        }
    }
}

pub(super) fn q8_0(group: &[u8], out: &mut [u8]) {
    each_block(&fmt::Q8_0, group, GROUP_BLOCK_BYTES, out, |g, out| {
        // SAFETY (whole block): `each_block` gives a whole stored block and a whole block of
        // each half; every offset below is inside them.
        unsafe {
            row_scales::<false>(g, out, 0);
            for c in 0..QK8_0 / MM_CHUNK {
                for i in 0..LANES {
                    let step = |s: usize| vld1q_u8(g.add(Q8_0_CODES + 4 * LAYOUT_ROWS * s + 16 * i));
                    store2(out[i / 2].add(4 * GROUP_ROWS + (c * PAIRS + 2 * (i % 2)) * 16), chunks(step(2 * c), step(2 * c + 1)));
                }
            }
        }
    });
}

pub(super) fn q4_k(group: &[u8], out: &mut [u8]) {
    const SUBS: usize = 8;
    each_block(&fmt::Q4_K, group, KBytes::len(SUBS), out, |g, out| {
        // SAFETY (whole block): as in `q8_0`.
        unsafe {
            row_scales::<false>(g, out, 0);
            row_scales::<true>(g.add(2 * LAYOUT_ROWS), out, KBytes::M);
            for h in 0..2 {
                for (j, a) in six(g.add(Q4_K_SCALES + 48 * h)).into_iter().enumerate() {
                    pair_scales(a, 4 * h + j, out);
                }
            }
            let (m0, m1) = (six(g.add(Q4_K_MINS)), six(g.add(Q4_K_MINS + 48)));
            for i in 0..LANES {
                store2(out[i / 2].add(KBytes::B + 32 * (i % 2)), chunks(m0[i], m1[i]));
            }
            let low = vdupq_n_u8(15);
            for c in 0..QK_K / MM_CHUNK {
                for i in 0..LANES / 2 {
                    let step = |s: usize| vld1q_u8(g.add(Q4_K_CODES + 4 * GROUP_ROWS * s + 16 * i));
                    let v = chunks(step(2 * c), step(2 * c + 1));
                    let at = KBytes::codes(SUBS) + (c * PAIRS + 2 * i) * 16;
                    store2(out[0].add(at), v.map(|v| vandq_u8(v, low)));
                    store2(out[1].add(at), v.map(|v| vshrq_n_u8::<4>(v)));
                }
            }
        }
    });
}

pub(super) fn q6_k(group: &[u8], out: &mut [u8]) {
    const SUBS: usize = 16;
    each_block(&fmt::Q6_K, group, KBytes::len(SUBS), out, |g, out| {
        // SAFETY (whole block): as in `q8_0`.
        unsafe {
            row_scales::<false>(g, out, 0);
            for j in 0..SUBS {
                pair_scales(vld1q_u8(g.add(Q6_K_SCALES + LAYOUT_ROWS * j)), j, out);
            }
            // The kernel reads the codes as `u − 32`.
            let zero = vdupq_n_u8(32);
            for c in 0..QK_K / MM_CHUNK {
                for i in 0..LANES / 2 {
                    let part = |p: usize| vld1q_u8(g.add(Q6_K_CODES + Q6_K_STEP2 * c + 32 * p + 16 * i));
                    let [e0, e1, o0, o1] = six_bit_codes(part(0), part(1), part(2)).map(|u| vsubq_u8(u, zero));
                    let at = KBytes::codes(SUBS) + (c * PAIRS + 2 * i) * 16;
                    store2(out[0].add(at), chunks(e0, o0));
                    store2(out[1].add(at), chunks(e1, o1));
                }
            }
        }
    });
}
