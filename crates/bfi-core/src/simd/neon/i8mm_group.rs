//! The q8 prefill group kernel on `smmla` (`FEAT_I8MM`): 8 repacked weight rows × `T`
//! tokens, TWO tokens per `smmla`, over the q8 **mm** layout
//! (`simd::repack::repack_*_mm`: per 8-byte chunk `c` and row pair `p`, 16 bytes
//! `[row 2p chunk c, row 2p+1 chunk c]`).
//!
//! `smmla Vd.4s, Vn.16b, Vm.16b` adds the 2×2 int32 product `d[2i + j] += Σ_k n[8i + k]
//! · m[8j + k]` (see `super::i8mm`). With `Vn` a row pair's chunk and `Vm` = `[token t
//! chunk c, token t+1 chunk c]`, every one of `smmla`'s 32 multiply-adds is useful (one
//! token alone would waste half on a duplicated column, so decode stays on `sdot`): a block takes 16
//! `smmla` per token pair where the `sdot` group kernel takes 32 `sdot`.
//!
//! Bits: after the four chunks, lane `2i + j` of pair `p` is row `2p + i`'s exact `Σ w·y`
//! with token `t + j` (integers, no rounding), the same i32 the `sdot` / `vmull` group
//! kernels form. `uzp1` / `uzp2` put rows 0..4 / 4..8 of each token in lane order, and the
//! fold is the q8 group kernel's own, `acc = fma(d_w · d_y, Σ, acc)` per lane, in block
//! order. So every output equals `super::group::q8_group`'s (and the 1-row tile's) bit
//! for bit. An odd last token is paired with itself and its duplicate column dropped.

use core::arch::aarch64::*;

use super::i8mm::smmla;
use super::q8::ld;
use crate::simd::act::BlockQ8_0;
use crate::simd::repack::{GROUP_BLOCK_BYTES, GROUP_ROWS, MM_CHUNK};
use crate::simd::tile::kernel_blocks;

/// Row pairs per group.
const PAIRS: usize = GROUP_ROWS / 2;
/// 8-byte chunks per 32-weight block.
const CHUNKS: usize = crate::simd::repack::GROUP_ELEMS / MM_CHUNK;

/// `lo = fma(d_lo · d_y, Σ_lo, lo)`, `hi` likewise: the q8 group kernel's fold.
#[inline(always)]
fn fold(acc: (&mut float32x4_t, &mut float32x4_t), d: (float32x4_t, float32x4_t), dy: f32, s: (int32x4_t, int32x4_t)) {
    // SAFETY: baseline NEON.
    unsafe {
        let yd = vdupq_n_f32(dy);
        *acc.0 = vfmaq_f32(*acc.0, vmulq_f32(d.0, yd), vcvtq_f32_s32(s.0));
        *acc.1 = vfmaq_f32(*acc.1, vmulq_f32(d.1, yd), vcvtq_f32_s32(s.1));
    }
}

/// The q8 group over the mm layout: `out[t][r]` = row `r` · token `t`, as
/// `super::group::q8_group` gives it over the step layout.
/// SAFETY (caller): the CPU has `i8mm` (the table holding the entry is installed only
/// after it was detected); every slice bound is checked here.
#[target_feature(enable = "i8mm")]
pub(super) unsafe fn q8_group_mm<const T: usize>(
    packed: &[u8],
    xs: &[BlockQ8_0],
    stride: usize,
    out: &mut [[f32; GROUP_ROWS]],
) {
    let nb = kernel_blocks("group", packed, GROUP_BLOCK_BYTES, 1, xs, stride, T);
    let (mut lo, mut hi) = ([vdupq_n_f32(0.0); T], [vdupq_n_f32(0.0); T]);
    // SAFETY (whole body): every offset is inside its 288-byte group block (the 8 f32
    // scales, then 16 operands of 16 bytes) or its token's 32-byte activation block;
    // `i8mm` is enabled for this function.
    unsafe {
        for b in 0..nb {
            let p = packed[b * GROUP_BLOCK_BYTES..].as_ptr();
            // The group block starts with its 8 f32 scales (rows 0..4, 4..8).
            let d = (vld1q_f32(p.cast::<f32>()), vld1q_f32(p.add(16).cast::<f32>()));
            let w = |c: usize, q: usize| ld(p.add(GROUP_ROWS * 4 + (c * PAIRS + q) * 2 * MM_CHUNK).cast::<i8>());
            let mut t = 0;
            while t < T {
                let t1 = if t + 1 < T { t + 1 } else { t };
                // Token t's and t1's 32 bytes as four 8-byte chunks each; column chunk c =
                // `[t chunk c, t1 chunk c]` (`zip1/zip2.2d` of the two 16-byte halves).
                let ya = xs[t * stride + b].qs.as_ptr().cast::<i64>();
                let yb = xs[t1 * stride + b].qs.as_ptr().cast::<i64>();
                let (a0, a1, b0, b1) = (vld1q_s64(ya), vld1q_s64(ya.add(2)), vld1q_s64(yb), vld1q_s64(yb.add(2)));
                let m = [vzip1q_s64(a0, b0), vzip2q_s64(a0, b0), vzip1q_s64(a1, b1), vzip2q_s64(a1, b1)].map(|v| vreinterpretq_s8_s64(v));
                let mut s = [vdupq_n_s32(0); PAIRS];
                for (c, &mc) in m.iter().enumerate().take(CHUNKS) {
                    for (q, sq) in s.iter_mut().enumerate() {
                        *sq = smmla(*sq, w(c, q), mc);
                    }
                }
                // Pair q lanes: [r2q·t, r2q·t1, r2q+1·t, r2q+1·t1].
                let first = (vuzp1q_s32(s[0], s[1]), vuzp1q_s32(s[2], s[3]));
                fold((&mut lo[t], &mut hi[t]), d, xs[t * stride + b].d, first);
                if t1 != t {
                    let second = (vuzp2q_s32(s[0], s[1]), vuzp2q_s32(s[2], s[3]));
                    fold((&mut lo[t1], &mut hi[t1]), d, xs[t1 * stride + b].d, second);
                }
                t += 2;
            }
        }
    }
    for ((o, &l), &h) in out.iter_mut().zip(&lo).zip(&hi) {
        // SAFETY: `o` is 8 floats.
        unsafe {
            vst1q_f32(o.as_mut_ptr(), l);
            vst1q_f32(o.as_mut_ptr().add(4), h);
        }
    }
}

#[cfg(test)]
#[path = "i8mm_group_tests.rs"]
mod tests;
