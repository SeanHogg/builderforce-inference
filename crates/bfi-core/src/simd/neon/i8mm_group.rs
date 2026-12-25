//! The q8 prefill tile on `smmla` (`FEAT_I8MM`), [`q8_tile`]: 8 repacked weight rows × up to
//! 8 tokens, TWO tokens per `smmla`, over the q8 **mm** layout
//! (`simd::repack::repack_*_mm`: per 8-byte chunk `c` and row pair `p`, 16 bytes
//! `[row 2p chunk c, row 2p+1 chunk c]`).
//!
//! `smmla Vd.4s, Vn.16b, Vm.16b` adds the 2×2 int32 product `d[2i + j] += Σ_k n[8i + k]
//! · m[8j + k]` (see `super::i8mm`). With `Vn` a row pair's chunk and `Vm` = `[token t
//! chunk c, token t+1 chunk c]`, every one of `smmla`'s 32 multiply-adds is useful (one
//! token alone would waste half on a duplicated column, so decode stays on `sdot`): a block takes 16
//! `smmla` per token pair where the `sdot` group kernel takes 32 `sdot`.
//!
//! It reads its tokens through [`TokenPairs`]: from the row-order blocks for an 8-row group
//! ([`q8_group_mm`]), from a token panel for half of a 16-row one (`super::mm_wide`).
//!
//! Bits: after the four chunks, lane `2i + j` of pair `p` is row `2p + i`'s exact `Σ w·y`
//! with token `t + j` (integers, no rounding), the same i32 the `sdot` / `vmull` group
//! kernels form, and the fold is the q8 group kernel's own, `acc = fma(d_w · d_y, Σ, acc)`
//! per lane, in block order. Only the final store ([`store`]) puts the rows of each token in
//! lane order. So every output equals `super::group::q8_group`'s (and the 1-row tile's) bit
//! for bit. An odd last token is paired with itself and its duplicate column dropped.

use core::arch::aarch64::*;

use super::i8mm::smmla;
use super::q8::ld;
use crate::simd::act::BlockQ8_0;
use crate::simd::repack::{GROUP_BLOCK_BYTES, GROUP_ROWS, MM_CHUNK};
use crate::simd::tile::kernel_blocks;

/// Row pairs per group.
pub(super) const PAIRS: usize = GROUP_ROWS / 2;
/// 8-byte chunks per 32-weight block.
const CHUNKS: usize = crate::simd::repack::GROUP_ELEMS / MM_CHUNK;

/// A tile's `Q8_0` tokens, two at a time: pair `k` is tokens `2k` and `2k + 1`, or token
/// `2k` twice with `single`.
pub(super) trait TokenPairs {
    /// `[token 2k chunk c, token 2k + 1 chunk c]` of block `b`.
    /// SAFETY (both, caller): the block, the chunk and the pair's tokens exist.
    unsafe fn chunk(&self, b: usize, c: usize, k: usize, single: bool) -> int8x16_t;
    /// The pair's two scales of block `b`.
    unsafe fn scales(&self, b: usize, k: usize, single: bool) -> float32x2_t;
}

/// Tokens in row order: `stride` blocks each.
struct Rows {
    xs: *const BlockQ8_0,
    stride: usize,
}

impl TokenPairs for Rows {
    #[inline(always)]
    unsafe fn chunk(&self, b: usize, c: usize, k: usize, single: bool) -> int8x16_t {
        // SAFETY: the caller's.
        unsafe {
            let at = |t: usize| vld1_s8((*self.xs.add(t * self.stride + b)).qs.as_ptr().add(MM_CHUNK * c));
            vcombine_s8(at(2 * k), at(2 * k + usize::from(!single)))
        }
    }
    #[inline(always)]
    unsafe fn scales(&self, b: usize, k: usize, single: bool) -> float32x2_t {
        // SAFETY: the caller's.
        unsafe {
            let at = |t: usize| (*self.xs.add(t * self.stride + b)).d;
            vld1_f32([at(2 * k), at(2 * k + usize::from(!single))].as_ptr())
        }
    }
}

/// `$tile::<pairs, odd, ..>(..)` for `$n` tokens.
macro_rules! by_tokens {
    ($n:expr, $tile:ident::<$($g:ident),*>$args:tt) => {
        match $n {
            1 => $tile::<1, true, $($g),*>$args,
            2 => $tile::<1, false, $($g),*>$args,
            3 => $tile::<2, true, $($g),*>$args,
            4 => $tile::<2, false, $($g),*>$args,
            5 => $tile::<3, true, $($g),*>$args,
            6 => $tile::<3, false, $($g),*>$args,
            7 => $tile::<4, true, $($g),*>$args,
            8 => $tile::<4, false, $($g),*>$args,
            n => panic!("mm tile of {n} tokens"),
        }
    };
}
pub(super) use by_tokens;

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
    let rows = Rows { xs: xs.as_ptr(), stride };
    // SAFETY: `kernel_blocks` checked both slices for `nb` blocks of `T` tokens.
    unsafe { by_tokens!(T, q8_tile::<GROUP_ROWS, Rows>(packed.as_ptr(), nb, &rows, 0, &mut out[..T])) }
}

/// 8 rows (`blocks` group blocks at `packed`) × `P` token pairs, the last a single token with
/// `ODD`, into columns `row..row + 8` of `out`.
/// SAFETY (caller): `i8mm`; `packed` holds `blocks` group blocks and `tokens` as many blocks
/// of each of the tile's tokens.
#[target_feature(enable = "neon,i8mm")]
pub(super) unsafe fn q8_tile<const P: usize, const ODD: bool, const R: usize, A: TokenPairs>(packed: *const u8, blocks: usize, tokens: &A, row: usize, out: &mut [[f32; R]]) {
    let mut acc = [[vdupq_n_f32(0.0); PAIRS]; P];
    for b in 0..blocks {
        // SAFETY (whole block): group block b is `GROUP_BLOCK_BYTES` at g, its 8 f32 scales
        // and then 16 operands of 16 bytes; the tokens' block b is the caller's contract.
        unsafe {
            let g = packed.add(b * GROUP_BLOCK_BYTES);
            let mut s = [[vdupq_n_s32(0); PAIRS]; P];
            for c in 0..CHUNKS {
                let w: [int8x16_t; PAIRS] = core::array::from_fn(|q| ld(g.add(4 * GROUP_ROWS + (c * PAIRS + q) * 2 * MM_CHUNK).cast()));
                for (k, s) in s.iter_mut().enumerate() {
                    let y = tokens.chunk(b, c, k, ODD && k + 1 == P);
                    for (s, &w) in s.iter_mut().zip(&w) {
                        *s = smmla(*s, w, y);
                    }
                }
            }
            let (d0, d1) = (vld1q_f32(g.cast()), vld1q_f32(g.add(16).cast()));
            let d = [vzip1q_f32(d0, d0), vzip2q_f32(d0, d0), vzip1q_f32(d1, d1), vzip2q_f32(d1, d1)];
            for (k, (acc, s)) in acc.iter_mut().zip(&s).enumerate() {
                let dy = tokens.scales(b, k, ODD && k + 1 == P);
                let dy = vcombine_f32(dy, dy);
                for q in 0..PAIRS {
                    acc[q] = vfmaq_f32(acc[q], vmulq_f32(d[q], dy), vcvtq_f32_s32(s[q]));
                }
            }
        }
    }
    store(out, row, &acc);
}

/// Store a tile's lanes `[r·t, r·t', r'·t, r'·t']`, regrouped by token, as rows `row..row + 8`.
#[inline(always)]
pub(super) fn store<const P: usize, const R: usize>(out: &mut [[f32; R]], row: usize, acc: &[[float32x4_t; PAIRS]; P]) {
    for (out, a) in out.chunks_mut(2).zip(acc) {
        for i in 0..2 {
            let at = row + 4 * i;
            // SAFETY: the slices are 4 floats; baseline NEON.
            unsafe {
                vst1q_f32(out[0][at..at + 4].as_mut_ptr(), vuzp1q_f32(a[2 * i], a[2 * i + 1]));
                if let Some(second) = out.get_mut(1) {
                    vst1q_f32(second[at..at + 4].as_mut_ptr(), vuzp2q_f32(a[2 * i], a[2 * i + 1]));
                }
            }
        }
    }
}

#[cfg(test)]
#[path = "i8mm_group_tests.rs"]
mod tests;
