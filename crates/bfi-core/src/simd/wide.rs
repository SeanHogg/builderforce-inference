//! The 16-row group kernel's shape, and the activation panels it reads.
//!
//! A 16-row group is a [`super::repack`] step layout at twice the rows: 4 weights of each
//! of 16 rows fill one 512-bit vector, one row per 32-bit lane, so one 4-byte activation
//! broadcast feeds all of it. Activations are laid out for that: a [`panel`] holds up to
//! [`WIDE_TOKENS`] tokens' blocks interleaved in reading order, so a kernel walks one
//! pointer and folds each broadcast into its multiply. A panel is written once per
//! matmul and read by every group.

use super::act::{ActBlock, BlockQ8K, BlockQ8_0, QK8_0, QK_K};
use super::repack::RepackFn;

/// Rows per wide group.
pub(crate) const WIDE_ROWS: usize = 16;
/// Tokens per panel, the wide kernels' widest tile.
pub(crate) const WIDE_TOKENS: usize = 8;

/// A wide group (`packed`, whole group blocks) · the `out.len()` tokens of `panel`:
/// `out[t][r]` is row `r`'s dot with token `t`, the 1-row tile's result bit for bit.
pub(crate) type WideFn = fn(packed: &[u8], panel: &[u32], out: &mut [[f32; WIDE_ROWS]]);

/// One weight type's wide kernel and the repack that feeds it.
pub(crate) struct WideGroup {
    pub type_id: u32,
    /// [`WIDE_ROWS`] rows into whole group blocks.
    pub repack: RepackFn,
    pub dot: WideFn,
    /// Repacked bytes per activation block.
    pub group_bytes: usize,
}

/// An activation block as a panel holds it: [`PanelBlock::WORDS`] 32-bit words, word `i`
/// of the panel's `T` tokens side by side at `i · T`.
pub(crate) trait PanelBlock: ActBlock {
    const WORDS: usize;
    /// Give each of the block's words, in order, to `put(i, word)`.
    fn words(&self, put: impl FnMut(usize, u32));
}

/// Four activations as one little-endian word.
#[inline(always)]
fn word(q: &[i8]) -> u32 {
    u32::from_le_bytes([q[0] as u8, q[1] as u8, q[2] as u8, q[3] as u8])
}

/// Words of a `Q8_0` panel block before its codes: the scale's bits, then `−128 · Σ qs`
/// (what a kernel that reads the weights as `w + 128` starts each sum from).
pub(crate) const Q8_HEAD: usize = 2;

impl PanelBlock for BlockQ8_0 {
    const WORDS: usize = Q8_HEAD + QK8_0 / 4;

    #[inline(always)]
    fn words(&self, mut put: impl FnMut(usize, u32)) {
        put(0, self.d.to_bits());
        put(1, (-128 * self.qs.iter().map(|&q| i32::from(q)).sum::<i32>()) as u32);
        for (i, q) in self.qs.chunks_exact(4).enumerate() {
            put(Q8_HEAD + i, word(q));
        }
    }
}

/// Words of a `Q8_K` panel block before its codes: the scale's bits, then `bsums` as 8
/// pairs of i16.
pub(crate) const K_HEAD: usize = 1 + QK_K / 32;

impl PanelBlock for BlockQ8K {
    const WORDS: usize = K_HEAD + QK_K / 4;

    #[inline(always)]
    fn words(&self, mut put: impl FnMut(usize, u32)) {
        put(0, self.d.to_bits());
        for (i, b) in self.bsums.chunks_exact(2).enumerate() {
            put(1 + i, u32::from(b[0] as u16) | u32::from(b[1] as u16) << 16);
        }
        for (i, q) in self.qs.chunks_exact(4).enumerate() {
            put(K_HEAD + i, word(q));
        }
    }
}

/// The panel of `rows` (whole tokens of `stride` blocks each, at most [`WIDE_TOKENS`]):
/// block after block, each block's words interleaved over the tokens.
pub(crate) fn panel<B: PanelBlock>(rows: &[B], stride: usize, out: &mut [u32]) {
    let tokens = rows.len() / stride;
    let per_block = B::WORDS * tokens;
    assert!((1..=WIDE_TOKENS).contains(&tokens) && rows.len() == tokens * stride && out.len() == stride * per_block, "panel: {} blocks of {stride} a token", rows.len());
    for (t, row) in rows.chunks_exact(stride).enumerate() {
        for (block, dst) in row.iter().zip(out.chunks_exact_mut(per_block)) {
            block.words(|i, w| dst[i * tokens + t] = w);
        }
    }
}

/// Check a wide kernel call's shape and return its block count.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
#[inline]
pub(crate) fn wide_blocks<B: PanelBlock>(packed: &[u8], group_bytes: usize, panel: &[u32], tokens: usize) -> usize {
    let nb = packed.len() / group_bytes;
    assert!(
        packed.len() == nb * group_bytes && (1..=WIDE_TOKENS).contains(&tokens) && panel.len() == nb * B::WORDS * tokens,
        "wide group shape: {} B of weights ({group_bytes} B blocks), {} panel words, {tokens} tokens",
        packed.len(),
        panel.len()
    );
    nb
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::act::quantize_rows;
    use bfi_gguf::synthetic_floats;

    /// Every word of every token's blocks sits at `block · per_block + word · tokens + token`.
    fn check<B: PanelBlock>(stride: usize) {
        for tokens in 1..=WIDE_TOKENS {
            let rows = quantize_rows::<B>(&synthetic_floats(tokens * stride * B::ELEMS, 3), tokens, stride * B::ELEMS);
            let mut out = vec![0u32; stride * B::WORDS * tokens];
            panel(&rows, stride, &mut out);
            for (at, b) in rows.iter().enumerate() {
                let (t, b0) = (at / stride, at % stride);
                let mut n = 0;
                b.words(|i, w| {
                    assert_eq!(out[(b0 * B::WORDS + i) * tokens + t], w, "token {t} block {b0} word {i}");
                    n += 1;
                });
                assert_eq!(n, B::WORDS, "every word given once");
            }
        }
    }

    #[test]
    fn a_panel_interleaves_every_word_of_its_tokens() {
        check::<BlockQ8_0>(3);
        check::<BlockQ8K>(2);
    }

    #[test]
    fn the_q8_head_is_the_scale_and_minus_128_times_the_sum() {
        let mut b = BlockQ8_0 { d: 0.5, qs: [-127; QK8_0] };
        b.qs[0] = 3;
        let mut w = Vec::new();
        b.words(|_, v| w.push(v));
        assert_eq!(f32::from_bits(w[0]), 0.5);
        assert_eq!(w[1] as i32, -128 * (3 - 127 * 31));
        assert_eq!(w[2].to_le_bytes(), [3, 129, 129, 129]);
    }
}
