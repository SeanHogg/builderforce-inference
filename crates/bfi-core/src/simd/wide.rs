//! The 16-row group kernel's shape, and the activation panels it reads.
//!
//! On x86_64 a 16-row group is a [`super::repack`] step layout at twice the rows: 4 weights
//! of each of 16 rows fill one 512-bit vector, one row per 32-bit lane, so one 4-byte
//! activation broadcast feeds all of it. On aarch64 it is two 8-row groups in the mm
//! layout, one after the other (`neon::mm_wide`). Activations are laid out for that: a [`panel`] holds up to
//! [`WIDE_TOKENS`] tokens' blocks interleaved in reading order, so a kernel walks one
//! pointer and folds each broadcast into its multiply. A panel is written once per
//! matmul and read by every group.

use super::act::{ActBlock, BlockQ8K, BlockQ8_0, QK8_0, QK_K};
use super::repack::RepackFn;

/// Rows per wide group.
pub(crate) const WIDE_ROWS: usize = 16;
/// Tokens per panel, the widest tile of a kernel that reads panels.
pub(crate) const WIDE_TOKENS: usize = 8;

/// Most tokens any wide kernel takes per call.
pub(crate) const MAX_WIDE_TOKENS: usize = 16;

/// Where a wide kernel reads its tokens' activations, as 32-bit words.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
pub(crate) enum Acts {
    /// An interleaved [`panel`].
    Panel,
    /// The quantized blocks themselves, token after token ([`as_words`]).
    Blocks,
}

/// A wide group (`packed`, whole group blocks) · the `out.len()` tokens of `acts`:
/// `out[t][r]` is row `r`'s dot with token `t`, the 1-row tile's result bit for bit.
pub(crate) type WideFn = fn(packed: &[u8], acts: &[u32], out: &mut [[f32; WIDE_ROWS]]);

/// One weight type's wide kernel and the repack that feeds it.
pub(crate) struct WideGroup {
    pub type_id: u32,
    /// [`WIDE_ROWS`] rows into whole group blocks.
    pub repack: RepackFn,
    pub dot: WideFn,
    /// Repacked bytes per activation block.
    pub group_bytes: usize,
    /// Most tokens per call, and how they are laid out.
    pub tokens: usize,
    pub acts: Acts,
}

/// Words of an activation block as it is ([`Acts::Blocks`]).
pub(crate) const fn block_words<B>() -> usize {
    std::mem::size_of::<B>() / 4
}

/// Activation blocks as their 32-bit words.
pub(crate) fn as_words<B: PanelBlock>(xs: &[B]) -> &[u32] {
    const { assert!(std::mem::align_of::<B>() == 4 && std::mem::size_of::<B>().is_multiple_of(4)) };
    // SAFETY: the two block types are `repr(C)` without padding (an f32, bytes, then i16
    // sums at even offsets), 4-aligned and whole words long (checked above).
    unsafe { std::slice::from_raw_parts(xs.as_ptr().cast(), std::mem::size_of_val(xs) / 4) }
}

/// 32-bit words of one token's codes that stay together in a panel: what one weight
/// vector's multiply reads per token. `vpdpbusd` broadcasts 4 activation bytes; `smmla`
/// takes 8 bytes of each of two tokens, so on aarch64 two neighbours fill its operand.
pub(crate) const UNIT: usize = if cfg!(target_arch = "aarch64") { 2 } else { 1 };
/// One token's [`UNIT`] words.
pub(crate) type Unit = [u32; UNIT];

/// An activation block as a panel holds it: [`PanelBlock::WORDS`] 32-bit words. The
/// first [`PanelBlock::LEAD`] go word by word, word `i` of the panel's `T` tokens side by
/// side at `i · T`; the rest goes [`UNIT`] by [`UNIT`], unit `u` of token `t` at
/// `LEAD · T + (u · T + t) · UNIT`.
pub(crate) trait PanelBlock: ActBlock {
    const LEAD: usize;
    const WORDS: usize;
    /// Give each of the block's leading words, in order, to `put(i, word)`.
    fn lead(&self, put: impl FnMut(usize, u32));
    /// Give each of its units after them, in order, to `put(u, unit)`.
    fn units(&self, put: impl FnMut(usize, Unit));
}

/// Four activations as one little-endian word.
#[inline(always)]
fn word(q: &[i8]) -> u32 {
    u32::from_le_bytes([q[0] as u8, q[1] as u8, q[2] as u8, q[3] as u8])
}

/// The units of `codes`, in order.
#[inline(always)]
fn code_units(codes: &[i8]) -> impl Iterator<Item = Unit> + '_ {
    codes.chunks_exact(4 * UNIT).map(|q| core::array::from_fn(|i| word(&q[4 * i..4 * i + 4])))
}

/// Words of a `Q8_0` panel block before its codes: the scale's bits, then `−128 · Σ qs`
/// (what a kernel that reads the weights as `w + 128` starts each sum from).
pub(crate) const Q8_HEAD: usize = 2;

impl PanelBlock for BlockQ8_0 {
    const LEAD: usize = Q8_HEAD;
    const WORDS: usize = Q8_HEAD + QK8_0 / 4;

    #[inline(always)]
    fn lead(&self, mut put: impl FnMut(usize, u32)) {
        put(0, self.d.to_bits());
        put(1, (-128 * self.qs.iter().map(|&q| i32::from(q)).sum::<i32>()) as u32);
    }

    #[inline(always)]
    fn units(&self, mut put: impl FnMut(usize, Unit)) {
        code_units(&self.qs).enumerate().for_each(|(u, w)| put(u, w));
    }
}

/// Units of a `Q8_K` panel block's sums.
#[cfg(not(target_arch = "aarch64"))]
const SUM_UNITS: usize = QK_K / 32;
#[cfg(target_arch = "aarch64")]
const SUM_UNITS: usize = 2;
/// Words of a `Q8_K` panel block before its codes: the scale's bits, then the sums
/// ([`sum_units`]).
pub(crate) const K_HEAD: usize = 1 + SUM_UNITS * UNIT;

/// `bsums` as 8 pairs of i16, what `vpdpwssd` reads.
#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
fn sum_units(bsums: &[i16; QK_K / 16]) -> [Unit; SUM_UNITS] {
    core::array::from_fn(|i| [u32::from(bsums[2 * i] as u16) | u32::from(bsums[2 * i + 1] as u16) << 16])
}

/// The 8 sums over 32 activations, each split as `64 · h + l` so that both halves are
/// signed bytes (`|Σ| ≤ 32 · 127` gives `h ∈ [−64, 63]`, `l ∈ [0, 63]`): the 8 `h`, then
/// the 8 `l`, one `smmla` operand's half each.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn sum_units(bsums: &[i16; QK_K / 16]) -> [Unit; SUM_UNITS] {
    let sum = |i: usize| bsums[2 * i] + bsums[2 * i + 1];
    let (h, l): ([i8; 8], [i8; 8]) = (core::array::from_fn(|i| (sum(i) >> 6) as i8), core::array::from_fn(|i| (sum(i) & 63) as i8));
    [&h, &l].map(|v| core::array::from_fn(|i| word(&v[4 * i..4 * i + 4])))
}

impl PanelBlock for BlockQ8K {
    const LEAD: usize = 1;
    const WORDS: usize = K_HEAD + QK_K / 4;

    #[inline(always)]
    fn lead(&self, mut put: impl FnMut(usize, u32)) {
        put(0, self.d.to_bits());
    }

    #[inline(always)]
    fn units(&self, mut put: impl FnMut(usize, Unit)) {
        sum_units(&self.bsums).into_iter().chain(code_units(&self.qs)).enumerate().for_each(|(u, w)| put(u, w));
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
            let (lead, units) = dst.split_at_mut(B::LEAD * tokens);
            block.lead(|i, w| lead[i * tokens + t] = w);
            block.units(|u, w| units[(u * tokens + t) * UNIT..][..UNIT].copy_from_slice(&w));
        }
    }
}

/// Check a wide kernel call's shape and return its block count.
#[cfg_attr(not(any(target_arch = "x86_64", target_arch = "aarch64")), allow(dead_code))]
#[inline]
pub(crate) fn wide_blocks<B: PanelBlock>(packed: &[u8], group_bytes: usize, panel: &[u32], tokens: usize) -> usize {
    checked_blocks(packed, group_bytes, panel, B::WORDS, tokens, WIDE_TOKENS)
}

/// [`wide_blocks`] for activation blocks of `words` words and up to `most` tokens.
#[cfg_attr(not(any(target_arch = "x86_64", target_arch = "aarch64")), allow(dead_code))]
#[inline]
pub(crate) fn checked_blocks(packed: &[u8], group_bytes: usize, acts: &[u32], words: usize, tokens: usize, most: usize) -> usize {
    let nb = packed.len() / group_bytes;
    assert!(
        packed.len() == nb * group_bytes && (1..=most).contains(&tokens) && acts.len() == nb * words * tokens,
        "wide group shape: {} B of weights ({group_bytes} B blocks), {} activation words, {tokens} tokens",
        packed.len(),
        acts.len()
    );
    nb
}

/// The words `g` reads for `xs`, its tokens of `stride` blocks each (tests).
#[cfg(test)]
pub(crate) fn acts_of<B: PanelBlock>(g: &WideGroup, xs: &[B], stride: usize) -> Vec<u32> {
    if g.acts == Acts::Blocks {
        return as_words(xs).to_vec();
    }
    let mut out = vec![0u32; xs.len() * B::WORDS];
    panel(xs, stride, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::act::quantize_rows;
    use bfi_gguf::synthetic_floats;

    /// Every leading word of every token's blocks sits at `block + i · tokens + token`, and
    /// every later unit's words together after them.
    fn check<B: PanelBlock>(stride: usize) {
        for tokens in 1..=WIDE_TOKENS {
            let rows = quantize_rows::<B>(&synthetic_floats(tokens * stride * B::ELEMS, 3), tokens, stride * B::ELEMS);
            let mut out = vec![0u32; stride * B::WORDS * tokens];
            panel(&rows, stride, &mut out);
            for (at, b) in rows.iter().enumerate() {
                let (t, b0) = (at / stride, at % stride * B::WORDS * tokens);
                let mut n = 0;
                b.lead(|i, w| {
                    assert_eq!(out[b0 + i * tokens + t], w, "token {t} block at {b0} word {i}");
                    n += 1;
                });
                assert_eq!(n, B::LEAD, "every leading word given once");
                b.units(|u, w| {
                    assert_eq!(out[b0 + B::LEAD * tokens + (u * tokens + t) * UNIT..][..UNIT], w, "token {t} block at {b0} unit {u}");
                    n += UNIT;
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
    fn blocks_as_words_keep_the_scale_the_codes_and_the_sums_in_place() {
        let xs = quantize_rows::<BlockQ8K>(&synthetic_floats(2 * QK_K, 4), 2, QK_K);
        let w = as_words(&xs);
        assert_eq!((w.len(), block_words::<BlockQ8K>(), block_words::<BlockQ8_0>()), (146, 73, 9));
        for (b, w) in xs.iter().zip(w.chunks(73)) {
            let bytes: Vec<u8> = w.iter().flat_map(|w| w.to_le_bytes()).collect();
            assert_eq!(f32::from_bits(w[0]), b.d);
            assert!(bytes[4..260].iter().zip(&b.qs).all(|(&w, &q)| w as i8 == q));
            assert!(bytes[260..].chunks(2).zip(&b.bsums).all(|(w, &s)| i16::from_le_bytes([w[0], w[1]]) == s));
        }
    }

    #[test]
    fn the_q8_head_is_the_scale_and_minus_128_times_the_sum() {
        let mut b = BlockQ8_0 { d: 0.5, qs: [-127; QK8_0] };
        b.qs[0] = 3;
        let mut w = Vec::new();
        b.lead(|_, v| w.push(v));
        b.units(|_, v| w.extend(v));
        assert_eq!(f32::from_bits(w[0]), 0.5);
        assert_eq!(w[1] as i32, -128 * (3 - 127 * 31));
        assert_eq!(w[2].to_le_bytes(), [3, 129, 129, 129]);
    }
}
