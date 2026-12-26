//! The 16-row group kernel's shape, and the activation panels it reads.
//!
//! On x86_64 a 16-row group is a [`super::repack`] step layout at twice the rows
//! (after ik_llama.cpp's `_r8` rows, see `THIRD_PARTY_NOTICES`): 4 weights
//! of each of 16 rows fill one 512-bit vector, one row per 32-bit lane, so one 4-byte
//! activation broadcast feeds all of it. On aarch64 it is two 8-row groups in the mm
//! layout, one after the other (`neon::mm_wide`). Activations are laid out for that: a [`panel`] holds up to
//! [`WIDE_TOKENS`] tokens' blocks interleaved in reading order, so a kernel walks one
//! pointer and folds each broadcast into its multiply. A panel is written once per
//! matmul and read by every group.

use super::act::{ActBlock, BlockQ8K, BlockQ8_0, QK8_0, QK_K};
use super::layout::Layout;
use super::repack::RepackFn;

/// Rows per wide group.
pub(crate) const WIDE_ROWS: usize = 16;
/// Tokens per panel of [`PanelShape::UNITS`], the vector kernels' widest tile.
pub(crate) const WIDE_TOKENS: usize = 8;
/// Most tokens per panel of any shape.
pub(crate) const MAX_WIDE_TOKENS: usize = 16;

/// How a kernel wants its panels laid out ([`PanelShape::write`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PanelShape {
    /// Most tokens per panel, at most [`MAX_WIDE_TOKENS`].
    pub tokens: usize,
    /// Words of one token's codes that stay together, a divisor of a block's.
    pub run: usize,
}

impl PanelShape {
    /// What the vector kernels read: runs of one [`Unit`].
    pub(crate) const UNITS: Self = PanelShape { tokens: WIDE_TOKENS, run: UNIT };
}

/// CPU state a kernel keeps between its calls, given back when this is dropped, by a panic
/// too. It is the thread's own, so this does not leave the thread.
pub(crate) struct TaskState {
    release: Option<fn()>,
    _thread: std::marker::PhantomData<*const ()>,
}

impl TaskState {
    /// Nothing to give back.
    pub(crate) fn none() -> Self {
        TaskState { release: None, _thread: std::marker::PhantomData }
    }

    /// `release` runs on drop.
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    pub(crate) fn until_dropped(release: fn()) -> Self {
        TaskState { release: Some(release), _thread: std::marker::PhantomData }
    }
}

impl Drop for TaskState {
    fn drop(&mut self) {
        if let Some(release) = self.release {
            release();
        }
    }
}

/// A wide group (`packed`, whole group blocks) · the `out.len()` tokens of `panel`:
/// `out[t][r]` is row `r`'s dot with token `t`, the 1-row tile's result bit for bit.
pub(crate) type WideFn = fn(packed: &[u8], panel: &[u32], out: &mut [[f32; WIDE_ROWS]]);

/// A stored 16-row group (`simd::layout`) into whole group blocks: the bytes
/// [`WideGroup::repack`] makes of its rows, without the rows in between.
pub(crate) type ExpandFn = fn(group: &[u8], out: &mut [u8]);

/// The stored blocks in `group`, checked: whole ones, and `out` exactly `out_block` bytes
/// for each.
#[cfg_attr(not(any(target_arch = "x86_64", target_arch = "aarch64")), allow(dead_code))]
pub(crate) fn expand_blocks(layout: &Layout, group: &[u8], out_block: usize, out: &[u8]) -> usize {
    let blocks = group.len() / layout.group_bytes();
    assert!(
        group.len() == blocks * layout.group_bytes() && out.len() == blocks * out_block,
        "expand: a group of {} B into {} B",
        group.len(),
        out.len()
    );
    blocks
}

/// How a weight stored in groups reaches the wide kernel.
#[cfg_attr(not(any(target_arch = "x86_64", target_arch = "aarch64")), allow(dead_code))]
pub(crate) struct Expand {
    pub expand: ExpandFn,
    /// Fewest tokens for which that beats the stored group's one-token kernel per token.
    pub min_tokens: usize,
}

/// One weight type's wide kernel and the repack that feeds it.
pub(crate) struct WideGroup {
    pub type_id: u32,
    /// [`WIDE_ROWS`] rows into whole group blocks.
    pub repack: RepackFn,
    pub dot: WideFn,
    /// The panels `dot` reads.
    pub panel: PanelShape,
    /// Held around a task's calls of `dot`. Every call works without it, and sets up and
    /// gives back its own state then.
    pub hold: fn() -> TaskState,
    /// Repacked bytes per activation block.
    pub group_bytes: usize,
    /// `None`: no layout of the type, or its groups go back to rows first.
    pub expand: Option<Expand>,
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
/// `LEAD · T + (u · T + t) · UNIT`. A shape with longer runs lays out the codes, the words from
/// [`PanelBlock::HEAD`], by those: run `r` at `HEAD · T + (r · T + t) · run`.
pub(crate) trait PanelBlock: ActBlock {
    const LEAD: usize;
    /// Words before the codes: the leading ones and the sums.
    const HEAD: usize;
    const WORDS: usize;
    /// Give each of the block's leading words, in order, to `put(i, word)`.
    fn lead(&self, put: impl FnMut(usize, u32));
    /// Give each unit of its sums, in order, to `put(u, unit)`.
    fn sums(&self, put: impl FnMut(usize, Unit));
    fn codes(&self) -> &[i8];
    /// Give each of its units after the leading words, in order, to `put(u, unit)`.
    #[inline(always)]
    fn units(&self, mut put: impl FnMut(usize, Unit)) {
        self.sums(&mut put);
        code_units(self.codes()).enumerate().for_each(|(u, w)| put((Self::HEAD - Self::LEAD) / UNIT + u, w));
    }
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
    const HEAD: usize = Q8_HEAD;
    const WORDS: usize = Q8_HEAD + QK8_0 / 4;

    #[inline(always)]
    fn lead(&self, mut put: impl FnMut(usize, u32)) {
        put(0, self.d.to_bits());
        put(1, (-128 * self.qs.iter().map(|&q| i32::from(q)).sum::<i32>()) as u32);
    }

    #[inline(always)]
    fn sums(&self, _: impl FnMut(usize, Unit)) {}

    #[inline(always)]
    fn codes(&self) -> &[i8] {
        &self.qs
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
    const HEAD: usize = K_HEAD;
    const WORDS: usize = K_HEAD + QK_K / 4;

    #[inline(always)]
    fn lead(&self, mut put: impl FnMut(usize, u32)) {
        put(0, self.d.to_bits());
    }

    #[inline(always)]
    fn sums(&self, mut put: impl FnMut(usize, Unit)) {
        sum_units(&self.bsums).into_iter().enumerate().for_each(|(u, w)| put(u, w));
    }

    #[inline(always)]
    fn codes(&self) -> &[i8] {
        &self.qs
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

impl PanelShape {
    /// [`panel`], with the codes in this shape's runs.
    pub(crate) fn write<B: PanelBlock>(self, rows: &[B], stride: usize, out: &mut [u32]) {
        if self == Self::UNITS {
            return panel(rows, stride, out);
        }
        let (tokens, run) = (rows.len() / stride, self.run);
        let per_block = B::WORDS * tokens;
        assert!((1..=self.tokens).contains(&tokens) && rows.len() == tokens * stride && out.len() == stride * per_block, "panel: {} blocks of {stride} a token", rows.len());
        for (t, row) in rows.chunks_exact(stride).enumerate() {
            for (block, dst) in row.iter().zip(out.chunks_exact_mut(per_block)) {
                let (head, codes) = dst.split_at_mut(B::HEAD * tokens);
                let (lead, sums) = head.split_at_mut(B::LEAD * tokens);
                block.lead(|i, w| lead[i * tokens + t] = w);
                block.sums(|u, w| sums[(u * tokens + t) * UNIT..][..UNIT].copy_from_slice(&w));
                for (r, q) in block.codes().chunks_exact(4 * run).enumerate() {
                    for (d, q) in codes[(r * tokens + t) * run..][..run].iter_mut().zip(q.chunks_exact(4)) {
                        *d = word(q);
                    }
                }
            }
        }
    }
}

/// Check a wide kernel call's shape, for a kernel of [`PanelShape::UNITS`], and return its
/// block count.
#[cfg_attr(not(any(target_arch = "x86_64", target_arch = "aarch64")), allow(dead_code))]
#[inline]
pub(crate) fn wide_blocks<B: PanelBlock>(packed: &[u8], group_bytes: usize, panel: &[u32], tokens: usize) -> usize {
    wide_blocks_upto::<B>(WIDE_TOKENS, packed, group_bytes, panel, tokens)
}

/// [`wide_blocks`] for a kernel of up to `most` tokens.
#[cfg_attr(not(any(target_arch = "x86_64", target_arch = "aarch64")), allow(dead_code))]
#[inline]
pub(crate) fn wide_blocks_upto<B: PanelBlock>(most: usize, packed: &[u8], group_bytes: usize, panel: &[u32], tokens: usize) -> usize {
    let nb = packed.len() / group_bytes;
    assert!(
        packed.len() == nb * group_bytes && (1..=most).contains(&tokens) && panel.len() == nb * B::WORDS * tokens,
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

    /// The words of a panel in runs of `run` are those of the panel by units, moved.
    fn check_runs<B: PanelBlock>(shape: PanelShape, stride: usize) {
        for tokens in 1..=shape.tokens {
            let rows = quantize_rows::<B>(&synthetic_floats(tokens * stride * B::ELEMS, 8), tokens, stride * B::ELEMS);
            let mut out = vec![0u32; stride * B::WORDS * tokens];
            shape.write(&rows, stride, &mut out);
            for (at, b) in rows.iter().enumerate() {
                let (t, block) = (at / stride, &out[at % stride * B::WORDS * tokens..][..B::WORDS * tokens]);
                b.lead(|i, w| assert_eq!(block[i * tokens + t], w, "token {t} word {i}"));
                b.sums(|u, w| assert_eq!(block[B::LEAD * tokens + (u * tokens + t) * UNIT..][..UNIT], w, "token {t} sum {u}"));
                for (i, q) in b.codes().chunks_exact(4).enumerate() {
                    let at = B::HEAD * tokens + (i / shape.run * tokens + t) * shape.run + i % shape.run;
                    assert_eq!(block[at], word(q), "token {t} of {tokens}, code word {i}");
                }
            }
        }
    }

    #[test]
    fn a_panel_of_longer_runs_keeps_the_head_and_groups_the_codes() {
        check_runs::<BlockQ8_0>(PanelShape { tokens: MAX_WIDE_TOKENS, run: 8 }, 3);
        check_runs::<BlockQ8K>(PanelShape { tokens: MAX_WIDE_TOKENS, run: 16 }, 2);
        check_runs::<BlockQ8K>(PanelShape::UNITS, 2);
    }

    #[test]
    fn task_state_is_given_back_once_and_by_a_panic_too() {
        thread_local!(static RELEASED: std::cell::Cell<u32> = const { std::cell::Cell::new(0) });
        let release = || RELEASED.set(RELEASED.get() + 1);
        drop(TaskState::none());
        assert_eq!(RELEASED.get(), 0);
        drop(TaskState::until_dropped(release));
        assert_eq!(RELEASED.get(), 1);
        let caught = std::panic::catch_unwind(|| {
            let _held = TaskState::until_dropped(|| RELEASED.set(RELEASED.get() + 1));
            panic!("inside a task");
        });
        assert!(caught.is_err());
        assert_eq!(RELEASED.get(), 2);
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
