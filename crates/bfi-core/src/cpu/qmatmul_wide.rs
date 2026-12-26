//! The 16-row part of a tiled prefill matmul (`super::qmatmul`), on a level that has wide
//! group kernels (`simd::wide`): the token panels, written once per matmul, and a task's
//! groups against them.
//!
//! Where every weight row goes through a wide group, the panels are the call's only copy of
//! the quantized activations: each panel's tokens are quantized into a small per-thread
//! buffer and laid out from there ([`with_activations`]). A call that also runs 8-row
//! groups or 1-row tiles (an `n_out` that is not a multiple of 16) keeps the row-order
//! blocks those read as well, as many bytes again.

use std::cell::Cell;
use std::ops::Range;

use super::qmatmul::{token_block, Columns};
use crate::simd::act::{quantize_blocks, quantize_rows_into};
use crate::simd::wide::{panel, PanelBlock, WideGroup, WIDE_ROWS, WIDE_TOKENS};
use crate::par;
use crate::scratch::{self, line_start, LINE};

/// Probe: nanoseconds packing and in the kernels, all threads.
pub(super) static PROBE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

thread_local! {
    /// The call's token panels, on the calling thread.
    static PANELS: Cell<Vec<u32>> = const { Cell::new(Vec::new()) };
    /// One task's repacked wide groups.
    static PACKED: Cell<Vec<u8>> = const { Cell::new(Vec::new()) };
}

/// `f(rows, panels)`: the activations `x` (`n_tokens` of `n_in`) quantized as the blocks of
/// each token in order when `rows`, and as the panels of every [`WIDE_TOKENS`] tokens back
/// to back when `panels`; an empty slice for a form not asked for.
pub(super) fn with_activations<B: PanelBlock, R>(
    x: &[f32],
    (n_tokens, n_in): (usize, usize),
    (rows, panels): (bool, bool),
    f: impl FnOnce(&[B], &[u32]) -> R,
) -> R {
    let stride = n_in / B::ELEMS;
    if !rows {
        return with_panels::<B, R>(panels, n_tokens, stride, |tokens, out| {
            scratch::with(B::scratch(), tokens.len() * stride, B::ZERO, |xs| {
                quantize_blocks(&x[tokens.start * n_in..tokens.end * n_in], xs);
                panel(xs, stride, out);
            });
        }, |panels| f(&[], panels));
    }
    scratch::with(B::scratch(), n_tokens * stride, B::ZERO, |xs| {
        quantize_rows_into(x, n_tokens, n_in, xs);
        let xs = &*xs;
        with_panels::<B, R>(panels, n_tokens, stride, |tokens, out| panel(&xs[tokens.start * stride..tokens.end * stride], stride, out), |panels| f(xs, panels))
    })
}

/// `f` with the panels `fill(tokens, panel)` writes, or with none when not `used`.
fn with_panels<B: PanelBlock, R>(used: bool, n_tokens: usize, stride: usize, fill: impl Fn(Range<usize>, &mut [u32]) + Sync + Send, f: impl FnOnce(&[u32]) -> R) -> R {
    let per_token = stride * B::WORDS;
    let words = if used { n_tokens * per_token } else { 0 };
    scratch::with(&PANELS, words, 0, |panels| {
        if words > 0 {
            par::for_each_chunk_indexed(par::Pool::for_tokens(n_tokens), panels, WIDE_TOKENS * per_token, |c, out| {
                let from = c * WIDE_TOKENS;
                fill(from..from + out.len() / per_token, out);
            });
        }
        f(panels)
    })
}

/// `rows` in groups of [`WIDE_ROWS`]: `pack(r0, out)` packs each group (rows from `r0`) once,
/// then every token block meets every group, one panel at a time. A last group past
/// `rows.end` is packed whole and its extra rows' products dropped.
pub(super) fn run_wide<B: PanelBlock>(
    g: &WideGroup,
    pack: &dyn Fn(usize, &mut [u8]),
    rows: Range<usize>,
    panels: &[u32],
    (stride, n_tokens): (usize, usize),
    cols: &Columns<'_>,
) {
    if rows.is_empty() {
        return;
    }
    let per_group = stride * g.group_bytes;
    let words = stride * B::WORDS;
    let block = token_block(words * std::mem::size_of::<u32>(), WIDE_TOKENS);
    let bytes = rows.len().div_ceil(WIDE_ROWS) * per_group;
    scratch::with(&PACKED, bytes + LINE, 0, |buf| {
        // Line-aligned, so no 64-byte load of the kernels crosses two lines.
        let pad = line_start(buf);
        let packed = &mut buf[pad..pad + bytes];
        let t0 = std::time::Instant::now();
        for (i, dst) in packed.chunks_exact_mut(per_group).enumerate() {
            pack(rows.start + WIDE_ROWS * i, dst);
        }
        PROBE[0].fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        let t0 = std::time::Instant::now();
        let mut lanes = [[0.0f32; WIDE_ROWS]; WIDE_TOKENS];
        for b0 in (0..n_tokens).step_by(block) {
            let b1 = (b0 + block).min(n_tokens);
            for (i, grp) in packed.chunks_exact(per_group).enumerate() {
                let r = rows.start + WIDE_ROWS * i;
                let n_rows = (rows.end - r).min(WIDE_ROWS);
                for t0 in (b0..b1).step_by(WIDE_TOKENS) {
                    let n = (b1 - t0).min(WIDE_TOKENS);
                    (g.dot)(grp, &panels[t0 * words..(t0 + n) * words], &mut lanes[..n]);
                    for (k, l) in lanes[..n].iter().enumerate() {
                        cols.write(t0 + k, r, &l[..n_rows]);
                    }
                }
            }
        }
        PROBE[1].fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    });
}
