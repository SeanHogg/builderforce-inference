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
use crate::simd::wide::{PanelBlock, PanelShape, WideGroup, MAX_WIDE_TOKENS, WIDE_ROWS};
use crate::par;
use crate::scratch::{self, line_start, LINE};

thread_local! {
    /// The call's token panels, on the calling thread.
    static PANELS: Cell<Vec<u32>> = const { Cell::new(Vec::new()) };
    /// One task's repacked wide groups.
    static PACKED: Cell<Vec<u8>> = const { Cell::new(Vec::new()) };
}

/// `f(rows, panels)`: the activations `x` (`n_tokens` of `n_in`) quantized as the blocks of
/// each token in order when `rows`, and as panels of the shape `panels`, back to back; an empty
/// slice for a form not asked for.
pub(super) fn with_activations<B: PanelBlock, R>(
    x: &[f32],
    (n_tokens, n_in): (usize, usize),
    (rows, panels): (bool, Option<PanelShape>),
    f: impl FnOnce(&[B], &[u32]) -> R,
) -> R {
    let stride = n_in / B::ELEMS;
    if !rows {
        return with_panels::<B, R>(panels, n_tokens, stride, |shape, tokens, out| {
            scratch::with(B::scratch(), tokens.len() * stride, B::ZERO, |xs| {
                quantize_blocks(&x[tokens.start * n_in..tokens.end * n_in], xs);
                shape.write(xs, stride, out);
            });
        }, |panels| f(&[], panels));
    }
    scratch::with(B::scratch(), n_tokens * stride, B::ZERO, |xs| {
        quantize_rows_into(x, n_tokens, n_in, xs);
        let xs = &*xs;
        with_panels::<B, R>(panels, n_tokens, stride, |shape, tokens, out| shape.write(&xs[tokens.start * stride..tokens.end * stride], stride, out), |panels| f(xs, panels))
    })
}

/// `f` with the panels `fill(shape, tokens, panel)` writes, the first one line-aligned, or
/// with none without a shape.
fn with_panels<B: PanelBlock, R>(
    shape: Option<PanelShape>,
    n_tokens: usize,
    stride: usize,
    fill: impl Fn(PanelShape, Range<usize>, &mut [u32]) + Sync + Send,
    f: impl FnOnce(&[u32]) -> R,
) -> R {
    let Some(shape) = shape else { return f(&[]) };
    let per_token = stride * B::WORDS;
    let words = n_tokens * per_token;
    scratch::with(&PANELS, words + LINE / 2, 0, |buf| {
        let pad = line_start(buf) + 5;
        let panels = &mut buf[pad..pad + words];
        par::for_each_chunk_indexed(par::Pool::for_tokens(n_tokens), panels, shape.tokens * per_token, |c, out| {
            let from = c * shape.tokens;
            fill(shape, from..from + out.len() / per_token, out);
        });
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
    let width = g.panel.tokens;
    let block = token_block(words * std::mem::size_of::<u32>(), width);
    let bytes = rows.len().div_ceil(WIDE_ROWS) * per_group;
    scratch::with(&PACKED, bytes + LINE, 0, |buf| {
        // Line-aligned, so no 64-byte load of the kernels crosses two lines.
        let pad = line_start(buf);
        let packed = &mut buf[pad..pad + bytes];
        for (i, dst) in packed.chunks_exact_mut(per_group).enumerate() {
            pack(rows.start + WIDE_ROWS * i, dst);
        }
        let _held = (g.hold)();
        let mut lanes = [[0.0f32; WIDE_ROWS]; MAX_WIDE_TOKENS];
        for b0 in (0..n_tokens).step_by(block) {
            let b1 = (b0 + block).min(n_tokens);
            for (i, grp) in packed.chunks_exact(per_group).enumerate() {
                let r = rows.start + WIDE_ROWS * i;
                let n_rows = (rows.end - r).min(WIDE_ROWS);
                for t0 in (b0..b1).step_by(width) {
                    let n = (b1 - t0).min(width);
                    (g.dot)(grp, &panels[t0 * words..(t0 + n) * words], &mut lanes[..n]);
                    for (k, l) in lanes[..n].iter().enumerate() {
                        cols.write(t0 + k, r, &l[..n_rows]);
                    }
                }
            }
        }
    });
}
