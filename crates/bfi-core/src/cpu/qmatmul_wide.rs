//! The 16-row part of a tiled prefill matmul (`super::qmatmul`), on a level that has wide
//! group kernels (`simd::wide`): the token panels, written once per matmul, and a task's
//! groups against them.

use std::cell::Cell;

use super::qmatmul::{token_block, Columns};
use crate::simd::wide::{as_words, block_words, panel, Acts, PanelBlock, WideGroup, MAX_WIDE_TOKENS, WIDE_ROWS, WIDE_TOKENS};
use crate::{par, scratch};

/// Bytes of a cache line, and of the vectors a wide kernel loads.
const LINE: usize = 64;

thread_local! {
    /// The call's token panels, on the calling thread.
    static PANELS: Cell<Vec<u32>> = const { Cell::new(Vec::new()) };
    /// One task's repacked wide groups.
    static PACKED: Cell<Vec<u8>> = const { Cell::new(Vec::new()) };
}

/// `f` with the panels of every [`WIDE_TOKENS`] tokens of `xs` (`stride` blocks a token)
/// back to back, or with none when no weight of the call reads them.
pub(super) fn with_panels<B: PanelBlock, R>(used: bool, xs: &[B], stride: usize, f: impl FnOnce(&[u32]) -> R) -> R {
    let words = if used { xs.len() * B::WORDS } else { 0 };
    scratch::with(&PANELS, words, 0, |panels| {
        if words > 0 {
            let n_tokens = xs.len() / stride;
            par::for_each_chunk_indexed(par::Pool::for_tokens(n_tokens), panels, WIDE_TOKENS * stride * B::WORDS, |c, out| {
                let from = c * WIDE_TOKENS * stride;
                panel(&xs[from..from + out.len() / B::WORDS], stride, out);
            });
        }
        f(panels)
    })
}

/// Rows `r0..r0 + n_rows` (`n_rows` a multiple of [`WIDE_ROWS`]): repack each 16-row group
/// once, then every token block against every group, one tile of tokens at a time.
/// `xs` are the tokens' blocks and `panels` their panels, if `g` reads those.
pub(super) fn run_wide<'a, B: PanelBlock>(
    g: &WideGroup,
    row: &dyn Fn(usize) -> &'a [u8],
    r0: usize,
    n_rows: usize,
    (xs, panels): (&[B], &[u32]),
    (stride, n_tokens): (usize, usize),
    cols: &Columns<'_>,
) {
    if n_rows == 0 {
        return;
    }
    let per_group = stride * g.group_bytes;
    let (acts, words) = match g.acts {
        Acts::Panel => (panels, stride * B::WORDS),
        Acts::Blocks => (as_words(xs), stride * block_words::<B>()),
    };
    let block = token_block(words * std::mem::size_of::<u32>(), g.tokens);
    let bytes = n_rows / WIDE_ROWS * per_group;
    scratch::with(&PACKED, bytes + LINE, 0, |buf| {
        // Line-aligned, so no 64-byte load of the kernels crosses two lines.
        let pad = buf.as_ptr().align_offset(LINE).min(LINE);
        let packed = &mut buf[pad..pad + bytes];
        for (i, dst) in packed.chunks_exact_mut(per_group).enumerate() {
            let rows: [&[u8]; WIDE_ROWS] = core::array::from_fn(|k| row(r0 + WIDE_ROWS * i + k));
            (g.repack)(&rows, dst);
        }
        let mut lanes = [[0.0f32; WIDE_ROWS]; MAX_WIDE_TOKENS];
        for b0 in (0..n_tokens).step_by(block) {
            let b1 = (b0 + block).min(n_tokens);
            for (i, grp) in packed.chunks_exact(per_group).enumerate() {
                for t0 in (b0..b1).step_by(g.tokens) {
                    let n = (b1 - t0).min(g.tokens);
                    (g.dot)(grp, &acts[t0 * words..(t0 + n) * words], &mut lanes[..n]);
                    for (k, l) in lanes[..n].iter().enumerate() {
                        cols.write(t0 + k, r0 + WIDE_ROWS * i, l);
                    }
                }
            }
        }
    });
}
