//! The rows of a packed weight as a multi-token task (`super::qmatmul`) reads them, however
//! the weight is stored.

use std::cell::Cell;
use std::ops::Range;

use super::qmatmul::Columns;
use crate::interleaved::Interleaved;
use crate::scratch;
use crate::simd::layout::{LayoutBlock, LAYOUT_ROWS};

thread_local! {
    /// One task's rows of an interleaved weight, back in GGUF order.
    static GGUF_ROWS: Cell<Vec<u8>> = const { Cell::new(Vec::new()) };
}

/// A packed weight's rows.
#[derive(Clone, Copy)]
pub(super) enum WeightRows<'a> {
    /// GGUF rows of `.1` bytes each.
    Gguf(&'a [u8], usize),
    Interleaved(&'a Interleaved),
}

impl WeightRows<'_> {
    /// `f` with a view of the task's rows `rows`: `row(o)` is row `o`'s GGUF bytes. An
    /// interleaved weight's rows are put back in GGUF order once, in per-thread scratch.
    pub(super) fn with<R>(self, rows: Range<usize>, f: impl for<'r> FnOnce(&'r (dyn Fn(usize) -> &'r [u8] + 'r)) -> R) -> R {
        match self {
            WeightRows::Gguf(bytes, rb) => f(&|o: usize| &bytes[o * rb..(o + 1) * rb]),
            WeightRows::Interleaved(w) => {
                let (r0, rb) = (rows.start, w.row_bytes());
                scratch::with(&GGUF_ROWS, rows.len() * rb, 0, |buf| {
                    let t0 = std::time::Instant::now();
                    w.copy_rows(rows, buf);
                    crate::exp::EXPAND.fetch_add(t0.elapsed().as_nanos() as u64, crate::exp::R);
                    crate::exp::peak(buf.len());
                    let buf = &*buf;
                    f(&|o: usize| &buf[(o - r0) * rb..(o - r0 + 1) * rb])
                })
            }
        }
    }

    /// Rows `rows` on the one-token group kernel, token after token (`stride` blocks of `xs`
    /// each): what a call too short to repack runs on an interleaved weight. `false`
    /// (nothing written) for GGUF rows.
    pub(super) fn run_groups_by_token<B: LayoutBlock>(self, rows: Range<usize>, xs: &[B], stride: usize, cols: &Columns<'_>) -> bool {
        let WeightRows::Interleaved(w) = self else { return false };
        for g in rows.start / LAYOUT_ROWS..rows.end.div_ceil(LAYOUT_ROWS) {
            for (t, x) in xs.chunks_exact(stride).enumerate() {
                let (at, y) = group_dot(w, g, x, &rows);
                cols.write(t, at.start, &y[at.start - g * LAYOUT_ROWS..at.end - g * LAYOUT_ROWS]);
            }
        }
        true
    }
}

/// Group `g` of `w` · `x`, and which of its rows lie in `rows`.
#[inline]
fn group_dot<B: LayoutBlock>(w: &Interleaved, g: usize, x: &[B], rows: &Range<usize>) -> (Range<usize>, [f32; LAYOUT_ROWS]) {
    let dot = B::dot_of(w.kernel().dot).expect("the layout and its type's tile read one activation format");
    let mut y = [0.0f32; LAYOUT_ROWS];
    dot(w.group(g), x, &mut y);
    ((g * LAYOUT_ROWS).max(rows.start)..((g + 1) * LAYOUT_ROWS).min(rows.end), y)
}

/// `out[i]` = row `r0 + i` of `w` · the one activation row `x`.
#[inline]
pub(super) fn interleaved_dots<B: LayoutBlock>(w: &Interleaved, r0: usize, x: &[B], out: &mut [f32]) {
    let rows = r0..r0 + out.len();
    for g in rows.start / LAYOUT_ROWS..rows.end.div_ceil(LAYOUT_ROWS) {
        let (at, y) = group_dot(w, g, x, &rows);
        out[at.start - r0..at.end - r0].copy_from_slice(&y[at.start - g * LAYOUT_ROWS..at.end - g * LAYOUT_ROWS]);
    }
}
