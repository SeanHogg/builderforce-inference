//! The integer matmul path: packed weights against activations quantized ONCE per
//! matmul (`simd::act`), through the active level's tile kernels (`simd::QuantDot`).
//!
//! - Decode (1 token): one 1-token tile per weight row, rows in parallel.
//! - Prefill: rows are split into tasks of [`ROWS_PER_TASK`]. A type with a group
//!   kernel (`Q8_0`, `Q1_0`) repacks each task's full 8-row groups into task-local
//!   scratch once (`simd::repack`) and dots every token against the group; any other
//!   type, and a task's leftover rows, run tiles of up to `max_tokens` tokens per weight
//!   row, so each weight block is unpacked once per tile.
//!
//! The group kernel and the 1-row tile compute the same per-(row, token) float
//! operations, and a tile computes each token alone, so a token's results are the same
//! bits on every path, alone or batched, at any thread count.

use crate::par;
use crate::simd::act::{quantize_rows, ActBlock};
use crate::simd::repack::{GROUP_BLOCK_BYTES, GROUP_ROWS};
use crate::simd::{GroupDot, TileFn};

use super::matmul::transpose_into;

/// Weight rows per parallel prefill task (a multiple of `GROUP_ROWS`): each task walks
/// its rows once per token tile, so the tile's activations stay in L1/L2 while the rows
/// stream.
const ROWS_PER_TASK: usize = 16;

/// A packed matmul's dimensions and the tile width of its kernel.
#[derive(Clone, Copy)]
pub(super) struct Shape {
    pub n_tokens: usize,
    pub n_out: usize,
    pub n_in: usize,
    pub row_bytes: usize,
    pub max_tokens: usize,
}

/// `out = x · Wᵀ` on the integer path (`group`: the type's interleaved-rows kernel).
pub(super) fn matmul_int<B: ActBlock>(
    tile: TileFn<B>,
    group: Option<GroupDot<B>>,
    s: Shape,
    bytes: &[u8],
    x: &[f32],
    out: &mut [f32],
) {
    let stride = s.n_in / B::ELEMS;
    let xs = quantize_rows::<B>(x, s.n_tokens, s.n_in);
    let row = |o: usize| &bytes[o * s.row_bytes..(o + 1) * s.row_bytes];
    if s.n_tokens <= 1 {
        par::for_each_indexed(out, |o, dst| {
            tile(row(o), &xs, stride, std::slice::from_mut(dst))
        });
        return;
    }
    let n_tokens = s.n_tokens;
    let mut cols = vec![0.0f32; s.n_out * n_tokens];
    par::for_each_chunk_indexed(&mut cols, ROWS_PER_TASK * n_tokens, |c, chunk| {
        let r0 = c * ROWS_PER_TASK;
        let n_rows = chunk.len() / n_tokens;
        let grouped = match group {
            Some(g) => {
                let n = n_rows / GROUP_ROWS * GROUP_ROWS;
                run_groups(
                    g,
                    &|r| row(r0 + r),
                    n,
                    &xs,
                    stride,
                    &mut chunk[..n * n_tokens],
                );
                n
            }
            None => 0,
        };
        for t0 in (0..n_tokens).step_by(s.max_tokens) {
            let t1 = (t0 + s.max_tokens).min(n_tokens);
            let xt = &xs[t0 * stride..];
            for r in grouped..n_rows {
                tile(row(r0 + r), xt, stride, &mut chunk[r * n_tokens..][t0..t1]);
            }
        }
    });
    transpose_into(&cols, out, n_tokens, s.n_out);
}

/// Rows `0..n_rows` (a multiple of `GROUP_ROWS`) of a task, 8 at a time: repack the
/// group, then one group dot per token into `cols` (`[row][token]`).
fn run_groups<'a, B: ActBlock>(
    g: GroupDot<B>,
    row: &dyn Fn(usize) -> &'a [u8],
    n_rows: usize,
    xs: &[B],
    stride: usize,
    cols: &mut [f32],
) {
    let n_tokens = cols.len() / n_rows.max(1);
    let mut packed = vec![0u8; stride * GROUP_BLOCK_BYTES];
    let mut lane = [0.0f32; GROUP_ROWS];
    for g0 in (0..n_rows).step_by(GROUP_ROWS) {
        let rows: [&[u8]; GROUP_ROWS] = core::array::from_fn(|i| row(g0 + i));
        (g.repack)(&rows, &mut packed);
        for t in 0..n_tokens {
            (g.dot)(&packed, &xs[t * stride..(t + 1) * stride], &mut lane);
            for (i, &v) in lane.iter().enumerate() {
                cols[(g0 + i) * n_tokens + t] = v;
            }
        }
    }
}
