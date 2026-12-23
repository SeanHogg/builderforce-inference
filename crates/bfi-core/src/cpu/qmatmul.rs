//! The integer matmul path: packed weights against activations quantized ONCE per
//! matmul (`simd::act`), through the active level's kernels (`simd::QuantDot`).
//!
//! - Decode (1 token) does not come here: `super::gemv` runs the same 1-token tiles.
//! - Prefill, at least the type's `min_tokens`: rows are split into tasks
//!   ([`task_rows`]); a task repacks its full 8-row groups into scratch ONCE
//!   (`simd::repack`), then, one L2-sized block of tokens at a time ([`token_block`]),
//!   runs every group against that block in register tiles of 8 rows × up to the group
//!   kernel's `max_tokens` tokens. A task's leftover rows, and shorter prefills, run the
//!   1-row tiles of up to the tile's `max_tokens` tokens.
//!
//! Results are written straight into the token-major output (no `[row][token]` buffer
//! and transpose): each task owns its rows' columns for every token ([`Columns`]).
//!
//! The group kernel and the 1-row tile compute the same per-(row, token) float
//! operations, and a tile computes each token alone, so a token's results are the same
//! bits on every path, alone or batched, at any thread count.
//!
//! The quantized activations and each task's repack live in per-thread reusable
//! buffers (`crate::scratch`): no allocation per matmul or task.

use std::cell::Cell;

use crate::simd::act::{quantize_rows_into, ActBlock};
use crate::simd::repack::GROUP_ROWS;
use crate::simd::tile::{group_min_tokens, MAX_TILE_TOKENS};
use crate::simd::{tile_width, GroupDot, QuantDot, QuantTile, TileFn};
use crate::{par, scratch};

/// Most weight rows per prefill task (a multiple of `GROUP_ROWS`).
const MAX_TASK_ROWS: usize = 64;
/// Tasks per pool thread a prefill aims for, so a loaded core does not stall the join.
const TASKS_PER_THREAD: usize = 4;
/// Activation bytes a task keeps hot per token block (fits L2 beside the repack).
const TOKEN_BLOCK_BYTES: usize = 128 << 10;
/// Most repacked bytes one task holds (its groups stay in L2 beside the token block).
const MAX_PACK_BYTES: usize = 256 << 10;

thread_local! {
    /// One task's repacked groups.
    static PACKED: Cell<Vec<u8>> = const { Cell::new(Vec::new()) };
}

/// A packed matmul's dimensions.
#[derive(Clone, Copy)]
struct Shape {
    n_tokens: usize,
    n_out: usize,
    n_in: usize,
    row_bytes: usize,
}

/// `out = x · Wᵀ` (`bytes`: `n_out` packed rows of `row_bytes`) through `q`'s kernels.
pub(super) fn matmul_tiled(
    q: &QuantDot,
    bytes: &[u8],
    x: &[f32],
    out: &mut [f32],
    (n_tokens, n_out, n_in, row_bytes): (usize, usize, usize, usize),
) {
    let s = Shape {
        n_tokens,
        n_out,
        n_in,
        row_bytes,
    };
    let tile_max = tile_width(q.max_tokens);
    match q.tile {
        QuantTile::Q8K(tile, group) => matmul_int(tile, tile_max, group, s, bytes, x, out),
        QuantTile::Q8_0(tile, group) => matmul_int(tile, tile_max, group, s, bytes, x, out),
    }
}

fn matmul_int<B: ActBlock>(
    tile: TileFn<B>,
    tile_max: usize,
    group: GroupDot<B>,
    s: Shape,
    bytes: &[u8],
    x: &[f32],
    out: &mut [f32],
) {
    let stride = s.n_in / B::ELEMS;
    scratch::with(B::scratch(), s.n_tokens * stride, B::ZERO, |xs| {
        quantize_rows_into(x, s.n_tokens, s.n_in, xs);
        let row = |o: usize| &bytes[o * s.row_bytes..(o + 1) * s.row_bytes];
        let group = Some(group).filter(|g| s.n_tokens >= group_min_tokens(g.min_tokens));
        let rows = task_rows(s.n_out, par::current_threads());
        let rows = match group {
            Some(g) => pack_rows(rows, stride * g.group_bytes),
            None => rows,
        };
        let cols = Columns::new(out, s.n_out);
        // Tile-only calls (spec-decode verify, small chunks) are decode-sized: they run on
        // the spinning decode team like the 1-token GEMV, not on rayon, whose wake-up per
        // call cost more than the matmul on a busy machine. Groups (prefill) stay on rayon.
        let task = |c: usize| {
            let (r0, r1) = (c * rows, ((c + 1) * rows).min(s.n_out));
            let grouped = match group {
                Some(g) => {
                    let n = (r1 - r0) / GROUP_ROWS * GROUP_ROWS;
                    run_groups(g, &row, r0, n, xs, s, &cols);
                    n
                }
                None => 0,
            };
            run_tiles(tile, tile_max, &row, r0 + grouped..r1, xs, s, &cols);
        };
        let n_tasks = s.n_out.div_ceil(rows);
        match group {
            Some(_) => par::for_each_indexed(&mut vec![(); n_tasks], |c, _| task(c)),
            None => par::for_each_task(par::Pool::Team, (0..n_tasks).collect(), task),
        }
    });
}

/// Rows per prefill task: enough tasks for every thread several times over, at most
/// [`MAX_TASK_ROWS`], a multiple of `GROUP_ROWS`.
fn task_rows(n_out: usize, threads: usize) -> usize {
    let want = n_out.div_ceil(TASKS_PER_THREAD * threads.max(1));
    want.div_ceil(GROUP_ROWS).clamp(1, MAX_TASK_ROWS / GROUP_ROWS) * GROUP_ROWS
}

/// `rows` cut so a task's repack (`per_group` bytes per 8-row group) fits
/// [`MAX_PACK_BYTES`]: a multiple of `GROUP_ROWS`, at least one group. Wide rows
/// (n_in = 8192 `Q4_K`: 92 KB a group) would otherwise spill a 64-row task out of L2.
fn pack_rows(rows: usize, per_group: usize) -> usize {
    let groups = (MAX_PACK_BYTES / per_group.max(1)).max(1);
    rows.min(groups * GROUP_ROWS)
}

/// Tokens per block whose activations (`row_bytes` each) stay hot while every group of
/// a task meets them: a multiple of `width`, at least one tile.
fn token_block(row_bytes: usize, width: usize) -> usize {
    (TOKEN_BLOCK_BYTES / row_bytes.max(1) / width).max(1) * width
}

/// Rows `r0..r0 + n_rows` (`n_rows` a multiple of `GROUP_ROWS`): repack each 8-row
/// group once, then every token block against every group in tiles of `g.max_tokens`.
fn run_groups<'a, B: ActBlock>(
    g: GroupDot<B>,
    row: &dyn Fn(usize) -> &'a [u8],
    r0: usize,
    n_rows: usize,
    xs: &[B],
    s: Shape,
    cols: &Columns,
) {
    if n_rows == 0 {
        return;
    }
    let stride = s.n_in / B::ELEMS;
    let per_group = stride * g.group_bytes;
    let width = tile_width(g.max_tokens);
    let block = token_block(stride * std::mem::size_of::<B>(), width);
    scratch::with(&PACKED, n_rows / GROUP_ROWS * per_group, 0, |packed| {
        for (i, dst) in packed.chunks_exact_mut(per_group).enumerate() {
            let rows: [&[u8]; GROUP_ROWS] = core::array::from_fn(|k| row(r0 + GROUP_ROWS * i + k));
            (g.repack)(&rows, dst);
        }
        let mut lanes = [[0.0f32; GROUP_ROWS]; MAX_TILE_TOKENS];
        for b0 in (0..s.n_tokens).step_by(block) {
            let b1 = (b0 + block).min(s.n_tokens);
            for (i, grp) in packed.chunks_exact(per_group).enumerate() {
                let r = r0 + GROUP_ROWS * i;
                for t0 in (b0..b1).step_by(width) {
                    let n = (b1 - t0).min(width);
                    (g.dot)(grp, &xs[t0 * stride..], stride, &mut lanes[..n]);
                    for (k, l) in lanes[..n].iter().enumerate() {
                        cols.write(t0 + k, r, l);
                    }
                }
            }
        }
    });
}

/// `rows` one at a time through the 1-row tile, `width` tokens per call.
fn run_tiles<'a, B: ActBlock>(
    tile: TileFn<B>,
    width: usize,
    row: &dyn Fn(usize) -> &'a [u8],
    rows: std::ops::Range<usize>,
    xs: &[B],
    s: Shape,
    cols: &Columns,
) {
    let stride = s.n_in / B::ELEMS;
    let mut vals = [0.0f32; MAX_TILE_TOKENS];
    for t0 in (0..s.n_tokens).step_by(width) {
        let n = (s.n_tokens - t0).min(width);
        for r in rows.clone() {
            tile(row(r), &xs[t0 * stride..], stride, &mut vals[..n]);
            for (k, &v) in vals[..n].iter().enumerate() {
                cols.write(t0 + k, r, std::slice::from_ref(&v));
            }
        }
    }
}

/// The token-major output `[n_tokens][n_out]`, written by row-disjoint tasks: a task
/// writes only its own rows' columns, so no two threads ever write the same element.
struct Columns<'a> {
    ptr: *mut f32,
    len: usize,
    n_out: usize,
    _out: std::marker::PhantomData<&'a mut [f32]>,
}

// SAFETY: `Columns` hands out no references; every write is to a distinct element per
// task (row-disjoint tasks, checked in bounds), and the borrow of `out` outlives the
// parallel region that uses it (the `'a` borrow).
unsafe impl Sync for Columns<'_> {}

impl<'a> Columns<'a> {
    fn new(out: &'a mut [f32], n_out: usize) -> Self {
        Self {
            ptr: out.as_mut_ptr(),
            len: out.len(),
            n_out,
            _out: std::marker::PhantomData,
        }
    }

    /// `out[t][r..r + v.len()] = v`. Callers own rows `r..r + v.len()` for every token.
    #[inline]
    fn write(&self, t: usize, r: usize, v: &[f32]) {
        let at = t * self.n_out + r;
        assert!(r + v.len() <= self.n_out && at + v.len() <= self.len, "column write out of bounds");
        // SAFETY: in bounds (checked above); the row range is owned by the calling task
        // (see the type doc), so this region is written by no other thread.
        unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), self.ptr.add(at), v.len()) };
    }
}

#[cfg(test)]
#[path = "qmatmul_tests.rs"]
mod tests;
