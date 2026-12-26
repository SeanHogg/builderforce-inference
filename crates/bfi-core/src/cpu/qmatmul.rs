//! The integer matmul path: packed weights against activations quantized ONCE per
//! matmul (`simd::act`), through the active level's kernels (`simd::QuantDot`).
//!
//! - Decode (1 token) does not come here: `super::gemv` runs it, to the same bits.
//! - Prefill, at least the type's `min_tokens`: rows are split into tasks
//!   ([`task_rows`]); a task repacks its full 8-row groups into scratch ONCE
//!   (`simd::repack`), then, one L2-sized block of tokens at a time ([`token_block`]),
//!   runs every group against that block in register tiles of 8 rows × up to the group
//!   kernel's `max_tokens` tokens. A task's leftover rows, and shorter prefills, run the
//!   1-row tiles of up to the tile's `max_tokens` tokens. A level with 16-row groups
//!   (`simd::wide`) runs a task's rows through those first (`super::qmatmul_wide`); the
//!   8-row groups then take what is left.
//! - A weight stored as interleaved groups (`simd::layout`) has no GGUF rows to run a tile on.
//!   Short prefills run the layout's one-token kernel token after token. Long ones pack the
//!   16-row groups from the stored ones where the level can (`WideGroup::expand`, from its own
//!   `min_tokens`) or the 8-row ones (`prefill::halves`, likewise), else run the steps above on
//!   the task's rows, first put back in GGUF order
//!   (`super::weight_rows`).
//! - Several weights that read one activation format (gate and up) run in ONE region
//!   ([`matmul_tiled_fused`]): the activations are quantized once, a task computes its
//!   rows of every weight and applies the call's [`Epilogue`] to those rows in place.
//!
//! Results are written straight into the token-major output (no `[row][token]` buffer
//! and transpose): each task owns its rows' columns for every token ([`Columns`]).
//!
//! The group kernel and the 1-row tile compute the same per-(row, token) float
//! operations, and a tile computes each token alone, so a token's results are the same
//! bits on every path, alone or batched, at any thread count; the epilogues are the
//! float ops of `add` / `swiglu`, so a fused call equals the composed ops bit for bit.
//!
//! The quantized activations and each task's repack live in per-thread reusable
//! buffers (`crate::scratch`): no allocation per matmul or task.

use std::cell::Cell;
use std::ops::Range;

use super::gemv::Epilogue;
use super::qmatmul_wide::{run_wide, with_activations};
use super::swiglu_into;
use super::weight_rows::WeightRows;
use crate::interleaved::Interleaved;
use crate::simd::act::ActBlock;
use crate::simd::layout::{LayoutBlock, LAYOUT_ROWS};
use crate::simd::prefill;
use crate::simd::repack::GROUP_ROWS;
use crate::simd::tile::{group_min_tokens, MAX_TILE_TOKENS};
use crate::simd::wide::{ExpandFn, PanelBlock, WideGroup, WIDE_ROWS};
use crate::simd::{tile_width, GroupDot, QuantDot, QuantTile, TileFn};
use crate::{par, scratch};

/// Most weight rows per prefill task (a multiple of `GROUP_ROWS`).
const MAX_TASK_ROWS: usize = 64;
/// Activation bytes a task keeps hot per token block (fits L2 beside the repack).
const TOKEN_BLOCK_BYTES: usize = 128 << 10;
/// Most repacked bytes one task holds (its groups stay in L2 beside the token block).
const MAX_PACK_BYTES: usize = 256 << 10;

thread_local! {
    /// One task's repacked groups.
    static PACKED: Cell<Vec<u8>> = const { Cell::new(Vec::new()) };
    /// One task's products of a fused call's second weight (swiglu's `up`).
    static SECOND: Cell<Vec<f32>> = const { Cell::new(Vec::new()) };
}

/// A packed matmul's dimensions.
#[derive(Clone, Copy)]
struct Shape {
    n_tokens: usize,
    n_out: usize,
    n_in: usize,
}

/// One packed weight of a tiled call: its kernels and its `n_out` rows.
pub(super) struct Weight<'a> {
    pub q: &'a QuantDot,
    pub rows: WeightRows<'a>,
}

/// A weight resolved for one activation block type `B`.
struct Operand<'a, B: 'static> {
    tile: TileFn<B>,
    tile_max: usize,
    /// The group kernel, when this call is long enough to repack.
    group: Option<GroupDot<B>>,
    /// The 16-row group kernel, on a level that has one, when `group` is used.
    wide: Option<&'static WideGroup>,
    /// On a level without that one: how a stored 16-row group becomes two of `group`'s.
    halves: Option<ExpandFn>,
    rows: WeightRows<'a>,
}

/// A stored group is a wide group's rows.
const _: () = assert!(LAYOUT_ROWS == WIDE_ROWS);

impl<'a, B: 'static> Operand<'a, B> {
    /// An interleaved weight whose stored groups the wide kernel's `expand` takes as they
    /// are, the last one with its zero rows.
    fn stored_groups(&self) -> Option<(&'static WideGroup, ExpandFn, &'a Interleaved)> {
        match (self.wide, self.rows) {
            (Some(g), WeightRows::Interleaved(w)) => Some((g, g.expand.as_ref()?.expand, w)),
            _ => None,
        }
    }
}

/// `out = x · Wᵀ` (`bytes`: `n_out` packed rows of `row_bytes`) through `q`'s kernels.
pub(super) fn matmul_tiled(
    q: &QuantDot,
    bytes: &[u8],
    x: &[f32],
    out: &mut [f32],
    (n_tokens, n_out, n_in, row_bytes): (usize, usize, usize, usize),
) {
    let ran = matmul_tiled_fused(&[Weight { q, rows: WeightRows::Gguf(bytes, row_bytes) }], x, out, (n_tokens, n_out, n_in), Epilogue::Store);
    debug_assert!(ran, "one weight reads one activation format");
}

/// `out = epilogue(x · W₀ᵀ [, x · W₁ᵀ])` in one region, the activations quantized once.
/// `false` (nothing written) when the weights read different activation formats.
pub(super) fn matmul_tiled_fused(ws: &[Weight<'_>], x: &[f32], out: &mut [f32], (n_tokens, n_out, n_in): (usize, usize, usize), epilogue: Epilogue<'_>) -> bool {
    let s = Shape { n_tokens, n_out, n_in };
    if let Some(ops) = operands(ws, n_tokens, |t| match *t {
        QuantTile::Q8K(tile, group) => Some((tile, group)),
        QuantTile::Q8_0(..) => None,
    }) {
        matmul_int(&ops, s, x, out, epilogue);
        return true;
    }
    if let Some(ops) = operands(ws, n_tokens, |t| match *t {
        QuantTile::Q8_0(tile, group) => Some((tile, group)),
        QuantTile::Q8K(..) => None,
    }) {
        matmul_int(&ops, s, x, out, epilogue);
        return true;
    }
    false
}

/// Every weight's `B` kernels, or `None` when one of them reads another format.
fn operands<'a, B>(ws: &[Weight<'a>], n_tokens: usize, pick: impl Fn(&QuantTile) -> Option<(TileFn<B>, GroupDot<B>)>) -> Option<Vec<Operand<'a, B>>> {
    ws.iter()
        .map(|w| {
            let (tile, group) = pick(&w.q.tile)?;
            let wide = prefill::wide_for(w.q.type_id, n_tokens);
            // Until then a stored weight runs its one-token kernel token by token.
            let expand = match (w.rows, wide) {
                (WeightRows::Gguf(..), _) => None,
                (_, Some(g)) => g.expand.as_ref(),
                (_, None) => prefill::halves(w.q.type_id),
            };
            let min_tokens = expand.map_or(group.min_tokens, |e| e.min_tokens);
            let group = Some(group).filter(|_| n_tokens >= group_min_tokens(min_tokens));
            Some(Operand {
                tile,
                tile_max: tile_width(w.q.max_tokens),
                group,
                wide: group.and(wide),
                halves: expand.filter(|_| wide.is_none()).map(|e| e.expand),
                rows: w.rows,
            })
        })
        .collect()
}

fn matmul_int<B: PanelBlock + LayoutBlock>(ops: &[Operand<'_, B>], s: Shape, x: &[f32], out: &mut [f32], epilogue: Epilogue<'_>) {
    let stride = s.n_in / B::ELEMS;
    // A level's kernels for one activation format read one shape of panel.
    let shape = ops.iter().find_map(|op| op.wide).map(|g| g.panel);
    debug_assert!(ops.iter().filter_map(|op| op.wide).all(|g| Some(g.panel) == shape));
    let all_wide = ops.iter().all(|op| op.wide.is_some() && (op.stored_groups().is_some() || s.n_out.is_multiple_of(WIDE_ROWS)));
    let stored = ops.iter().any(|op| matches!(op.rows, WeightRows::Interleaved(_)));
    // What 8 rows of each repacking weight take in a task's scratch.
    let packs = ops.iter().filter_map(|op| match (op.wide, op.group) {
        (Some(g), _) => Some(stride * g.group_bytes / (WIDE_ROWS / GROUP_ROWS)),
        (None, g) => g.map(|g| stride * g.group_bytes),
    });
    let rows = packed_task_rows(task_rows(s.n_out, par::current_threads()), packs, shape.is_some() || stored);
    let out = Columns::new(out, s.n_out);
    with_activations(x, (s.n_tokens, s.n_in), (!all_wide, shape), |xs: &[B], panels| {
        let task = |c: usize| {
            let r = c * rows..((c + 1) * rows).min(s.n_out);
            // The second weight's products of these rows alone: every entry the epilogue
            // reads, the tiles wrote first.
            let n_second = if ops.len() > 1 { s.n_tokens * r.len() } else { 0 };
            scratch::with(&SECOND, n_second, 0.0, |second| {
                let second = Columns::of_rows(second, r.clone());
                let cols = [&out, &second];
                for (op, col) in ops.iter().zip(cols) {
                    if op.group.is_none() && op.rows.run_groups_by_token(r.clone(), xs, stride, col) {
                        continue;
                    }
                    if let Some((g, expand, w)) = op.stored_groups() {
                        run_wide::<B>(g, &|r0, dst| expand(w.group(r0 / LAYOUT_ROWS), dst), r.clone(), panels, (stride, s.n_tokens), col);
                        continue;
                    }
                    if let (Some(g), Some(expand), WeightRows::Interleaved(w)) = (op.group, op.halves, op.rows) {
                        run_groups(g, LAYOUT_ROWS, &|r0, dst| expand(w.group(r0 / LAYOUT_ROWS), dst), r.clone(), xs, s, col);
                        continue;
                    }
                    op.rows.with(r.clone(), |row| {
                        let mut at = r.start;
                        if let Some(g) = op.wide {
                            let end = at + r.len() / WIDE_ROWS * WIDE_ROWS;
                            let repack = |r0: usize, dst: &mut [u8]| {
                                let rows: [&[u8]; WIDE_ROWS] = core::array::from_fn(|k| row(r0 + k));
                                (g.repack)(&rows, dst);
                            };
                            run_wide::<B>(g, &repack, at..end, panels, (stride, s.n_tokens), col);
                            at = end;
                        }
                        if let Some(g) = op.group {
                            let n = (r.end - at) / GROUP_ROWS * GROUP_ROWS;
                            let repack = |r0: usize, dst: &mut [u8]| {
                                let rows: [&[u8]; GROUP_ROWS] = core::array::from_fn(|k| row(r0 + k));
                                (g.repack)(&rows, dst);
                            };
                            run_groups(g, GROUP_ROWS, &repack, at..at + n, xs, s, col);
                            at += n;
                        }
                        run_tiles(op.tile, op.tile_max, row, at..r.end, xs, s, col);
                    });
                }
                match epilogue {
                    Epilogue::Store => {}
                    Epilogue::Add(residual) => cols[0].update(s.n_tokens, r, |at, y| residual[at] + y),
                    Epilogue::SwiGlu => cols[0].swiglu(cols[1], s.n_tokens, r),
                }
            });
        };
        // Decode-sized calls (spec-decode verify, small chunks) run on the spinning
        // team like the 1-token GEMV and that step's attention; prefill on rayon.
        par::for_each_task(par::Pool::for_tokens(s.n_tokens), (0..s.n_out.div_ceil(rows)).collect(), task);
    });
}

/// `rows` per task cut to what each weight's repack (`packs`: bytes per 8 rows) leaves in
/// [`MAX_PACK_BYTES`], in whole groups: of [`WIDE_ROWS`] when a weight runs those, else of
/// [`GROUP_ROWS`]. At least one group, the only case that can exceed the budget.
fn packed_task_rows(rows: usize, packs: impl Iterator<Item = usize>, wide: bool) -> usize {
    let group = if wide { WIDE_ROWS } else { GROUP_ROWS };
    packs.fold(rows.next_multiple_of(group), pack_rows).max(group) / group * group
}

/// Rows per prefill task: [`par::task_len_for`]'s share, rounded up to whole groups, at
/// most [`MAX_TASK_ROWS`].
fn task_rows(n_out: usize, threads: usize) -> usize {
    par::task_len_for(n_out, 1, threads).div_ceil(GROUP_ROWS).clamp(1, MAX_TASK_ROWS / GROUP_ROWS) * GROUP_ROWS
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
pub(super) fn token_block(row_bytes: usize, width: usize) -> usize {
    (TOKEN_BLOCK_BYTES / row_bytes.max(1) / width).max(1) * width
}

/// `rows` in 8-row groups: `pack(r0, out)` packs the `unit` rows from `r0` (one or more whole
/// groups) once, then every token block meets every group in tiles of `g.max_tokens`. Rows
/// packed past `rows.end` are dropped.
fn run_groups<B: ActBlock>(
    g: GroupDot<B>,
    unit: usize,
    pack: &dyn Fn(usize, &mut [u8]),
    rows: Range<usize>,
    xs: &[B],
    s: Shape,
    cols: &Columns,
) {
    if rows.is_empty() {
        return;
    }
    let stride = s.n_in / B::ELEMS;
    let per_group = stride * g.group_bytes;
    let width = tile_width(g.max_tokens);
    let block = token_block(stride * std::mem::size_of::<B>(), width);
    let per_unit = unit / GROUP_ROWS * per_group;
    scratch::with(&PACKED, rows.len().div_ceil(unit) * per_unit, 0, |packed| {
        for (i, dst) in packed.chunks_exact_mut(per_unit).enumerate() {
            pack(rows.start + unit * i, dst);
        }
        let mut lanes = [[0.0f32; GROUP_ROWS]; MAX_TILE_TOKENS];
        for b0 in (0..s.n_tokens).step_by(block) {
            let b1 = (b0 + block).min(s.n_tokens);
            for (i, grp) in packed.chunks_exact(per_group).enumerate().take(rows.len().div_ceil(GROUP_ROWS)) {
                let r = rows.start + GROUP_ROWS * i;
                let n_rows = (rows.end - r).min(GROUP_ROWS);
                for t0 in (b0..b1).step_by(width) {
                    let n = (b1 - t0).min(width);
                    (g.dot)(grp, &xs[t0 * stride..], stride, &mut lanes[..n]);
                    for (k, l) in lanes[..n].iter().enumerate() {
                        cols.write(t0 + k, r, &l[..n_rows]);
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

/// Token-major products `[n_tokens][rows.len()]` of the weight rows `rows`: a call's output,
/// written by row-disjoint tasks (a task writes only its own rows' columns, so no two
/// threads ever write the same element), or one task's own.
pub(super) struct Columns<'a> {
    ptr: *mut f32,
    len: usize,
    rows: Range<usize>,
    _out: std::marker::PhantomData<&'a mut [f32]>,
}

// SAFETY: `Columns` hands out no references; every write is to a distinct element per
// task (row-disjoint tasks, checked in bounds), and the borrow of `out` outlives the
// parallel region that uses it (the `'a` borrow).
unsafe impl Sync for Columns<'_> {}

impl<'a> Columns<'a> {
    fn new(out: &'a mut [f32], n_out: usize) -> Self {
        Self::of_rows(out, 0..n_out)
    }

    fn of_rows(out: &'a mut [f32], rows: Range<usize>) -> Self {
        Self {
            ptr: out.as_mut_ptr(),
            len: out.len(),
            rows,
            _out: std::marker::PhantomData,
        }
    }

    /// Where `rows` of token `t` start; a panic when they are not all held.
    #[inline]
    fn at(&self, t: usize, rows: &Range<usize>) -> usize {
        assert!(self.rows.start <= rows.start && rows.end <= self.rows.end, "column write out of bounds");
        let at = t * self.rows.len() + rows.start - self.rows.start;
        assert!(at + rows.len() <= self.len, "column write out of bounds");
        at
    }

    /// `out[t][r] = f(at, out[t][r])`, `at` its index, for every token and the caller's `rows`.
    fn update(&self, n_tokens: usize, rows: Range<usize>, f: impl Fn(usize, f32) -> f32) {
        for t in 0..n_tokens {
            let start = self.at(t, &rows);
            for at in start..start + rows.len() {
                // SAFETY: in bounds (checked above); the rows are the calling task's own.
                unsafe { *self.ptr.add(at) = f(at, *self.ptr.add(at)) };
            }
        }
    }

    /// `out[t][rows] = silu(out[t][rows]) · up[t][rows]` for every token and the caller's
    /// `rows`, which it wrote in both.
    fn swiglu(&self, up: &Columns<'_>, n_tokens: usize, rows: Range<usize>) {
        let n = rows.len();
        for t in 0..n_tokens {
            let (gate, up) = (self.ptr.wrapping_add(self.at(t, &rows)), up.ptr.wrapping_add(up.at(t, &rows)));
            // SAFETY: in bounds (`at` checks) and two buffers; the rows are the calling
            // task's own in both, so no other thread touches them.
            unsafe { swiglu_into(std::slice::from_raw_parts_mut(gate, n), std::slice::from_raw_parts(up, n)) };
        }
    }

    /// `out[t][r..r + v.len()] = v`. Callers own rows `r..r + v.len()` for every token.
    #[inline]
    pub(super) fn write(&self, t: usize, r: usize, v: &[f32]) {
        let at = self.at(t, &(r..r + v.len()));
        // SAFETY: in bounds (`at` checks); the row range is owned by the calling task
        // (see the type doc), so this region is written by no other thread.
        unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), self.ptr.add(at), v.len()) };
    }
}

#[cfg(test)]
#[path = "qmatmul_tests.rs"]
mod tests;
