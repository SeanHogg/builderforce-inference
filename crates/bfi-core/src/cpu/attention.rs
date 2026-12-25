//! `CpuBackend::attention` / `attention_cached`: softmax(q·kᵀ·scale)·v per (token,
//! head), grouped-query (`hq / hkv` query heads share a K/V head), optionally causal.
//!
//! K and V are read where they are — an F32 tensor, or a KV cache in its own dtype
//! (`super::kv`) — never copied: a key row is dotted by the same row kernel a matmul
//! uses for that type ([`Kernel`]; an F16 row is dequantized once per unit and dotted
//! with each query by the `dot_f32` that kernel ends in), a value row is dequantized
//! (any packed type, F16 included) into a per-thread row and accumulated.
//!
//! Work units ([`Plan`]) are a block of consecutive query tokens × one K/V head × the
//! query heads of that head's group: every K and V row a unit sees is read (and
//! dequantized) ONCE for all its query rows, so a spec-decode verify of `t` tokens
//! reads the cache once, not `t` times. When there are fewer units than threads (a
//! decode step of a model with few K/V heads) each group's query heads are split
//! across units. F32 K/V (read in place, so a re-read costs no dequantizing) are cut
//! into a few units a thread instead, for slack on a loaded machine. Every query row
//! is computed by the same float operations in the same order whichever unit runs it
//! and whichever rows share its unit, so the result is bit-identical at any thread
//! count and batching — and, for F32 K/V, to the former per-head copy-then-attend
//! loop.

use std::cell::Cell;

use bfi_gguf::{dequant_tensor, GgmlType};

#[cfg(test)]
use super::attention_prefetch::PREFETCH_KEYS;
use super::attention_blocks;
use super::attention_prefetch::{prefetch_ahead, PREFETCH_MIN_KEYS};
use super::elementwise::softmax_row;
use super::gemv::{Acts, Kernel};
use crate::backend::KeyWindow;
use crate::simd::act::{ActBlock, BlockQ8_0};
use crate::{par, scratch, simd};

thread_local! {
    /// One unit's scores: its query rows over the keys they see.
    static SCORES: Cell<Vec<f32>> = const { Cell::new(Vec::new()) };
    /// One unit's queries in `Q8_0` (for keys whose row kernel reads them).
    static QUERIES: Cell<Vec<BlockQ8_0>> = const { Cell::new(Vec::new()) };
    /// One unit's query rows: (first query value, keys seen, first key in its window).
    static ROWS: Cell<Vec<(usize, usize, usize)>> = const { Cell::new(Vec::new()) };
    /// One dequantized V row.
    static VROW: Cell<Vec<f32>> = const { Cell::new(Vec::new()) };
    /// One dequantized K row (keys whose kernel dequantizes whole rows: F16).
    static KROW: Cell<Vec<f32>> = const { Cell::new(Vec::new()) };
}

/// Most scores a unit holds (its query rows × the keys they see): bounds how many
/// query tokens one unit batches at a long context.
const UNIT_SCORES: usize = 1 << 17;
/// Most query tokens one unit batches.
pub(super) const MAX_UNIT_TOKENS: usize = 16;
/// Units per thread a multi-token step of K/V read in place (F32) is cut into. One
/// unit per thread lost to the former per-token split at ctx 512, t = 5..8 (1.3-1.5x),
/// because a single slow thread sets the step's time; 4 a thread matched it.
pub(super) const IN_PLACE_UNITS_PER_THREAD: usize = 4;

/// The V rows: F32 in place, or packed rows of one GGML type (F16 included).
#[derive(Clone, Copy)]
pub(super) enum Values<'a> {
    F32(&'a [f32]),
    Packed { ty: &'static GgmlType, bytes: &'a [u8], row_bytes: usize },
}

impl Values<'_> {
    /// V row `row` (`d` values) as F32: in place, or dequantized into `tmp` (`d`
    /// long for packed values, unused for F32).
    #[inline]
    fn row<'t>(&'t self, row: usize, d: usize, tmp: &'t mut [f32]) -> &'t [f32] {
        match *self {
            Values::F32(v) => &v[row * d..row * d + d],
            Values::Packed { ty, bytes, row_bytes } => {
                dequant_tensor(ty, &bytes[row * row_bytes..(row + 1) * row_bytes], tmp).expect("whole blocks, checked by the caller");
                tmp
            }
        }
    }

    fn is_packed(&self) -> bool {
        matches!(self, Values::Packed { .. })
    }
}

/// How [`attend`] cuts its work: units of `tokens` consecutive query tokens × one K/V
/// head × `rows` of that head's query heads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Plan {
    pub tokens: usize,
    pub rows: usize,
}

impl Plan {
    /// The plan for `tq` queries of `reps` heads per K/V head over `tk` keys and `hkv`
    /// K/V heads on `threads` threads: each group's heads split when the fewest units
    /// ([`MAX_UNIT_TOKENS`] tokens each) are fewer than the threads, then as many tokens
    /// per unit as [`UNIT_SCORES`] allows for the unit's own rows (blocks evened out),
    /// then the token blocks made finer until each thread has `units_per_thread` units
    /// (a one-token step keeps one).
    pub(super) fn new((tq, reps, tk, hkv): (usize, usize, usize, usize), threads: usize, units_per_thread: usize) -> Self {
        let (reps, hkv, tq) = (reps.max(1), hkv.max(1), tq.max(1));
        let split = threads.div_ceil(tq.div_ceil(MAX_UNIT_TOKENS) * hkv).clamp(1, reps);
        let rows = reps.div_ceil(split);
        let most = (UNIT_SCORES / (rows * tk).max(1)).clamp(1, MAX_UNIT_TOKENS);
        let mut blocks = tq.div_ceil(most);
        // Slack: finer token blocks until there are `units_per_thread` units a thread.
        blocks = blocks.max((threads * units_per_thread).div_ceil(reps.div_ceil(rows) * hkv)).min(tq);
        Plan { tokens: tq.div_ceil(blocks), rows }
    }
}

/// A unit's share of one (token, K/V head) group: query heads `r0..` of token `t`.
pub(super) struct Piece<'o> {
    /// (K/V head, token block, head chunk): the unit it belongs to.
    pub(super) unit: (usize, usize, usize),
    pub(super) t: usize,
    pub(super) r0: usize,
    pub(super) out: &'o mut [f32],
}

/// `q` `[tq, hq, d]` against `tk` key/value rows `[tk, hkv, d]` (shapes already
/// checked) → `[tq, hq, d]`. Causal: query row `t` sits at position `tk - tq + t` (or
/// `t` when `tq == tk`) and sees keys `..= that`.
///
/// A decode-sized step runs on the decode team, a prefill on rayon
/// (`par::Pool::for_tokens`, the same choice its matmuls make).
pub(super) fn attend(
    q: &[f32],
    keys: Kernel<'_>,
    values: Values<'_>,
    dims: (usize, usize, usize),
    kv: (usize, usize),
    causal: bool,
) -> Vec<f32> {
    attend_window(q, keys, values, dims, kv, causal, None)
}

/// The token count a call's pool comes from: the forward step's when the call is one chunk
/// of it ([`KeyWindow::n_tokens`]), so a short last chunk of a prefill stays on rayon like
/// the rest of its step; else the call's own `tq` queries.
fn step_tokens(tq: usize, window: Option<KeyWindow>) -> usize {
    window.map_or(tq, |w| w.n_tokens)
}

/// [`attend`], each query row at position `p` also blind to keys `< p + 1 - window.keys`
/// (llama.cpp `LLAMA_SWA_TYPE_STANDARD`), on the pool of [`step_tokens`]. A
/// row's scores are softmaxed over exactly its window, in key order, and its masked keys
/// weigh 0 (skipped), so a row equals [`attend`] of that row alone over its window's keys,
/// bit for bit.
pub(super) fn attend_window(
    q: &[f32],
    keys: Kernel<'_>,
    values: Values<'_>,
    (tq, hq, d): (usize, usize, usize),
    (tk, hkv): (usize, usize),
    causal: bool,
    window: Option<KeyWindow>,
) -> Vec<f32> {
    // A prefill reads its packed K/V rows from an F32 copy made once (same bits).
    if let Some(un) = super::attention_dequant::once(keys, values, (tq, tk * hkv, d), MAX_UNIT_TOKENS) {
        let keys = un.k.as_deref().map_or(keys, |k| Kernel::F32(k, d));
        let values = un.v.as_deref().map_or(values, Values::F32);
        return attend_window(q, keys, values, (tq, hq, d), (tk, hkv), causal, window);
    }
    let t_wall = super::attention_prof::now();
    let mut out = vec![0.0f32; tq * hq * d];
    if d == 0 || tq * hq == 0 {
        return out;
    }
    let reps = hq / hkv;
    // A unit re-reads its K/V rows, so more units cost only when the rows are
    // dequantized per unit (F16, packed V); rows read in place (F32) take the slack.
    let in_place = keys.whole_row_dequant().is_none() && !values.is_packed();
    let upt = if in_place { IN_PLACE_UNITS_PER_THREAD } else { 1 };
    let plan = Plan::new((tq, reps, tk, hkv), par::current_threads(), upt);
    let mut pieces = Vec::with_capacity(tq * hkv * reps.div_ceil(plan.rows));
    for (g, og) in out.chunks_mut(reps * d).enumerate() {
        let (t, h) = (g / hkv, g % hkv);
        for (c, ou) in og.chunks_mut(plan.rows * d).enumerate() {
            pieces.push(Piece { unit: (h, t / plan.tokens, c), t, r0: c * plan.rows, out: ou });
        }
    }
    let qpos = |t: usize| if tq == tk { t } else { tk.saturating_sub(tq) + t };
    // Row `t` sees keys `first(t)..visible(t)`.
    let visible = |t: usize| if causal { (qpos(t) + 1).min(tk) } else { tk };
    let first = |t: usize| window.map_or(0, |w| w.first_key(qpos(t))).min(visible(t));
    let seen = |t: usize| (first(t), visible(t));
    let run = |unit: &mut [Piece<'_>]| attend_unit(unit, q, d, keys, values, (unit[0].unit.0, hkv, reps), &seen);
    let n_tokens = step_tokens(tq, window);
    if tq == 1 {
        // One query: the pieces were pushed in unit order and each is a unit of its own,
        // so they are the tasks' units as they stand.
        let per_task = par::task_len(pieces.len(), 1);
        par::for_each_task(par::Pool::for_tokens(n_tokens), pieces.chunks_mut(per_task).collect(), |task| {
            task.iter_mut().for_each(|p| run(std::slice::from_mut(p)));
        });
        return out;
    }
    pieces.sort_unstable_by_key(|p| (p.unit, p.t));
    let mut units: Vec<&mut [Piece<'_>]> = pieces.chunk_by_mut(|a, b| a.unit == b.unit).collect();
    let per_task = par::task_len(units.len(), 1);
    let tasks: Vec<_> = units.chunks_mut(per_task).collect();
    par::for_each_task(par::Pool::for_tokens(n_tokens), tasks, |task| task.iter_mut().for_each(|unit| { let t = super::attention_prof::now(); run(unit); super::attention_prof::add(1, t) }));
    drop(units);
    drop(pieces);
    super::attention_prof::done(tq, par::current_threads(), t_wall);
    out
}

/// One unit: its query rows (K/V head `h`) over the keys each sees, into the pieces'
/// outputs. Masked keys get weight 0 and are skipped: each row's sums are over the same
/// terms, in the same order, as a loop that scores them -inf.
fn attend_unit(
    pieces: &mut [Piece<'_>],
    q: &[f32],
    d: usize,
    keys: Kernel<'_>,
    values: Values<'_>,
    (h, hkv, reps): (usize, usize, usize),
    seen: &dyn Fn(usize) -> (usize, usize),
) {
    use super::attention_prof as prof;
    let t0 = prof::now();
    let n_rows: usize = pieces.iter().map(|p| p.out.len() / d).sum();
    let scale = 1.0 / (d as f32).sqrt();
    let n_qb = if keys.reads_q8_0() { d / BlockQ8_0::ELEMS } else { 0 };
    let dequant_k = keys.whole_row_dequant();
    // Several query rows per pass, where the level has it and the unit has the rows.
    let blocks = attention_blocks::kernels(n_rows);
    scratch::with(&ROWS, n_rows, (0, 0, 0), |rows| {
        let mut i = 0;
        for p in pieces.iter() {
            let (from, to) = seen(p.t);
            for r in 0..p.out.len() / d {
                rows[i] = (((p.t * hkv + h) * reps + p.r0 + r) * d, to, from);
                i += 1;
            }
        }
        let n_keys = rows.iter().map(|r| r.1).max().unwrap_or(0);
        let prefetch = n_keys >= PREFETCH_MIN_KEYS;
        let qrow = |r: usize| &q[rows[r].0..rows[r].0 + d];
        scratch::with(&QUERIES, n_rows * n_qb, BlockQ8_0::ZERO, |qb| {
            if n_qb > 0 {
                for (r, bs) in qb.chunks_exact_mut(n_qb).enumerate() {
                    for (b, xs) in bs.iter_mut().zip(qrow(r).chunks_exact(BlockQ8_0::ELEMS)) {
                        *b = BlockQ8_0::quantize(xs);
                    }
                }
            }
            // Keys are dotted one row at a time (`Kernel::dot`), which needs no activation sums.
            let query = |r: usize| Acts {
                x: qrow(r),
                q8k: &[],
                q8_0: &qb[r * n_qb..(r + 1) * n_qb],
                q8_0_sums: &[],
            };
            // Row r's scores are `scores[r * n_keys..][..rows[r].1]`, each written below
            // before it is read; the rest of its stretch is never read.
            let rows = &*rows;
            scratch::with(&SCORES, n_rows * n_keys, 0.0, |scores| {
                // A whole F32 key row (in place, or F16 dequantized once) is dotted with each
                // query by the `dot_f32(row, q)` its row kernel ends in. F32 keys get a loop
                // of their own, so the kernel's per-row match stays out of the hot loop.
                let mut score_key = |s: usize, r0: usize, krow: &[f32]| {
                    for r in r0..n_rows {
                        scores[r * n_keys + s] = simd::dot_f32(krow, qrow(r)) * scale;
                    }
                };
                prof::add(2, t0);
                let t1 = prof::now();
                match (keys, dequant_k, blocks) {
                    (Kernel::F32(w, _), _, Some(a)) => {
                        attention_blocks::score(a, q, rows, (w, h, hkv, d), prefetch, |r, s, dot| scores[r * n_keys + s] = dot * scale);
                    }
                    (Kernel::F32(w, n_in), _, None) => {
                        for (keys_seen, r0) in key_runs(rows) {
                            let end = keys_seen.end;
                            for s in keys_seen {
                                let row = s * hkv + h;
                                if prefetch {
                                    prefetch_ahead(w, (s, end, hkv, h), n_in);
                                }
                                score_key(s, r0, &w[row * n_in..(row + 1) * n_in]);
                            }
                        }
                    }
                    (_, Some((ty, w, rb)), _) => scratch::with(&KROW, d, 0.0, |krow| {
                        for (keys_seen, r0) in key_runs(rows) {
                            let end = keys_seen.end;
                            for s in keys_seen {
                                let row = s * hkv + h;
                                if prefetch {
                                    prefetch_ahead(w, (s, end, hkv, h), rb);
                                }
                                dequant_tensor(ty, &w[row * rb..(row + 1) * rb], krow).expect("whole blocks, checked by the caller");
                                score_key(s, r0, krow);
                            }
                        }
                    }),
                    (_, None, _) => {
                        // No K prefetch here (keys read through `keys.dot`, not whole-row dequantized):
                        // this path was never timed with the hint, so it is left out rather than added
                        // unmeasured.
                        for (keys_seen, r0) in key_runs(rows) {
                            for s in keys_seen {
                                for r in r0..n_rows {
                                    scores[r * n_keys + s] = keys.dot(s * hkv + h, &query(r)) * scale;
                                }
                            }
                        }
                    }
                }
                prof::add(3, t1);
                let t2 = prof::now();
                prof::T[7].fetch_add(rows.iter().map(|r| (r.1 - r.2) as u64).sum(), std::sync::atomic::Ordering::Relaxed);
                // A windowed row's keys from the unit's first window to its own were scored too
                // (key runs share suffixes of rows); they weigh 0, and its window alone is softmaxed.
                for (r, &(_, seen, from)) in rows.iter().enumerate() {
                    let row = &mut scores[r * n_keys..r * n_keys + seen];
                    row[..from].fill(0.0);
                    if seen > from {
                        softmax_row(&mut row[from..]);
                    }
                }
                prof::add(4, t2);
                let t3 = prof::now();
                if let (Values::F32(v), Some(a)) = (values, blocks) {
                    attention_blocks::accumulate::<{ attention_blocks::KEY_BLOCK }>(a, pieces, rows.first().map_or(0, |r| r.2), |r| &scores[r * n_keys..r * n_keys + rows[r].1], (v, h, hkv, d));
                    prof::add(5, t3);
                    return;
                }
                // The unit's output rows: one piece's slice as it is (every unit of a decode),
                // else walked across its pieces.
                let mut outs = match pieces {
                    [p] => Outs::One(&mut *p.out),
                    _ => Outs::Many(pieces),
                };
                scratch::with(&VROW, if values.is_packed() { d } else { 0 }, 0.0, |tmp| {
                    for (keys_seen, r0) in key_runs(rows) {
                        let end = keys_seen.end;
                        for s in keys_seen {
                            match values {
                                Values::F32(v) if prefetch => prefetch_ahead(v, (s, end, hkv, h), d),
                                Values::Packed { bytes, row_bytes, .. } if prefetch => prefetch_ahead(bytes, (s, end, hkv, h), row_bytes),
                                _ => {}
                            }
                            if (r0..n_rows).all(|r| scores[r * n_keys + s] == 0.0) {
                                continue;
                            }
                            let v = values.row(s * hkv + h, d, tmp);
                            let w = |r: usize| scores[r * n_keys + s];
                            match &mut outs {
                                Outs::One(out) => add_value(out.chunks_mut(d), r0, w, v),
                                Outs::Many(ps) => add_value(ps.iter_mut().flat_map(|p| p.out.chunks_mut(d)), r0, w, v),
                            }
                        }
                    }
                });
            });
        });
    });
}

/// A unit's output rows ([`attend_unit`]).
enum Outs<'a, 'o> {
    One(&'a mut [f32]),
    Many(&'a mut [Piece<'o>]),
}

/// `o += w(r) · v` for every output row `r` from `r0` with a nonzero weight.
#[inline(always)]
fn add_value<'o>(outs: impl Iterator<Item = &'o mut [f32]>, r0: usize, w: impl Fn(usize) -> f32, v: &[f32]) {
    for (r, o) in outs.enumerate().skip(r0) {
        let w = w(r);
        if w != 0.0 {
            simd::axpy(o, w, v);
        }
    }
}

/// A unit's keys in runs, each with the first row that sees them: the rows are in token
/// order, so the keys a row sees never shrink along them, and the rows that see key
/// `s` are a suffix `r0..` that is the same for a whole run of keys. They start at the
/// first row's window: no later row's starts before it.
pub(super) fn key_runs(rows: &[(usize, usize, usize)]) -> impl Iterator<Item = (std::ops::Range<usize>, usize)> + '_ {
    let first = rows.first().map_or(0, |r| r.2);
    rows.iter().enumerate().scan(first, |from, (r0, &(_, seen, _))| {
        let keys = *from..seen.max(*from);
        *from = keys.end;
        Some((keys, r0))
    })
}

/// [`attend`] over F32 K/V slices.
pub(super) fn attention_rows(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    dims: (usize, usize, usize),
    kv: (usize, usize),
    causal: bool,
) -> Vec<f32> {
    attend(q, Kernel::F32(k, dims.2), Values::F32(v), dims, kv, causal)
}

#[cfg(test)]
#[path = "attention_tests.rs"]
mod tests;
