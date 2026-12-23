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
//! across units. Every query row is computed by the same float operations in the same
//! order whichever unit runs it and whichever rows share its unit, so the result is
//! bit-identical at any thread count and batching — and, for F32 K/V, to the former
//! per-head copy-then-attend loop.

use std::cell::Cell;

use bfi_gguf::{dequant_tensor, GgmlType};

use super::elementwise::softmax_row;
use super::gemv::{Acts, Kernel};
use crate::simd::act::{ActBlock, BlockQ8_0};
use crate::{par, scratch, simd};

thread_local! {
    /// One unit's scores: its query rows over the keys they see.
    static SCORES: Cell<Vec<f32>> = const { Cell::new(Vec::new()) };
    /// One unit's queries in `Q8_0` (for keys whose row kernel reads them).
    static QUERIES: Cell<Vec<BlockQ8_0>> = const { Cell::new(Vec::new()) };
    /// One unit's query rows: (first query value, keys seen).
    static ROWS: Cell<Vec<(usize, usize)>> = const { Cell::new(Vec::new()) };
    /// One dequantized V row.
    static VROW: Cell<Vec<f32>> = const { Cell::new(Vec::new()) };
    /// One dequantized K row (keys whose kernel dequantizes whole rows: F16).
    static KROW: Cell<Vec<f32>> = const { Cell::new(Vec::new()) };
}

/// Most scores a unit holds (its query rows × the keys they see): bounds how many
/// query tokens one unit batches at a long context.
const UNIT_SCORES: usize = 1 << 17;
/// Most query tokens one unit batches.
const MAX_UNIT_TOKENS: usize = 16;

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
    /// K/V heads on `threads` threads: as many tokens per unit as [`UNIT_SCORES`] and
    /// [`MAX_UNIT_TOKENS`] allow (blocks evened out), then each group's heads split
    /// when the units are fewer than the threads.
    pub(super) fn new((tq, reps, tk, hkv): (usize, usize, usize, usize), threads: usize) -> Self {
        let most = (UNIT_SCORES / (reps * tk).max(1)).clamp(1, MAX_UNIT_TOKENS);
        let blocks = tq.div_ceil(most).max(1);
        let tokens = tq.div_ceil(blocks).max(1);
        let split = threads.div_ceil(blocks * hkv.max(1)).clamp(1, reps.max(1));
        Plan { tokens, rows: reps.max(1).div_ceil(split) }
    }
}

/// A unit's share of one (token, K/V head) group: query heads `r0..` of token `t`.
struct Piece<'o> {
    /// (K/V head, token block, head chunk): the unit it belongs to.
    unit: (usize, usize, usize),
    t: usize,
    r0: usize,
    out: &'o mut [f32],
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
    (tq, hq, d): (usize, usize, usize),
    (tk, hkv): (usize, usize),
    causal: bool,
) -> Vec<f32> {
    let mut out = vec![0.0f32; tq * hq * d];
    if d == 0 || tq * hq == 0 {
        return out;
    }
    let reps = hq / hkv;
    let plan = Plan::new((tq, reps, tk, hkv), par::current_threads());
    let mut pieces = Vec::with_capacity(tq * hkv * reps.div_ceil(plan.rows));
    for (g, og) in out.chunks_mut(reps * d).enumerate() {
        let (t, h) = (g / hkv, g % hkv);
        for (c, ou) in og.chunks_mut(plan.rows * d).enumerate() {
            pieces.push(Piece { unit: (h, t / plan.tokens, c), t, r0: c * plan.rows, out: ou });
        }
    }
    pieces.sort_unstable_by_key(|p| (p.unit, p.t));
    let mut units: Vec<&mut [Piece<'_>]> = pieces.chunk_by_mut(|a, b| a.unit == b.unit).collect();
    let per_task = par::task_len(units.len(), 1);
    let tasks: Vec<_> = units.chunks_mut(per_task).collect();
    let visible = |t: usize| {
        let qpos = if tq == tk { t } else { tk.saturating_sub(tq) + t };
        if causal {
            (qpos + 1).min(tk)
        } else {
            tk
        }
    };
    par::for_each_task(par::Pool::for_tokens(tq), tasks, |task| {
        for unit in task.iter_mut() {
            let h = unit[0].unit.0;
            attend_unit(unit, q, d, keys, values, (h, hkv, reps), &visible);
        }
    });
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
    visible: &dyn Fn(usize) -> usize,
) {
    let n_rows: usize = pieces.iter().map(|p| p.out.len() / d).sum();
    let scale = 1.0 / (d as f32).sqrt();
    let n_qb = if keys.reads_q8_0() { d / BlockQ8_0::ELEMS } else { 0 };
    let dequant_k = keys.whole_row_dequant();
    scratch::with(&ROWS, n_rows, (0, 0), |rows| {
        let mut i = 0;
        for p in pieces.iter() {
            for r in 0..p.out.len() / d {
                rows[i] = (((p.t * hkv + h) * reps + p.r0 + r) * d, visible(p.t));
                i += 1;
            }
        }
        let n_keys = rows.iter().map(|r| r.1).max().unwrap_or(0);
        let qrow = |r: usize| &q[rows[r].0..rows[r].0 + d];
        scratch::with(&QUERIES, n_rows * n_qb, BlockQ8_0::ZERO, |qb| {
            if n_qb > 0 {
                for (r, bs) in qb.chunks_exact_mut(n_qb).enumerate() {
                    for (b, xs) in bs.iter_mut().zip(qrow(r).chunks_exact(BlockQ8_0::ELEMS)) {
                        *b = BlockQ8_0::quantize(xs);
                    }
                }
            }
            let query = |r: usize| Acts { x: qrow(r), q8k: &[], q8_0: &qb[r * n_qb..(r + 1) * n_qb] };
            // Row r's scores are `scores[r * n_keys..][..rows[r].1]`, each written below
            // before it is read; the rest of its stretch is never read.
            scratch::with(&SCORES, n_rows * n_keys, 0.0, |scores| {
                scratch::with(&KROW, if dequant_k.is_some() { d } else { 0 }, 0.0, |krow| {
                    for s in 0..n_keys {
                        let row = s * hkv + h;
                        if let Some((ty, w, rb)) = dequant_k {
                            dequant_tensor(ty, &w[row * rb..(row + 1) * rb], krow).expect("whole blocks, checked by the caller");
                        }
                        for r in (0..n_rows).filter(|&r| s < rows[r].1) {
                            let dot = match dequant_k {
                                Some(_) => simd::dot_f32(krow, qrow(r)),
                                None => keys.dot(row, &query(r)),
                            };
                            scores[r * n_keys + s] = dot * scale;
                        }
                    }
                });
                for (r, &(_, seen)) in rows.iter().enumerate() {
                    if seen > 0 {
                        softmax_row(&mut scores[r * n_keys..r * n_keys + seen]);
                    }
                }
                let weight = |r: usize, s: usize| if s < rows[r].1 { scores[r * n_keys + s] } else { 0.0 };
                scratch::with(&VROW, if values.is_packed() { d } else { 0 }, 0.0, |tmp| {
                    for s in 0..n_keys {
                        if (0..n_rows).all(|r| weight(r, s) == 0.0) {
                            continue;
                        }
                        let v = values.row(s * hkv + h, d, tmp);
                        let outs = pieces.iter_mut().flat_map(|p| p.out.chunks_mut(d));
                        for (r, o) in outs.enumerate() {
                            let w = weight(r, s);
                            if w != 0.0 {
                                simd::axpy(o, w, v);
                            }
                        }
                    }
                });
            });
        });
    });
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
