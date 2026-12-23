//! `CpuBackend::attention` / `attention_cached`: softmax(q·kᵀ·scale)·v per (token,
//! head), grouped-query (`hq / hkv` query heads share a K/V head), optionally causal.
//!
//! K and V are read where they are — an F32 tensor, or a KV cache in its own dtype
//! (`super::kv`) — never copied: a key row is dotted by the same row kernel a matmul
//! uses for that type ([`Kernel`]), a value row is widened / dequantized into a stack
//! row and accumulated. The query heads that share a K/V head are done together, so
//! each K and V row is read (and widened) once per group rather than once per head.
//! Every (token, K/V head) group is independent, so the groups run in parallel; each
//! query row is computed by the same float operations in the same order whatever
//! thread runs it and whichever group-mates it has, so the result is bit-identical at
//! any thread count — and, for F32 K/V, to the former per-head copy-then-attend loop.

use std::cell::Cell;

use bfi_gguf::{f16_to_f32, GgmlType};

use super::gemv::{Acts, Kernel};
use crate::simd::act::{ActBlock, BlockQ8_0};
use crate::{par, scratch, simd};

thread_local! {
    /// One group's scores: `reps` rows over its visible keys.
    static SCORES: Cell<Vec<f32>> = const { Cell::new(Vec::new()) };
    /// One group's queries in `Q8_0` (for keys whose row kernel reads them).
    static QUERIES: Cell<Vec<BlockQ8_0>> = const { Cell::new(Vec::new()) };
}

/// Widest head a quantized K/V row may have (the per-row stack buffers).
pub(super) const MAX_HEAD_DIM: usize = 512;

/// The K rows: any packed or F32 layout a matmul row kernel reads, or F16.
#[derive(Clone, Copy)]
pub(super) enum Keys<'a> {
    Rows(Kernel<'a>),
    F16(&'a [u8]),
}

/// The V rows: F32, F16, or packed rows of one GGML type with its per-block dequant.
#[derive(Clone, Copy)]
pub(super) enum Values<'a> {
    F32(&'a [f32]),
    F16(&'a [u8]),
    Packed { ty: &'static GgmlType, bytes: &'a [u8], row_bytes: usize },
}

/// F16 row `row` (of `out.len()` values) of `bytes`, widened.
#[inline]
fn widen_f16(bytes: &[u8], row: usize, out: &mut [f32]) {
    let d = out.len();
    for (o, h) in out.iter_mut().zip(bytes[2 * row * d..2 * (row + 1) * d].chunks_exact(2)) {
        *o = f16_to_f32(u16::from_le_bytes([h[0], h[1]]));
    }
}

impl Values<'_> {
    /// V row `row` as F32: in place, or widened / dequantized into `tmp`.
    #[inline]
    fn row<'t>(&'t self, row: usize, tmp: &'t mut [f32]) -> &'t [f32] {
        let d = tmp.len();
        match *self {
            Values::F32(v) => &v[row * d..row * d + d],
            Values::F16(bytes) => {
                widen_f16(bytes, row, tmp);
                tmp
            }
            Values::Packed { ty, bytes, row_bytes } => {
                let src = &bytes[row * row_bytes..(row + 1) * row_bytes];
                for (blk, o) in src.chunks_exact(ty.block_bytes).zip(tmp.chunks_exact_mut(ty.block_elems)) {
                    (ty.dequant_row)(blk, o);
                }
                tmp
            }
        }
    }
}

/// (token, K/V head) groups per parallel task: a few tasks per thread.
const TASKS_PER_THREAD: usize = 4;

/// `q` `[tq, hq, d]` against `tk` key/value rows `[tk, hkv, d]` (shapes already
/// checked; `d ≤ MAX_HEAD_DIM` for F16 / packed K/V) → `[tq, hq, d]`. Causal: query
/// row `t` sits at position `tk - tq + t` (or `t` when `tq == tk`) and sees keys
/// `..= that`.
///
/// The groups run as a few tasks per thread on `par::for_each_task` (the decode team).
pub(super) fn attend(
    q: &[f32],
    keys: Keys<'_>,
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
    let group = reps * d;
    let n_groups = tq * hkv;
    let per_task = n_groups.div_ceil(par::current_threads() * TASKS_PER_THREAD).max(1);
    let tasks: Vec<(usize, &mut [f32])> = out.chunks_mut(per_task * group).enumerate().collect();
    par::for_each_task(tasks, |(c, chunk)| {
        for (j, og) in chunk.chunks_mut(group).enumerate() {
            let g = c * per_task + j;
            let (t, hkv_i) = (g / hkv, g % hkv);
            let qpos = if tq == tk { t } else { tk.saturating_sub(tq) + t };
            let visible = if causal { (qpos + 1).min(tk) } else { tk };
            let qs = &q[g * group..(g + 1) * group];
            attend_group(qs, d, keys, values, (hkv_i, hkv), visible, og);
        }
    });
    out
}

/// The `reps` query rows `qs` (each `d` long) of K/V head `hkv_i` over its first
/// `visible` keys, into `out` (`reps` rows). Masked keys get weight 0 and are skipped:
/// each row's sums are over the same terms, in the same order, as a loop that scores
/// them -inf.
fn attend_group(qs: &[f32], d: usize, keys: Keys<'_>, values: Values<'_>, (hkv_i, hkv): (usize, usize), visible: usize, out: &mut [f32]) {
    let reps = qs.len() / d;
    let scale = 1.0 / (d as f32).sqrt();
    let n_qb = if matches!(keys, Keys::Rows(k) if k.reads_q8_0()) { d / BlockQ8_0::ELEMS } else { 0 };
    let mut tmp = [0.0f32; MAX_HEAD_DIM];
    scratch::with(&QUERIES, reps * n_qb, BlockQ8_0::ZERO, |qb| {
        for (b, xs) in qb.iter_mut().zip(qs.chunks_exact(BlockQ8_0::ELEMS)) {
            *b = BlockQ8_0::quantize(xs);
        }
        let query = |r: usize| Acts { x: &qs[r * d..(r + 1) * d], q8k: &[], q8_0: &qb[r * n_qb..(r + 1) * n_qb] };
        // Every score is written below before it is read.
        scratch::with(&SCORES, reps * visible, 0.0, |scores| {
            for s in 0..visible {
                let row = s * hkv + hkv_i;
                if let Keys::F16(bytes) = keys {
                    widen_f16(bytes, row, &mut tmp[..d]);
                }
                for r in 0..reps {
                    let dot = match keys {
                        Keys::Rows(k) => k.dot(row, &query(r)),
                        Keys::F16(_) => simd::dot_f32(&tmp[..d], query(r).x),
                    };
                    scores[r * visible + s] = dot * scale;
                }
            }
            if visible > 0 {
                scores.chunks_mut(visible).for_each(softmax_row);
            }
            for s in 0..visible {
                if (0..reps).all(|r| scores[r * visible + s] == 0.0) {
                    continue;
                }
                let v = values.row(s * hkv + hkv_i, &mut tmp[..d]);
                for (r, o) in out.chunks_mut(d).enumerate() {
                    let w = scores[r * visible + s];
                    if w != 0.0 {
                        simd::axpy(o, w, v);
                    }
                }
            }
        });
    });
}

/// `row = softmax(row)` over its finite scores (a non-finite score gets weight 0).
fn softmax_row(row: &mut [f32]) {
    let mut max = f32::NEG_INFINITY;
    for &v in row.iter() {
        if v > max {
            max = v;
        }
    }
    let mut sum = 0.0f32;
    for score in row.iter_mut() {
        if score.is_finite() {
            *score = (*score - max).exp();
            sum += *score;
        } else {
            *score = 0.0;
        }
    }
    if sum > 0.0 {
        for s in row.iter_mut() {
            *s /= sum;
        }
    }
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
    attend(q, Keys::Rows(Kernel::F32(k, dims.2)), Values::F32(v), dims, kv, causal)
}

#[cfg(test)]
mod tests {
    use super::*;
    use bfi_gguf::synthetic_floats;

    /// The former single-threaded copy-then-attend loop, verbatim: the reference the
    /// generic row path must equal bit for bit on F32 K/V.
    fn reference(q: &[f32], k: &[f32], v: &[f32], (tq, hq, d): (usize, usize, usize), (tk, hkv): (usize, usize)) -> Vec<f32> {
        let reps = hq / hkv;
        let scale = 1.0 / (d as f32).sqrt();
        let mut out = vec![0.0f32; tq * hq * d];
        for i in 0..tq * hq {
            let (t, h) = (i / hq, i % hq);
            let hkv_i = h / reps;
            let qv = &q[(t * hq + h) * d..(t * hq + h) * d + d];
            let qpos = if tq == tk { t } else { tk.saturating_sub(tq) + t };
            let mut scores = vec![0.0f32; tk];
            let mut max = f32::NEG_INFINITY;
            for s in 0..tk {
                if s > qpos {
                    scores[s] = f32::NEG_INFINITY;
                    continue;
                }
                let kv = &k[(s * hkv + hkv_i) * d..(s * hkv + hkv_i) * d + d];
                scores[s] = simd::dot_f32(qv, kv) * scale;
                max = max.max(scores[s]);
            }
            let mut sum = 0.0f32;
            for sc in scores.iter_mut() {
                if sc.is_finite() {
                    *sc = (*sc - max).exp();
                    sum += *sc;
                } else {
                    *sc = 0.0;
                }
            }
            for sc in scores.iter_mut() {
                *sc /= sum;
            }
            let ov = &mut out[i * d..(i + 1) * d];
            for (s, &w) in scores.iter().enumerate() {
                if w != 0.0 {
                    simd::axpy(ov, w, &v[(s * hkv + hkv_i) * d..(s * hkv + hkv_i) * d + d]);
                }
            }
        }
        out
    }

    #[test]
    fn regression_parallel_rows_equal_the_sequential_loop_bit_for_bit() {
        // regression: attention ran single-threaded over (head, token), then over
        // copied K/V with `dot_f32(q, k)`; the parallel in-place rows (`dot(k, q)`) must
        // produce the same bits, for prefill (tq == tk) and decode-like (tq < tk) shapes.
        // Group sizes 1 (MHA), 2, 3 and 8 (MQA); the last shape spans many tasks.
        for (tq, hq, d, tk, hkv) in [(7, 4, 16, 7, 2), (1, 4, 16, 9, 2), (3, 6, 32, 11, 2), (5, 4, 16, 5, 4), (2, 8, 32, 9, 1), (8, 8, 64, 512, 4)] {
            let q = synthetic_floats(tq * hq * d, 1);
            let k = synthetic_floats(tk * hkv * d, 2);
            let v = synthetic_floats(tk * hkv * d, 3);
            let par_out = attention_rows(&q, &k, &v, (tq, hq, d), (tk, hkv), true);
            let seq_out = par::with_sequential(|| attention_rows(&q, &k, &v, (tq, hq, d), (tk, hkv), true));
            let want = reference(&q, &k, &v, (tq, hq, d), (tk, hkv));
            assert_eq!(par_out.len(), tq * hq * d);
            for ((a, b), c) in par_out.iter().zip(&seq_out).zip(&want) {
                assert_eq!(a.to_bits(), b.to_bits());
                assert_eq!(a.to_bits(), c.to_bits(), "tq={tq} tk={tk}");
            }
        }
    }
}
