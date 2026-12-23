//! `CpuBackend::attention` / `attention_cached`: softmax(q·kᵀ·scale)·v per (token,
//! head), grouped-query (`hq / hkv` query heads share a K/V head), optionally causal.
//!
//! K and V are read where they are — an F32 tensor, or a KV cache in its own dtype
//! (`super::kv`) — never copied: a key row is dotted by the same row kernel a matmul
//! uses for that type ([`Kernel`]), a value row is dequantized (any packed type, F16
//! included) into a per-thread row and accumulated. The query heads that share a K/V
//! head are done together, so each V row is read (and dequantized) once per group and
//! each K row once per group for F32 / `Q8_0`-reading kernels.
//!
//! Work units are (token, K/V head) groups; when there are fewer groups than threads (a
//! decode step of a model with few K/V heads) each group's query rows are split across
//! units too. Every query row is computed by the same float operations in the same
//! order whichever unit runs it and whichever rows share its unit, so the result is
//! bit-identical at any thread count — and, for F32 K/V, to the former per-head
//! copy-then-attend loop.

use std::cell::Cell;

use bfi_gguf::{dequant_tensor, GgmlType};

use super::elementwise::softmax_row;
use super::gemv::{Acts, Kernel};
use crate::simd::act::{ActBlock, BlockQ8_0};
use crate::{par, scratch, simd};

thread_local! {
    /// One unit's scores: its query rows over their visible keys.
    static SCORES: Cell<Vec<f32>> = const { Cell::new(Vec::new()) };
    /// One unit's queries in `Q8_0` (for keys whose row kernel reads them).
    static QUERIES: Cell<Vec<BlockQ8_0>> = const { Cell::new(Vec::new()) };
    /// One dequantized V row.
    static VROW: Cell<Vec<f32>> = const { Cell::new(Vec::new()) };
}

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

/// `q` `[tq, hq, d]` against `tk` key/value rows `[tk, hkv, d]` (shapes already
/// checked) → `[tq, hq, d]`. Causal: query row `t` sits at position `tk - tq + t` (or
/// `t` when `tq == tk`) and sees keys `..= that`.
///
/// One token (decode) runs on the decode team, more (prefill) on rayon (`par::Pool`).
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
    let n_groups = tq * hkv;
    // Rows per unit: a whole group, or a share of one when groups are fewer than threads.
    let split = par::current_threads().div_ceil(n_groups).clamp(1, reps);
    let rows = reps.div_ceil(split);
    let mut units = Vec::with_capacity(n_groups * split);
    for (g, og) in out.chunks_mut(reps * d).enumerate() {
        for (c, ou) in og.chunks_mut(rows * d).enumerate() {
            units.push((g, c * rows, ou));
        }
    }
    let per_task = par::task_len(units.len(), 1);
    let tasks: Vec<_> = units.chunks_mut(per_task).collect();
    par::for_each_task(par::Pool::for_tokens(tq), tasks, |task| {
        for (g, r0, ou) in task.iter_mut() {
            let (t, hkv_i) = (*g / hkv, *g % hkv);
            let qpos = if tq == tk { t } else { tk.saturating_sub(tq) + t };
            let visible = if causal { (qpos + 1).min(tk) } else { tk };
            let first = *g * reps + *r0;
            let qs = &q[first * d..first * d + ou.len()];
            attend_rows(qs, d, keys, values, (hkv_i, hkv), visible, ou);
        }
    });
    out
}

/// The query rows `qs` (each `d` long) of K/V head `hkv_i` over its first `visible`
/// keys, into `out` (as many rows). Masked keys get weight 0 and are skipped: each
/// row's sums are over the same terms, in the same order, as a loop that scores them
/// -inf.
fn attend_rows(qs: &[f32], d: usize, keys: Kernel<'_>, values: Values<'_>, (hkv_i, hkv): (usize, usize), visible: usize, out: &mut [f32]) {
    let n_rows = qs.len() / d;
    let scale = 1.0 / (d as f32).sqrt();
    let n_qb = if keys.reads_q8_0() { d / BlockQ8_0::ELEMS } else { 0 };
    let n_tmp = if values.is_packed() { d } else { 0 };
    scratch::with(&QUERIES, n_rows * n_qb, BlockQ8_0::ZERO, |qb| {
        for (b, xs) in qb.iter_mut().zip(qs.chunks_exact(BlockQ8_0::ELEMS)) {
            *b = BlockQ8_0::quantize(xs);
        }
        let query = |r: usize| Acts { x: &qs[r * d..(r + 1) * d], q8k: &[], q8_0: &qb[r * n_qb..(r + 1) * n_qb] };
        // Every score is written below before it is read.
        scratch::with(&SCORES, n_rows * visible, 0.0, |scores| {
            for s in 0..visible {
                let row = s * hkv + hkv_i;
                for r in 0..n_rows {
                    scores[r * visible + s] = keys.dot(row, &query(r)) * scale;
                }
            }
            if visible > 0 {
                scores.chunks_mut(visible).for_each(softmax_row);
            }
            scratch::with(&VROW, n_tmp, 0.0, |tmp| {
                for s in 0..visible {
                    if (0..n_rows).all(|r| scores[r * visible + s] == 0.0) {
                        continue;
                    }
                    let v = values.row(s * hkv + hkv_i, d, tmp);
                    for (r, o) in out.chunks_mut(d).enumerate() {
                        let w = scores[r * visible + s];
                        if w != 0.0 {
                            simd::axpy(o, w, v);
                        }
                    }
                }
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

    #[test]
    fn regression_an_f32_head_wider_than_512_attends() {
        // regression: the V row buffer was a 512-float stack array sliced `[..d]` for
        // every V format, so F32 attention (exempt from the quantized-cache limit)
        // panicked at d > 512.
        let (tq, hq, d, tk, hkv) = (2, 2, 576, 5, 1);
        let q = synthetic_floats(tq * hq * d, 4);
        let k = synthetic_floats(tk * hkv * d, 5);
        let v = synthetic_floats(tk * hkv * d, 6);
        let got = attention_rows(&q, &k, &v, (tq, hq, d), (tk, hkv), true);
        let want = reference(&q, &k, &v, (tq, hq, d), (tk, hkv));
        assert!(got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()));
    }

    #[test]
    fn a_decode_with_two_kv_heads_splits_its_groups_and_keeps_the_bits() {
        // One token, 16 query heads over 2 K/V heads: 2 groups, fewer than the threads,
        // so each group's 8 query rows are split across units; every row must still be
        // the reference's, at any thread count.
        let (tq, hq, d, tk, hkv) = (1, 16, 64, 37, 2);
        let q = synthetic_floats(tq * hq * d, 7);
        let k = synthetic_floats(tk * hkv * d, 8);
        let v = synthetic_floats(tk * hkv * d, 9);
        let want = reference(&q, &k, &v, (tq, hq, d), (tk, hkv));
        for got in [
            attention_rows(&q, &k, &v, (tq, hq, d), (tk, hkv), true),
            par::with_sequential(|| attention_rows(&q, &k, &v, (tq, hq, d), (tk, hkv), true)),
        ] {
            assert!(got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()));
        }
    }
}
