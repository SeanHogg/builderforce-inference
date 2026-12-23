//! `CpuBackend::attention`: softmax(q·kᵀ·scale)·v per (token, head), grouped-query
//! (`hq / hkv` query heads share a K/V head), optionally causal.
//!
//! Every (token, head) output row is independent, so the rows run in parallel; each is
//! computed by the same code whatever thread runs it, so the result is bit-identical at
//! any thread count (and to the former single-threaded loop).

use std::cell::Cell;

use crate::{par, scratch, simd};

thread_local! {
    /// One (token, head) row's scores over the `tk` keys.
    static SCORES: Cell<Vec<f32>> = const { Cell::new(Vec::new()) };
}

/// `q` `[tq, hq, d]`, `k` / `v` `[tk, hkv, d]` (shapes already checked) → `[tq, hq, d]`.
pub(super) fn attention_rows(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    (tq, hq, d): (usize, usize, usize),
    (tk, hkv): (usize, usize),
    causal: bool,
) -> Vec<f32> {
    let reps = hq / hkv;
    let scale = 1.0 / (d as f32).sqrt();
    let mut out = vec![0.0f32; tq * hq * d];
    if d == 0 {
        return out;
    }
    par::for_each_chunk_indexed(&mut out, d, |i, ov| {
        let (t, h) = (i / hq, i % hq);
        let hkv_i = h / reps;
        let qv = &q[(t * hq + h) * d..(t * hq + h) * d + d];
        // Every score is written below before it is read.
        scratch::with(&SCORES, tk, 0.0, |scores| {
            let qpos = if tq == tk {
                t
            } else {
                tk.saturating_sub(tq) + t
            };
            let mut max = f32::NEG_INFINITY;
            for s in 0..tk {
                if causal && s > qpos {
                    scores[s] = f32::NEG_INFINITY;
                    continue;
                }
                let kv = &k[(s * hkv + hkv_i) * d..(s * hkv + hkv_i) * d + d];
                scores[s] = simd::dot_f32(qv, kv) * scale;
                if scores[s] > max {
                    max = scores[s];
                }
            }
            let mut sum = 0.0f32;
            for score in scores.iter_mut() {
                if score.is_finite() {
                    *score = (*score - max).exp();
                    sum += *score;
                } else {
                    *score = 0.0;
                }
            }
            if sum > 0.0 {
                for s in scores.iter_mut() {
                    *s /= sum;
                }
            }
            for (s, &w) in scores.iter().enumerate() {
                if w == 0.0 {
                    continue;
                }
                let vv = &v[(s * hkv + hkv_i) * d..(s * hkv + hkv_i) * d + d];
                simd::axpy(ov, w, vv);
            }
        });
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use bfi_gguf::synthetic_floats;

    /// The same rows, one after another on this thread.
    fn sequential(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        dims: (usize, usize, usize),
        kv: (usize, usize),
    ) -> Vec<f32> {
        par::with_sequential(|| attention_rows(q, k, v, dims, kv, true))
    }

    #[test]
    fn regression_parallel_rows_equal_the_sequential_loop_bit_for_bit() {
        // regression: attention ran single-threaded over (head, token); the parallel
        // rows must produce the same bits.
        let (tq, hq, d, tk, hkv) = (7, 4, 16, 9, 2);
        let q = synthetic_floats(tq * hq * d, 1);
        let k = synthetic_floats(tk * hkv * d, 2);
        let v = synthetic_floats(tk * hkv * d, 3);
        let par_out = attention_rows(&q, &k, &v, (tq, hq, d), (tk, hkv), true);
        let seq_out = sequential(&q, &k, &v, (tq, hq, d), (tk, hkv));
        assert_eq!(par_out.len(), tq * hq * d);
        for (a, b) in par_out.iter().zip(&seq_out) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
}
