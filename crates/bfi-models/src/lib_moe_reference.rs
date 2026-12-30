//! The MoE families' forward pass written straight from the formulas, in f32: every token by
//! itself, no batches, no groups of experts, no kernels. What the models are compared with.

use std::collections::BTreeMap;

use super::moe_fixtures::{MoeToy, HEAD_DIM, N_EMBD, N_HEAD, N_USED};

const EPS: f32 = 1e-6;
pub(super) const ROPE_BASE: f32 = 10_000.0;

pub(super) struct Reference<'a> {
    toy: &'a MoeToy,
    weights: BTreeMap<String, Vec<f32>>,
}

/// The logits after each of `tokens`.
pub(super) fn logits(toy: &MoeToy, tokens: &[u32]) -> Vec<Vec<f32>> {
    logits_by(toy, tokens, |r, i, rows| {
        let qkv: Vec<[Vec<f32>; 3]> = rows.iter().enumerate().map(|(pos, x)| r.qkv(i, pos, x)).collect();
        (0..rows.len()).map(|t| r.attention(i, &qkv[..=t])).collect()
    })
}

/// [`logits`] where `attention` gives what layer `i`'s adds to each of its rows.
pub(super) fn logits_by(toy: &MoeToy, tokens: &[u32], attention: impl Fn(&Reference<'_>, usize, &[Vec<f32>]) -> Vec<Vec<f32>>) -> Vec<Vec<f32>> {
    let weights = toy.tensors.iter().map(|t| (t.name.clone(), bfi_gguf::f32s_from_le(&t.data))).collect();
    let r = Reference { toy, weights };
    let embedding = |&t: &u32| r.weights["token_embd.weight"][t as usize * N_EMBD..][..N_EMBD].to_vec();
    let mut rows: Vec<Vec<f32>> = tokens.iter().map(embedding).collect();
    for i in 0..toy.n_layer {
        let attended = attention(&r, i, &rows);
        let layer = |(x, attended): (&Vec<f32>, &Vec<f32>)| {
            let x = add(x, attended);
            add(&x, &r.ffn(i, &x))
        };
        let next = rows.iter().zip(&attended).map(layer).collect();
        rows = next;
    }
    let head = |x: &Vec<f32>| mat(&r.weights["output.weight"], &rms(x, &r.weights["output_norm.weight"]));
    rows.iter().map(head).collect()
}

impl Reference<'_> {
    pub(super) fn optional(&self, i: usize, name: &str) -> Option<&Vec<f32>> {
        self.weights.get(&format!("blk.{i}.{name}"))
    }

    pub(super) fn weight(&self, i: usize, name: &str) -> &Vec<f32> {
        self.optional(i, name).unwrap_or_else(|| panic!("blk.{i}.{name}"))
    }

    /// The projections of the token at `pos`, Q and K normed and rotated per head.
    fn qkv(&self, i: usize, pos: usize, x: &[f32]) -> [Vec<f32>; 3] {
        let h = rms(x, self.weight(i, "attn_norm.weight"));
        ["attn_q", "attn_k", "attn_v"].map(|name| {
            let mut y = mat(self.weight(i, &format!("{name}.weight")), &h);
            if let Some(bias) = self.optional(i, &format!("{name}.bias")) {
                y = add(&y, bias);
            }
            if name == "attn_v" {
                return y;
            }
            let heads = y.chunks(HEAD_DIM).map(|head| {
                let norm = self.optional(i, &format!("{name}_norm.weight"));
                rotated(norm.map_or(head.to_vec(), |w| rms(head, w)), pos, self.toy.n_rot)
            });
            heads.collect::<Vec<_>>().concat()
        })
    }

    /// Attention of the last token of `qkv` over all of them. All heads share one K/V head.
    fn attention(&self, i: usize, qkv: &[[Vec<f32>; 3]]) -> Vec<f32> {
        let q = &qkv[qkv.len() - 1][0];
        let mut heads = Vec::with_capacity(N_HEAD * HEAD_DIM);
        for q in q.chunks(HEAD_DIM) {
            let scores = softmax(qkv.iter().map(|[_, k, _]| dot(q, k) / (HEAD_DIM as f32).sqrt()).collect());
            let zero = vec![0.0; HEAD_DIM];
            heads.extend(scores.iter().zip(qkv).fold(zero, |sum, (p, [_, _, v])| add(&sum, &scaled(v, *p))));
        }
        mat(self.weight(i, "attn_output.weight"), &heads)
    }

    fn ffn(&self, i: usize, x: &[f32]) -> Vec<f32> {
        let norm = self.optional(i, "ffn_norm.weight").unwrap_or_else(|| self.weight(i, "post_attention_norm.weight"));
        let h = rms(x, norm);
        let Some(router) = self.optional(i, "ffn_gate_inp.weight") else {
            return self.gated(i, "", 0, 1, &h);
        };
        let logits = mat(router, &h);
        let n_expert = logits.len();
        let probs = if self.toy.softmax { softmax(logits) } else { logits.iter().map(|&x| sigmoid(x)).collect() };
        let scores = match self.optional(i, "exp_probs_b.bias") {
            Some(bias) => add(&probs, bias),
            None => probs.clone(),
        };
        let mut order: Vec<usize> = (0..n_expert).collect();
        order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
        order.truncate(N_USED);
        let sum: f32 = order.iter().map(|&e| probs[e]).sum();
        order.sort_unstable();
        let mut out = vec![0.0; N_EMBD];
        for e in order {
            out = add(&out, &scaled(&self.gated(i, "_exps", e, n_expert, &h), probs[e] / sum * self.toy.scale));
        }
        if self.optional(i, "ffn_gate_shexp.weight").is_some() {
            out = add(&out, &self.gated(i, "_shexp", 0, 1, &h));
        }
        out
    }

    /// The SwiGLU FFN of `h` by the `e`-th of the `n` that tensors `ffn_*{suffix}` hold.
    fn gated(&self, i: usize, suffix: &str, e: usize, n: usize, h: &[f32]) -> Vec<f32> {
        let part = |name: &str| {
            let all = self.weight(i, &format!("{name}{suffix}.weight"));
            &all[all.len() / n * e..][..all.len() / n]
        };
        let (gate, up) = (mat(part("ffn_gate"), h), mat(part("ffn_up"), h));
        let hidden: Vec<f32> = gate.iter().zip(&up).map(|(g, u)| g * sigmoid(*g) * u).collect();
        mat(part("ffn_down"), &hidden)
    }
}

pub(super) fn add(a: &[f32], b: &[f32]) -> Vec<f32> {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(a, b)| a + b).collect()
}

pub(super) fn scaled(a: &[f32], s: f32) -> Vec<f32> {
    a.iter().map(|a| a * s).collect()
}

pub(super) fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// `w`, rows of `x`'s length, times `x`.
pub(super) fn mat(w: &[f32], x: &[f32]) -> Vec<f32> {
    w.chunks_exact(x.len()).map(|row| dot(row, x)).collect()
}

pub(super) fn rms(x: &[f32], w: &[f32]) -> Vec<f32> {
    let mean = dot(x, x) / x.len() as f32;
    x.iter().zip(w).map(|(x, w)| x / (mean + EPS).sqrt() * w).collect()
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

pub(super) fn softmax(x: Vec<f32>) -> Vec<f32> {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f32> = x.iter().map(|x| (x - max).exp()).collect();
    let sum: f32 = e.iter().sum();
    scaled(&e, 1.0 / sum)
}

/// The first `n_rot` values of a head, `i` paired with `i + n_rot/2`, turned by the position.
fn rotated(mut head: Vec<f32>, pos: usize, n_rot: usize) -> Vec<f32> {
    let half = n_rot / 2;
    for i in 0..half {
        let (sin, cos) = (pos as f32 / ROPE_BASE.powf(2.0 * i as f32 / n_rot as f32)).sin_cos();
        let (a, b) = (head[i], head[i + half]);
        (head[i], head[i + half]) = (a * cos - b * sin, a * sin + b * cos);
    }
    head
}
