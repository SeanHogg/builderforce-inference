//! Which experts each token gets, and how much each weighs.

use std::cmp::Ordering;

use anyhow::ensure;
use bfi_core::{Backend, Tensor};

use super::spec::{Gating, MoeSpec};
use crate::tutil;
use crate::weights::check_in_out;

/// The least the chosen weights are divided by when they are normalised.
const MIN_WEIGHT_SUM: f32 = 6.103_515_6e-5;

/// A layer's router, in the precision the file has.
pub(super) struct Router {
    weight: Tensor,
    /// Added to an expert's probability to choose by, not to weigh by. F32.
    bias: Option<Tensor>,
}

/// The experts of `t` tokens, `n_used` each: token `i`'s are at `i × n_used`, best first.
#[derive(Debug, PartialEq)]
pub(super) struct Routes {
    pub(super) experts: Vec<u32>,
    pub(super) weights: Vec<f32>,
}

impl Router {
    /// Layer `i`'s router over rows of `n_embd`, through `get`.
    pub(super) fn load(spec: &MoeSpec, n_embd: usize, i: usize, mut get: impl FnMut(&str) -> anyhow::Result<Tensor>) -> anyhow::Result<Self> {
        let weight = get(&format!("blk.{i}.ffn_gate_inp.weight"))?;
        check_in_out(&weight, n_embd, spec.n_expert, i, "ffn_gate_inp")?;
        let bias = spec.bias.then(|| get(&format!("blk.{i}.exp_probs_b.bias"))).transpose()?;
        if let Some(bias) = &bias {
            ensure!(bias.n_elems() == spec.n_expert, "blk.{i}.exp_probs_b.bias shape {:?} != [{}]", bias.shape, spec.n_expert);
        }
        Ok(Self { weight, bias })
    }

    /// The experts of each of the normed rows `h`.
    pub(super) fn route(&self, b: &dyn Backend, spec: &MoeSpec, h: &Tensor) -> anyhow::Result<Routes> {
        let mut probs = b.matmul_q(&self.weight, h)?;
        match spec.gating {
            Gating::Softmax => b.softmax_inplace(&mut probs)?,
            Gating::Sigmoid => probs = b.sigmoid(&probs)?,
        }
        let bias = self.bias.as_ref().map(tutil::as_f32).transpose()?;
        Ok(choose(spec, tutil::as_f32(&probs)?, bias))
    }
}

/// The `n_used` experts of each row of `probs` with the highest `probs + bias`, the lower
/// index first where two are equal. Their weights are the probabilities without the bias.
pub(super) fn choose(spec: &MoeSpec, probs: &[f32], bias: Option<&[f32]>) -> Routes {
    let (n, k) = (spec.n_expert, spec.n_used);
    let slots = probs.len() / n * k;
    let mut routes = Routes { experts: Vec::with_capacity(slots), weights: Vec::with_capacity(slots) };
    let mut order: Vec<u32> = Vec::with_capacity(n);
    for row in probs.chunks_exact(n) {
        let score = |e: u32| row[e as usize] + bias.map_or(0.0, |b| b[e as usize]);
        let best_first = |a: &u32, b: &u32| -> Ordering { score(*b).total_cmp(&score(*a)).then(a.cmp(b)) };
        order.clear();
        order.extend(0..n as u32);
        if k < n {
            order.select_nth_unstable_by(k - 1, best_first);
        }
        let chosen = &mut order[..k];
        chosen.sort_unstable_by(best_first);
        routes.experts.extend_from_slice(chosen);
        let at = routes.weights.len();
        routes.weights.extend(chosen.iter().map(|&e| row[e as usize]));
        weigh(spec, &mut routes.weights[at..]);
    }
    routes
}

/// One token's probabilities into its weights: normalised, then scaled, as `spec` says.
fn weigh(spec: &MoeSpec, weights: &mut [f32]) {
    if spec.normalise {
        // Summed in f64, as llama.cpp does.
        let sum = weights.iter().map(|&w| f64::from(w)).sum::<f64>() as f32;
        let sum = sum.max(MIN_WEIGHT_SUM);
        weights.iter_mut().for_each(|w| *w /= sum);
    }
    if spec.scale != 0.0 && spec.scale != 1.0 {
        weights.iter_mut().for_each(|w| *w *= spec.scale);
    }
}

#[cfg(test)]
#[path = "route_tests.rs"]
mod tests;
