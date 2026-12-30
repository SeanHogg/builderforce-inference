//! The MoE half of a pre-norm layer. Tokens are grouped by expert, so an expert runs once per
//! layer over the rows that chose it, and its weights are asked for once.
//!
//! A token's bits do not depend on its batch, nor on how many experts the store hands out at
//! once or when each of them comes: experts run in ascending index and each adds its weighted
//! rows straight into its tokens' sums, so every sum is in that order. No buffer holds more than
//! one row per token, however many experts a token uses.

use anyhow::{ensure, Context};
use bfi_core::{for_each_row_step, in_step, reused, Backend, DType, Tensor};

use super::route::{Router, Routes};
use super::spec::MoeSpec;
use super::store::{Expert, ExpertStore};
use crate::dense::{check_gated, keep_spare, load_gated};
use crate::host_ops::add_in_place;
use crate::tutil;
use crate::weights::last_dim;

/// A layer's pre-norm, router and shared experts. Its other experts are in an [`ExpertStore`].
pub(crate) struct MoeFfn {
    layer: usize,
    spec: MoeSpec,
    norm: Tensor,
    router: Router,
    shared: Option<Expert>,
}

/// Memory one expert hands to the next.
#[derive(Default)]
struct Work {
    /// The rows that chose the expert.
    picked: Vec<f32>,
    hidden: Vec<f32>,
    /// What the expert makes of them.
    out: Vec<f32>,
}

impl MoeFfn {
    /// Layer `layer`'s weights through `get`, its pre-norm stored as `norm`.
    pub(crate) fn load(
        spec: MoeSpec,
        n_embd: usize,
        layer: usize,
        norm: &str,
        mut get: impl FnMut(&str) -> anyhow::Result<Tensor>,
    ) -> anyhow::Result<Self> {
        let norm = get(&format!("blk.{layer}.{norm}.weight"))?;
        let router = Router::load(&spec, n_embd, layer, &mut get)?;
        let shared = match spec.n_ff_shared() {
            Some(n_ff) => {
                let [gate, up, down] = load_gated(layer, "_shexp", get)?;
                check_gated([&gate, &up, &down], [n_embd, n_ff], layer, "_shexp")?;
                Some(Expert { gate, up, down })
            }
            None => None,
        };
        Ok(Self { layer, spec, norm, router, shared })
    }

    /// `x + (Σ weight · expert(h) + shared(h))` with `h = rms_norm(x)`. `spare` is hidden rows'
    /// memory, handed from one layer to the next as in [`crate::dense::Ffn::run`].
    pub(crate) fn run(&self, b: &dyn Backend, x: &Tensor, eps: f32, experts: &dyn ExpertStore, spare: &mut Vec<f32>) -> anyhow::Result<Tensor> {
        // An expert's rows are a part of the step's: they say nothing of its length.
        in_step(x.n_elems() / last_dim(x).max(1), || {
            let h = b.rms_norm(x, &self.norm, eps)?;
            let routes = self.router.route(b, &self.spec, &h)?;
            let mut y = b.alloc(&h.shape, DType::F32)?;
            let mut work = Work { hidden: std::mem::take(spare), ..Work::default() };
            self.run_experts(b, &h, &routes, experts, &mut y, &mut work)?;
            if let Some(shared) = &self.shared {
                add_in_place(&mut y, &shared.output(b, &h, &mut work.hidden, work.out)?)?;
            }
            *spare = work.hidden;
            add_in_place(&mut y, x)?;
            Ok(y)
        })
    }

    /// Add `weight · expert(h)` of every token's experts to its row of `y`.
    fn run_experts(
        &self,
        b: &dyn Backend,
        h: &Tensor,
        routes: &Routes,
        experts: &dyn ExpertStore,
        y: &mut Tensor,
        work: &mut Work,
    ) -> anyhow::Result<()> {
        let n_tokens = h.n_elems() / last_dim(h).max(1);
        let expert_of = |slot: &u32| routes.experts[*slot as usize];
        let mut slots: Vec<u32> = (0..routes.experts.len() as u32).collect();
        slots.sort_unstable_by_key(|slot| (expert_of(slot), *slot));
        let groups: Vec<&[u32]> = slots.chunk_by(|a, b| expert_of(a) == expert_of(b)).collect();

        let at_once = experts.capacity(self.layer);
        ensure!(at_once > 0, "blk.{}: there is no room for one expert", self.layer);
        for wave in groups.chunks(at_once) {
            let wanted: Vec<u32> = wave.iter().map(|group| expert_of(&group[0])).collect();
            let mut left = wave.iter();
            experts.each(self.layer, &wanted, &mut |expert| {
                let group = left.next().with_context(|| format!("blk.{}: more experts than the {} asked for", self.layer, wanted.len()))?;
                // A token has an expert once at most, so a group of all of them is `h` itself.
                let picked = if group.len() == n_tokens {
                    None
                } else {
                    Some(pick_rows(h, group, self.spec.n_used, std::mem::take(&mut work.picked))?)
                };
                let out = expert.output(b, picked.as_ref().unwrap_or(h), &mut work.hidden, std::mem::take(&mut work.out))?;
                add_weighted(y, &out, group, &routes.weights, self.spec.n_used)?;
                keep_spare(&mut work.out, out, true);
                if let Some(picked) = picked {
                    keep_spare(&mut work.picked, picked, true);
                }
                Ok(())
            })?;
            let missing = left.len();
            ensure!(missing == 0, "blk.{}: {} experts instead of {}", self.layer, wanted.len() - missing, wanted.len());
        }
        Ok(())
    }
}

/// The rows of `h` whose tokens the slots of `group` belong to, in `spare`'s memory.
fn pick_rows(h: &Tensor, group: &[u32], n_used: usize, spare: Vec<f32>) -> anyhow::Result<Tensor> {
    let (rows, n_embd) = (tutil::as_f32(h)?, last_dim(h));
    let mut picked = reused(spare, group.len() * n_embd)?;
    let from = |&slot: &u32| &rows[slot as usize / n_used * n_embd..][..n_embd];
    let mut copies: Vec<(&mut [f32], &[f32])> = picked.chunks_exact_mut(n_embd).zip(group.iter().map(from)).collect();
    for_each_row_step(&mut copies, n_embd, |(to, from)| to.copy_from_slice(from));
    Ok(tutil::f32_tensor(vec![group.len(), n_embd], picked))
}

/// Add row `i` of `out`, times its slot's weight, to the row of `y` of the token that slot
/// `group[i]` belongs to.
fn add_weighted(y: &mut Tensor, out: &Tensor, group: &[u32], weights: &[f32], n_used: usize) -> anyhow::Result<()> {
    let n_embd = last_dim(out);
    let mut sums = Vec::with_capacity(group.len());
    // A group is in slot order, so its tokens ascend: what is left of `y` starts at `next`.
    let (mut rest, mut next) = (y.as_f32_mut()?, 0);
    for (&slot, row) in group.iter().zip(tutil::as_f32(out)?.chunks_exact(n_embd)) {
        let token = slot as usize / n_used;
        let (_, from_token) = rest.split_at_mut((token - next) * n_embd);
        let (sum, after) = from_token.split_at_mut(n_embd);
        sums.push((sum, row, weights[slot as usize]));
        (rest, next) = (after, token + 1);
    }
    for_each_row_step(&mut sums, n_embd, |(sum, row, weight)| {
        sum.iter_mut().zip(row.iter()).for_each(|(s, v)| *s += *weight * v);
    });
    Ok(())
}

#[cfg(test)]
#[path = "forward_tests.rs"]
mod tests;
