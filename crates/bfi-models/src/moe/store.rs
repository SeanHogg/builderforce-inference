//! Where expert weights live. A layer reaches them through [`ExpertStore`] only, so whether they
//! are all in memory is the store's business.

use std::sync::Arc;

use anyhow::Context;
use bfi_core::{Backend, Tensor};

use super::spec::MoeSpec;
use crate::dense::keep_spare;
use crate::weights::WeightSource;

/// One expert's SwiGLU projections; the shared experts are one too.
pub(crate) struct Expert {
    pub(crate) gate: Tensor,
    pub(crate) up: Tensor,
    pub(crate) down: Tensor,
}

impl Expert {
    /// `down(silu(gate·h) ⊙ up·h)` for the rows `h`, in `out`'s memory. `spare` is hidden rows'
    /// memory, handed from one call to the next ([`Backend::matmul_swiglu_in`]).
    pub(super) fn output(&self, b: &dyn Backend, h: &Tensor, spare: &mut Vec<f32>, out: Vec<f32>) -> anyhow::Result<Tensor> {
        let (hidden, reusable) = b.matmul_swiglu_in(std::mem::take(spare), &self.gate, &self.up, h)?;
        let y = b.matmul_q_in(out, &self.down, &hidden)?;
        keep_spare(spare, hidden, reusable);
        Ok(y)
    }
}

/// The expert weights of a model.
pub(crate) trait ExpertStore: Send + Sync {
    /// The weights of `experts` of `layer`, in that order, all usable until the handles drop.
    fn get(&self, layer: usize, experts: &[u32]) -> anyhow::Result<Vec<Arc<Expert>>>;
    /// How many experts of `layer` [`Self::get`] can hand out at once. A layer asks for no
    /// more, and drops the handles before it asks again.
    fn capacity(&self, layer: usize) -> usize;
}

/// Every expert of the model, placed at load.
pub(crate) struct ResidentExperts {
    /// By layer; a dense layer has none.
    layers: Vec<Vec<Arc<Expert>>>,
}

impl ResidentExperts {
    /// The experts of the `n_layer` layers of `src`'s model, whose rows are `n_embd` wide. They
    /// are most of the file, so none is placed until every one's name and dims are checked.
    pub(crate) fn load(src: &WeightSource<'_>, b: &dyn Backend, spec: &MoeSpec, n_layer: usize, n_embd: usize) -> anyhow::Result<Self> {
        let (n_ff, n) = (spec.n_ff_exp, spec.n_expert);
        let stacks = |i: usize| {
            [("gate", [n_embd, n_ff, n]), ("up", [n_embd, n_ff, n]), ("down", [n_ff, n_embd, n])]
                .map(|(part, dims)| (format!("blk.{i}.ffn_{part}_exps.weight"), dims))
        };
        for (name, dims) in (0..n_layer).filter(|&i| spec.is_moe(i)).flat_map(stacks) {
            src.stacked_info(&name, dims)?;
        }
        let layer = |i: usize| -> anyhow::Result<Vec<Arc<Expert>>> {
            if !spec.is_moe(i) {
                return Ok(Vec::new());
            }
            let [gates, ups, downs] = stacks(i).map(|(name, dims)| src.load_stacked(b, &name, dims));
            let parts = gates?.into_iter().zip(ups?).zip(downs?);
            Ok(parts.map(|((gate, up), down)| Arc::new(Expert { gate, up, down })).collect())
        };
        Ok(Self { layers: (0..n_layer).map(layer).collect::<anyhow::Result<_>>()? })
    }
}

impl ExpertStore for ResidentExperts {
    fn get(&self, layer: usize, experts: &[u32]) -> anyhow::Result<Vec<Arc<Expert>>> {
        let held = self.layers.get(layer).map(Vec::as_slice).unwrap_or_default();
        let expert = |&e: &u32| held.get(e as usize).cloned().with_context(|| format!("blk.{layer} has no expert {e}"));
        experts.iter().map(expert).collect()
    }

    fn capacity(&self, layer: usize) -> usize {
        self.layers.get(layer).map_or(0, Vec::len)
    }
}
