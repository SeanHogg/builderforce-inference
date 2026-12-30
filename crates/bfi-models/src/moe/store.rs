//! Where expert weights live. A layer reaches them through [`ExpertStore`] only, so whether they
//! are all in memory is the store's business.

use std::sync::Arc;

use anyhow::Context;
use bfi_core::{Backend, Tensor};
use bfi_gguf::ModelHeader;

use super::spec::MoeSpec;
use crate::dense::keep_spare;
use crate::weights::{stacked_info, WeightSource};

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
    /// Run `run` on the weights of each of `experts` of `layer`, in that order. All of them are
    /// asked for at once, and a store that has to fetch some runs each as soon as it is there,
    /// while later ones are on their way. The first error, of a fetch or of `run`, ends it.
    fn each(&self, layer: usize, experts: &[u32], run: &mut dyn FnMut(Arc<Expert>) -> anyhow::Result<()>) -> anyhow::Result<()> {
        self.get(layer, experts)?.into_iter().try_for_each(run)
    }
    /// How many experts of `layer` [`Self::get`] and [`Self::each`] can ask for at once. A layer
    /// asks for no more, and drops the handles before it asks again.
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
        let stacks = checked_stacks(src.header(), spec, n_layer, n_embd)?;
        Self::of(stacks, |(name, dims)| src.load_stacked(b, &name, dims))
    }

    /// The experts of these checked stacks; `matrices` gives those of one.
    pub(super) fn of(stacks: Vec<Option<[Stack; 3]>>, mut matrices: impl FnMut(Stack) -> anyhow::Result<Vec<Tensor>>) -> anyhow::Result<Self> {
        let layer = |stacks: Option<[Stack; 3]>| -> anyhow::Result<Vec<Arc<Expert>>> {
            let Some(stacks) = stacks else { return Ok(Vec::new()) };
            let [gates, ups, downs] = stacks.map(&mut matrices);
            let parts = gates?.into_iter().zip(ups?).zip(downs?);
            Ok(parts.map(|((gate, up), down)| Arc::new(Expert { gate, up, down })).collect())
        };
        Ok(Self { layers: stacks.into_iter().map(layer).collect::<anyhow::Result<_>>()? })
    }
}

/// One projection of all of a layer's experts: its tensor, and that one's
/// `[n_in, n_out, n_expert]`.
pub(super) type Stack = (String, [usize; 3]);

/// The projections an expert has, in the order [`Stack`]s are listed.
pub(super) const PARTS: [&str; 3] = ["gate", "up", "down"];

/// The tensor with the projection `part` of layer `i`'s experts.
pub(super) fn stack_name(i: usize, part: &str) -> String {
    format!("blk.{i}.ffn_{part}_exps.weight")
}

/// The gate, up and down stacks of each layer, `None` for a dense one, every tensor's name and
/// dims checked against the header.
pub(super) fn checked_stacks(header: &ModelHeader, spec: &MoeSpec, n_layer: usize, n_embd: usize) -> anyhow::Result<Vec<Option<[Stack; 3]>>> {
    let (n_ff, n) = (spec.n_ff_exp, spec.n_expert);
    let layer = |i: usize| -> anyhow::Result<Option<[Stack; 3]>> {
        if !spec.is_moe(i) {
            return Ok(None);
        }
        let [gate, up, down] = PARTS.map(|part| stack_name(i, part));
        let stacks = [(gate, [n_embd, n_ff, n]), (up, [n_embd, n_ff, n]), (down, [n_ff, n_embd, n])];
        for (name, dims) in &stacks {
            stacked_info(header, name, *dims)?;
        }
        Ok(Some(stacks))
    };
    (0..n_layer).map(layer).collect()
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
