//! A layer's weights by GGUF name and their shape checks: the attention half
//! ([`AttnWeights`]), the FFN half ([`Ffn::load`]), and both ([`DenseWeights`], qwen3's layer).

use bfi_core::{Backend, Tensor};

use super::{Act, Ffn, LayerDims};
use crate::weights::check_in_out;

/// The attention half of a layer: its pre-norm and the Q/K/V/O projections.
pub(crate) struct AttnWeights {
    pub(crate) norm: Tensor,
    pub(crate) wq: Tensor,
    pub(crate) wk: Tensor,
    pub(crate) wv: Tensor,
    pub(crate) wo: Tensor,
}

impl AttnWeights {
    /// Layer `i`'s, one tensor each, through `get`.
    pub(crate) fn load(i: usize, mut get: impl FnMut(&str) -> anyhow::Result<Tensor>) -> anyhow::Result<Self> {
        let mut w = |name: &str| get(&format!("blk.{i}.{name}.weight"));
        Ok(Self { norm: w("attn_norm")?, wq: w("attn_q")?, wk: w("attn_k")?, wv: w("attn_v")?, wo: w("attn_output")? })
    }

    /// Every projection of layer `i` against `dims`.
    pub(crate) fn check(&self, dims: &LayerDims, i: usize) -> anyhow::Result<()> {
        dims.check_attention([&self.wq, &self.wk, &self.wv, &self.wo], i)
    }
}

/// Layer `i`'s gate, up and down projections, named `ffn_gate{suffix}` and so on.
pub(crate) fn load_gated(i: usize, suffix: &str, mut get: impl FnMut(&str) -> anyhow::Result<Tensor>) -> anyhow::Result<[Tensor; 3]> {
    let mut w = |name: &str| get(&format!("blk.{i}.{name}{suffix}.weight"));
    Ok([w("ffn_gate")?, w("ffn_up")?, w("ffn_down")?])
}

/// [`load_gated`]'s tensors go from `n_embd` to `n_ff` and back.
pub(crate) fn check_gated([gate, up, down]: [&Tensor; 3], [n_embd, n_ff]: [usize; 2], i: usize, suffix: &str) -> anyhow::Result<()> {
    check_in_out(gate, n_embd, n_ff, i, &format!("ffn_gate{suffix}"))?;
    check_in_out(up, n_embd, n_ff, i, &format!("ffn_up{suffix}"))?;
    check_in_out(down, n_ff, n_embd, i, &format!("ffn_down{suffix}"))
}

impl Ffn<Tensor> {
    /// Layer `i`'s FFN through `get`, its pre-norm stored as `norm`.
    pub(crate) fn load(i: usize, norm: &str, mut get: impl FnMut(&str) -> anyhow::Result<Tensor>) -> anyhow::Result<Self> {
        let norm = get(&format!("blk.{i}.{norm}.weight"))?;
        let [gate, up, down] = load_gated(i, "", get)?;
        Ok(Self { norm, gate, up, down, folds: [None, None] })
    }

    /// Every projection of layer `i` against `dims`.
    pub(crate) fn check(&self, dims: &LayerDims, i: usize) -> anyhow::Result<()> {
        check_gated([&self.gate, &self.up, &self.down], [dims.n_embd, dims.n_ff], i, "")
    }
}

impl LayerDims {
    /// Layer `i`'s Q, K, V and O projections (errors name `blk.{i}.*`).
    fn check_attention(&self, [wq, wk, wv, wo]: [&Tensor; 4], i: usize) -> anyhow::Result<()> {
        let (e, q_out, kv_out) = (self.n_embd, self.q_out(), self.kv_out());
        check_in_out(wq, e, q_out, i, "attn_q")?;
        check_in_out(wk, e, kv_out, i, "attn_k")?;
        check_in_out(wv, e, kv_out, i, "attn_v")?;
        check_in_out(wo, q_out, e, i, "attn_output")
    }
}

/// A layer's norms and projections, as the forward pass reads them.
pub(crate) struct DenseWeights {
    pub(crate) attn_norm: Tensor,
    pub(crate) wq: Tensor,
    pub(crate) wk: Tensor,
    pub(crate) wv: Tensor,
    pub(crate) wo: Tensor,
    pub(crate) ffn_norm: Tensor,
    pub(crate) gate: Tensor,
    pub(crate) up: Tensor,
    pub(crate) down: Tensor,
}

impl DenseWeights {
    /// Layer `i`'s weights by GGUF name (`blk.{i}.attn_q.weight`, …) through `get`.
    pub(crate) fn load(i: usize, mut get: impl FnMut(&str) -> anyhow::Result<Tensor>) -> anyhow::Result<Self> {
        let AttnWeights { norm: attn_norm, wq, wk, wv, wo } = AttnWeights::load(i, &mut get)?;
        let Ffn { norm: ffn_norm, gate, up, down, .. } = Ffn::load(i, "ffn_norm", get)?;
        Ok(Self { attn_norm, wq, wk, wv, wo, ffn_norm, gate, up, down })
    }

    /// The FFN half of a layer ([`Ffn::run`]).
    pub(crate) fn ffn_with(&self, b: &dyn Backend, x: &Tensor, eps: f32, act: Act, post: Option<&Tensor>, spare: &mut Vec<f32>) -> anyhow::Result<Tensor> {
        let (norm, gate, up, down) = (&self.ffn_norm, &self.gate, &self.up, &self.down);
        Ffn { norm, gate, up, down, folds: [None, None] }.run(b, x, eps, act, post, spare)
    }

    /// Every projection of layer `i` against `dims` (errors name `blk.{i}.*`).
    pub(crate) fn check(&self, dims: &LayerDims, i: usize) -> anyhow::Result<()> {
        dims.check_attention([&self.wq, &self.wk, &self.wv, &self.wo], i)?;
        check_gated([&self.gate, &self.up, &self.down], [dims.n_embd, dims.n_ff], i, "")
    }
}
