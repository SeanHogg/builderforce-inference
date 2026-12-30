//! The attention half of a layer: heads with keys and values of their own, or one compressed row
//! for all of them ([`crate::mla`]).

use anyhow::anyhow;
use bfi_core::{Backend, RopeParams, Tensor};

use crate::dense::{Attend, AttnWeights, LayerDims, QkNorm};
use crate::mla::LatentAttn;
use crate::state::SeqState;

/// The attention half of a layer.
pub(crate) enum LayerAttn {
    Heads(HeadsAttn),
    Latent(LatentAttn),
}

/// Attention whose heads have keys and values of their own, or share them in groups.
pub(crate) struct HeadsAttn {
    pub(crate) weights: AttnWeights,
    /// Q's, K's and V's bias, for a family with [`crate::family::Family::qkv_bias`].
    pub(crate) qkv_bias: [Option<Tensor>; 3],
    /// `(attn_q_norm, attn_k_norm)` when [`crate::family::Family::qk_norm`].
    pub(crate) qk_norm: Option<(Tensor, Tensor)>,
}

/// What a layer's attention is given besides its weights and the hidden rows.
pub(super) struct Step<'a> {
    pub(super) b: &'a dyn Backend,
    pub(super) dims: &'a LayerDims,
    pub(super) eps: f32,
    pub(super) pos: &'a [i32],
    pub(super) rope: &'a RopeParams,
    pub(super) window: Option<usize>,
    pub(super) q_scale: Option<f32>,
    pub(super) layer: usize,
}

impl LayerAttn {
    /// The heads' outputs for the hidden rows `x`, joined, whose keys and values are added to
    /// `state`'s cache.
    pub(super) fn run(&self, step: &Step<'_>, x: &Tensor, state: &mut SeqState) -> anyhow::Result<Tensor> {
        match self {
            LayerAttn::Heads(heads) => heads.run(step, x, state),
            LayerAttn::Latent(latent) => latent.run(step.b, x, step.eps, (step.pos, step.rope), state, step.layer),
        }
    }

    /// The projection of the heads' outputs to a hidden row.
    pub(super) fn wo(&self) -> &Tensor {
        match self {
            LayerAttn::Heads(heads) => &heads.weights.wo,
            LayerAttn::Latent(latent) => &latent.wo,
        }
    }

    /// Whether the load stored any of its weights in another type than the file's.
    pub(super) fn converted(&self) -> bool {
        matches!(self, LayerAttn::Latent(latent) if latent.converted)
    }
}

impl HeadsAttn {
    fn run(&self, step: &Step<'_>, x: &Tensor, state: &mut SeqState) -> anyhow::Result<Tensor> {
        let (b, eps, w) = (step.b, step.eps, &self.weights);
        let h = b.rms_norm(x, &w.norm, eps)?;
        let mut qkv: [Tensor; 3] = b
            .matmul_many(&[&w.wq, &w.wk, &w.wv], &h)?
            .try_into()
            .map_err(|_| anyhow!("matmul_many: expected 3 outputs"))?;
        drop(h);
        for (rows, bias) in qkv.iter_mut().zip(&self.qkv_bias) {
            if let Some(bias) = bias {
                crate::host_ops::add_in_place(rows, bias)?;
            }
        }
        let norm = self.qk_norm.as_ref().map(|(q, k)| QkNorm { q, k, eps });
        let opts = Attend { norm, window: step.window, q_scale: step.q_scale };
        let rope = |t: &mut Tensor| b.rope(t, step.pos, step.rope);
        step.dims.attend(b, qkv, opts, rope, state, step.layer)
    }
}
