//! The ONE config-driven decoder: every [`Family`] (llama, gemma3, phi3, qwen3moe, glm4moe)
//! loads into a [`DenseModel`] and runs this forward pass. What differs between families is
//! data read from the [`Family`] entry and its [`FamilyConfig`]: the Q/K norm, the Q/K/V bias,
//! the sandwich norms, the activation, the embedding scale, the per-layer RoPE and the sliding
//! window. The attention block and dense FFN are the ones qwen3 runs ([`crate::dense`]); a
//! layer with experts runs [`crate::moe`] instead of the latter ([`LayerFfn`]).

use std::sync::Arc;

use anyhow::{anyhow, Context};
use bfi_core::{Backend, RopeParams, Tensor};

use crate::arch::Model;
use crate::decoder::{self, Decoder};
use crate::dense::{residual, Attend, AttnWeights, Ffn, LayerDims, QkNorm};
use crate::family::{Family, FamilyConfig};
use crate::moe::{ExpertStore, MoeFfn};
use crate::state::{Logits, SeqState, StateLayout};

mod load;
#[cfg(test)]
pub(crate) use load::assemble;
pub(crate) use load::{load, open_streamed};

/// The FFN half of a layer.
pub(crate) enum LayerFfn {
    Dense(Ffn<Tensor>),
    Moe(MoeFfn),
}

/// One layer: its two halves plus the family's optional norms and biases.
pub(crate) struct DenseLayer {
    pub(crate) attn: AttnWeights,
    /// Q's, K's and V's bias, for a family with [`Family::qkv_bias`].
    pub(crate) qkv_bias: [Option<Tensor>; 3],
    /// `(attn_q_norm, attn_k_norm)` when [`Family::qk_norm`].
    pub(crate) qk_norm: Option<(Tensor, Tensor)>,
    pub(crate) ffn: LayerFfn,
    /// `(post_attention_norm, post_ffw_norm)` when [`Family::post_norms`].
    pub(crate) post: Option<(Tensor, Tensor)>,
}

pub(crate) struct DenseModel {
    family: Family,
    backend: Arc<dyn Backend>,
    cfg: FamilyConfig,
    /// Per layer (local layers have their own base).
    ropes: Vec<RopeParams>,
    tok_embd: Tensor,
    output_norm: Tensor,
    /// `None` = tied to `tok_embd`.
    output: Option<Tensor>,
    layers: Vec<DenseLayer>,
    /// The experts of every [`LayerFfn::Moe`]; `None` for a dense family.
    experts: Option<Arc<dyn ExpertStore>>,
}

/// The final logit soft cap, `c · tanh(x / c)` in place.
fn soft_cap(logits: &mut [f32], c: f32) {
    for x in logits {
        *x = c * (*x / c).tanh();
    }
}

impl DenseModel {
    fn dims(&self) -> LayerDims {
        self.cfg.base.layer_dims()
    }

    fn experts(&self) -> anyhow::Result<&dyn ExpertStore> {
        self.experts.as_deref().with_context(|| format!("{}: no expert weights", self.family.name))
    }
}

impl Decoder for DenseModel {
    fn hidden(&self, tokens: &[u32], pos: &[i32], state: &mut SeqState) -> anyhow::Result<Tensor> {
        let (b, cfg) = (self.backend.as_ref(), &self.cfg.base);
        let mut x = decoder::embed_step(b, &self.tok_embd, tokens, pos, state.n, cfg.n_ctx)?;
        if self.family.embed_scale {
            crate::host_ops::scale_in_place(&mut x, (cfg.n_embd as f32).sqrt())?;
        }
        let (dims, eps) = (self.dims(), cfg.rms_eps);
        let mut spare = Vec::new();
        for (i, layer) in self.layers.iter().enumerate() {
            let w = &layer.attn;
            let h = b.rms_norm(&x, &w.norm, eps)?;
            let mut qkv: [Tensor; 3] = b
                .matmul_many(&[&w.wq, &w.wk, &w.wv], &h)?
                .try_into()
                .map_err(|_| anyhow!("matmul_many: expected 3 outputs"))?;
            for (rows, bias) in qkv.iter_mut().zip(&layer.qkv_bias) {
                if let Some(bias) = bias {
                    crate::host_ops::add_in_place(rows, bias)?;
                }
            }
            let norm = layer.qk_norm.as_ref().map(|(q, k)| QkNorm { q, k, eps });
            let opts = Attend { norm, window: self.cfg.window_of(i), q_scale: self.cfg.q_scale };
            let params = &self.ropes[i];
            let rope = |t: &mut Tensor| b.rope(t, pos, params);
            let attn = dims.attend(b, qkv, opts, rope, state, i)?;
            let (post_attn, post_ffn) = match &layer.post {
                Some((a, f)) => (Some(a), Some(f)),
                None => (None, None),
            };
            x = residual(b, &w.wo, &attn, &x, post_attn, eps)?;
            x = match &layer.ffn {
                LayerFfn::Dense(ffn) => ffn.run(b, &x, eps, self.family.act, post_ffn, &mut spare)?,
                LayerFfn::Moe(ffn) => ffn.run(b, &x, eps, self.experts()?, &mut spare)?,
            };
        }
        state.n += tokens.len();
        Ok(x)
    }

    fn head(&self, x: &Tensor) -> anyhow::Result<Vec<Logits>> {
        let lm_head = decoder::lm_head(&self.output, &self.tok_embd);
        let mut rows = self.cfg.base.head(self.backend.as_ref(), x, &self.output_norm, lm_head)?;
        if let Some(c) = self.cfg.logit_softcap {
            rows.iter_mut().for_each(|r| soft_cap(&mut r.values, c));
        }
        Ok(rows)
    }
}

impl Model for DenseModel {
    fn architecture(&self) -> &'static str {
        self.family.name
    }
    fn n_layer(&self) -> usize {
        self.cfg.base.n_layer
    }
    fn n_embd(&self) -> usize {
        self.cfg.base.n_embd
    }
    fn n_vocab(&self) -> usize {
        self.cfg.base.n_vocab
    }
    fn n_ctx(&self) -> usize {
        self.cfg.base.n_ctx
    }
    fn n_head(&self) -> usize {
        self.cfg.base.n_head
    }
    fn n_head_kv(&self) -> usize {
        self.cfg.base.n_head_kv
    }
    fn head_dim(&self) -> usize {
        self.cfg.base.head_dim
    }
    fn forward(&self, tokens: &[u32], pos: &[i32], state: &mut SeqState) -> anyhow::Result<Logits> {
        decoder::forward_last(self, tokens, pos, state)
    }
    fn decoder(&self) -> Option<&dyn Decoder> {
        Some(self)
    }
    fn state_layout(&self) -> StateLayout {
        self.cfg.base.state_layout()
    }
}

#[cfg(test)]
mod tests;
