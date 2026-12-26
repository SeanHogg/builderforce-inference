//! The weights every dense layer has: the two pre-norms,
//! the Q/K/V/O projections and the SwiGLU gate/up/down. qwen3 and the dense families load
//! and check them here once. The full-attention block and the gated FFN tail, which qwen35
//! runs over its own weights too, live here.

use std::borrow::Borrow;

use anyhow::ensure;
use bfi_core::{Backend, Storage, Tensor};

use crate::arch::Parts;
use crate::hadamard::{folded, Fold};
use crate::state::SeqState;
use crate::tutil;
use crate::weights::{check_in_out, last_dim};

/// A full-attention layer's per-head Q/K RMSNorm weights and their epsilon.
pub(crate) struct QkNorm<'a> {
    pub(crate) q: &'a Tensor,
    pub(crate) k: &'a Tensor,
    pub(crate) eps: f32,
}

/// How [`LayerDims::attend`] treats Q/K: the per-head norm (qwen3, gemma3) or none
/// (llama, phi3), and the sliding window of a local layer (gemma3), if any.
pub(crate) struct Attend<'a> {
    pub(crate) norm: Option<QkNorm<'a>>,
    pub(crate) window: Option<usize>,
    /// Q is multiplied by this after its norm and RoPE, before attention's `1/√head_dim`
    /// (gemma3 27B's `1/√(n_embd/n_head)`: [`crate::family::QueryScale`]).
    pub(crate) q_scale: Option<f32>,
}

/// The shapes a layer's weights must have.
pub(crate) struct LayerDims {
    pub(crate) n_embd: usize,
    pub(crate) n_ff: usize,
    pub(crate) n_head: usize,
    pub(crate) n_head_kv: usize,
    pub(crate) head_dim: usize,
}

impl LayerDims {
    pub(crate) fn new(n_embd: usize, n_ff: usize, n_head: usize, n_head_kv: usize, head_dim: usize) -> Self {
        Self { n_embd, n_ff, n_head, n_head_kv, head_dim }
    }

    /// The Q projection's width, `n_head × head_dim`.
    pub(crate) fn q_out(&self) -> usize {
        self.n_head * self.head_dim
    }

    /// The K (and V) projection's width, `n_head_kv × head_dim`.
    pub(crate) fn kv_out(&self) -> usize {
        self.n_head_kv * self.head_dim
    }

    /// The one tensor a file may hold Q (`q` rows), K and V in.
    pub(crate) fn qkv_parts(&self, q: usize) -> Parts<3> {
        ("attn_qkv.weight", [("attn_q.weight", q), ("attn_k.weight", self.kv_out()), ("attn_v.weight", self.kv_out())])
    }

    /// Full attention for layer `i` over the projected `[t, ·]` rows `q, k, v`: split into
    /// heads, Q/K RMSNorm per head, `rope` on Q then K, append K/V to `state`'s cache at
    /// `state.n` (which the caller advances after every layer), attend over the cache, and
    /// return the heads joined back to `[t, n_head × head_dim]`.
    pub(crate) fn full_attention(
        &self,
        b: &dyn Backend,
        [q, k, v]: [Tensor; 3],
        norm: QkNorm<'_>,
        rope: impl Fn(&mut Tensor) -> anyhow::Result<()>,
        state: &mut SeqState,
        i: usize,
    ) -> anyhow::Result<Tensor> {
        self.attend(b, [q, k, v], Attend { norm: Some(norm), window: None, q_scale: None }, rope, state, i)
    }

    /// [`Self::full_attention`] with the Q/K norm optional and an optional sliding window
    /// (each query sees only the last `window` keys) — the one attention block of every
    /// dense family (`crate::family`). With `Some(norm)` and no window it runs exactly the
    /// backend calls `full_attention` always ran.
    pub(crate) fn attend(
        &self,
        b: &dyn Backend,
        [q, k, v]: [Tensor; 3],
        opts: Attend<'_>,
        rope: impl Fn(&mut Tensor) -> anyhow::Result<()>,
        state: &mut SeqState,
        i: usize,
    ) -> anyhow::Result<Tensor> {
        let (t, d) = (tutil::shape_of(&q)[0], self.head_dim);
        let mut q = tutil::reshape(q, vec![t, self.n_head, d])?;
        let mut k = tutil::reshape(k, vec![t, self.n_head_kv, d])?;
        let v = tutil::reshape(v, vec![t, self.n_head_kv, d])?;
        if let Some(norm) = opts.norm {
            q = b.rms_norm(&q, norm.q, norm.eps)?;
            k = b.rms_norm(&k, norm.k, norm.eps)?;
        }
        rope(&mut q)?;
        rope(&mut k)?;
        if let Some(s) = opts.q_scale {
            crate::host_ops::scale_in_place(&mut q, s)?;
        }
        let n = state.n;
        let cache = state.host_mut()?;
        let (k_cache, v_cache) = (&mut cache.k[i], &mut cache.v[i]);
        b.kv_store(k_cache, n, &k)?;
        b.kv_store(v_cache, n, &v)?;
        let n_kv = n + t;
        let attn = match opts.window {
            Some(w) if n_kv > w => crate::host_ops::windowed_attention(b, &q, k_cache, v_cache, n, w)?,
            _ => b.attention_cached(&q, k_cache, v_cache, n_kv)?,
        };
        tutil::reshape(attn, vec![t, self.q_out()])
    }

    /// Layer `i`'s per-head Q/K RMSNorm weights are `head_dim` wide.
    pub(crate) fn check_qk_norm(&self, q_norm: &Tensor, k_norm: &Tensor, i: usize) -> anyhow::Result<()> {
        for (w, name) in [(q_norm, "attn_q_norm"), (k_norm, "attn_k_norm")] {
            ensure!(
                last_dim(w) == self.head_dim,
                "blk.{i}.{name} last dim {} != head_dim {}",
                last_dim(w),
                self.head_dim
            );
        }
        Ok(())
    }
}

/// The gated FFN activation: `silu(g)·u` (qwen, llama, phi3) or `gelu_tanh(g)·u` (gemma).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Act {
    SwiGlu,
    GeGluTanh,
}

/// `x + w·h`, or `x + rms_norm(w·h, post)` when the family norms a block's output before
/// the residual (gemma3's sandwich norms).
pub(crate) fn residual(b: &dyn Backend, w: &Tensor, h: &Tensor, x: &Tensor, post: Option<&Tensor>, eps: f32) -> anyhow::Result<Tensor> {
    match post {
        None => b.matmul_add(w, h, x),
        Some(norm) => {
            let y = b.rms_norm(&b.matmul_q(w, h)?, norm, eps)?;
            b.add(x, &y)
        }
    }
}

/// The FFN half of a pre-norm layer: its norm and the gate / up / down projections, owned
/// or borrowed from the layer that holds them.
pub(crate) struct Ffn<T> {
    pub(crate) norm: T,
    pub(crate) gate: T,
    pub(crate) up: T,
    pub(crate) down: T,
    /// The Hadamard folds of the gate's and up's shared input, and of down's.
    pub(crate) folds: [Option<Fold>; 2],
}

impl<T: Borrow<Tensor>> Ffn<T> {
    /// `x + down(act(gate·h, up·h))` with `h = rms_norm(x)`; `post`, when given, is an RMS
    /// norm on the output before the residual add (gemma3's `post_ffw_norm`).
    ///
    /// `spare` hands the hidden rows' memory, a forward pass's largest result, from one
    /// layer to the next: the caller owns it for one pass and passes it to every layer, so
    /// it is freed with the pass. Only hidden rows the backend reports reusable
    /// ([`Backend::matmul_swiglu_in`]) are left there; GeGLU never takes a spare.
    pub(crate) fn run(&self, b: &dyn Backend, x: &Tensor, eps: f32, act: Act, post: Option<&Tensor>, spare: &mut Vec<f32>) -> anyhow::Result<Tensor> {
        let (gate, up) = (self.gate.borrow(), self.up.borrow());
        let h = b.rms_norm(x, self.norm.borrow(), eps)?;
        let h = folded(&self.folds[0], b, &h)?;
        let (hidden, reusable) = match act {
            Act::SwiGlu => b.matmul_swiglu_in(std::mem::take(spare), gate, up, &h)?,
            Act::GeGluTanh => (crate::host_ops::geglu(&b.matmul_q(gate, &h)?, &b.matmul_q(up, &h)?)?, false),
        };
        let input = folded(&self.folds[1], b, &hidden)?;
        let y = residual(b, self.down.borrow(), &input, x, post, eps)?;
        drop(input);
        if let (true, Storage::F32(values)) = (reusable, hidden.storage) {
            *spare = values;
        }
        Ok(y)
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
        let mut w = |name: &str| get(&format!("blk.{i}.{name}.weight"));
        Ok(Self {
            attn_norm: w("attn_norm")?,
            wq: w("attn_q")?,
            wk: w("attn_k")?,
            wv: w("attn_v")?,
            wo: w("attn_output")?,
            ffn_norm: w("ffn_norm")?,
            gate: w("ffn_gate")?,
            up: w("ffn_up")?,
            down: w("ffn_down")?,
        })
    }

    /// The FFN half of a layer ([`Ffn::run`]).
    pub(crate) fn ffn_with(&self, b: &dyn Backend, x: &Tensor, eps: f32, act: Act, post: Option<&Tensor>, spare: &mut Vec<f32>) -> anyhow::Result<Tensor> {
        let (norm, gate, up, down) = (&self.ffn_norm, &self.gate, &self.up, &self.down);
        Ffn { norm, gate, up, down, folds: [None, None] }.run(b, x, eps, act, post, spare)
    }

    /// Every projection of layer `i` against `dims` (errors name `blk.{i}.*`).
    pub(crate) fn check(&self, dims: &LayerDims, i: usize) -> anyhow::Result<()> {
        let (e, ff, q_out, kv_out) = (dims.n_embd, dims.n_ff, dims.q_out(), dims.kv_out());
        check_in_out(&self.wq, e, q_out, i, "attn_q")?;
        check_in_out(&self.wk, e, kv_out, i, "attn_k")?;
        check_in_out(&self.wv, e, kv_out, i, "attn_v")?;
        check_in_out(&self.wo, q_out, e, i, "attn_output")?;
        check_in_out(&self.gate, e, ff, i, "ffn_gate")?;
        check_in_out(&self.up, e, ff, i, "ffn_up")?;
        check_in_out(&self.down, ff, e, i, "ffn_down")
    }
}

#[cfg(test)]
#[path = "dense_tests.rs"]
mod tests;
