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
    /// norm on the output before the residual add (gemma3's `post_ffw_norm`). `spare` hands
    /// the hidden rows' memory, a forward pass's largest result, from one layer to the next.
    pub(crate) fn run(&self, b: &dyn Backend, x: &Tensor, eps: f32, act: Act, post: Option<&Tensor>, spare: &mut Vec<f32>) -> anyhow::Result<Tensor> {
        let (gate, up) = (self.gate.borrow(), self.up.borrow());
        let h = b.rms_norm(x, self.norm.borrow(), eps)?;
        let h = folded(&self.folds[0], b, &h)?;
        let hidden = match act {
            Act::SwiGlu => b.matmul_swiglu_in(std::mem::take(spare), gate, up, &h)?,
            Act::GeGluTanh => crate::host_ops::geglu(&b.matmul_q(gate, &h)?, &b.matmul_q(up, &h)?)?,
        };
        let input = folded(&self.folds[1], b, &hidden)?;
        let y = residual(b, self.down.borrow(), &input, x, post, eps)?;
        drop(input);
        if let Storage::F32(values) = hidden.storage {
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
mod tests {
    use super::*;
    use crate::tutil::zeros_f32;

    const DIMS: LayerDims = LayerDims { n_embd: 4, n_ff: 6, n_head: 2, n_head_kv: 1, head_dim: 2 };

    impl DenseWeights {
        fn ffn(&self, b: &dyn Backend, x: &Tensor, eps: f32) -> anyhow::Result<Tensor> {
            self.ffn_with(b, x, eps, Act::SwiGlu, None, &mut Vec::new())
        }
    }

    fn f32s(shape: Vec<usize>, seed: usize) -> Tensor {
        let n = shape.iter().product();
        crate::tutil::f32_tensor(shape, crate::test_fixtures::pattern(n, seed))
    }

    /// A one-layer F32 K/V state of [`DIMS`] with room for 8 tokens, `n` of them past.
    fn state_at(n: usize) -> SeqState {
        let mut state = SeqState::allocate(&crate::StateLayout {
            n_layer: 1,
            n_ctx: 8,
            n_head_kv: 1,
            head_dim: 2,
            n_recurrent: 0,
            recurrent_shape: [0; 3],
            kv_dtype: bfi_core::DType::F32,
        });
        state.n = n;
        state
    }

    #[test]
    fn ffn_is_x_plus_down_of_swiglu_of_the_normed_rows() {
        let b = bfi_core::CpuBackend;
        let mut w = layer(0);
        (w.ffn_norm, w.gate, w.up, w.down) = (f32s(vec![4], 1), f32s(vec![6, 4], 2), f32s(vec![6, 4], 3), f32s(vec![4, 6], 4));
        let x = f32s(vec![2, 4], 5);
        let got = w.ffn(&b, &x, 1e-6).unwrap();
        let h = b.rms_norm(&x, &w.ffn_norm, 1e-6).unwrap();
        let want = b.matmul_add(&w.down, &b.matmul_swiglu(&w.gate, &w.up, &h).unwrap(), &x).unwrap();
        assert_eq!(tutil::as_f32(&got).unwrap(), tutil::as_f32(&want).unwrap());
    }

    #[test]
    fn the_hidden_rows_of_one_layer_are_the_spare_memory_of_the_next() {
        let b = bfi_core::CpuBackend;
        let mut w = layer(0);
        (w.ffn_norm, w.gate, w.up, w.down) = (f32s(vec![4], 1), f32s(vec![6, 4], 2), f32s(vec![6, 4], 3), f32s(vec![4, 6], 4));
        let x = f32s(vec![2, 4], 5);
        let mut spare = vec![f32::NAN; 40];
        let got = w.ffn_with(&b, &x, 1e-6, Act::SwiGlu, None, &mut spare).unwrap();
        assert_eq!(tutil::as_f32(&got).unwrap(), tutil::as_f32(&w.ffn(&b, &x, 1e-6).unwrap()).unwrap());
        assert_eq!(spare.len(), 2 * 6, "the hidden rows, handed back");
    }

    #[test]
    fn full_attention_caches_k_v_at_n_and_returns_the_joined_heads() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let b = bfi_core::CpuBackend;
        let mut state = state_at(3);
        let (q, k, v) = (f32s(vec![2, 4], 1), f32s(vec![2, 2], 2), f32s(vec![2, 2], 3));
        let want_v = tutil::as_f32(&v).unwrap().to_vec();
        let ones = crate::tutil::ones_f32(vec![2]);
        let ropes = AtomicUsize::new(0);
        let rope = |_: &mut Tensor| {
            ropes.fetch_add(1, Ordering::Relaxed);
            Ok(())
        };
        let norm = QkNorm { q: &ones, k: &ones, eps: 1e-6 };
        let out = DIMS.full_attention(&b, [q, k, v], norm, rope, &mut state, 0).unwrap();
        assert_eq!(tutil::shape_of(&out), [2, 4], "[t, n_head × head_dim]");
        assert_eq!(ropes.load(Ordering::Relaxed), 2, "RoPE on Q, then on K");
        assert_eq!(&tutil::as_f32(&state.host().unwrap().v[0]).unwrap()[6..10], &want_v[..], "V lands at rows n..n+t");
        assert_eq!(state.n, 3, "the caller advances n after every layer");
    }

    #[test]
    fn regression_the_q_scale_multiplies_q_after_its_norm_and_rope() {
        // regression: gemma3 27B's Q scale was only tested as a parsed number. `attend`
        // must apply it to Q alone, after the norm (which would cancel it) and RoPE. The
        // stand-in RoPE adds a constant, so scaling before it gives other bits.
        let b = bfi_core::CpuBackend;
        let (t, n_past, s) = (2, 3, 0.5f32);
        let qkv = || [f32s(vec![t, 4], 1), f32s(vec![t, 2], 2), f32s(vec![t, 2], 3)];
        let (qn, kn) = (f32s(vec![2], 4), f32s(vec![2], 5));
        let rope = |x: &mut Tensor| -> anyhow::Result<()> {
            x.as_f32_mut()?.iter_mut().for_each(|v| *v += 0.25);
            Ok(())
        };
        let bits = |x: &Tensor| tutil::as_f32(x).unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        let attended = |q_scale: Option<f32>| {
            let mut state = state_at(n_past);
            let opts = Attend { norm: Some(QkNorm { q: &qn, k: &kn, eps: 1e-6 }), window: None, q_scale };
            bits(&DIMS.attend(&b, qkv(), opts, rope, &mut state, 0).unwrap())
        };

        let [q, k, v] = qkv();
        let mut q = b.rms_norm(&tutil::reshape(q, vec![t, 2, 2]).unwrap(), &qn, 1e-6).unwrap();
        let mut k = b.rms_norm(&tutil::reshape(k, vec![t, 1, 2]).unwrap(), &kn, 1e-6).unwrap();
        rope(&mut q).unwrap();
        rope(&mut k).unwrap();
        q.as_f32_mut().unwrap().iter_mut().for_each(|x| *x *= s);
        let (mut kc, mut vc) = (zeros_f32(vec![8, 1, 2]), zeros_f32(vec![8, 1, 2]));
        b.kv_store(&mut kc, n_past, &k).unwrap();
        b.kv_store(&mut vc, n_past, &tutil::reshape(v, vec![t, 1, 2]).unwrap()).unwrap();
        let want = b.attention_cached(&q, &kc, &vc, n_past + t).unwrap();

        assert_eq!(attended(Some(s)), bits(&want));
        assert_ne!(attended(Some(s)), attended(None), "the scale reaches the output");
    }

    #[test]
    fn new_keeps_the_argument_order() {
        let d = LayerDims::new(4, 6, 2, 1, 2);
        assert_eq!((d.n_embd, d.n_ff, d.n_head, d.n_head_kv, d.head_dim), (4, 6, 2, 1, 2));
        assert_eq!((d.q_out(), d.kv_out()), (4, 2));
    }

    fn layer(i: usize) -> DenseWeights {
        DenseWeights::load(i, |name| {
            let shape = match name.trim_start_matches(&format!("blk.{i}.")) {
                "attn_q.weight" => vec![4, 4],
                "attn_k.weight" | "attn_v.weight" => vec![2, 4],
                "attn_output.weight" => vec![4, 4],
                "ffn_gate.weight" | "ffn_up.weight" => vec![6, 4],
                "ffn_down.weight" => vec![4, 6],
                _ => vec![4],
            };
            Ok(zeros_f32(shape))
        })
        .unwrap()
    }

    #[test]
    fn load_names_every_weight_by_its_layer() {
        let mut names = Vec::new();
        DenseWeights::load(3, |name| {
            names.push(name.to_string());
            Ok(zeros_f32(vec![1]))
        })
        .unwrap();
        assert_eq!(names, [
            "blk.3.attn_norm.weight",
            "blk.3.attn_q.weight",
            "blk.3.attn_k.weight",
            "blk.3.attn_v.weight",
            "blk.3.attn_output.weight",
            "blk.3.ffn_norm.weight",
            "blk.3.ffn_gate.weight",
            "blk.3.ffn_up.weight",
            "blk.3.ffn_down.weight",
        ]);
    }

    #[test]
    fn check_passes_the_right_shapes_and_names_the_wrong_one() {
        layer(0).check(&DIMS, 0).unwrap();
        let mut bad = layer(5);
        bad.wv = zeros_f32(vec![4, 4]);
        let err = bad.check(&DIMS, 5).unwrap_err().to_string();
        assert!(err.starts_with("blk.5.attn_v shape [4, 4]"), "{err}");
    }

    #[test]
    fn the_qk_norms_must_be_head_dim_wide() {
        DIMS.check_qk_norm(&zeros_f32(vec![2]), &zeros_f32(vec![2]), 1).unwrap();
        let err = DIMS.check_qk_norm(&zeros_f32(vec![2]), &zeros_f32(vec![3]), 1).unwrap_err().to_string();
        assert_eq!(err, "blk.1.attn_k_norm last dim 3 != head_dim 2");
    }
}
