//! qwen35 (Bonsai): hybrid gated-delta (~75%) + full attention (~25%).
//!
//! Spec: [`SPEC.md`](./SPEC.md). qwen3 stays the dense all-full-attn baseline.

use std::sync::Arc;

use anyhow::{anyhow, ensure, Context};
use bfi_core::{Backend, DType, GatedDeltaParams, RopeParams, Tensor};
use bfi_gguf::GgufFile;

use crate::arch::{ArchReg, Architecture, Model};
use crate::decoder::{self, Decoder};
use crate::dense::{DenseWeights, LayerDims, QkNorm};
use crate::state::{Logits, SeqState, StateLayout};
use crate::tutil;

mod load;

pub(crate) use load::default_is_recurrent;
use crate::lora::LoraAdapter;
use crate::weights::WeightSource;
use load::{load_layer, load_mtp, parse_config, rope_sections};

pub const ARCH_NAME: &str = "qwen35";

pub struct Qwen35Arch;

pub static QWEN35: Qwen35Arch = Qwen35Arch;

inventory::submit! {
    ArchReg(&QWEN35)
}

struct Qwen35Config {
    n_layer: usize,
    n_embd: usize,
    n_ff: usize,
    n_vocab: usize,
    n_ctx: usize,
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    rms_eps: f32,
    rope_freq_base: f32,
    n_rot: usize,
    /// `true` = gated-delta (linear) layer.
    layer_recurrent: Vec<bool>,
    /// The KV cache type of the full-attention layers (`crate::kv_cache`).
    kv_dtype: DType,
}

enum AttnKind {
    Full {
        q_norm: Tensor,
        k_norm: Tensor,
    },
    Delta {
        conv: Option<Tensor>,
        a_gate: Option<Tensor>,
        beta: Option<Tensor>,
    },
}

struct Qwen35Layer {
    attn: AttnKind,
    dense: DenseWeights,
}

pub(crate) struct Qwen35Model {
    backend: Arc<dyn Backend>,
    cfg: Qwen35Config,
    rope: RopeParams,
    pub(crate) tok_embd: Tensor,
    output_norm: Tensor,
    /// `None` when tied to `tok_embd` ([`decoder::lm_head`]).
    pub(crate) output: Option<Tensor>,
    layers: Vec<Qwen35Layer>,
    mtp: Vec<(String, Tensor)>,
}


impl Architecture for Qwen35Arch {
    fn name(&self) -> &'static str {
        ARCH_NAME
    }

    fn load_gguf_adapted(
        &self,
        file: &GgufFile,
        backend: Arc<dyn Backend>,
        adapter: Option<&LoraAdapter>,
    ) -> anyhow::Result<Box<dyn Model>> {
        Ok(Box::new(Qwen35Model::load(file, backend, adapter)?))
    }
}

impl Qwen35Model {
    pub(crate) fn load(file: &GgufFile, backend: Arc<dyn Backend>, adapter: Option<&LoraAdapter>) -> anyhow::Result<Self> {
        let src = WeightSource::new(file, adapter);
        let header = file.header();
        let mut cfg = parse_config(header)?;

        let tok_embd = src.load(backend.as_ref(), "token_embd.weight")?;
        ensure!(
            tok_embd.shape.len() >= 2,
            "token_embd.weight expected [n_vocab, n_embd], got {:?}",
            tok_embd.shape
        );
        cfg.n_vocab = tok_embd.shape[0];
        ensure!(
            tok_embd.shape[1] == cfg.n_embd,
            "token_embd n_embd {} != embedding_length {}",
            tok_embd.shape[1],
            cfg.n_embd
        );

        let mut layers = Vec::with_capacity(cfg.n_layer);
        for i in 0..cfg.n_layer {
            layers.push(load_layer(src, backend.as_ref(), i, &cfg)?);
        }

        let output_norm = src.load(backend.as_ref(), "output_norm.weight")?;
        let output = match header.tensor("output.weight") {
            Ok(_) => Some(src.load(backend.as_ref(), "output.weight")?),
            Err(_) => None,
        };

        let mtp = load_mtp(src, backend.as_ref(), cfg.n_layer)?;

        let sections = rope_sections(header, cfg.n_rot);
        let rope = RopeParams {
            n_dims: cfg.head_dim,
            n_ctx: cfg.n_ctx,
            freq_base: cfg.rope_freq_base,
            freq_scale: 1.0,
            ext_factor: 0.0,
            attn_factor: 1.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
            n_rot: cfg.n_rot,
            sections: Some(sections),
            neox: false,
        };

        Ok(Self {
            backend,
            cfg,
            rope,
            tok_embd,
            output_norm,
            output,
            layers,
            mtp,
        })
    }
}

/// A delta layer's Q, K and V (`[t, channels]` each) through its causal conv, which runs
/// over their channels side by side; without a conv they pass as they are, uncopied.
///
/// `history` ([`SeqState::conv_history`]) is the conv's last `min(n, kernel - 1)` input rows:
/// they go in front of this call's, so a token's window reaches the same rows, in the same
/// order, however the sequence is cut into calls.
pub(crate) fn conv_qkv(
    b: &dyn Backend,
    conv: Option<&Tensor>,
    qkv: [Tensor; 3],
    history: &mut Option<Tensor>,
) -> anyhow::Result<[Tensor; 3]> {
    let Some(kernel) = conv else { return Ok(qkv) };
    let sizes = qkv.each_ref().map(|x| x.shape.last().copied().unwrap_or(0));
    let new = tutil::concat_last(&qkv)?;
    let (held, x) = match history.as_ref() {
        Some(h) => (h.shape[0], tutil::concat_rows(h, &new)?),
        None => (0, new),
    };
    let mut mixed = b.conv1d_causal(&x, kernel)?;
    let n = x.shape[0];
    if held > 0 {
        mixed = tutil::rows(&mixed, held..n)?;
    }
    let keep = kernel.shape.last().map_or(0, |k| k.saturating_sub(1)).min(n);
    *history = (keep > 0).then(|| tutil::rows(&x, n - keep..n)).transpose()?;
    <[Tensor; 3]>::try_from(tutil::split_last(&mixed, &sizes)?).map_err(|p| anyhow!("mixed QKV split into {}", p.len()))
}

impl Decoder for Qwen35Model {
    fn hidden(&self, tokens: &[u32], pos: &[i32], state: &mut SeqState) -> anyhow::Result<Tensor> {
        let b = self.backend.as_ref();
        let mut x = decoder::embed_step(b, &self.tok_embd, tokens, pos, state.n, self.cfg.n_ctx)?;
        let t = tokens.len();

        let n_head = self.cfg.n_head;
        let n_kv = self.cfg.n_head_kv;
        let d = self.cfg.head_dim;
        let q_dim = n_head * d;
        let eps = self.cfg.rms_eps;
        let cfg = &self.cfg;
        let dims = LayerDims::new(cfg.n_embd, cfg.n_ff, n_head, n_kv, d);

        for (i, layer) in self.layers.iter().enumerate() {
            let h = b.rms_norm(&x, &layer.dense.attn_norm, eps)?;
            // Q, K, V (and a delta layer's gate / beta projections) in one region.
            let mut ws = vec![&layer.dense.wq, &layer.dense.wk, &layer.dense.wv];
            if let AttnKind::Delta { a_gate, beta, .. } = &layer.attn {
                ws.extend(a_gate.iter().chain(beta.iter()));
            }
            let mut proj = b.matmul_many(&ws, &h)?.into_iter();
            let mut next = || proj.next().context("matmul_many: one output per weight");
            let (q, k, v) = (next()?, next()?, next()?);

            let attn = match &layer.attn {
                AttnKind::Delta {
                    conv,
                    a_gate,
                    beta,
                } => {
                    let [q, k, v] = conv_qkv(b, conv.as_ref(), [q, k, v], state.conv_history(i))?;
                    let mut q = tutil::reshape(q, vec![t, n_head, d])?;
                    let mut k = tutil::reshape(k, vec![t, n_kv, d])?;
                    let v = tutil::reshape(v, vec![t, n_kv, d])?;
                    q = b.l2_norm(&q, eps)?;
                    k = b.l2_norm(&k, eps)?;
                    let g = match a_gate {
                        Some(_) => b.softplus(&next()?)?,
                        None => tutil::zeros_f32(vec![t, n_kv]),
                    };
                    let beta_t = match beta {
                        Some(_) => b.sigmoid(&next()?)?,
                        None => tutil::ones_f32(vec![t, n_kv]),
                    };
                    let rec = state.recurrent[i].get_or_insert_with(|| {
                        tutil::zeros_f32(vec![n_kv, d, d])
                    });
                    let attn = b.gated_delta_step(GatedDeltaParams {
                        q: &q,
                        k: &k,
                        v: &v,
                        g: &g,
                        beta: &beta_t,
                        state: rec,
                    })?;
                    tutil::reshape(attn, vec![t, q_dim])?
                }
                AttnKind::Full { q_norm, k_norm } => {
                    let norm = QkNorm { q: q_norm, k: k_norm, eps };
                    let rope = |x: &mut Tensor| b.rope_multi(x, pos, &self.rope);
                    dims.full_attention(b, [q, k, v], norm, rope, state, i)?
                }
            };
            x = b.matmul_add(&layer.dense.wo, &attn, &x)?;

            x = layer.dense.ffn(b, &x, eps)?;
        }

        // MTP tensors live on `self.mtp` and are never forwarded.

        state.n += t;
        Ok(x)
    }

    fn head(&self, x: &Tensor) -> anyhow::Result<Vec<Logits>> {
        let (b, cfg) = (self.backend.as_ref(), &self.cfg);
        let lm_head = decoder::lm_head(&self.output, &self.tok_embd);
        decoder::norm_head(b, x, &self.output_norm, cfg.rms_eps, lm_head, cfg.n_vocab)
    }
}

impl Model for Qwen35Model {
    fn architecture(&self) -> &'static str {
        ARCH_NAME
    }
    fn n_layer(&self) -> usize {
        self.cfg.n_layer
    }
    fn n_embd(&self) -> usize {
        self.cfg.n_embd
    }
    fn n_vocab(&self) -> usize {
        self.cfg.n_vocab
    }
    fn n_ctx(&self) -> usize {
        self.cfg.n_ctx
    }
    fn n_head(&self) -> usize {
        self.cfg.n_head
    }
    fn n_head_kv(&self) -> usize {
        self.cfg.n_head_kv
    }
    fn head_dim(&self) -> usize {
        self.cfg.head_dim
    }
    fn mtp_loaded(&self) -> usize {
        self.mtp.len()
    }

    fn forward(&self, tokens: &[u32], pos: &[i32], state: &mut SeqState) -> anyhow::Result<Logits> {
        decoder::forward_last(self, tokens, pos, state)
    }
    fn decoder(&self) -> Option<&dyn Decoder> {
        Some(self)
    }

    fn state_layout(&self) -> StateLayout {
        let n_recurrent = self
            .cfg
            .layer_recurrent
            .iter()
            .filter(|r| **r)
            .count();
        StateLayout {
            n_layer: self.cfg.n_layer,
            n_ctx: self.cfg.n_ctx,
            n_head_kv: self.cfg.n_head_kv,
            head_dim: self.cfg.head_dim,
            n_recurrent,
            recurrent_shape: if n_recurrent > 0 {
                [self.cfg.n_head_kv, self.cfg.head_dim, self.cfg.head_dim]
            } else {
                [0, 0, 0]
            },
            kv_dtype: self.cfg.kv_dtype,
        }
    }
}


