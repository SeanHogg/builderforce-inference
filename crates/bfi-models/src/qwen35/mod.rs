//! qwen35 (Bonsai): hybrid gated-delta (~75%) + full attention (~25%).
//!
//! Spec: [`SPEC.md`](./SPEC.md). qwen3 stays the dense all-full-attn baseline.

use std::sync::Arc;

use anyhow::{anyhow, ensure, Context};
use bfi_core::{Backend, DType, GatedDeltaParams, RopeParams, Tensor};
use bfi_gguf::GgufFile;

use crate::arch::{ArchReg, Architecture, Model};
use crate::state::{Logits, SeqState, StateLayout};
use crate::tutil;

mod load;

use load::{load_layer, load_mtp, load_weight, parse_config, rope_sections};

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
    attn_norm: Tensor,
    wq: Tensor,
    wk: Tensor,
    wv: Tensor,
    wo: Tensor,
    ffn_norm: Tensor,
    gate: Tensor,
    up: Tensor,
    down: Tensor,
}

struct Qwen35Model {
    backend: Arc<dyn Backend>,
    cfg: Qwen35Config,
    rope: RopeParams,
    tok_embd: Tensor,
    output_norm: Tensor,
    output: Tensor,
    layers: Vec<Qwen35Layer>,
    mtp: Vec<(String, Tensor)>,
}


impl Architecture for Qwen35Arch {
    fn name(&self) -> &'static str {
        ARCH_NAME
    }

    fn load_gguf(
        &self,
        file: &GgufFile,
        backend: Arc<dyn Backend>,
    ) -> anyhow::Result<Box<dyn Model>> {
        let header = file.header();
        let mut cfg = parse_config(header)?;

        let tok_embd = load_weight(file, backend.as_ref(), "token_embd.weight")?;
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
            layers.push(load_layer(file, backend.as_ref(), i, &cfg)?);
        }

        let output_norm = load_weight(file, backend.as_ref(), "output_norm.weight")?;
        let output = match file.header().tensor("output.weight") {
            Ok(_) => load_weight(file, backend.as_ref(), "output.weight")?,
            Err(_) => tok_embd.clone(),
        };

        let mtp = load_mtp(file, backend.as_ref(), cfg.n_layer)?;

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

        Ok(Box::new(Qwen35Model {
            backend,
            cfg,
            rope,
            tok_embd,
            output_norm,
            output,
            layers,
            mtp,
        }))
    }
}

impl Qwen35Model {
    /// Every layer over `tokens`, committing their K/V (and recurrent state) to `state`.
    /// Returns the final hidden rows `[t, n_embd]`, before the output norm.
    fn hidden(&self, tokens: &[u32], pos: &[i32], state: &mut SeqState) -> anyhow::Result<Tensor> {
        ensure!(!tokens.is_empty(), "forward: empty token list");
        ensure!(
            pos.len() == tokens.len(),
            "forward: pos len {} != tokens {}",
            pos.len(),
            tokens.len()
        );
        let t = tokens.len();
        ensure!(
            state.n + t <= self.cfg.n_ctx,
            "forward: KV overflow n={} + t={t} > n_ctx={}",
            state.n,
            self.cfg.n_ctx
        );

        let b = self.backend.as_ref();
        let ids: Vec<i32> = tokens.iter().map(|&tok| tok as i32).collect();
        let mut x = b.get_rows(&self.tok_embd, &ids)?;

        let n_head = self.cfg.n_head;
        let n_kv = self.cfg.n_head_kv;
        let d = self.cfg.head_dim;
        let q_dim = n_head * d;
        let kv_dim = n_kv * d;
        let eps = self.cfg.rms_eps;

        for (i, layer) in self.layers.iter().enumerate() {
            let h = b.rms_norm(&x, &layer.attn_norm, eps)?;
            // Q, K, V (and a delta layer's gate / beta projections) in one region.
            let mut ws = vec![&layer.wq, &layer.wk, &layer.wv];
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
                    let mut mixed = tutil::concat_last(&q, &k)?;
                    mixed = tutil::concat_last(&mixed, &v)?;
                    if let Some(ker) = conv {
                        mixed = b.conv1d_causal(&mixed, ker)?;
                    }
                    let mut parts = tutil::split_last(&mixed, &[q_dim, kv_dim, kv_dim])?;
                    ensure!(parts.len() == 3, "mixed QKV split");
                    let mut q = tutil::reshape(parts.remove(0), vec![t, n_head, d])?;
                    let mut k = tutil::reshape(parts.remove(0), vec![t, n_kv, d])?;
                    let v = tutil::reshape(parts.remove(0), vec![t, n_kv, d])?;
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
                    let mut q = tutil::reshape(q, vec![t, n_head, d])?;
                    let mut k = tutil::reshape(k, vec![t, n_kv, d])?;
                    let v = tutil::reshape(v, vec![t, n_kv, d])?;
                    q = b.rms_norm(&q, q_norm, eps)?;
                    k = b.rms_norm(&k, k_norm, eps)?;
                    b.rope_multi(&mut q, pos, &self.rope)?;
                    b.rope_multi(&mut k, pos, &self.rope)?;
                    b.kv_store(&mut state.k[i], state.n, &k)?;
                    b.kv_store(&mut state.v[i], state.n, &v)?;
                    let attn = b.attention_cached(&q, &state.k[i], &state.v[i], state.n + t)?;
                    tutil::reshape(attn, vec![t, q_dim])?
                }
            };
            x = b.matmul_add(&layer.wo, &attn, &x)?;

            let h = b.rms_norm(&x, &layer.ffn_norm, eps)?;
            let hidden = b.matmul_swiglu(&layer.gate, &layer.up, &h)?;
            x = b.matmul_add(&layer.down, &hidden, &x)?;
        }

        // MTP tensors live on `self.mtp` and are never forwarded.

        state.n += t;
        Ok(x)
    }

    /// Output norm + lm_head over every row of `x` (`[t, n_embd]`) → `t` logit rows.
    fn head(&self, x: &Tensor) -> anyhow::Result<Vec<Logits>> {
        let b = self.backend.as_ref();
        let x = b.rms_norm(x, &self.output_norm, self.cfg.rms_eps)?;
        let logits = b.matmul_q(&self.output, &x)?;
        let rows = tutil::logit_rows(logits, self.cfg.n_vocab)?;
        ensure!(rows.len() == tutil::shape_of(&x)[0], "lm_head rows {} != hidden rows", rows.len());
        Ok(rows)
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

    fn forward(
        &self,
        tokens: &[u32],
        pos: &[i32],
        state: &mut SeqState,
    ) -> anyhow::Result<Logits> {
        let x = self.hidden(tokens, pos, state)?;
        self.head(&last_row(&x)?)?
            .pop()
            .ok_or_else(|| anyhow!("forward: lm_head produced no logits"))
    }

    fn forward_each(
        &self,
        tokens: &[u32],
        pos: &[i32],
        state: &mut SeqState,
    ) -> anyhow::Result<Vec<Logits>> {
        let x = self.hidden(tokens, pos, state)?;
        self.head(&x)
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


fn last_row(x: &Tensor) -> anyhow::Result<Tensor> {
    let s = tutil::shape_of(x);
    ensure!(s.len() == 2, "expected [t, d], got {s:?}");
    let t = s[0];
    let d = s[1];
    ensure!(t > 0, "empty sequence");
    let data = tutil::as_f32(x)?;
    Ok(tutil::f32_tensor(
        vec![1, d],
        data[(t - 1) * d..t * d].to_vec(),
    ))
}
