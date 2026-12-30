//! qwen35 (Qwen3.5, Bonsai): hybrid gated-delta (~75%) + full attention (~25%).
//!
//! Spec: [`SPEC.md`](./SPEC.md). qwen3 stays the dense all-full-attn baseline.
//! [`full`] and [`delta`] are the two attentions, [`projections`] how a layer's tensors
//! are read, [`load`] the header and the assembly, from a file or a stream.

use std::sync::Arc;

use bfi_core::{Backend, DType, RopeParams, Tensor};
use bfi_gguf::{GgufFile, ModelHeader};

use crate::arch::{ArchReg, Architecture, FusedTensor, Model};
use crate::decoder::{self, Decoder};
use crate::dense::{Act, Ffn, LayerDims};
use crate::hadamard::{folded, Fold, Folding};
use crate::kv_plan::{KvShape, SequenceShape};
use crate::lora::LoraAdapter;
use crate::qwen3::Qwen3Config;
use crate::state::{Logits, SeqState, StateLayout};
use crate::step_memory::{Products, StepMemory, Values};
use crate::streamed::{Assemble, StreamedConfig};
use crate::weights::WeightSource;

mod delta;
mod full;
mod load;
mod projections;

use delta::{DeltaAttn, DeltaDims};
use full::FullAttn;
pub(crate) use load::default_is_recurrent;
pub(crate) use load::parse_config;

pub const ARCH_NAME: &str = "qwen35";

pub struct Qwen35Arch;

pub static QWEN35: Qwen35Arch = Qwen35Arch;

inventory::submit! {
    ArchReg(&QWEN35)
}

pub(crate) struct Qwen35Config {
    /// What a qwen35 header shares with a qwen3 one; `n_layer` leaves the MTP blocks out.
    base: Qwen3Config,
    /// `true` = gated-delta (linear) layer.
    layer_recurrent: Vec<bool>,
    /// `Some` when any layer is a delta layer.
    delta: Option<DeltaDims>,
    /// `Some` when the file's weights are Hadamard-folded (Bonsai 2).
    folding: Option<Folding>,
    /// The header's MTP tensors, loaded and never run.
    mtp: Vec<String>,
}

impl Qwen35Config {
    fn layer_dims(&self) -> LayerDims {
        self.base.layer_dims()
    }

    /// The delta layers' shape, when `layer` is one.
    fn delta_at(&self, layer: usize) -> Option<DeltaDims> {
        self.delta.filter(|_| self.layer_recurrent[layer])
    }

    /// What a layer's file may fuse goes by the layer's kind: both have an `attn_qkv`, a delta
    /// layer one of other rows, which no `attn_q` is among.
    fn fused_tensors(&self) -> Vec<FusedTensor> {
        let dims = self.layer_dims();
        let of = |layer| match self.delta_at(layer) {
            Some(d) => vec![FusedTensor::new(layer, d.qkv_z_parts()), FusedTensor::new(layer, d.beta_alpha_parts())],
            None => vec![FusedTensor::new(layer, full::qkv_parts(&dims))],
        };
        (0..self.base.n_layer).flat_map(of).collect()
    }

    /// What a step of the model `header` describes holds: the larger of its two kinds of
    /// attention, and the FFN they share.
    fn step_memory(&self, header: &ModelHeader, kv: DType) -> StepMemory {
        let (dims, products) = (self.layer_dims(), Products::of(header, self.base.n_layer));
        let (n_embd, folded) = (dims.n_embd as Values, self.folding.is_some());
        let of = |layer: usize| {
            let has = |name: &str| header.tensor(&format!("blk.{layer}.{name}")).is_ok();
            match self.delta_at(layer) {
                Some(d) => d.held(&products, n_embd, has(d.qkv_z_parts().0), folded),
                None => full::held(&products, &dims, has(full::qkv_parts(&dims).0)),
            }
        };
        let attention = (0..self.base.n_layer).map(of).max().unwrap_or(0);
        let ffn = products.dense_ffn(n_embd, dims.n_ff as Values, Act::SwiGlu, folded, false);
        StepMemory::of(attention, ffn, &self.base, kv)
    }
}

// One a layer, a few dozen in all: a box would save little and cost a jump a layer.
#[allow(clippy::large_enum_variant)]
enum Attn {
    Full(FullAttn),
    Delta(DeltaAttn),
}

struct Qwen35Layer {
    attn_norm: Tensor,
    attn: Attn,
    ffn: Ffn<Tensor>,
}

pub(crate) struct Qwen35Model {
    backend: Arc<dyn Backend>,
    cfg: Qwen35Config,
    rope: RopeParams,
    pub(crate) tok_embd: Tensor,
    output_norm: Tensor,
    /// `None` when tied to `tok_embd` ([`decoder::lm_head`]).
    pub(crate) output: Option<Tensor>,
    /// The folds of the token embedding and of the head ([`decoder::lm_head`]).
    embd_fold: Option<Fold>,
    head_fold: Option<Fold>,
    layers: Vec<Qwen35Layer>,
    mtp: Vec<(String, Tensor)>,
}

impl Architecture for Qwen35Arch {
    fn name(&self) -> &'static str {
        ARCH_NAME
    }

    fn kv_shape(&self, header: &ModelHeader) -> anyhow::Result<KvShape> {
        Ok(parse_config(header)?.base.kv_shape())
    }

    fn sequence_shape(&self, header: &ModelHeader) -> anyhow::Result<SequenceShape> {
        Ok(parse_config(header)?.sequence_shape())
    }

    fn step_memory(&self, header: &ModelHeader, kv: DType) -> anyhow::Result<StepMemory> {
        Ok(parse_config(header)?.step_memory(header, kv))
    }

    fn fused_tensors(&self, header: &ModelHeader) -> anyhow::Result<Vec<FusedTensor>> {
        Ok(parse_config(header)?.fused_tensors())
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
        let cfg = parse_config(file.header())?;
        let stored = adapter.map(|a| cfg.stored_adapter(backend.as_ref(), a)).transpose()?.flatten();
        let src = WeightSource::new(file, stored.as_ref().or(adapter));
        cfg.assemble(backend, &mut |b, name| src.optional(b, name))
    }
}

impl Decoder for Qwen35Model {
    fn hidden(&self, tokens: &[u32], pos: &[i32], state: &mut SeqState) -> anyhow::Result<Tensor> {
        let b = self.backend.as_ref();
        let (cfg, dims) = (&self.cfg.base, self.cfg.layer_dims());
        let eps = cfg.rms_eps;
        let mut x = decoder::begin_step(b, &self.tok_embd, tokens, pos, state, cfg.n_ctx)?;
        if let Some(fold) = &self.embd_fold {
            fold.undo(b, &mut x)?;
        }

        let mut spare = Vec::new();
        for (i, layer) in self.layers.iter().enumerate() {
            let h = b.rms_norm(&x, &layer.attn_norm, eps)?;
            let (attn, out) = match &layer.attn {
                Attn::Delta(a) => (a.forward(b, h, eps, state, i)?, &a.out),
                Attn::Full(a) => (a.forward(b, &dims, h, eps, (pos, &self.rope), state, i)?, &a.out),
            };
            x = b.matmul_add(out, &attn, &x)?;
            drop(attn);
            x = layer.ffn.run(b, &x, eps, Act::SwiGlu, None, &mut spare)?;
        }

        // MTP tensors live on `self.mtp` and are never forwarded.

        state.n += tokens.len();
        Ok(x)
    }

    fn head(&self, x: &Tensor) -> anyhow::Result<Vec<Logits>> {
        let (b, cfg) = (self.backend.as_ref(), &self.cfg.base);
        let x = b.rms_norm(x, &self.output_norm, cfg.rms_eps)?;
        let lm_head = decoder::lm_head(&self.output, &self.tok_embd);
        let x = folded(&self.head_fold, b, &x)?;
        decoder::logit_head(b, &x, lm_head, cfg.n_vocab)
    }
}

impl Model for Qwen35Model {
    fn architecture(&self) -> &'static str {
        ARCH_NAME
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
    fn mtp_loaded(&self) -> usize {
        self.mtp.len()
    }

    fn forward(&self, tokens: &[u32], pos: &[i32], state: &mut SeqState) -> anyhow::Result<Logits> {
        decoder::forward_last(self, tokens, pos, state)
    }
    fn decoder(&self) -> Option<&dyn Decoder> {
        Some(self)
    }

    fn recurrent_layers(&self) -> Option<&[bool]> {
        Some(&self.cfg.layer_recurrent)
    }
    fn state_layout(&self) -> StateLayout {
        StateLayout {
            n_recurrent: self.cfg.layer_recurrent.iter().filter(|r| **r).count(),
            recurrent_shape: self.cfg.delta.map_or([0; 3], |d| d.state_shape()),
            ..self.cfg.base.state_layout()
        }
    }
}


