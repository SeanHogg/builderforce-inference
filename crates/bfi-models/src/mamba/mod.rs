//! Mamba-1 GGUF on the host. A sequence keeps a causal convolution tail and
//! selective state per channel, with no attention rows. Only complete recurrent
//! snapshots can resume a prefix.
use std::sync::Arc;

use anyhow::{ensure, Context, Result};
use bfi_core::{Backend, DType, Tensor};
use bfi_gguf::{GgufFile, ModelHeader};

use crate::arch::{ArchReg, Architecture, Model};
use crate::decoder::{self, Decoder};
use crate::kv_plan::{KvShape, SequenceShape};
use crate::lora::LoraAdapter;
use crate::state::{Logits, SeqState, StateLayout};
use crate::step_memory::StepMemory;

#[cfg(test)]
pub(crate) mod fixture;
mod load;
mod scan;
#[cfg(test)]
mod tests;

pub(crate) const ARCH_NAME: &str = "mamba";

pub(crate) fn open_streamed(h: &ModelHeader) -> Result<Box<dyn crate::streamed::AssembleBoxed>> {
    Ok(Box::new(load::config(h)?))
}

struct MambaArch;
inventory::submit! { ArchReg(&MambaArch) }

struct Config {
    layers: usize,
    width: usize,
    vocab: usize,
    ctx: usize,
    inner: usize,
    state: usize,
    conv: usize,
    rank: usize,
    eps: f32,
    untied: bool,
}

impl Config {
    fn shape(&self) -> SequenceShape {
        let kv = KvShape {
            n_layer: 0,
            n_head_kv: 1,
            head_dim: 1,
            values: Default::default(),
            trained_ctx: self.ctx,
        };
        let cells = (self.conv - 1 + self.state) as u64;
        SequenceShape { kv, recurrent_bytes: 4 * self.layers as u64 * self.inner as u64 * cells }
    }
}

struct Layer {
    norm: Tensor,
    input: Tensor,
    kernel: Tensor,
    bias: Tensor,
    x: Tensor,
    dt: Tensor,
    dt_bias: Tensor,
    a: Tensor,
    d: Tensor,
    output: Tensor,
}

struct Mamba {
    backend: Arc<dyn Backend>,
    cfg: Config,
    recurrent: Vec<bool>,
    embedding: Tensor,
    norm: Tensor,
    output: Option<Tensor>,
    layers: Vec<Layer>,
}

impl Architecture for MambaArch {
    fn name(&self) -> &'static str { ARCH_NAME }

    fn kv_shape(&self, h: &ModelHeader) -> Result<KvShape> {
        let c = load::config(h)?;
        Ok(KvShape { n_layer: c.layers, ..c.shape().kv })
    }

    fn sequence_shape(&self, h: &ModelHeader) -> Result<SequenceShape> {
        Ok(load::config(h)?.shape())
    }

    fn step_memory(&self, h: &ModelHeader, _: DType) -> Result<StepMemory> {
        let c = load::config(h)?;
        // Include all live projections, hidden and residual rows, and output logits.
        let per_token = 4 * (5 * c.width as u64 + 8 * c.inner as u64
            + 2 * c.rank as u64 + 2 * c.state as u64 + c.vocab as u64);
        Ok(StepMemory { per_token, fixed: 0, per_position: 0, most_copied: 0 })
    }

    fn load_gguf_adapted(&self, file: &GgufFile, backend: Arc<dyn Backend>, adapter: Option<&LoraAdapter>) -> Result<Box<dyn Model>> {
        ensure!(adapter.is_none(), "mamba: adapters are not supported");
        load::model(file, backend)
    }
}

impl Decoder for Mamba {
    fn hidden(&self, tokens: &[u32], pos: &[i32], state: &mut SeqState) -> Result<Tensor> {
        let b = self.backend.as_ref();
        let mut x = decoder::begin_step(b, &self.embedding, tokens, pos, state, self.cfg.ctx)?;
        let memories = &mut state.host_mut()?.recurrent;
        ensure!(memories.len() == self.layers.len(), "mamba: wrong state layer count");
        for (layer, slot) in self.layers.iter().zip(memories) {
            let memory = slot.as_mut().context("mamba: missing recurrent state")?;
            let norm = b.rms_norm(&x, &layer.norm, self.cfg.eps)?;
            let delta = layer.mix(&self.cfg, b, &norm, memory.as_f32_mut()?)?;
            x = b.add(&x, &delta)?;
        }
        state.n += tokens.len();
        Ok(x)
    }

    fn head(&self, x: &Tensor) -> Result<Vec<Logits>> {
        let head = decoder::lm_head(&self.output, &self.embedding);
        decoder::norm_head(self.backend.as_ref(), x, &self.norm, self.cfg.eps, head, self.cfg.vocab)
    }
}

impl Model for Mamba {
    fn architecture(&self) -> &'static str { ARCH_NAME }
    fn n_layer(&self) -> usize { self.cfg.layers }
    fn n_embd(&self) -> usize { self.cfg.width }
    fn n_vocab(&self) -> usize { self.cfg.vocab }
    fn n_ctx(&self) -> usize { self.cfg.ctx }
    fn n_head(&self) -> usize { 0 }
    fn n_head_kv(&self) -> usize { 0 }
    fn head_dim(&self) -> usize { 0 }

    fn forward(&self, tokens: &[u32], pos: &[i32], state: &mut SeqState) -> Result<Logits> {
        decoder::forward_last(self, tokens, pos, state)
    }

    fn decoder(&self) -> Option<&dyn Decoder> { Some(self) }
    fn recurrent_layers(&self) -> Option<&[bool]> { Some(&self.recurrent) }

    fn state_layout(&self) -> StateLayout {
        let c = &self.cfg;
        StateLayout {
            n_layer: c.layers,
            n_ctx: c.ctx,
            n_head_kv: 1,
            head_dim: 1,
            kv_values: Default::default(),
            n_recurrent: c.layers,
            recurrent_shape: [c.inner, 1, c.conv - 1 + c.state],
            kv_dtype: DType::F32,
        }
    }
}
