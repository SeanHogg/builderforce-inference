//! Streaming load onto a host-tensor [`Backend`]: the CPU engine's one loader, for every
//! family [`crate::streamed`] lists for it. Each tensor arrives from
//! [`bfi_gguf::TensorStream`], goes onto the backend through the SAME `Tables::place` the
//! file loader uses (matrices stay packed: `Q1_0` is 18 bytes per 128 weights in wasm
//! memory; a LoRA target is merged and kept f32), and the model is assembled by the SAME
//! `assemble` as the family's file load ([`crate::streamed::Assemble`]) — this file only collects
//! tensors by name.

use std::collections::HashMap;
use std::sync::Arc;

use anyhow::Result;
use bfi_core::{Backend, DType, Tensor};
use bfi_gguf::{ModelHeader, StreamedTensor};

use crate::kv_plan::{KvShape, SequenceShape};
use crate::lora::{LoraAdapter, StreamMerge};
use crate::session::Session;
use crate::streamed::{accepted, AssembleBoxed, StreamBackend};
use crate::weights::Tables;

/// The engine named when a streamed header is refused ([`accepted`]).
const ENGINE: &str = "CPU engine";

pub struct StreamLoader {
    backend: Arc<dyn Backend>,
    cfg: Box<dyn AssembleBoxed>,
    shape: SequenceShape,
    tables: Tables,
    tensors: HashMap<String, Tensor>,
    params: u64,
    /// The adapter merged as its targets arrive (every one must, before [`Self::finish`]).
    merge: Option<StreamMerge>,
}

impl StreamLoader {
    pub fn new(backend: Arc<dyn Backend>, header: &ModelHeader) -> Result<Self> {
        Self::new_adapted(backend, header, None)
    }

    /// [`Self::new`], merging `adapter` into the tensors it targets as they stream in. The
    /// adapter is checked against `header` (architecture, targets, shapes) here, before any
    /// weight byte arrives.
    pub fn new_adapted(backend: Arc<dyn Backend>, header: &ModelHeader, adapter: Option<Arc<LoraAdapter>>) -> Result<Self> {
        let mut cfg = accepted(header, StreamBackend::Cpu, ENGINE)?.open(header)?;
        let shape = cfg.sequence_shape();
        let mut merge = StreamMerge::for_base(adapter, header)?;
        if let Some(merge) = &mut merge {
            if let Some(stored) = cfg.stored_adapter(backend.as_ref(), merge.adapter())? {
                merge.replace(stored);
            }
        }
        Ok(Self { backend, cfg, shape, tables: Tables::of(header), tensors: HashMap::new(), params: 0, merge })
    }

    /// What a sequence of the model keeps, for planning its context.
    pub fn sequence_shape(&self) -> SequenceShape {
        self.shape
    }

    /// The KV cache's part of [`Self::sequence_shape`].
    pub fn kv_shape(&self) -> KvShape {
        self.shape.kv
    }

    /// Put one streamed tensor on the backend; its host bytes are dropped after.
    pub fn accept(&mut self, t: StreamedTensor) -> Result<()> {
        let info = t.info;
        self.params += info.n_elems();
        let adapter = self.merge.as_ref().map(StreamMerge::adapter);
        let tensor = self.tables.place(self.backend.as_ref(), &info.name, info.ggml_type, &info.dims, &t.bytes, adapter)?;
        drop(t.bytes);
        if let Some(merge) = &mut self.merge {
            merge.arrived(&info.name);
        }
        self.tensors.insert(info.name, tensor);
        Ok(())
    }

    /// Assemble the model and a sequence with a KV cache of `n_ctx` tokens (clamped to
    /// the trained context) stored as `kv_dtype` (`crate::kv_cache`).
    pub fn finish(self, n_ctx: usize, kv_dtype: DType) -> Result<Session> {
        let Self { backend, mut cfg, mut tensors, params, merge, .. } = self;
        if let Some(merge) = merge {
            merge.finish()?;
        }
        cfg.attention().cap_context(n_ctx);
        cfg.attention().set_kv_dtype(kv_dtype);
        let model = cfg.assemble_boxed(backend, &mut |_, name| Ok(tensors.remove(name)))?;
        Session::try_new(model, params)
    }
}

#[cfg(test)]
mod tests;
