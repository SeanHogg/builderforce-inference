//! Streaming load of qwen3 onto a host-tensor [`Backend`] — the browser engine's CPU
//! backend. Each tensor arrives from [`bfi_gguf::TensorStream`], goes onto the backend
//! through the SAME `adapted_weight` the file loader uses (matrices stay packed:
//! `Q1_0` is 18 bytes per 128 weights in wasm memory; a LoRA target is merged and kept
//! f32), and the model is assembled by the SAME `qwen3::assemble` — this file only
//! collects tensors by name.

use std::collections::HashMap;
use std::sync::Arc;

use anyhow::Result;
use bfi_core::{Backend, DType, Tensor};
use bfi_gguf::{ModelHeader, StreamedTensor};

use crate::kv_plan::KvShape;
use crate::lora::{LoraAdapter, StreamMerge};
use crate::qwen3::{assemble, streamed_base, Qwen3Config};
use crate::session::Session;
use crate::weights::adapted_weight;

/// The engine named when a streamed header is refused ([`streamed_base`]).
const ENGINE: &str = "browser engine";

pub struct Qwen3StreamLoader {
    backend: Arc<dyn Backend>,
    cfg: Qwen3Config,
    tensors: HashMap<String, Tensor>,
    params: u64,
    /// The adapter merged as its targets arrive (every one must, before [`Self::finish`]).
    merge: Option<StreamMerge>,
}

impl Qwen3StreamLoader {
    pub fn new(backend: Arc<dyn Backend>, header: &ModelHeader) -> Result<Self> {
        Self::new_adapted(backend, header, None)
    }

    /// [`Self::new`], merging `adapter` into the tensors it targets as they stream in. The
    /// adapter is checked against `header` (architecture, targets, shapes) here, before any
    /// weight byte arrives.
    pub fn new_adapted(backend: Arc<dyn Backend>, header: &ModelHeader, adapter: Option<Arc<LoraAdapter>>) -> Result<Self> {
        let (cfg, merge) = streamed_base(header, ENGINE, adapter)?;
        Ok(Self { backend, cfg, tensors: HashMap::new(), params: 0, merge })
    }

    /// The KV-relevant shape, for [`crate::kv_plan::cpu_served_context`].
    pub fn kv_shape(&self) -> KvShape {
        self.cfg.kv_shape()
    }

    /// Put one streamed tensor on the backend; its host bytes are dropped after.
    pub fn accept(&mut self, t: StreamedTensor) -> Result<()> {
        let info = t.info;
        self.params += info.n_elems();
        let adapter = self.merge.as_ref().map(StreamMerge::adapter);
        let tensor = adapted_weight(self.backend.as_ref(), &info.name, info.ggml_type, &info.dims, &t.bytes, adapter)?;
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
        let Self { backend, cfg, mut tensors, params, merge } = self;
        if let Some(merge) = merge {
            merge.finish()?;
        }
        let mut model = assemble(cfg, backend, |_, name| Ok(tensors.remove(name)))?;
        model.cap_context(n_ctx);
        model.set_kv_dtype(kv_dtype);
        Ok(Session::new(Box::new(model), params))
    }
}

#[cfg(test)]
mod tests;
