//! Streaming load onto a host-tensor [`Backend`]: the CPU engine's one loader, for every
//! family [`crate::streamed`] lists for it. Each tensor arrives from
//! [`bfi_gguf::TensorStream`], goes onto the backend through the SAME `Tables::place` the
//! file loader uses (matrices stay packed: `Q1_0` is 18 bytes per 128 weights in wasm
//! memory; a LoRA target is merged and kept f32), and the model is assembled by the SAME
//! `assemble` as the family's file load ([`crate::streamed::Assemble`]) — this file only collects
//! tensors by name. The experts of a model that has some arrive as the other tensors do, or
//! stay in the model's file and are read when a token needs them (`StreamLoader::page_experts`).

use std::collections::HashMap;
use std::sync::Arc;

use anyhow::Result;
use bfi_core::{Backend, DType, Tensor};
use bfi_gguf::{ModelHeader, StreamedTensor};

use crate::kv_plan::SequenceShape;
use crate::lora::{LoraAdapter, StreamMerge};
use crate::moe::ArrivingExperts;
use crate::session::Session;
#[cfg(test)]
use crate::streamed::open_unlisted;
use crate::streamed::{accepted, AssembleBoxed, StreamBackend};
use crate::weights::Tables;
#[cfg(not(target_arch = "wasm32"))]
use crate::{
    arch::no_experts,
    moe::{ExpertBudget, ExpertSizes, ExpertStats, PagedExperts, Room},
    weights::WeightSource,
};

/// The engine named when a streamed header is refused ([`accepted`]).
const ENGINE: &str = "CPU engine";

pub struct StreamLoader {
    backend: Arc<dyn Backend>,
    cfg: Box<dyn AssembleBoxed>,
    shape: SequenceShape,
    tables: Tables,
    tensors: HashMap<String, Tensor>,
    /// Weight elements of every tensor in the header, those that are never placed too.
    params: u64,
    /// The adapter merged as its targets arrive (every one must, before [`Self::finish`]).
    merge: Option<StreamMerge>,
    /// Of a model with experts.
    experts: Option<ArrivingExperts>,
    /// The experts stay in the model's file: none of them arrives.
    paged: bool,
}

impl StreamLoader {
    pub fn new(backend: Arc<dyn Backend>, header: &ModelHeader) -> Result<Self> {
        Self::new_adapted(backend, header, None)
    }

    /// [`Self::new`], merging `adapter` into the tensors it targets as they stream in. The
    /// adapter is checked against `header` (architecture, targets, shapes) here, before any
    /// weight byte arrives.
    pub fn new_adapted(backend: Arc<dyn Backend>, header: &ModelHeader, adapter: Option<Arc<LoraAdapter>>) -> Result<Self> {
        Self::of(backend, header, accepted(header, StreamBackend::Cpu, ENGINE)?.open(header)?, adapter)
    }

    /// [`Self::new`], of a family too that no engine accepts yet (`crate::streamed`): for the
    /// tests of its loads.
    #[cfg(test)]
    pub(crate) fn new_unlisted(backend: Arc<dyn Backend>, header: &ModelHeader) -> Result<Self> {
        Self::of(backend, header, open_unlisted(header, ENGINE)?, None)
    }

    fn of(backend: Arc<dyn Backend>, header: &ModelHeader, mut cfg: Box<dyn AssembleBoxed>, adapter: Option<Arc<LoraAdapter>>) -> Result<Self> {
        let shape = cfg.sequence_shape();
        let mut merge = StreamMerge::for_base(adapter, header)?;
        if let Some(merge) = &mut merge {
            if let Some(stored) = cfg.stored_adapter(backend.as_ref(), merge.adapter())? {
                merge.replace(stored);
            }
        }
        let experts = match cfg.moe() {
            Some(spec) => {
                let base = cfg.attention()?;
                Some(ArrivingExperts::of(header, &spec, base.n_layer, base.n_embd)?)
            }
            None => None,
        };
        let params = header.tensors.iter().fold(0u64, |n, t| n.saturating_add(t.n_elems()));
        let (tables, tensors) = (Tables::of(header), HashMap::new());
        Ok(Self { backend, cfg, shape, tables, tensors, params, merge, experts, paged: false })
    }

    /// What a sequence of the model keeps, for planning its context.
    pub fn sequence_shape(&self) -> SequenceShape {
        self.shape
    }

    /// Read the experts from `file`, the one whose header this loader was made from, when a
    /// token needs them, through `budget`, which in bytes is a stated size; from now on
    /// [`Self::wants`] none of them. The counters are returned. A budget they cannot run in is
    /// refused.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn page_experts(&mut self, file: &bfi_gguf::GgufFile, budget: impl Into<ExpertBudget>) -> Result<Arc<ExpertStats>> {
        let (Some(spec), Some(sizes)) = (self.cfg.moe(), ExpertSizes::of(file.header())?) else {
            return Err(no_experts(file.header().architecture().unwrap_or_default()));
        };
        let room = Room::of(&sizes, budget)?;
        let base = self.cfg.attention()?;
        let layers = (base.n_layer, base.n_embd);
        let experts = PagedExperts::open(&WeightSource::new(file, None), Arc::clone(&self.backend), &spec, layers, &sizes, room)?;
        let stats = experts.stats();
        self.cfg.set_experts(Arc::new(experts));
        self.paged = true;
        Ok(stats)
    }

    /// Whether the model needs the bytes of tensor `name` now. [`Self::accept`] drops one it
    /// does not need, so asking only saves the read.
    pub fn wants(&self, name: &str) -> bool {
        let dropped = |experts: &ArrivingExperts| experts.skips(name) || (self.paged && experts.has(name));
        !self.experts.as_ref().is_some_and(dropped)
    }

    /// Transfer a completed buffer so the CPU can retain packed rows in place.
    pub fn accept(&mut self, t: StreamedTensor) -> Result<()> {
        let info = t.info;
        if !self.wants(&info.name) {
            return Ok(());
        }
        if let Some(experts) = &mut self.experts {
            if experts.place(self.backend.as_ref(), &info, &t.bytes)? {
                return Ok(());
            }
        }
        let adapter = self.merge.as_ref().map(StreamMerge::adapter);
        let tensor = self.tables.place(self.backend.as_ref(), &info.name, info.ggml_type, &info.dims, t.bytes.into(), adapter)?;
        if let Some(merge) = &mut self.merge {
            merge.arrived(&info.name);
        }
        self.tensors.insert(info.name, tensor);
        Ok(())
    }

    /// Assemble the model and a sequence with a KV cache of `n_ctx` tokens (clamped to
    /// the trained context) stored as `kv_dtype` (`crate::kv_cache`).
    pub fn finish(self, n_ctx: usize, kv_dtype: DType) -> Result<Session> {
        let Self { backend, mut cfg, mut tensors, params, merge, experts, paged, .. } = self;
        if let Some(merge) = merge {
            merge.finish()?;
        }
        if let Some(experts) = experts.filter(|_| !paged) {
            cfg.set_experts(Arc::new(experts.finish()?));
        }
        cfg.context().configure(n_ctx, kv_dtype);
        let model = cfg.assemble_boxed(backend, &mut |_, name| Ok(tensors.remove(name)))?;
        Session::try_new(model, params)
    }
}

#[cfg(test)]
mod tests;
#[cfg(test)]
pub(crate) use tests::streamed;
