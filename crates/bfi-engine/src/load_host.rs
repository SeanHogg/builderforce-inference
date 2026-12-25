//! The CPU backend's load: the same qwen3 the native `bfi` runs (`StreamLoader` on
//! bfi-core's `CpuBackend`), every matrix kept PACKED in host memory as the stream
//! completes it, then a `Session` with a KV cache (`LoadOptions::cpu_kv_dtype`) sized by
//! `kv_plan::cpu_served_context` — exactly what `contextFor({ backend: "cpu" })`
//! predicts under the same [`HostProfile`].
//!
//! The header alone says how big the weights are, so a model whose weights, planned KV
//! and working set cannot fit the profile's ceiling (wasm32's 4 GiB, or natively the RAM
//! share the host plans to use) is refused with `cpu_memory_exceeded` before a single
//! weight byte is placed.

use std::sync::Arc;

use bfi_core::{Backend, CpuBackend, DType};
use bfi_gguf::{ModelHeader, StreamedTensor};
use bfi_models::kv_plan::{cpu_memory_bytes, cpu_served_context};
use bfi_models::{LoraAdapter, StreamLoader};
use bfi_runtime::Tokenizer;

use crate::errors::{classify, error, gguf, EngineError, Kind};
use crate::fallback::Fallback;
use crate::host::HostProfile;
use crate::loader::{tokenizer_for, LoadOptions, Loaded};
use crate::runner::Runner;
use crate::stream::{pump, ByteSource, TensorSink};

pub(crate) struct CpuSink {
    kv_budget: u64,
    kv_dtype: DType,
    memory_cap: u64,
    planned: usize,
    /// Merged into the tensors it targets as they stream in.
    adapter: Option<Arc<LoraAdapter>>,
    /// Why an `auto` engine loads the file here: goes into the model's info, or beside the
    /// CPU's own refusal.
    pub(crate) instead: Option<Fallback>,
    pending: Option<(StreamLoader, (Tokenizer, Option<String>))>,
}

impl CpuSink {
    pub(crate) fn new(profile: &HostProfile, opts: &LoadOptions, adapter: Option<Arc<LoraAdapter>>) -> Self {
        Self {
            kv_budget: opts.kv_budget_bytes.unwrap_or(profile.cpu_kv_budget_bytes),
            kv_dtype: opts.cpu_kv_dtype(),
            memory_cap: profile.cpu_memory_cap,
            planned: 0,
            adapter,
            instead: None,
            pending: None,
        }
    }

    /// The model, once every tensor has arrived.
    pub(crate) fn finish(self, opts: LoadOptions) -> Result<Loaded, EngineError> {
        let (loader, tokenizer) = self.pending.ok_or_else(|| error(Kind::LoadFailed, "empty GGUF stream"))?;
        let session = loader
            .finish(self.planned, self.kv_dtype)
            .map_err(|e| refused(&self.instead, classify(Kind::LoadFailed, &e)))?;
        let mut loaded = Loaded::new(Runner::Cpu(session), tokenizer, opts.prefix_cache());
        loaded.fallback = self.instead;
        Ok(loaded)
    }

    fn place(&mut self, header: &ModelHeader, done: Vec<StreamedTensor>) -> Result<(), EngineError> {
        if self.pending.is_none() {
            self.start(header)?;
        }
        let (loader, _) = self.pending.as_mut().expect("started above");
        for t in done {
            loader.accept(t).map_err(|e| classify(Kind::LoadFailed, &e))?;
        }
        Ok(())
    }

    fn start(&mut self, header: &ModelHeader) -> Result<(), EngineError> {
        let backend: Arc<dyn Backend> = Arc::new(CpuBackend);
        let loader = StreamLoader::new_adapted(backend, header, self.adapter.clone())
            .map_err(|e| classify(Kind::LoadFailed, &e))?;
        let shape = loader.kv_shape();
        let planned = cpu_served_context(&shape, self.kv_budget, self.kv_dtype);
        // Merged adapter targets are held as f32, not packed.
        let merged = self.adapter.as_ref().map_or(0, |a| a.extra_bytes(header));
        let weights = header.weight_bytes().map_err(gguf)? + merged;
        let need = cpu_memory_bytes(weights, &shape, planned, self.kv_dtype);
        if need > self.memory_cap {
            return Err(error(
                Kind::CpuMemoryExceeded,
                format!(
                    "{weights} bytes of weights + a {planned}-token KV cache need {need} bytes, over this host's {} for the CPU backend; lower kvBudgetBytes ({})",
                    self.memory_cap, self.kv_budget
                ),
            ));
        }
        self.planned = planned;
        self.pending = Some((loader, tokenizer_for(header)?));
        Ok(())
    }
}

/// The CPU's refusal `e` of a file, with why the GPU does not run it.
fn refused(instead: &Option<Fallback>, e: EngineError) -> EngineError {
    match instead {
        Some(why) => why.beside(e),
        None => e,
    }
}

impl TensorSink for CpuSink {
    async fn accept(&mut self, header: &ModelHeader, done: Vec<StreamedTensor>) -> Result<(), EngineError> {
        self.place(header, done).map_err(|e| refused(&self.instead, e))
    }
}

pub async fn load(
    profile: &HostProfile,
    source: &mut impl ByteSource,
    total_bytes: f64,
    on_progress: &mut dyn FnMut(f64, f64),
    opts: LoadOptions,
    adapter: Option<Arc<LoraAdapter>>,
) -> Result<Loaded, EngineError> {
    load_into(CpuSink::new(profile, &opts, adapter), source, total_bytes, on_progress, opts).await
}

/// [`load`] into `sink`, made for the same `opts`.
pub(crate) async fn load_into(
    mut sink: CpuSink,
    source: &mut impl ByteSource,
    total_bytes: f64,
    on_progress: &mut dyn FnMut(f64, f64),
    opts: LoadOptions,
) -> Result<Loaded, EngineError> {
    let read = pump(source, total_bytes, on_progress, &mut sink).await;
    read.and_then(|()| sink.finish(opts)).map_err(EngineError::on_cpu)
}
