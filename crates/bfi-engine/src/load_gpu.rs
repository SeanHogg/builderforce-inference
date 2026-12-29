//! The GPU backend's load: every tensor uploaded packed into its own GPU buffer as the
//! stream completes it (inside the device's error scopes where the host has them, so an
//! out-of-memory upload fails the load as `gpu_out_of_memory`), then a KV cache sized by
//! `kv_plan` and allocated with halving retries. A LoRA adapter's targets are merged on the
//! CPU and uploaded merged (F16); see `bfi_models::lora::StreamMerge::resident`.

use std::sync::Arc;

use bfi_core::resident::{Gpu, ResidentError};
use bfi_gguf::{ModelHeader, StreamedTensor};
use bfi_models::kv_plan::{
    kv_buffer_bytes, kv_buffer_limit, retry_contexts, served_context, DEFAULT_KV_BUDGET_BYTES,
};
use bfi_models::{streamed_architectures, LoraAdapter, Qwen3ResidentLoader, StreamBackend};
use bfi_runtime::Tokenizer;

use crate::adapter::check_gpu_merge;
use crate::errors::{classify, error, gpu_error, EngineError, Kind};
use crate::fallback::{Fallback, UNSUPPORTED_ARCHITECTURE};
use crate::loader::{tokenizer_for, LoadOptions, Loaded};
use crate::runner::Runner;
use crate::stream::{pump, ByteSource, TensorSink};
use crate::support::AdapterInfo;

/// The largest single storage buffer the adapter allows (same rule as `contextFor`).
pub fn max_buffer_bytes(adapter: &AdapterInfo) -> u64 {
    kv_buffer_limit(
        Some(adapter.max_binding_bytes as u64),
        Some(adapter.max_buffer_bytes as u64),
    )
}

pub(crate) struct GpuSink<'a> {
    gpu: &'a Gpu,
    adapter: &'a AdapterInfo,
    /// Merged on the CPU into its targets before they are uploaded.
    lora: Option<Arc<LoraAdapter>>,
    /// Which engines take a file with a matrix over this device's limit.
    advice: &'static str,
    pending: Option<(Qwen3ResidentLoader, Tokenizer)>,
}

/// An `auto` engine reads a model's header first and gives such a file to the CPU
/// ([`GpuSink::refusal`]). A draft has no such choice: it runs where its target does.
const ADVICE: &str = "an engine created with backend 'cpu' or 'auto' has no such limit";
const DRAFT_ADVICE: &str = "a draft runs beside its target; an engine created with backend 'cpu' has no such limit";

impl<'a> GpuSink<'a> {
    pub(crate) fn new(gpu: &'a Gpu, adapter: &'a AdapterInfo, opts: &LoadOptions, lora: Option<Arc<LoraAdapter>>) -> Self {
        let advice = if opts.is_draft { DRAFT_ADVICE } else { ADVICE };
        Self { gpu, adapter, lora, advice, pending: None }
    }

    /// The native K-quant kernels are available by explicit request only.
    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn opt_in(&self, header: &ModelHeader) -> Option<Fallback> {
        let t = Qwen3ResidentLoader::explicit_gpu_only(header, self.lora.as_deref())?;
        let ty = bfi_gguf::lookup_type(t.ggml_type)?.name;
        Some(Fallback {
            code: crate::fallback::GPU_OPT_IN,
            detail: format!("tensor {} uses {ty}, select backend 'webgpu' explicitly to use the GPU", t.name),
        })
    }

    /// Why this device would refuse the file `header` opens, by the checks the load itself
    /// makes and nothing placed: the family, the adapter, every matrix's type and size.
    pub(crate) fn refusal(&self, header: &ModelHeader) -> Option<Fallback> {
        let refused = Qwen3ResidentLoader::check(header, self.lora.clone())
            .map_err(|e| classify(Kind::LoadFailed, &e))
            .and_then(|()| check_buffers(&self.lora, header, max_buffer_bytes(self.adapter)));
        let e = refused.err()?;
        let listed = header.architecture().is_some_and(|a| streamed_architectures(StreamBackend::WebGpu).contains(&a));
        let code = if listed { e.kind.prefix() } else { UNSUPPORTED_ARCHITECTURE };
        Some(Fallback { code, detail: e.detail().to_string() })
    }

    /// Create the loader + tokenizer once (checking that every matrix fits the device first),
    /// then upload the tensors this chunk completed.
    fn place(&mut self, header: &ModelHeader, done: Vec<StreamedTensor>) -> Result<(), EngineError> {
        if self.pending.is_none() {
            check_buffers(&self.lora, header, max_buffer_bytes(self.adapter)).map_err(|e| e.noting(self.advice))?;
            let loader = Qwen3ResidentLoader::new_adapted(self.gpu.clone(), header, self.lora.clone())
                .map_err(|e| classify(Kind::LoadFailed, &e))?;
            self.pending = Some((loader, tokenizer_for(header)?));
        }
        let (loader, _) = self.pending.as_mut().expect("set above");
        for t in done {
            loader.accept(t).map_err(|e| classify(Kind::LoadFailed, &e))?;
        }
        Ok(())
    }

    /// The model, once every tensor is uploaded, with the KV cache that fits.
    pub(crate) async fn finish(self, opts: LoadOptions) -> Result<Loaded, EngineError> {
        let Self { gpu, adapter, pending, .. } = self;
        let (loader, tokenizer) = pending.ok_or_else(|| error(Kind::LoadFailed, "empty GGUF stream"))?;
        let kv_budget = opts.kv_budget_bytes.unwrap_or(DEFAULT_KV_BUDGET_BYTES);

        // f16 KV when the adapter offers shader-f16 (half the bytes → twice the
        // context); f32 otherwise. Start at the planned context (what `contextFor`
        // predicts) and halve on allocation failure down to the floor, never above
        // the trained context. A failure is either the probe or the real
        // allocation (inside error scopes); the smallest context's names the load's error.
        let shape = loader.kv_shape();
        let kv_f16 = opts.resolve_kv_f16(adapter.f16);
        let planned = served_context(&shape, kv_f16, kv_budget, max_buffer_bytes(adapter));
        let mut model = gpu
            .checked("assemble", || loader.assemble(kv_f16, adapter.max_binding_bytes as u64))
            .await
            .map_err(|e| gpu_error(Kind::LoadFailed, &e))?
            .map_err(|e| classify(Kind::LoadFailed, &e))?;
        let (mut failures, mut kind) = (Vec::<String>::new(), Kind::LoadFailed);
        for ctx in retry_contexts(planned, &shape) {
            let fits = match gpu.probe_kv(kv_buffer_bytes(&shape, kv_f16, ctx), 2 * shape.n_layer).await {
                Ok(()) => gpu.checked("KV cache", || model.allocate_kv(ctx)).await,
                refused => refused,
            };
            match fits {
                Ok(()) => break,
                Err(e @ ResidentError::DeviceLost(_)) => return Err(gpu_error(Kind::LoadFailed, &e)),
                Err(e) => {
                    model.release_kv();
                    gpu.release_unused();
                    kind = gpu_error(Kind::LoadFailed, &e).kind;
                    failures.push(format!("{ctx} ({e})"));
                }
            }
        }
        if model.n_ctx() == 0 {
            return Err(error(
                kind,
                format!(
                    "the KV cache does not fit: planned {planned} tokens; tried {} and none allocated (kvBudgetBytes {kv_budget})",
                    failures.join(", "),
                ),
            ));
        }
        Ok(Loaded::new(Runner::Gpu(Box::new(model)), tokenizer, opts.prefix_cache()))
    }
}

/// Every matrix, the merged targets of `lora` included, fits one buffer of the device.
fn check_buffers(lora: &Option<Arc<LoraAdapter>>, header: &ModelHeader, max_buffer_bytes: u64) -> Result<(), EngineError> {
    if let Some(lora) = lora {
        check_gpu_merge(lora, header, Qwen3ResidentLoader::merged_type(), max_buffer_bytes)?;
    }
    Qwen3ResidentLoader::check_buffers(header, lora.as_deref(), max_buffer_bytes).map_err(|e| gpu_error(Kind::LoadFailed, &e))
}

impl TensorSink for GpuSink<'_> {
    async fn accept(&mut self, header: &ModelHeader, done: Vec<StreamedTensor>) -> Result<(), EngineError> {
        if done.is_empty() && self.pending.is_some() {
            return Ok(());
        }
        let gpu = self.gpu;
        gpu.checked("weight upload", || self.place(header, done))
            .await
            .map_err(|e| gpu_error(Kind::LoadFailed, &e))?
    }
}

pub async fn load(
    gpu: &Gpu,
    adapter: &AdapterInfo,
    source: &mut impl ByteSource,
    total_bytes: f64,
    on_progress: &mut dyn FnMut(f64, f64),
    opts: LoadOptions,
    lora: Option<Arc<LoraAdapter>>,
) -> Result<Loaded, EngineError> {
    let mut sink = GpuSink::new(gpu, adapter, &opts, lora);
    pump(source, total_bytes, on_progress, &mut sink).await?;
    sink.finish(opts).await
}
