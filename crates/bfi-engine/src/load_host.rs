//! The CPU backend's load: the same models the native `bfi` runs (`StreamLoader` on
//! bfi-core's `CpuBackend`), every matrix kept PACKED in host memory as the stream
//! completes it, then a `Session` with a KV cache (`LoadOptions::cpu_kv_dtype`) sized by
//! `SequenceShape::cpu_served_context` — exactly what `contextFor({ backend: "cpu" })`
//! predicts under the same [`HostProfile`].
//!
//! The header alone says how big the weights are, so a model whose weights, planned KV
//! and working set cannot fit the profile's ceiling (wasm32's 4 GiB, or natively the RAM
//! share the host plans to use) is refused with `cpu_memory_exceeded` before a single
//! weight byte is placed.

use std::sync::Arc;

use bfi_core::{Backend, CpuBackend, DType};
#[cfg(not(target_arch = "wasm32"))]
use bfi_gguf::GgufFile;
use bfi_gguf::{ModelHeader, StreamedTensor};
use bfi_models::{step_memory, weight_memory, ExpertSizes, LoraAdapter, SequenceShape, StepMemory, StreamLoader};
use bfi_runtime::{Experts, Tokenizer};

use crate::chat::MAX_DRAFT_LEN;
use crate::cpu_passes::{CpuPasses, LongPasses};
use crate::errors::{classify, error, EngineError, Kind};
use crate::experts::{self, Room, Settled};
use crate::fallback::Fallback;
use crate::host::HostProfile;
use crate::load_options::LoadOptions;
use crate::loader::{tokenizer_for, Loaded};
use crate::runner::{Runner, CPU_PREFILL_YIELD_TOKENS};
use crate::stream::{read_model, ByteSource, TensorSink};

mod groups;

pub(crate) struct CpuSink {
    opts: LoadOptions,
    kv_budget: u64,
    kv_dtype: DType,
    memory_cap: u64,
    /// Merged into the tensors it targets as they stream in.
    adapter: Option<Arc<LoraAdapter>>,
    /// Why an `auto` engine loads the file here: goes into the model's info, or beside the
    /// CPU's own refusal.
    pub(crate) instead: Option<Fallback>,
    /// The model's file, when the host gave its path.
    #[cfg(not(target_arch = "wasm32"))]
    file: Option<Arc<GgufFile>>,
    pending: Option<Pending>,
}

/// A model whose header was accepted.
struct Pending {
    loader: StreamLoader,
    tokenizer: Tokenizer,
    /// The context it will serve.
    planned: usize,
    /// Of a model with experts: where they are, and what the prefix cache and a draft got.
    settled: Option<Settled>,
    /// The memory it was checked for.
    takes: u64,
    group: usize,
    /// Of a model with experts, in place of `group`.
    long: Option<LongPasses>,
}

impl CpuSink {
    pub(crate) fn new(profile: &HostProfile, opts: &LoadOptions, adapter: Option<Arc<LoraAdapter>>) -> Self {
        Self {
            opts: opts.clone(),
            kv_budget: opts.cpu_kv_budget(profile),
            kv_dtype: opts.cpu_kv_dtype(),
            memory_cap: profile.cpu_memory_cap,
            adapter,
            instead: None,
            #[cfg(not(target_arch = "wasm32"))]
            file: None,
            pending: None,
        }
    }

    /// The model, once every tensor has arrived.
    pub(crate) fn finish(self) -> Result<Loaded, EngineError> {
        let mut opts = self.opts;
        let Pending { loader, tokenizer, planned, settled, takes, group, long } =
            self.pending.ok_or_else(|| error(Kind::LoadFailed, "empty GGUF stream"))?;
        let session = loader
            .finish(planned, self.kv_dtype)
            .map_err(|e| refused(&self.instead, classify(Kind::LoadFailed, &e)))?;
        opts.prefix_cache_bytes = settled.as_ref().map(|settled| settled.prefix_cache).or(opts.prefix_cache_bytes);
        let passes = long.map_or_else(|| groups::choose(session.params(), group).into(), CpuPasses::from);
        let mut loaded = Loaded::new(Runner::Cpu(session, passes), tokenizer, opts.prefix_cache());
        loaded.fallback = self.instead;
        loaded.takes = takes;
        if let Some(settled) = settled {
            (loaded.experts, loaded.left) = (Some(settled.experts), Some(settled.left));
        }
        Ok(loaded)
    }

    fn place(&mut self, header: &ModelHeader, done: Vec<StreamedTensor>) -> Result<(), EngineError> {
        if self.pending.is_none() {
            self.start(header)?;
        }
        let loader = &mut self.pending.as_mut().expect("started above").loader;
        for t in done {
            loader.accept(t).map_err(|e| classify(Kind::LoadFailed, &e))?;
        }
        Ok(())
    }

    fn start(&mut self, header: &ModelHeader) -> Result<(), EngineError> {
        let backend: Arc<dyn Backend> = Arc::new(CpuBackend);
        let failed = |e: anyhow::Error| classify(Kind::LoadFailed, &e);
        #[cfg_attr(target_arch = "wasm32", allow(unused_mut))]
        let mut loader = StreamLoader::new_adapted(backend, header, self.adapter.clone()).map_err(failed)?;
        let shape = loader.sequence_shape();
        let planned = shape.cpu_served_context(self.kv_budget, self.kv_dtype);
        if planned == 0 {
            let why = format!("{} bytes of recurrent state exceed kvBudgetBytes ({})", shape.recurrent_bytes, self.kv_budget);
            return Err(error(Kind::CpuMemoryExceeded, why));
        }
        // Merged adapter targets are held as f32, not packed; the adapter itself is held while
        // it merges, so the peak counts it too.
        let (merged, held) = self.adapter.as_ref().map_or((0, 0), |a| (a.extra_bytes(header), a.held_bytes()));
        let weights = weight_memory(header).map_err(failed)? + merged;
        let sizes = ExpertSizes::of(header).map_err(failed)?;
        let mut need = shape.cpu_memory_bytes(weights, planned, self.kv_dtype).saturating_add(held);
        if sizes.is_some() || shape.kv.n_layer == 0 {
            need = need.saturating_add(step_bytes(header, &self.opts, self.kv_dtype, planned)?);
        }
        let cap = self.memory_cap;
        let over = || {
            let kept = kept(&shape, planned);
            let mut why = format!("{weights} bytes of weights + {kept} need {need} bytes, over this host's {cap} for the CPU backend");
            if shape.kv.n_layer != 0 {
                why.push_str(&format!("; lower kvBudgetBytes ({})", self.kv_budget));
            }
            error(Kind::CpuMemoryExceeded, why)
        };
        let settled = match &sizes {
            None if need > cap => return Err(over()),
            None => None,
            Some(sizes) => {
                let room = Room::new(&self.opts, need, weights, cap);
                #[cfg(not(target_arch = "wasm32"))]
                let placed = experts::from_file(&self.opts, self.file.as_deref(), &mut loader, sizes, room)?;
                #[cfg(target_arch = "wasm32")]
                let placed: Option<Settled> = None;
                match placed {
                    Some(settled) => Some(settled),
                    None if need > cap => {
                        let e = over();
                        return Err(match experts::would_page(&self.opts, sizes, need, cap) {
                            Some(hint) => e.noting(hint),
                            None => e,
                        });
                    }
                    None => Some(room.resident(sizes)),
                }
            }
        };
        let tokenizer = tokenizer_for(header)?;
        // Larger groups are optional. Leave admission, KV capacity and the prefix cache intact.
        let group = if self.adapter.is_some() || sizes.is_some() {
            CPU_PREFILL_YIELD_TOKENS
        } else {
            groups::plan(header, &self.opts, self.kv_dtype, planned, cap.saturating_sub(need))
        };
        let long = settled.as_ref().map(|settled| self.long_passes(header, settled)).transpose()?.flatten();
        self.pending = Some(Pending { loader, tokenizer, planned, settled, takes: need, group, long });
        Ok(())
    }

    /// The passes of a model whose experts are where `settled` says; `None` for one that keeps
    /// the short groups.
    fn long_passes(&self, header: &ModelHeader, settled: &Settled) -> Result<Option<LongPasses>, EngineError> {
        let lender = match &settled.experts {
            Experts::Paged { stats, .. } => Some(Arc::clone(stats)),
            // What a draft leaves free is its target's, and the count of a pass does not know what
            // an adapter changes.
            Experts::Resident { .. } if self.opts.is_draft || self.adapter.is_some() => return Ok(None),
            Experts::Resident { .. } => None,
        };
        // Beside what a layer holds, the hidden row of each token.
        let row = header.arch_u64("embedding_length").map_or(u64::MAX, |width| width.saturating_mul(4));
        let per_token = step_of(header, self.kv_dtype)?.per_token.saturating_add(row);
        let left = (settled.left, settled.left_to_passes);
        Ok(Some(LongPasses::new(lender, left, per_token, counted_tokens(&self.opts))))
    }
}

/// What the longest pass of a model with experts takes in a context of `ctx` tokens. A load counts
/// it beside `SequenceShape::cpu_memory_bytes`, whose working set is sized for models without.
pub(crate) fn step_bytes(header: &ModelHeader, opts: &LoadOptions, kv: DType, ctx: usize) -> Result<u64, EngineError> {
    Ok(step_of(header, kv)?.bytes(counted_tokens(opts) as u64, ctx as u64))
}

fn step_of(header: &ModelHeader, kv: DType) -> Result<StepMemory, EngineError> {
    step_memory(header, kv).map_err(|e| classify(Kind::LoadFailed, &e))
}

/// The tokens of the longest pass a load has to have memory for: a group of a prompt, or the
/// check of a draft and the token before it. A longer group is optional ([`LongPasses`]).
fn counted_tokens(opts: &LoadOptions) -> usize {
    if opts.draft_model.is_some() { MAX_DRAFT_LEN + 1 } else { CPU_PREFILL_YIELD_TOKENS }
}

/// What a sequence of `ctx` tokens keeps, in words.
fn kept(shape: &SequenceShape, ctx: usize) -> String {
    match shape.recurrent_bytes {
        0 => format!("a {ctx}-token KV cache"),
        bytes if shape.kv.n_layer == 0 => format!("{bytes} bytes of recurrent state"),
        bytes => format!("a {ctx}-token KV cache + {bytes} bytes of recurrent state"),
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

    #[cfg(not(target_arch = "wasm32"))]
    fn opened(&mut self, file: &Arc<GgufFile>) {
        self.file = Some(Arc::clone(file));
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn wants(&self, name: &str) -> bool {
        self.pending.as_ref().is_none_or(|pending| pending.loader.wants(name))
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
    load_into(CpuSink::new(profile, &opts, adapter), source, total_bytes, on_progress).await
}

/// [`load`] into `sink`, by the options it was made for.
pub(crate) async fn load_into(
    mut sink: CpuSink,
    source: &mut impl ByteSource,
    total_bytes: f64,
    on_progress: &mut dyn FnMut(f64, f64),
) -> Result<Loaded, EngineError> {
    let path = sink.opts.model_path.clone();
    let read = read_model(source, path.as_deref(), total_bytes, on_progress, &mut sink).await;
    read.and_then(|()| sink.finish()).map_err(EngineError::on_cpu)
}

#[cfg(test)]
mod tests {
    use bfi_models::KvShape;

    use super::*;

    #[test]
    fn regression_a_memory_refusal_names_the_recurrent_state_too() {
        // regression: qwen35's refusal gave the KV cache alone for what both parts need.
        let kv = KvShape { n_layer: 1, n_head_kv: 1, head_dim: 8, values: Default::default(), trained_ctx: 512 };
        assert_eq!(kept(&kv.into(), 512), "a 512-token KV cache");
        assert_eq!(kept(&SequenceShape { kv, recurrent_bytes: 37_376 }, 512), "a 512-token KV cache + 37376 bytes of recurrent state");
    }
}
