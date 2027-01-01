//! `BfiEngine.load`: stream GGUF bytes from the host onto the engine's backend.
//!
//! The host owns download and cache and hands over a [`ByteSource`];
//! [`crate::stream::read_model`] turns it into whole tensors (or reads them from the file the
//! stream is of, when the host names it) and the backend's sink places
//! them — packed GPU buffers (`load_gpu`) or packed host memory (`load_host`). Either
//! way `Q1_0` stays 18 B / 128 weights and the host never holds the whole file.

use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
use std::sync::Arc;

use bfi_gguf::ModelHeader;
use bfi_models::{ExpertStats, StopCheck};
use bfi_prefix::PrefixCache;
use bfi_runtime::{token_pieces, Experts, OnceReport, Tokenizer};
use serde_json::{json, Value};

use bfi_models::LoraAdapter;

use crate::adapter::LoraSummary;
use crate::device::Device;
use crate::draft::{check_vocab, Draft, DraftSpec, DraftStatus};
use crate::errors::{classify, EngineError, Kind};
use crate::experts::Left;
use crate::fallback::Fallback;
use crate::host::HostProfile;
use crate::load_host::{self, CpuSink};
use crate::load_options::LoadOptions;
use crate::runner::Runner;
use crate::stream::ByteSource;

/// What `load` resolves with: `{ arch, backend, contextTokens, vocab, params, kvF16 }`;
/// `contextTokens` is what was actually allocated, `backend` where the model runs.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelInfo {
    pub arch: &'static str,
    pub backend: &'static str,
    pub context_tokens: usize,
    pub kv_f16: bool,
    pub vocab: usize,
    pub params: u64,
    /// The requested draft model's outcome (`None` when `load` was not given one).
    pub draft: Option<DraftStatus>,
    /// The merged LoRA adapter (`None` when `load` was not given one).
    pub lora: Option<LoraSummary>,
    /// Why an `auto` engine loaded this file on the CPU.
    pub fallback: Option<Fallback>,
    /// Where the experts of a model that has some are: [`Experts::to_json`], the `experts` of an
    /// `/api/ps` row.
    pub experts: Option<Value>,
}

impl ModelInfo {
    pub fn to_json(&self) -> Value {
        let mut info = json!({
            "arch": self.arch,
            "backend": self.backend,
            "contextTokens": self.context_tokens,
            "kvF16": self.kv_f16,
            "vocab": self.vocab,
            "params": self.params,
        });
        if let Some(draft) = &self.draft {
            info["draftModel"] = draft.to_json();
        }
        if let Some(lora) = &self.lora {
            info["loraAdapter"] = lora.to_json();
        }
        if let Some(why) = &self.fallback {
            info["fallback"] = why.to_json();
        }
        if let Some(experts) = &self.experts {
            info["experts"] = experts.clone();
        }
        info
    }
}

/// A loaded model plus everything `chat` needs between turns.
pub struct Loaded {
    pub(crate) model: Runner,
    /// Whole snapshot still in the runner. Consumed before any mutation.
    pub(crate) live: Option<u64>,
    pub tokenizer: Tokenizer,
    /// Earlier prompts' KV states (prompt-prefix reuse across turns and conversations) —
    /// the same cache the native engine uses.
    pub(crate) prefix: PrefixCache,
    /// The speculative draft model (same vocabulary as `model`), when `load` brought a
    /// compatible one.
    pub draft: Option<Draft>,
    /// What became of a requested draft (`None` = none was requested).
    pub draft_status: Option<DraftStatus>,
    /// The LoRA adapter merged into `model` (`None` = none was requested).
    pub lora: Option<LoraSummary>,
    /// Why `auto` took the CPU for this file.
    pub fallback: Option<Fallback>,
    /// Where its experts are (`None` = it has none).
    pub experts: Option<Experts>,
    /// The host memory its load was checked for; 0 for a model on the GPU.
    pub(crate) takes: u64,
    /// Of a model with experts: what it and its prefix cache leave to a draft.
    pub(crate) left: Option<Left>,
    /// Its chat template's failure goes to the host once.
    pub(crate) template_warning: OnceReport,
    pieces: Option<Arc<Vec<String>>>,
}

impl Loaded {
    pub fn new(
        model: Runner,
        tokenizer: Tokenizer,
        prefix: PrefixCache,
    ) -> Self {
        Self {
            model,
            live: None,
            tokenizer,
            prefix,
            draft: None,
            draft_status: None,
            lora: None,
            fallback: None,
            experts: None,
            takes: 0,
            left: None,
            template_warning: OnceReport::default(),
            pieces: None,
        }
    }

    /// Inspect the backend without changing its live rows.
    pub fn model(&self) -> &Runner {
        &self.model
    }

    pub fn model_mut(&mut self) -> &mut Runner {
        self.live = None;
        &mut self.model
    }

    pub fn prefix(&self) -> &PrefixCache {
        &self.prefix
    }

    pub fn prefix_mut(&mut self) -> &mut PrefixCache {
        self.live = None;
        &mut self.prefix
    }

    /// The counters of experts that are read from disk.
    fn paged(&self) -> Option<&ExpertStats> {
        match &self.experts {
            Some(Experts::Paged { stats, .. }) => Some(stats),
            _ => None,
        }
    }

    /// The `stop` of the next request: one of `flags` is set. It also ends a running pass of a
    /// model with experts, which can take minutes; other passes are short, and run to their end.
    /// It replaces the flags of the request before.
    pub fn stop_on<const N: usize>(&self, flags: [Arc<AtomicBool>; N]) -> StopCheck {
        let stop: StopCheck = Arc::new(move || flags.iter().any(|flag| flag.load(SeqCst)));
        self.stop_passes_when(Some(Arc::clone(&stop)));
        stop
    }

    /// Let `check` end a pass of a model with experts, and with it the request (`aborted`).
    pub(crate) fn stop_passes_when(&self, check: Option<StopCheck>) {
        self.model.stop_passes_when(check);
    }

    /// The rules `draft` loads by beside this model. One with experts shares the host's limit: the
    /// draft gets what it left, and what experts that are read from disk can do without.
    fn beside(&self, profile: &HostProfile, draft: &DraftSpec) -> HostProfile {
        let Some(left) = self.left else { return *profile };
        let cap = left.most(self.paged().map_or(0, ExpertStats::spare_bytes));
        // Its buffers need room too.
        let kv = cap.saturating_sub(draft.total_bytes as u64) / 2;
        HostProfile { cpu_kv_budget_bytes: profile.cpu_kv_budget_bytes.min(kv), cpu_memory_cap: cap }
    }

    /// Adopt `draft` (a freshly loaded model) as the speculative draft, unless its
    /// vocabulary is not this model's: then it is dropped, the refusal is recorded in
    /// [`Self::draft_status`] and decoding stays non-speculative.
    pub fn attach_draft(&mut self, draft: Loaded) {
        let target = (&self.tokenizer, &self.model);
        self.draft_status = Some(match check_vocab(target, (&draft.tokenizer, &draft.model)) {
            Ok(()) => {
                self.model.leave_to_draft(draft.takes);
                let status = DraftStatus::Ready { arch: draft.model.architecture(), params: draft.model.params() };
                self.draft = Some(Draft { model: draft.model });
                status
            }
            Err(e) => DraftStatus::Refused(e),
        });
    }

    /// [`token_pieces`] of the tokenizer; built on first constrained request.
    pub fn pieces(&mut self) -> Arc<Vec<String>> {
        if let Some(p) = &self.pieces {
            return p.clone();
        }
        let p = Arc::new(token_pieces(&self.tokenizer));
        self.pieces = Some(p.clone());
        p
    }

    pub fn info(&self) -> ModelInfo {
        let m = &self.model;
        ModelInfo {
            arch: m.architecture(),
            backend: m.backend(),
            context_tokens: m.n_ctx(),
            kv_f16: m.kv_f16(),
            vocab: m.n_vocab(),
            params: m.params(),
            draft: self.draft_status.clone(),
            lora: self.lora.clone(),
            fallback: self.fallback.clone(),
            experts: self.experts.as_ref().map(Experts::to_json),
        }
    }
}

/// The GGUF's tokenizer, its chat template included — both backends build it from the header.
pub fn tokenizer_for(header: &ModelHeader) -> Result<Tokenizer, EngineError> {
    Tokenizer::from_header(header).map_err(|e| classify(Kind::LoadFailed, &e))
}

/// Load the model from `source`, then — when `opts.draft_model` is set — the draft model
/// from the bytes that follow on the same source. A draft that fails to load or does not
/// share the vocabulary is refused (see [`Loaded::draft_status`]), never a failed load. It
/// loads where the primary runs ([`Device::for_draft`]).
/// With `opts.lora_adapter`, the adapter's bytes come first on the source and it is merged
/// into the primary model (on the GPU: merged on the CPU, then uploaded); a refused adapter
/// fails the load (`adapter_refused:`).
/// `on_progress` restarts at 0 for each stream.
pub async fn load(
    device: &Device,
    profile: &HostProfile,
    source: &mut impl ByteSource,
    total_bytes: f64,
    on_progress: &mut dyn FnMut(f64, f64),
    mut opts: LoadOptions,
) -> Result<Loaded, EngineError> {
    opts.check()?;
    let (adapter, first) = match opts.lora_adapter.take() {
        Some(spec) => {
            let (adapter, first) = crate::adapter::read(&spec, source, on_progress).await?;
            (Some(adapter), first)
        }
        None => (None, None),
    };
    // A chunk read past the adapter's end is the base's first: it leads the base's stream.
    let mut source = crate::adapter::Prefixed::new(first, source);
    let draft = opts.draft_model;
    let draft_opts = opts.for_draft();
    let mut loaded = load_one(device, profile, &mut source, total_bytes, on_progress, opts, adapter.clone()).await?;
    loaded.lora = adapter.as_deref().map(LoraSummary::of);
    if let Some(spec) = draft {
        let beside = device.for_draft(loaded.model.backend());
        let room = loaded.beside(profile, &spec);
        match load_one(&beside, &room, &mut source, spec.total_bytes, on_progress, draft_opts, None).await {
            Ok(draft) => loaded.attach_draft(draft),
            Err(e) => loaded.draft_status = Some(DraftStatus::Refused(e)),
        }
        if loaded.draft.is_none() {
            beside.release_unused();
        }
    }
    Ok(loaded)
}

async fn load_one(
    device: &Device,
    profile: &HostProfile,
    source: &mut impl ByteSource,
    total_bytes: f64,
    on_progress: &mut dyn FnMut(f64, f64),
    opts: LoadOptions,
    adapter: Option<Arc<LoraAdapter>>,
) -> Result<Loaded, EngineError> {
    match device {
        #[cfg(feature = "webgpu")]
        Device::Gpu { gpu, adapter: info } => {
            crate::load_gpu::load(gpu, info, source, total_bytes, on_progress, opts, adapter).await
        }
        #[cfg(feature = "webgpu")]
        Device::Auto { gpu, adapter: info } => {
            crate::load_auto::load((gpu, info), profile, source, total_bytes, on_progress, opts, adapter).await
        }
        Device::Cpu => load_host::load(profile, source, total_bytes, on_progress, opts, adapter).await,
        Device::CpuInstead(why) => {
            let mut sink = CpuSink::new(profile, &opts, adapter);
            sink.instead = Some(why.clone());
            load_host::load_into(sink, source, total_bytes, on_progress).await
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "load_file_tests.rs"]
mod file_tests;
