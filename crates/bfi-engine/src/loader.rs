//! `BfiEngine.load`: stream GGUF bytes from the host onto the engine's backend.
//!
//! The host owns download and cache and hands over a [`ByteSource`];
//! [`crate::stream::pump`] turns it into whole tensors and the backend's sink places
//! them — packed GPU buffers (`load_gpu`) or packed host memory (`load_host`). Either
//! way `Q1_0` stays 18 B / 128 weights and the host never holds the whole file.

use std::sync::Arc;

use bfi_core::DType;
use bfi_gguf::ModelHeader;
use bfi_prefix::PrefixCache;
use bfi_runtime::{token_pieces, Tokenizer};
use serde_json::{json, Value};

use bfi_models::LoraAdapter;

use crate::adapter::{LoraSpec, LoraSummary};
use crate::device::Device;
use crate::draft::{check_vocab, Draft, DraftSpec, DraftStatus};
use crate::errors::{classify, EngineError, Kind};
use crate::fallback::Fallback;
use crate::host::HostProfile;
use crate::runner::Runner;
use crate::stream::ByteSource;

/// Prefix-cache budget when `load` is not told one: native hosts (`bfi-node`) use the same
/// 1 GiB as the native engine; a wasm32 build shares its 4 GiB address space with the
/// packed weights, the KV cache and the working set, so it defaults to a quarter of that.
#[cfg(target_arch = "wasm32")]
pub const DEFAULT_PREFIX_CACHE_BYTES: u64 = 256 << 20;
#[cfg(not(target_arch = "wasm32"))]
pub const DEFAULT_PREFIX_CACHE_BYTES: u64 = bfi_prefix::DEFAULT_PREFIX_CACHE_BYTES as u64;

/// Most a wasm32 build accepts (a request above it is clamped): the cache is host memory
/// inside the same 4 GiB as everything else the engine holds.
pub const WASM_MAX_PREFIX_CACHE_BYTES: u64 = 1 << 30;

/// KV-cache element type a `load` may request (`kvDtype`): `f32` | `f16` | `q8_0`
/// (`bfi_models::kv_cache::parse_kv_type`, the one parser).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvDtype {
    F16,
    F32,
    /// CPU only (ggml `block_q8_0` rows); the GPU keeps its adapter's choice.
    Q8_0,
}

/// `load` options (`{ kvBudgetBytes?, prefixCacheBudgetBytes?, kvDtype?, kvPageTokens?,
/// draftModel?, loraAdapter? }`).
#[derive(Debug, Clone, Default)]
pub struct LoadOptions {
    /// `kvDtype`: the KV cache type. On the GPU it overrides the adapter's choice (`f16`
    /// on an adapter without `shader-f16` falls back to f32; `q8_0` keeps the adapter's
    /// choice). On the CPU it is the cache type ([`Self::cpu_kv_dtype`]); unset = the
    /// process default (`BFI_KV_TYPE`, f32).
    pub kv_dtype: Option<KvDtype>,
    /// Total KV-cache budget; `None` = the backend's default (2 GiB on the GPU, the
    /// [`HostProfile`]'s on the CPU). With 1-bit weights the cache, not the model, is what
    /// fills memory.
    pub kv_budget_bytes: Option<u64>,
    /// Host-memory budget of the prefix cache (K/V rows + logits of earlier prompts, so a
    /// repeated or extended conversation skips its prefill); `None` =
    /// [`DEFAULT_PREFIX_CACHE_BYTES`], `0` disables reuse.
    pub prefix_cache_bytes: Option<u64>,
    /// `kvPageTokens`: tokens per KV page of the prefix cache. `0` (default) keeps whole
    /// snapshots; above 0 a KV-only model's cached sequences are fixed-size pages shared
    /// between conversations (recurrent models stay whole snapshots).
    pub kv_page_tokens: u32,
    /// `draftModel`: a second, smaller model (same tokenizer) for speculative decoding. Its
    /// GGUF bytes follow the primary's on the same [`ByteSource`]; see [`crate::draft`].
    pub draft_model: Option<DraftSpec>,
    /// `loraAdapter`: a PEFT LoRA adapter merged into the primary model at load. Its
    /// safetensors bytes come FIRST on the [`ByteSource`]; see [`crate::adapter`].
    pub lora_adapter: Option<LoraSpec>,
}

impl LoadOptions {
    /// From the options object as JSON (absent / invalid fields = defaults).
    pub fn from_json(opts: Option<&Value>) -> Self {
        let bytes = |key: &str, allow_zero: bool| {
            opts.and_then(|o| o.get(key))
                .and_then(Value::as_f64)
                .filter(|v| v.is_finite() && (*v > 0.0 || (allow_zero && *v == 0.0)))
                .map(|v| v as u64)
        };
        let kv_dtype = opts.and_then(|o| o.get("kvDtype")).and_then(Value::as_str).and_then(|v| {
            let parsed = bfi_models::kv_cache::parse_kv_type(v);
            if parsed.is_none() {
                eprintln!("bfi: kvDtype {v:?} is not f32, f16 or q8_0; ignored");
            }
            match parsed? {
                DType::F16 => Some(KvDtype::F16),
                DType::Q8_0 => Some(KvDtype::Q8_0),
                _ => Some(KvDtype::F32),
            }
        });
        Self {
            kv_dtype,
            kv_budget_bytes: bytes("kvBudgetBytes", false),
            prefix_cache_bytes: bytes("prefixCacheBudgetBytes", true),
            kv_page_tokens: bytes("kvPageTokens", true).map_or(0, |v| v.min(u32::MAX as u64) as u32),
            draft_model: DraftSpec::from_options(opts),
            lora_adapter: LoraSpec::from_options(opts),
        }
    }

    /// The options the draft model loads under: the same KV budget and dtype, no prefix
    /// cache (a draft is re-synced from the target's tokens each round), no nested draft,
    /// and no adapter (the adapter is the target's).
    pub(crate) fn for_draft(&self) -> Self {
        Self {
            prefix_cache_bytes: Some(0),
            kv_page_tokens: 0,
            draft_model: None,
            lora_adapter: None,
            ..self.clone()
        }
    }

    /// Whether the GPU KV cache is f16: the request, else what the adapter offers; an f16
    /// request the adapter cannot serve is f32.
    pub fn resolve_kv_f16(&self, adapter_f16: bool) -> bool {
        match self.kv_dtype {
            Some(KvDtype::F32) => false,
            Some(KvDtype::F16 | KvDtype::Q8_0) | None => adapter_f16,
        }
    }

    /// The CPU KV cache type: the request, else the process default
    /// (`bfi_models::kv_cache::kv_dtype`). `load` and `contextFor` both plan with it.
    pub fn cpu_kv_dtype(&self) -> DType {
        match self.kv_dtype {
            Some(KvDtype::F32) => DType::F32,
            Some(KvDtype::F16) => DType::F16,
            Some(KvDtype::Q8_0) => DType::Q8_0,
            None => bfi_models::kv_cache::kv_dtype(),
        }
    }

    /// The prefix-cache budget this load uses: the request or the default, clamped to
    /// [`WASM_MAX_PREFIX_CACHE_BYTES`] on wasm32.
    pub fn prefix_cache_bytes(&self) -> usize {
        let want = self.prefix_cache_bytes.unwrap_or(DEFAULT_PREFIX_CACHE_BYTES);
        let want = if cfg!(target_arch = "wasm32") { want.min(WASM_MAX_PREFIX_CACHE_BYTES) } else { want };
        usize::try_from(want).unwrap_or(usize::MAX)
    }

    /// The prefix cache this load builds: [`Self::prefix_cache_bytes`] of budget, paged
    /// when `kvPageTokens` > 0.
    pub fn prefix_cache(&self) -> PrefixCache {
        PrefixCache::with_page_tokens(self.prefix_cache_bytes(), self.kv_page_tokens as usize)
    }
}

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
    /// Why an `auto` engine with a GPU loaded this file on the CPU.
    pub fallback: Option<Fallback>,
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
        info
    }
}

/// A loaded model plus everything `chat` needs between turns.
pub struct Loaded {
    pub model: Runner,
    pub tokenizer: Tokenizer,
    pub template: Option<String>,
    /// Earlier prompts' KV states (prompt-prefix reuse across turns and conversations) —
    /// the same cache the native engine uses.
    pub prefix: PrefixCache,
    /// The speculative draft model (same vocabulary as `model`), when `load` brought a
    /// compatible one.
    pub draft: Option<Draft>,
    /// What became of a requested draft (`None` = none was requested).
    pub draft_status: Option<DraftStatus>,
    /// The LoRA adapter merged into `model` (`None` = none was requested).
    pub lora: Option<LoraSummary>,
    /// Why `auto` took the CPU for this file although it has a GPU.
    pub fallback: Option<Fallback>,
    pieces: Option<Arc<Vec<String>>>,
}

impl Loaded {
    pub fn new(
        model: Runner,
        (tokenizer, template): (Tokenizer, Option<String>),
        prefix: PrefixCache,
    ) -> Self {
        Self {
            model,
            tokenizer,
            template,
            prefix,
            draft: None,
            draft_status: None,
            lora: None,
            fallback: None,
            pieces: None,
        }
    }

    /// Adopt `draft` (a freshly loaded model) as the speculative draft, unless its
    /// vocabulary is not this model's: then it is dropped, the refusal is recorded in
    /// [`Self::draft_status`] and decoding stays non-speculative.
    pub fn attach_draft(&mut self, draft: Loaded) {
        let target = (&self.tokenizer, &self.model);
        self.draft_status = Some(match check_vocab(target, (&draft.tokenizer, &draft.model)) {
            Ok(()) => {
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
        }
    }
}

/// The GGUF's tokenizer and chat template — both backends build them from the header.
pub fn tokenizer_for(header: &ModelHeader) -> Result<(Tokenizer, Option<String>), EngineError> {
    let tokenizer = Tokenizer::from_header(header).map_err(|e| classify(Kind::LoadFailed, &e))?;
    let template = tokenizer.chat_template().map(str::to_string);
    Ok((tokenizer, template))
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
    let adapter = match opts.lora_adapter.take() {
        Some(spec) => Some(crate::adapter::read(&spec, source, on_progress).await?),
        None => None,
    };
    let draft = opts.draft_model;
    let draft_opts = opts.for_draft();
    let mut loaded = load_one(device, profile, source, total_bytes, on_progress, opts, adapter.clone()).await?;
    loaded.lora = adapter.as_deref().map(LoraSummary::of);
    if let Some(spec) = draft {
        let beside = device.for_draft(loaded.model.backend());
        match load_one(&beside, profile, source, spec.total_bytes, on_progress, draft_opts, None).await {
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
        Device::Cpu => crate::load_host::load(profile, source, total_bytes, on_progress, opts, adapter).await,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regression_load_options_parse_prefix_budget_and_kv_dtype() {
        let o = LoadOptions::from_json(Some(&json!({
            "kvBudgetBytes": 1024, "prefixCacheBudgetBytes": 4096, "kvDtype": "f32"
        })));
        assert_eq!(o.kv_budget_bytes, Some(1024));
        assert_eq!(o.prefix_cache_bytes, Some(4096));
        assert_eq!(o.kv_dtype, Some(KvDtype::F32));
        assert_eq!(o.prefix_cache_bytes(), 4096);
        // 0 disables the prefix cache; it is not "unset".
        let off = LoadOptions::from_json(Some(&json!({ "prefixCacheBudgetBytes": 0, "kvDtype": "bf16" })));
        assert_eq!(off.prefix_cache_bytes(), 0);
        assert_eq!(off.kv_dtype, None, "an unknown dtype is ignored");
        let q8 = LoadOptions::from_json(Some(&json!({ "kvDtype": "q8_0" })));
        assert_eq!(q8.kv_dtype, Some(KvDtype::Q8_0));
        assert_eq!(q8.cpu_kv_dtype(), DType::Q8_0);
        assert!(q8.resolve_kv_f16(true), "q8_0 keeps the GPU adapter's choice");
        // Absent = the documented default.
        let d = LoadOptions::from_json(None);
        assert_eq!(d.prefix_cache_bytes(), DEFAULT_PREFIX_CACHE_BYTES as usize);
    }

    #[test]
    fn regression_load_options_parse_kv_page_tokens() {
        let page = |v: Value| LoadOptions::from_json(Some(&json!({ "kvPageTokens": v }))).kv_page_tokens;
        assert_eq!(page(json!(64)), 64);
        assert_eq!(page(json!(0)), 0);
        assert_eq!(page(json!(-5)), 0, "negative = default");
        assert_eq!(page(json!("big")), 0, "not a number = default");
        assert_eq!(LoadOptions::from_json(None).kv_page_tokens, 0, "absent = whole snapshots");
        let o = LoadOptions::from_json(Some(&json!({ "kvPageTokens": 16, "prefixCacheBudgetBytes": 4096 })));
        assert_eq!(o.prefix_cache().page_tokens(), 16);
        assert_eq!(LoadOptions::default().prefix_cache().page_tokens(), 0);
    }

    #[test]
    fn regression_load_options_parse_a_draft_model_and_the_draft_loads_without_a_prefix_cache() {
        let o = LoadOptions::from_json(Some(&json!({
            "draftModel": { "totalBytes": 2048 }, "prefixCacheBudgetBytes": 4096, "kvPageTokens": 16
        })));
        assert_eq!(o.draft_model, Some(DraftSpec { total_bytes: 2048.0 }));
        assert_eq!(LoadOptions::from_json(None).draft_model, None, "absent = no draft");
        let d = o.for_draft();
        assert_eq!((d.prefix_cache_bytes(), d.kv_page_tokens, d.draft_model), (0, 0, None));
        assert_eq!(d.kv_budget_bytes, o.kv_budget_bytes, "the draft shares the KV settings");
    }

    #[test]
    fn regression_kv_dtype_overrides_the_adapter_and_f16_falls_back_to_f32() {
        let with = |d| LoadOptions { kv_dtype: d, ..LoadOptions::default() };
        assert!(with(None).resolve_kv_f16(true));
        assert!(!with(None).resolve_kv_f16(false));
        assert!(!with(Some(KvDtype::F32)).resolve_kv_f16(true), "f32 overrides an f16 adapter");
        assert!(with(Some(KvDtype::F16)).resolve_kv_f16(true));
        assert!(!with(Some(KvDtype::F16)).resolve_kv_f16(false), "unsupported f16 falls back to f32");
    }
}
