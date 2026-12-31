//! What a host may ask of a `load` (`BfiLoadOptions`), and the defaults.

use bfi_core::DType;
use bfi_prefix::PrefixCache;
#[cfg(not(target_arch = "wasm32"))]
use bfi_runtime::ExpertMemory;
use serde_json::Value;

use crate::adapter::LoraSpec;
use crate::draft::DraftSpec;
#[cfg(not(target_arch = "wasm32"))]
use crate::errors::classify;
#[cfg(target_arch = "wasm32")]
use crate::errors::error;
use crate::errors::{EngineError, Kind};
use crate::host::HostProfile;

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
    /// CPU only (34 bytes per 32 values); the GPU keeps its adapter's choice.
    Q8_0,
}

/// `load` options (`{ kvBudgetBytes?, prefixCacheBudgetBytes?, kvDtype?, kvPageTokens?,
/// draftModel?, loraAdapter?, modelPath?, expertMemory? }`).
#[derive(Debug, Clone, Default)]
pub struct LoadOptions {
    /// `kvDtype`: the KV cache type. On the GPU it overrides the adapter's choice (`f16`
    /// on an adapter without `shader-f16` falls back to f32; `q8_0` keeps the adapter's
    /// choice). On the CPU it is the cache type ([`Self::cpu_kv_dtype`]); unset = the
    /// process default (`BFI_KV_TYPE`, f32).
    pub kv_dtype: Option<KvDtype>,
    /// Total KV-cache budget; `None` = the backend's default (2 GiB on the GPU, the
    /// [`HostProfile`](crate::HostProfile)'s on the CPU). With 1-bit weights the cache, not the
    /// model, is what fills memory.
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
    /// GGUF bytes follow the primary's on the same [`ByteSource`](crate::ByteSource); see
    /// [`crate::draft`].
    pub draft_model: Option<DraftSpec>,
    /// `loraAdapter`: a PEFT LoRA adapter merged into the primary model at load. Its
    /// safetensors bytes come FIRST on the [`ByteSource`](crate::ByteSource); see
    /// [`crate::adapter`].
    pub lora_adapter: Option<LoraSpec>,
    /// `modelPath`: the file the primary's stream is of, the first one of a model in several
    /// parts. The weights are then read from it, and the stream only shows that it is the same
    /// model (`crate::load_file`). A build without files refuses it.
    pub model_path: Option<String>,
    /// `expertMemory`: the memory for the experts of a model that has some, in the words of
    /// `BFI_EXPERT_MEMORY`, which it goes before. A build without files refuses it.
    pub expert_memory: Option<String>,
    /// These are a draft's options ([`Self::for_draft`]).
    pub is_draft: bool,
}

impl LoadOptions {
    /// From the options object as JSON (absent / invalid fields = defaults, but for `modelPath`
    /// and `expertMemory`: the load refuses what they cannot be).
    pub fn from_json(opts: Option<&Value>) -> Self {
        let bytes = |key: &str, allow_zero: bool| {
            opts.and_then(|o| o.get(key))
                .and_then(Value::as_f64)
                .filter(|v| v.is_finite() && (*v > 0.0 || (allow_zero && *v == 0.0)))
                .map(|v| v as u64)
        };
        let text = |key: &str| match opts?.get(key)? {
            Value::Null => None,
            Value::String(text) => Some(text.clone()),
            other => Some(other.to_string()),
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
            model_path: text("modelPath"),
            expert_memory: text("expertMemory"),
            is_draft: false,
        }
    }

    /// Refuse, before a byte is read, what this build cannot do or the host misspelled.
    #[cfg(target_arch = "wasm32")]
    pub(crate) fn check(&self) -> Result<(), EngineError> {
        let asked = [("modelPath", &self.model_path), ("expertMemory", &self.expert_memory)];
        match asked.into_iter().find(|(_, value)| value.is_some()) {
            Some((name, _)) => Err(error(Kind::LoadFailed, format!("{name}: this build of the engine reads no files, only the stream it is given"))),
            None => Ok(()),
        }
    }

    /// Refuse, before a byte is read, what this build cannot do or the host misspelled.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn check(&self) -> Result<(), EngineError> {
        self.asked_expert_memory().map(drop)
    }

    /// `expertMemory`, by the parser of `BFI_EXPERT_MEMORY`.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn asked_expert_memory(&self) -> Result<Option<ExpertMemory>, EngineError> {
        let asked = self.expert_memory.as_deref().map(|value| ExpertMemory::parse("expertMemory", value));
        asked.transpose().map_err(|e| classify(Kind::LoadFailed, &e))
    }

    /// The options the draft model loads under: the same KV budget and dtype, no prefix
    /// cache (a draft is re-synced from the target's tokens each round), no nested draft,
    /// and no adapter, file or memory for experts (those are the target's).
    pub(crate) fn for_draft(&self) -> Self {
        Self {
            prefix_cache_bytes: Some(0),
            kv_page_tokens: 0,
            draft_model: None,
            lora_adapter: None,
            model_path: None,
            expert_memory: None,
            is_draft: true,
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

    /// The K/V budget of a CPU load on the host of `profile`: the request, else the host's.
    pub(crate) fn cpu_kv_budget(&self, profile: &HostProfile) -> u64 {
        self.kv_budget_bytes.unwrap_or(profile.cpu_kv_budget_bytes)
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

#[cfg(test)]
#[path = "loader_tests.rs"]
mod tests;
