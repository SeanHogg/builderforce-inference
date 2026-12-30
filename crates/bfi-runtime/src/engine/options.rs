//! Engine knobs chosen at load time (and toggleable on a loaded engine).

use std::path::PathBuf;

use bfi_models::lora::ADAPTER_WEIGHTS_FILE;
use bfi_models::{LoraAdapter, LoraError};

use crate::artifact_path::safe_path;

pub use bfi_prefix::DEFAULT_PREFIX_CACHE_BYTES;

/// Prompt-lookup speculative decoding (PRD E4). Drafts come from the context itself, so
/// there is no draft model: the win is on outputs that copy their input (code edits,
/// quoting, JSON echo, RAG answers).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpecLookup {
    /// Tokens drafted per verify pass (k).
    pub draft_len: usize,
    /// Longest context n-gram matched first; shorter ones are the fallback.
    pub ngram_max: usize,
    pub ngram_min: usize,
}

impl Default for SpecLookup {
    fn default() -> Self {
        Self { draft_len: 4, ngram_max: 3, ngram_min: 2 }
    }
}

/// Draft-model speculative decoding (AI-15): a smaller GGUF that shares the target's
/// vocabulary proposes `draft_len` greedy tokens, the target verifies them in one batched
/// pass. A draft whose vocabulary differs from the target's is refused at load.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpecDraft {
    pub path: PathBuf,
    /// Tokens drafted per verify pass (k).
    pub draft_len: usize,
}

/// A PEFT LoRA adapter directory (`adapter_config.json` + the weights file) merged into the
/// model at load (`bfi_models::lora`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoraDir {
    pub dir: PathBuf,
    /// The weights' file name in `dir`: `adapter_model.safetensors` unless a tenant manifest
    /// lists them under another. Part of what two adapters are compared by.
    pub weights_file: String,
    /// The base architecture the adapter was trained for (a tenant manifest's
    /// `architecture`), checked against the GGUF; `None` = only the supported-arch check.
    pub architecture: Option<String>,
}

impl LoraDir {
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Self { dir: dir.into(), weights_file: ADAPTER_WEIGHTS_FILE.into(), architecture: None }
    }

    /// Read the adapter. A refusal is a typed `bfi_models::LoraError`; so is a `weights_file`
    /// that is not one file name inside `dir`, by the rules a manifest's paths are held to.
    pub fn load(&self) -> Result<LoraAdapter, LoraError> {
        let name = &self.weights_file;
        let refuse = |why: &str| LoraError::Malformed(format!("weights file name {name:?} {why}"));
        safe_path(name).map_err(|why| refuse(&why))?;
        if name.contains('/') {
            return Err(refuse("is not a file name"));
        }
        let adapter = LoraAdapter::from_files(&self.dir, name)?;
        Ok(match &self.architecture {
            Some(arch) => adapter.with_architecture(arch.clone()),
            None => adapter,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineOptions {
    /// `None` (default) = plain one-token-per-forward decode.
    pub spec_lookup: Option<SpecLookup>,
    /// `None` (default) = no draft model. Exclusive with `spec_lookup`.
    pub spec_draft: Option<SpecDraft>,
    /// Byte budget of the in-process prefix cache (0 disables it).
    pub prefix_cache_bytes: usize,
    /// `None` (default) = the base model as it is. The draft model never takes it.
    pub lora_adapter: Option<LoraDir>,
    /// With `BFI_BACKEND=fastest`: forget what was measured for the model, or that its GPU
    /// failed, and measure again. Once per model in a process; other devices ignore it.
    pub reprobe: bool,
}

impl Default for EngineOptions {
    fn default() -> Self {
        Self {
            spec_lookup: None,
            spec_draft: None,
            prefix_cache_bytes: DEFAULT_PREFIX_CACHE_BYTES,
            lora_adapter: None,
            reprobe: false,
        }
    }
}
