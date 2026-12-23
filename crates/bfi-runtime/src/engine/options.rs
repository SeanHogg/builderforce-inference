//! Engine knobs chosen at load time (and toggleable on a loaded engine).

use std::path::PathBuf;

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

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineOptions {
    /// `None` (default) = plain one-token-per-forward decode.
    pub spec_lookup: Option<SpecLookup>,
    /// `None` (default) = no draft model. Exclusive with `spec_lookup`.
    pub spec_draft: Option<SpecDraft>,
    /// Byte budget of the in-process prefix cache (0 disables it).
    pub prefix_cache_bytes: usize,
}

impl Default for EngineOptions {
    fn default() -> Self {
        Self { spec_lookup: None, spec_draft: None, prefix_cache_bytes: DEFAULT_PREFIX_CACHE_BYTES }
    }
}
