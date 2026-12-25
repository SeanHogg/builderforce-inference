//! SentencePiece (`tokenizer.ggml.model = "llama"`) tokenizer: llama.cpp's
//! `llm_tokenizer_spm` — TinyLlama, Mistral, Phi-3, Gemma.
//!
//! Spaces become `▁` (U+2581), a `▁` is prefixed to each text fragment that starts
//! the input or follows a special token (when `add_space_prefix`), the fragment is
//! split into UTF-8 characters, and adjacent symbols are merged greedily: always the
//! pair whose concatenation is a vocab token with the highest score (ties: leftmost).
//! A final symbol that is not a token falls back to `<0xXX>` byte tokens.

use std::cmp::Ordering;

use anyhow::Result;
use bfi_gguf::ModelHeader;

use super::merge::Merger;
use super::meta::{meta_bool, token_scores, NORMAL_TOKEN_TYPE as TYPE_NORMAL, USER_DEFINED_TOKEN_TYPE as TYPE_USER_DEFINED};
use super::Tokenizer;

/// SentencePiece word-boundary marker.
const SPACE: char = '\u{2581}';

/// GGUF `tokenizer.ggml.token_type` of a byte token.
const TYPE_BYTE: i64 = 6;

/// SPM-only vocab data.
#[derive(Debug, Clone)]
pub(super) struct Spm {
    scores: Vec<f32>,
    types: Vec<i64>,
    /// `tokenizer.ggml.add_space_prefix` (llama.cpp default for SPM: true; Gemma sets false).
    add_space_prefix: bool,
}

impl Spm {
    /// `types` is the per-token `tokenizer.ggml.token_type` (normal when absent).
    pub(super) fn from_header(h: &ModelHeader, types: Vec<i64>) -> Self {
        Self {
            scores: token_scores(h),
            types,
            add_space_prefix: meta_bool(h, "tokenizer.ggml.add_space_prefix").unwrap_or(true),
        }
    }

    fn score(&self, id: u32) -> f32 {
        self.scores.get(id as usize).copied().unwrap_or(0.0)
    }

    /// llama.cpp `token_to_piece(special = false)` for a non-byte token: normal pieces
    /// with `▁` → space, user-defined verbatim, control / unknown / unused nothing.
    pub(super) fn decode_into(&self, id: u32, tok: &str, out: &mut Vec<u8>) {
        match self.types.get(id as usize).copied().unwrap_or(TYPE_NORMAL) {
            TYPE_NORMAL | TYPE_BYTE => out.extend_from_slice(tok.replace(SPACE, " ").as_bytes()),
            TYPE_USER_DEFINED => out.extend_from_slice(tok.as_bytes()),
            _ => {}
        }
    }
}

/// A merge's score (none in a vocab is NaN; one would tie with every other).
struct Score(f32);

impl Ord for Score {
    fn cmp(&self, o: &Self) -> Ordering {
        self.0.partial_cmp(&o.0).unwrap_or(Ordering::Equal)
    }
}

impl PartialOrd for Score {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}

impl PartialEq for Score {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == Ordering::Equal
    }
}

impl Eq for Score {}

impl Tokenizer {
    /// Encode the special-token split of a text (llama.cpp `tokenize_impl`, SPM case;
    /// BOS/EOS are added by the caller).
    pub(super) fn spm_encode(&self, spm: &Spm, fragments: &[(&str, Option<u32>)], ids: &mut Vec<u32>) -> Result<()> {
        let mut prev_special = true;
        let mut merger = Merger::new();
        for &(segment, special) in fragments {
            if let Some(id) = special {
                ids.push(id);
                prev_special = true;
                continue;
            }
            if segment.is_empty() {
                continue;
            }
            merger.clear();
            let prefix = (spm.add_space_prefix && prev_special).then_some(' ');
            for ch in prefix.into_iter().chain(segment.chars()) {
                merger.push_char(if ch == ' ' { SPACE } else { ch });
            }
            self.spm_merge(spm, &mut merger, ids)?;
            prev_special = false;
        }
        Ok(())
    }

    /// llama.cpp `llm_tokenizer_spm_session::tokenize` on already-escaped characters.
    fn spm_merge(&self, spm: &Spm, merger: &mut Merger<Score>, out: &mut Vec<u32>) -> Result<()> {
        merger.check_size()?;
        merger.merge(|pair, _| self.token_to_id.get(pair).map(|&id| Score(spm.score(id))));

        // Resegment. llama.cpp also keeps a `rev_merge` map to split a merged symbol
        // that is not a token, but a merge only ever forms a token, so every symbol is
        // either a token or an unmerged character that falls back to bytes.
        for symbol in merger.symbols() {
            if let Some(&id) = self.token_to_id.get(symbol) {
                out.push(id);
            } else {
                for b in symbol.bytes() {
                    out.push(self.byte_token_id(b)?);
                }
            }
        }
        Ok(())
    }
}
