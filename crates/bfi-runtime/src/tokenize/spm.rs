//! SentencePiece (`tokenizer.ggml.model = "llama"`) tokenizer: llama.cpp's
//! `llm_tokenizer_spm` — TinyLlama, Mistral, Phi-3, Gemma.
//!
//! Spaces become `▁` (U+2581), a `▁` is prefixed to each text fragment that starts
//! the input or follows a special token (when `add_space_prefix`), the fragment is
//! split into UTF-8 characters, and adjacent symbols are merged greedily: always the
//! pair whose concatenation is a vocab token with the highest score (ties: leftmost).
//! A final symbol that is not a token falls back to `<0xXX>` byte tokens.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use anyhow::Result;
use bfi_gguf::ModelHeader;

use super::meta::{meta_bool, token_scores, NORMAL_TOKEN_TYPE as TYPE_NORMAL};
use super::Tokenizer;

/// SentencePiece word-boundary marker.
const SPACE: &str = "\u{2581}";

/// GGUF `tokenizer.ggml.token_type` values.
const TYPE_USER_DEFINED: i64 = 4;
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

#[derive(Clone, Copy)]
struct Symbol {
    start: usize,
    /// Byte length; 0 once merged into its left neighbour.
    n: usize,
    prev: Option<usize>,
    next: Option<usize>,
}

/// A candidate merge. The heap's top is the highest score, then the leftmost.
struct Bigram {
    left: usize,
    right: usize,
    score: f32,
    size: usize,
}

impl Ord for Bigram {
    fn cmp(&self, o: &Self) -> Ordering {
        self.score
            .partial_cmp(&o.score)
            .unwrap_or(Ordering::Equal)
            .then_with(|| o.left.cmp(&self.left))
    }
}

impl PartialOrd for Bigram {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}

impl PartialEq for Bigram {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == Ordering::Equal
    }
}

impl Eq for Bigram {}

impl Tokenizer {
    /// Encode the special-token split of a text (llama.cpp `tokenize_impl`, SPM case;
    /// BOS/EOS are added by the caller).
    pub(super) fn spm_encode(&self, spm: &Spm, fragments: &[(&str, Option<u32>)], ids: &mut Vec<u32>) -> Result<()> {
        let mut prev_special = true;
        for &(segment, special) in fragments {
            if let Some(id) = special {
                ids.push(id);
                prev_special = true;
                continue;
            }
            if segment.is_empty() {
                continue;
            }
            let mut text = String::with_capacity(segment.len() + 1);
            if spm.add_space_prefix && prev_special {
                text.push(' ');
            }
            text.push_str(segment);
            self.spm_session(spm, &text.replace(' ', SPACE), ids)?;
            prev_special = false;
        }
        Ok(())
    }

    /// llama.cpp `llm_tokenizer_spm_session::tokenize` on already-escaped text.
    fn spm_session(&self, spm: &Spm, text: &str, out: &mut Vec<u32>) -> Result<()> {
        let mut symbols: Vec<Symbol> = Vec::new();
        for (start, ch) in text.char_indices() {
            let i = symbols.len();
            let n = ch.len_utf8();
            symbols.push(Symbol {
                start,
                n,
                prev: i.checked_sub(1),
                next: (start + n < text.len()).then_some(i + 1),
            });
        }

        let mut queue = BinaryHeap::new();
        let try_add = |queue: &mut BinaryHeap<Bigram>, symbols: &[Symbol], left: Option<usize>, right: Option<usize>| {
            let (Some(left), Some(right)) = (left, right) else { return };
            let (l, r) = (symbols[left], symbols[right]);
            let size = l.n + r.n;
            if let Some(&id) = self.token_to_id.get(&text[l.start..l.start + size]) {
                queue.push(Bigram { left, right, score: spm.score(id), size });
            }
        };
        for i in 1..symbols.len() {
            try_add(&mut queue, &symbols, Some(i - 1), Some(i));
        }

        while let Some(b) = queue.pop() {
            let (l, r) = (symbols[b.left], symbols[b.right]);
            // Stale: one side was already merged away since this pair was queued.
            if l.n == 0 || r.n == 0 || l.n + r.n != b.size {
                continue;
            }
            symbols[b.left].n += r.n;
            symbols[b.right].n = 0;
            symbols[b.left].next = r.next;
            if let Some(next) = r.next {
                symbols[next].prev = Some(b.left);
            }
            try_add(&mut queue, &symbols, l.prev, Some(b.left));
            try_add(&mut queue, &symbols, Some(b.left), r.next);
        }

        // Resegment. llama.cpp also keeps a `rev_merge` map to split a merged symbol
        // that is not a token, but a merge only ever forms a token, so every symbol is
        // either a token or an unmerged character that falls back to bytes.
        let mut i = (!symbols.is_empty()).then_some(0);
        while let Some(at) = i {
            let s = symbols[at];
            let piece = &text[s.start..s.start + s.n];
            if let Some(&id) = self.token_to_id.get(piece) {
                out.push(id);
            } else {
                for &b in piece.as_bytes() {
                    out.push(self.byte_token_id(b)?);
                }
            }
            i = s.next;
        }
        Ok(())
    }
}
