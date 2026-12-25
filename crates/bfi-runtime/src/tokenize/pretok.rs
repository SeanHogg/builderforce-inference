//! BPE pre-tokenizers: llama.cpp's `llm_tokenizer_bpe` regex table, keyed by the GGUF
//! `tokenizer.ggml.pre` name, applied as llama.cpp's `unicode_regex_split` does.
//!
//! A pre-tokenizer is a *sequence* of regexes. The first splits the whole text; each
//! later one splits every piece the previous left, independently (a match never
//! crosses a piece boundary, and a lookahead at a piece's end sees end of text). The
//! text between matches is kept as its own piece, never dropped.
//!
//! llama.cpp's one lookahead, `\s+(?!\S)`, is spelled `\s+` here and finished by
//! [`PreTok::match_end`], so the regexes run on a linear-time engine: a backtracking one
//! gives up on a run of about a million characters of one class.

use std::sync::{Once, OnceLock};

use regex::{Match, Regex};

/// GPT-2 (llama.cpp `LLAMA_VOCAB_PRE_TYPE_GPT2`, and the core of `DEFAULT` / `SMOLLM`).
const GPT2: &str = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+";

/// Llama 3 (llama.cpp `LLAMA_VOCAB_PRE_TYPE_LLAMA3`, the case-adapted regex it ships).
const LLAMA3: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+";

/// Qwen2/Qwen3 (llama.cpp `LLAMA_VOCAB_PRE_TYPE_QWEN2`).
const QWEN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PreTok {
    /// llama.cpp `LLAMA_VOCAB_PRE_TYPE_DEFAULT` (`"default"` or no `pre` key).
    Default = 0,
    Gpt2 = 1,
    /// llama.cpp `SMOLLM` group: every digit split off, then GPT-2.
    Smollm = 2,
    Llama3 = 3,
    Qwen = 4,
}

impl PreTok {
    const ALL: [PreTok; 5] = [PreTok::Default, PreTok::Gpt2, PreTok::Smollm, PreTok::Llama3, PreTok::Qwen];

    /// The pre-tokenizer for a GGUF `tokenizer.ggml.pre` name. An unknown name (which
    /// llama.cpp refuses to load) falls back to GPT-2, warning once.
    pub(super) fn from_name(pre: &str) -> PreTok {
        let lower = pre.to_ascii_lowercase();
        match lower.as_str() {
            "" | "default" => PreTok::Default,
            "gpt-2" | "gpt2" | "phi-2" | "mpt" | "olmo" | "jais" | "jina-es" | "jina-de" | "gigachat" | "jina-v1-en"
            | "jina-v2-es" | "jina-v2-de" => PreTok::Gpt2,
            "smollm" | "refact" | "command-r" | "codeshell" | "exaone" | "starcoder" | "minerva-7b" => PreTok::Smollm,
            "llama3" | "llama-v3" | "llama-bpe" | "falcon3" | "pixtral" | "falcon-h1" | "midm-2.0" | "lfm2" => PreTok::Llama3,
            // qwen35 kept on the Qwen2 regex it ran before the exact-name table.
            "qwen2" | "deepseek-r1-qwen" | "qwen35" => PreTok::Qwen,
            other => {
                static WARN: Once = Once::new();
                WARN.call_once(|| {
                    eprintln!("bfi: unknown tokenizer.ggml.pre {other:?}; using the GPT-2 pre-tokenizer");
                });
                PreTok::Gpt2
            }
        }
    }

    /// llama.cpp's `add_bos` default for this pre-tokenizer when the GGUF has no
    /// `tokenizer.ggml.add_bos_token` key.
    pub(super) fn default_add_bos(self) -> bool {
        self == PreTok::Llama3
    }

    /// llama.cpp `ignore_merges`: a whole pre-token that is itself a vocab entry is
    /// emitted as that one token, without running BPE merges.
    pub(super) fn ignore_merges(self) -> bool {
        self == PreTok::Llama3
    }

    /// Whether `\s*[\r\n]+` is an alternative: whitespace up to a line end is one piece.
    pub(super) fn keeps_line_ends(self) -> bool {
        matches!(self, PreTok::Llama3 | PreTok::Qwen)
    }

    pub(super) fn exprs(self) -> &'static [&'static str] {
        match self {
            PreTok::Default => &[r"[\p{P}\$\+<=>\^~\|]+", GPT2, r"\p{N}+", "[0-9][0-9][0-9]"],
            PreTok::Gpt2 => &[GPT2],
            PreTok::Smollm => &[r"\p{N}", GPT2],
            PreTok::Llama3 => &[LLAMA3],
            PreTok::Qwen => &[QWEN],
        }
    }

    fn regexes(self) -> &'static [Regex] {
        static ALL: OnceLock<Vec<Vec<Regex>>> = OnceLock::new();
        let all = ALL.get_or_init(|| {
            PreTok::ALL
                .iter()
                .map(|p| p.exprs().iter().map(|e| Regex::new(e).expect("pretok regex")).collect())
                .collect()
        });
        &all[self as usize]
    }

    /// Split `text` into pre-tokens (empty text → none).
    pub(super) fn pieces(self, text: &str) -> Vec<&str> {
        let mut pieces: Vec<&str> = if text.is_empty() { Vec::new() } else { vec![text] };
        for re in self.regexes() {
            let mut next = Vec::with_capacity(pieces.len());
            for piece in pieces {
                // No regex matches an empty text, so every match moves `last` on.
                let mut last = 0;
                while let Some(m) = re.find_at(piece, last) {
                    if m.start() > last {
                        next.push(&piece[last..m.start()]);
                    }
                    last = self.match_end(piece, m);
                    next.push(&piece[m.start()..last]);
                }
                if last < piece.len() {
                    next.push(&piece[last..]);
                }
            }
            pieces = next;
        }
        pieces
    }

    /// [`Self::pieces`], owned.
    #[cfg(test)]
    pub(super) fn split(self, text: &str) -> anyhow::Result<Vec<String>> {
        Ok(self.pieces(text).into_iter().map(str::to_string).collect())
    }

    /// Where `m`, a match in `piece`, ends once `\s+` is read as llama.cpp's `\s+(?!\S)`:
    /// a whitespace run with text after it leaves its last character to the next match (a
    /// lone one has no shorter match and stays a piece). Only `\s+` and, where it is an
    /// alternative, `\s*[\r\n]+` match whitespace alone.
    fn match_end(self, piece: &str, m: Match<'_>) -> usize {
        let run = m.as_str();
        let line_end = self.keeps_line_ends() && run.ends_with(['\r', '\n']);
        if m.end() == piece.len() || line_end || !run.chars().all(char::is_whitespace) {
            return m.end();
        }
        match run.char_indices().next_back() {
            Some((shorter, _)) if shorter > 0 => m.start() + shorter,
            _ => m.end(),
        }
    }
}
