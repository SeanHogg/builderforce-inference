//! BPE pre-tokenizers: llama.cpp's `llm_tokenizer_bpe` regex table, keyed by the GGUF
//! `tokenizer.ggml.pre` name, applied as llama.cpp's `unicode_regex_split` does.
//!
//! A pre-tokenizer is a *sequence* of regexes. The first splits the whole text; each
//! later one splits every piece the previous left, independently (a match never
//! crosses a piece boundary, and a lookahead at a piece's end sees end of text). The
//! text between matches is kept as its own piece, never dropped.

use std::sync::{Once, OnceLock};

use anyhow::{anyhow, Result};
use fancy_regex::Regex;

/// GPT-2 (llama.cpp `LLAMA_VOCAB_PRE_TYPE_GPT2`, and the core of `DEFAULT` / `SMOLLM`).
const GPT2: &str = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)";

/// Llama 3 (llama.cpp `LLAMA_VOCAB_PRE_TYPE_LLAMA3`, the case-adapted regex it ships).
const LLAMA3: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Qwen2/Qwen3 (llama.cpp `LLAMA_VOCAB_PRE_TYPE_QWEN2`).
const QWEN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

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

    fn exprs(self) -> &'static [&'static str] {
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
    pub(super) fn split(self, text: &str) -> Result<Vec<String>> {
        if text.is_empty() {
            return Ok(Vec::new());
        }
        let mut pieces: Vec<&str> = vec![text];
        for re in self.regexes() {
            let mut next = Vec::with_capacity(pieces.len());
            for piece in pieces {
                let mut last = 0;
                for m in re.find_iter(piece) {
                    let m = m.map_err(|e| anyhow!("pretok: {e}"))?;
                    if m.start() > last {
                        next.push(&piece[last..m.start()]);
                    }
                    if m.end() > m.start() {
                        next.push(m.as_str());
                    }
                    last = m.end();
                }
                if last < piece.len() {
                    next.push(&piece[last..]);
                }
            }
            pieces = next;
        }
        Ok(pieces.into_iter().map(str::to_string).collect())
    }
}
