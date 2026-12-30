//! BPE pre-tokenizers: llama.cpp's `llm_tokenizer_bpe` regex table, keyed by the GGUF
//! `tokenizer.ggml.pre` name, applied as llama.cpp's `llama_vocab_regex_split` does.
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

/// The regex of Llama 3 and of Qwen, which differ in how many digits one piece holds.
macro_rules! words {
    ($digits:literal) => {
        concat!(
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|",
            $digits,
            r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+"
        )
    };
}

/// Llama 3 (llama.cpp `LLAMA_VOCAB_PRE_TYPE_LLAMA3`), also GLM 4's (`CHATGLM4`).
const LLAMA3: &str = words!(r"\p{N}{1,3}");

/// Qwen2/Qwen3 (llama.cpp `LLAMA_VOCAB_PRE_TYPE_QWEN2`).
const QWEN: &str = words!(r"\p{N}");

/// The last regex of DeepSeek V3 and R1 (llama.cpp `LLAMA_VOCAB_PRE_TYPE_DEEPSEEK3_LLM`).
const DEEPSEEK_V3: &str =
    r"[!-/:-@\[-`{-~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+";

/// The words of DeepSeek V2 (llama.cpp `LLAMA_VOCAB_PRE_TYPE_DEEPSEEK_LLM`): the letters that
/// have a case, which its authors listed by range.
const DEEPSEEK_LLM_WORDS: &str = concat!(
    r"\s?[A-Za-z\u{B5}\u{C0}-\u{D6}\u{D8}-\u{F6}\u{F8}-\u{1BA}\u{1BC}-\u{1BF}\u{1C4}-\u{293}\u{295}-\u{2AF}",
    r"\u{370}-\u{373}\u{376}\u{377}\u{37B}-\u{37D}\u{37F}\u{386}\u{388}-\u{38A}\u{38C}\u{38E}-\u{3A1}",
    r"\u{3A3}-\u{3F5}\u{3F7}-\u{481}\u{48A}-\u{52F}\u{531}-\u{556}\u{10A0}-\u{10C5}\u{13A0}-\u{13F5}",
    r"\u{13F8}-\u{13FD}\u{1C90}-\u{1CBA}\u{1CBD}-\u{1CBF}\u{1D00}-\u{1D2B}\u{1D6B}-\u{1D77}\u{1D79}-\u{1D9A}",
    r"\u{1E00}-\u{1F15}\u{1F18}-\u{1F1D}\u{1F20}-\u{1F45}\u{1F48}-\u{1F4D}\u{1F50}-\u{1F57}\u{1F59}\u{1F5B}",
    r"\u{1F5D}\u{1F5F}-\u{1F7D}\u{1F80}-\u{1FB4}\u{1FB6}-\u{1FBC}\u{1FBE}\u{1FC2}-\u{1FC4}\u{1FC6}-\u{1FCC}",
    r"\u{1FD0}-\u{1FD3}\u{1FD6}-\u{1FDB}\u{1FE0}-\u{1FEC}\u{1FF2}-\u{1FF4}\u{1FF6}-\u{1FFC}\u{2102}\u{2107}",
    r"\u{210A}-\u{2113}\u{2115}\u{2119}-\u{211D}\u{2124}\u{2126}\u{2128}\u{212A}-\u{212D}\u{212F}-\u{2134}",
    r"\u{2139}\u{213C}-\u{213F}\u{2145}-\u{2149}\u{214E}\u{2183}\u{2184}\u{2C00}-\u{2C7B}\u{2C7E}-\u{2CE4}",
    r"\u{2CEB}-\u{2CEE}\u{2CF2}\u{2CF3}\u{A640}-\u{A66D}\u{A680}-\u{A69B}\u{A722}-\u{A76F}\u{A771}-\u{A787}",
    r"\u{A78B}-\u{A78E}\u{AB70}-\u{ABBF}\u{FB00}-\u{FB06}\u{FB13}-\u{FB17}\u{FF21}-\u{FF3A}\u{FF41}-\u{FF5A}",
    r"\u{10400}-\u{1044F}\u{104B0}-\u{104D3}\u{104D8}-\u{104FB}\u{10C80}-\u{10CB2}\u{10CC0}-\u{10CF2}",
    r"\u{118A0}-\u{118DF}\u{1E900}-\u{1E943}]+",
);

/// DeepSeek V2. Its punctuation class holds the ASCII letters too (`:-~`), so the third regex
/// splits a word of the second at every letter outside ASCII. The models are trained on that.
const DEEPSEEK_LLM: [&str; 6] = [
    r"[\r\n]",
    DEEPSEEK_LLM_WORDS,
    r"\s?[!-/:-~\u{FF01}-\u{FF0F}\u{FF1A}-\u{FF5E}\u{2018}-\u{201F}\u{3000}-\u{3002}]+",
    r"\s+$",
    r"[\u{800}-\u{9FA5}\u{AC00}-\u{D7FF}]+",
    r"\p{N}",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PreTok {
    /// llama.cpp `LLAMA_VOCAB_PRE_TYPE_DEFAULT` (`"default"` or no `pre` key).
    Default = 0,
    Gpt2 = 1,
    /// llama.cpp `SMOLLM` group: every digit split off, then GPT-2.
    Smollm = 2,
    Llama3 = 3,
    Qwen = 4,
    /// DeepSeek V2 and V2 Lite, the Coder models of that generation included.
    DeepseekLlm = 5,
    /// DeepSeek V3, V3.1, V3.2 and R1.
    DeepseekV3 = 6,
    /// GLM 4 to 4.7: Llama 3's regex, without its BOS.
    Glm4 = 7,
}

impl PreTok {
    const COUNT: usize = PreTok::Glm4 as usize + 1;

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
            "deepseek-llm" => PreTok::DeepseekLlm,
            "deepseek-v3" => PreTok::DeepseekV3,
            "glm4" | "glm5" => PreTok::Glm4,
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
        matches!(self, PreTok::Llama3 | PreTok::Glm4)
    }

    /// Whether `\s*[\r\n]+` is an alternative: whitespace up to a line end is one piece.
    pub(super) fn keeps_line_ends(self) -> bool {
        matches!(self, PreTok::Llama3 | PreTok::Qwen | PreTok::DeepseekV3 | PreTok::Glm4)
    }

    /// Whether a `\s+` of its regexes stands for `\s+(?!\S)`. DeepSeek V2 has none: what it
    /// matches of whitespace alone is a line end, a run at the end, or U+3000 as punctuation.
    fn has_lookahead(self) -> bool {
        self != PreTok::DeepseekLlm
    }

    pub(super) fn exprs(self) -> &'static [&'static str] {
        match self {
            PreTok::Default => &[r"[\p{P}\$\+<=>\^~\|]+", GPT2, r"\p{N}+", "[0-9][0-9][0-9]"],
            PreTok::Gpt2 => &[GPT2],
            PreTok::Smollm => &[r"\p{N}", GPT2],
            PreTok::Llama3 | PreTok::Glm4 => &[LLAMA3],
            PreTok::Qwen => &[QWEN],
            PreTok::DeepseekLlm => &DEEPSEEK_LLM,
            PreTok::DeepseekV3 => &[r"\p{N}{1,3}", r"[\u{4E00}-\u{9FA5}\u{3040}-\u{30FF}]+", DEEPSEEK_V3],
        }
    }

    /// [`Self::exprs`], each chain compiled when a text first needs it.
    fn regexes(self) -> &'static [Regex] {
        static BUILT: [OnceLock<Vec<Regex>>; PreTok::COUNT] = [const { OnceLock::new() }; PreTok::COUNT];
        BUILT[self as usize].get_or_init(|| self.exprs().iter().map(|e| Regex::new(e).expect("pretok regex")).collect())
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
        if !self.has_lookahead() || m.end() == piece.len() || line_end || !run.chars().all(char::is_whitespace) {
            return m.end();
        }
        match run.char_indices().next_back() {
            Some((shorter, _)) if shorter > 0 => m.start() + shorter,
            _ => m.end(),
        }
    }
}
