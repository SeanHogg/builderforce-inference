//! Tokenizers loaded from GGUF metadata: BPE (`tokenizer.ggml.model = "gpt2"`, with
//! llama.cpp's pre-tokenizers in [`pretok`]) and SentencePiece (`"llama"`, in [`spm`]).

use std::collections::HashMap;

use anyhow::{anyhow, bail, Result};
use bfi_gguf::ModelHeader;

use crate::byte_level;

mod meta;
mod pretok;
mod spm;

use meta::{meta_bool, meta_u32, parse_byte_token, token_types};
use pretok::PreTok;
use spm::Spm;

/// GGUF `tokenizer.ggml.token_type` values that are matched verbatim in text
/// (llama.cpp's special cache: `LLAMA_TOKEN_TYPE_UNKNOWN` / `CONTROL` / `USER_DEFINED`),
/// e.g. `<unk>`, `<|im_start|>`.
const SPECIAL_TOKEN_TYPES: [i64; 3] = [2, 3, 4];

/// The bytes a RSTRIP special drops after it: C `isspace` (ASCII whitespace plus `\v`).
fn is_c_space(b: u8) -> bool {
    b.is_ascii_whitespace() || b == 0x0B
}

/// Specials that llama.cpp does *not* mark RSTRIP for a Phi-3 model.
const PHI3_KEEP_SPACE: [&str; 3] = ["<unk>", "<s>", "<|endoftext|>"];

/// BPE (GPT-2 / Qwen / Llama 3) or SentencePiece tokenizer.
#[derive(Debug, Clone)]
pub struct Tokenizer {
    tokens: Vec<String>,
    token_to_id: HashMap<String, u32>,
    /// Merge pair → rank (lower merges first).
    merges: HashMap<(String, String), u32>,
    bos_id: Option<u32>,
    eos_id: Option<u32>,
    pad_id: Option<u32>,
    unk_id: Option<u32>,
    add_bos: bool,
    add_eos: bool,
    pre: PreTok,
    chat_template: Option<String>,
    /// Token id for each of the 256 bytes, if the vocab has a fallback.
    byte_id: [Option<u32>; 256],
    /// `tokenizer.ggml.model == "gpt2"`: tokens are in the byte-level alphabet.
    byte_level: bool,
    /// llama.cpp `ignore_merges` (Llama 3): a pre-token that is a vocab entry is one token.
    ignore_merges: bool,
    /// `tokenizer.ggml.model == "llama"`: SentencePiece instead of BPE.
    spm: Option<Spm>,
    /// Control / user-defined tokens, longest first, matched before BPE / SPM, with
    /// whether the ASCII whitespace after them is dropped (llama.cpp `RSTRIP`).
    specials: Vec<(String, u32, bool)>,
}

impl Tokenizer {
    pub fn from_header(h: &ModelHeader) -> Result<Self> {
        let raw_tokens = h
            .get("tokenizer.ggml.tokens")
            .and_then(|v| v.as_string_array())
            .ok_or_else(|| anyhow!("missing tokenizer.ggml.tokens"))?;
        let tokens: Vec<String> = raw_tokens.into_iter().map(|s| s.to_string()).collect();

        let raw_merges = h
            .get("tokenizer.ggml.merges")
            .and_then(|v| v.as_string_array())
            .unwrap_or_default();
        let merges: Vec<String> = raw_merges.into_iter().map(|s| s.to_string()).collect();

        let model = h.get_str("tokenizer.ggml.model");
        let types = token_types(h, tokens.len());
        // llama.cpp: SPM has no pre-tokenizer and defaults bos=1, eos=2, unk=0, add_bos.
        let spm = (model == Some("llama")).then(|| Spm::from_header(h, types.clone()));
        let pre = if spm.is_some() {
            PreTok::Default
        } else {
            PreTok::from_name(h.get_str("tokenizer.ggml.pre").unwrap_or(""))
        };
        let spm_id = |id: u32| spm.as_ref().map(|_| id);
        let bos_id = meta_u32(h, "tokenizer.ggml.bos_token_id").or(spm_id(1));
        let eos_id = meta_u32(h, "tokenizer.ggml.eos_token_id").or(spm_id(2));
        let pad_id = meta_u32(h, "tokenizer.ggml.padding_token_id");
        let unk_id = meta_u32(h, "tokenizer.ggml.unknown_token_id").or(spm_id(0));
        let add_bos = meta_bool(h, "tokenizer.ggml.add_bos_token")
            .unwrap_or(spm.is_some() || pre.default_add_bos());
        let add_eos = meta_bool(h, "tokenizer.ggml.add_eos_token").unwrap_or(false);
        let chat_template = h.get_str("tokenizer.chat_template").map(|s| s.to_string());

        // llama.cpp marks every special RSTRIP (bar a few) for a model named Phi-3.
        let name = h.get_str("general.name").unwrap_or("").to_ascii_lowercase();
        let phi3 = name.contains("phi-3") || name.contains("phi3");
        let mut specials: Vec<(String, u32, bool)> = types
            .iter()
            .enumerate()
            .filter(|(_, t)| SPECIAL_TOKEN_TYPES.contains(*t))
            .filter_map(|(i, _)| tokens.get(i).map(|t| (t.clone(), i as u32)))
            .filter(|(t, _)| !t.is_empty())
            .map(|(t, i)| {
                let rstrip = phi3 && !PHI3_KEEP_SPACE.contains(&t.as_str());
                (t, i, rstrip)
            })
            .collect();
        specials.sort_by_key(|s| std::cmp::Reverse(s.0.len()));

        Ok(Self {
            bos_id,
            eos_id,
            pad_id,
            unk_id,
            add_bos,
            add_eos,
            pre,
            chat_template,
            byte_level: model == Some("gpt2"),
            ignore_merges: pre.ignore_merges(),
            spm,
            specials,
            ..Self::build(tokens, &merges)
        })
    }

    /// Test / synthetic constructor. `merges` are `"left right"` pairs in rank order.
    pub fn from_parts(tokens: Vec<String>, merges: Vec<String>) -> Self {
        Self::build(tokens, &merges)
    }

    /// The vocab and merge tables, with no special ids, no BOS/EOS insertion, the Qwen
    /// pre-tokenizer and no chat template ([`Self::from_header`] overrides those).
    fn build(tokens: Vec<String>, merges: &[String]) -> Self {
        let mut token_to_id = HashMap::with_capacity(tokens.len());
        let mut byte_id = [None; 256];
        for (i, t) in tokens.iter().enumerate() {
            let id = i as u32;
            token_to_id.entry(t.clone()).or_insert(id);
            if let Some(b) = parse_byte_token(t) {
                byte_id[b as usize] = Some(id);
            } else if t.len() == 1 {
                let b = t.as_bytes()[0];
                if byte_id[b as usize].is_none() {
                    byte_id[b as usize] = Some(id);
                }
            }
        }

        let mut merge_map = HashMap::with_capacity(merges.len());
        for (rank, m) in merges.iter().enumerate() {
            if let Some((a, b)) = m.split_once(' ') {
                merge_map
                    .entry((a.to_string(), b.to_string()))
                    .or_insert(rank as u32);
            }
        }

        Self {
            tokens,
            token_to_id,
            merges: merge_map,
            bos_id: None,
            eos_id: None,
            pad_id: None,
            unk_id: None,
            add_bos: false,
            add_eos: false,
            pre: PreTok::Qwen,
            chat_template: None,
            byte_id,
            byte_level: false,
            ignore_merges: false,
            spm: None,
            specials: Vec::new(),
        }
    }

    pub fn encode(&self, text: &str, add_special: bool) -> Result<Vec<u32>> {
        let mut ids = Vec::new();
        if add_special && self.add_bos {
            if let Some(bos) = self.bos_id {
                ids.push(bos);
            }
        }

        let fragments = self.split_specials(text);
        if let Some(spm) = &self.spm {
            self.spm_encode(spm, &fragments, &mut ids)?;
        } else {
            for (segment, special) in fragments {
                if let Some(id) = special {
                    ids.push(id);
                    continue;
                }
                for piece in self.pre.split(segment)? {
                    ids.extend(self.bpe(&piece)?);
                }
            }
        }

        if add_special && self.add_eos {
            if let Some(eos) = self.eos_id {
                ids.push(eos);
            }
        }
        Ok(ids)
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        let mut bytes = Vec::new();
        for &id in ids {
            self.decode_bytes_into(id, &mut bytes)?;
        }
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    /// Append token `id`'s raw bytes (possibly part of a UTF-8 character) to
    /// `out`. `decode` is this per id + one lossy UTF-8 conversion; streaming
    /// decoders call it per token and convert incrementally.
    pub fn decode_bytes_into(&self, id: u32, out: &mut Vec<u8>) -> Result<()> {
        let Some(tok) = self.tokens.get(id as usize) else {
            bail!("token id {id} out of range (n_vocab={})", self.tokens.len());
        };
        if let Some(b) = parse_byte_token(tok) {
            out.push(b);
        } else if let Some(spm) = &self.spm {
            spm.decode_into(id, tok, out);
        } else if self.byte_level {
            byte_level::decode_into(tok, out);
        } else {
            out.extend_from_slice(tok.as_bytes());
        }
        Ok(())
    }

    pub fn bos(&self) -> Option<u32> {
        self.bos_id
    }

    pub fn eos(&self) -> Option<u32> {
        self.eos_id
    }

    pub fn pad(&self) -> Option<u32> {
        self.pad_id
    }

    pub fn n_vocab(&self) -> usize {
        self.tokens.len()
    }

    /// Whether `other` maps the same ids to the same pieces (and agrees on EOS), so token
    /// ids from one model mean the same thing to the other — what a speculative draft
    /// model must share with its target.
    pub fn same_vocab(&self, other: &Tokenizer) -> bool {
        self.tokens == other.tokens && self.eos_id == other.eos_id
    }

    pub fn chat_template(&self) -> Option<&str> {
        self.chat_template.as_deref()
    }

    /// Split `text` around special tokens: `(segment, None)` for ordinary text,
    /// `(token_text, Some(id))` for a verbatim special token.
    fn split_specials<'a>(&self, text: &'a str) -> Vec<(&'a str, Option<u32>)> {
        if self.specials.is_empty() {
            return vec![(text, None)];
        }
        let mut out = Vec::new();
        let mut start = 0;
        let mut i = 0;
        while i < text.len() {
            if !text.is_char_boundary(i) {
                i += 1;
                continue;
            }
            let rest = &text[i..];
            if let Some((s, id, rstrip)) = self.specials.iter().find(|(s, _, _)| rest.starts_with(s.as_str())) {
                if start < i {
                    out.push((&text[start..i], None));
                }
                out.push((&text[i..i + s.len()], Some(*id)));
                i += s.len();
                if *rstrip {
                    let ws = text.as_bytes()[i..].iter().take_while(|b| is_c_space(**b)).count();
                    i += ws;
                }
                start = i;
            } else {
                i += 1;
            }
        }
        if start < text.len() {
            out.push((&text[start..], None));
        }
        out
    }

    fn bpe(&self, piece: &str) -> Result<Vec<u32>> {
        if piece.is_empty() {
            return Ok(Vec::new());
        }
        if self.ignore_merges {
            let whole: String = if self.byte_level {
                byte_level::encode_bytes(piece).collect()
            } else {
                piece.to_string()
            };
            if let Some(&id) = self.token_to_id.get(&whole) {
                return Ok(vec![id]);
            }
        }

        let mut word: Vec<String> = Vec::new();
        if self.byte_level {
            word.extend(byte_level::encode_bytes(piece).map(|c| c.to_string()));
        } else {
            for ch in piece.chars() {
                let s = ch.to_string();
                if self.token_to_id.contains_key(&s) {
                    word.push(s);
                } else {
                    for b in s.into_bytes() {
                        word.push(self.tokens[self.byte_token_id(b)? as usize].clone());
                    }
                }
            }
        }

        loop {
            if word.len() < 2 {
                break;
            }
            let mut best_i = None;
            let mut best_rank = u32::MAX;
            for i in 0..word.len() - 1 {
                if let Some(&rank) = self.merges.get(&(word[i].clone(), word[i + 1].clone())) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_i = Some(i);
                    }
                }
            }
            let Some(i) = best_i else { break };
            let merged = format!("{}{}", word[i], word[i + 1]);
            word[i] = merged;
            word.remove(i + 1);
        }

        word.into_iter()
            .map(|s| self.id_of(&s))
            .collect()
    }

    /// llama.cpp `byte_to_token`: the `<0xXX>` token, else the one-byte token, else unk.
    fn byte_token_id(&self, b: u8) -> Result<u32> {
        if let Some(id) = self.byte_id[b as usize] {
            return Ok(id);
        }
        if let Some(unk) = self.unk_id {
            return Ok(unk);
        }
        bail!("no vocab entry for byte 0x{b:02X}");
    }

    fn id_of(&self, s: &str) -> Result<u32> {
        if let Some(&id) = self.token_to_id.get(s) {
            return Ok(id);
        }
        if let Some(unk) = self.unk_id {
            return Ok(unk);
        }
        bail!("unknown token {s:?}");
    }
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod pretok_tests;
#[cfg(test)]
mod spm_tests;
