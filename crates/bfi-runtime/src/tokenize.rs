//! Tokenizers loaded from GGUF metadata: BPE (`tokenizer.ggml.model = "gpt2"`, with
//! llama.cpp's pre-tokenizers in [`pretok`], merges in [`bpe`]) and SentencePiece
//! (`"llama"`, in [`spm`]).

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::Arc;

use anyhow::{anyhow, bail, Result};
use bfi_gguf::ModelHeader;
use bfi_models::EmbedRecipe;
use unicode_normalization_alignments::UnicodeNormalization;

use crate::byte_level;
use crate::prompt_error::PromptError;

mod bpe;
mod chat_tokens;
mod embed;
mod ends;
mod merge;
mod meta;
mod pretok;
mod specials;
mod spm;

use bpe::Merges;
pub use embed::{mark_cut, EmbedInput, EmbedRefusal};
pub(crate) use ends::EndTokens;
use merge::Merger;
use meta::{eos_id, meta_bool, meta_u32, parse_byte_token, token_types, CONTROL_TOKEN_TYPE, USER_DEFINED_TOKEN_TYPE};
use pretok::PreTok;
use specials::{Special, Specials};
use spm::Spm;

/// GGUF `tokenizer.ggml.token_type` values that are matched verbatim in text
/// (llama.cpp's special cache: `LLAMA_TOKEN_TYPE_UNKNOWN` / `CONTROL` / `USER_DEFINED`),
/// e.g. `<unk>`, `<|im_start|>`.
const SPECIAL_TOKEN_TYPES: [i64; 3] = [2, CONTROL_TOKEN_TYPE, USER_DEFINED_TOKEN_TYPE];

/// Specials that llama.cpp does *not* mark RSTRIP for a Phi-3 model.
const PHI3_KEEP_SPACE: [&str; 3] = ["<unk>", "<s>", "<|endoftext|>"];

/// BPE (GPT-2 / Qwen / Llama 3) or SentencePiece tokenizer.
#[derive(Debug, Clone)]
pub struct Tokenizer {
    // Share each piece between the ID table and the reverse lookup. Lookups still borrow &str.
    tokens: Vec<Arc<str>>,
    token_to_id: HashMap<Arc<str>, u32>,
    merges: Merges,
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
    /// Control / user-defined tokens, matched before BPE / SPM.
    specials: Specials,
    /// The tokens that end an answer.
    ends: EndTokens,
    /// How the model's text is embedded; its `nfc` holds for every text.
    embed_recipe: &'static EmbedRecipe,
    /// Why the file is not embedded with, if it is not.
    embed_refusal: Option<EmbedRefusal>,
}

impl Tokenizer {
    pub fn from_header(h: &ModelHeader) -> Result<Self> {
        let raw_tokens = h
            .get("tokenizer.ggml.tokens")
            .and_then(|v| v.as_string_array())
            .ok_or_else(|| anyhow!("missing tokenizer.ggml.tokens"))?;
        let tokens: Vec<_> = raw_tokens.into_iter().map(Arc::<str>::from).collect();

        // Borrow the GGUF pairs only while building the table. No owned copy of the input list.
        let merges = Merges::new(&h.get("tokenizer.ggml.merges").and_then(|v| v.as_string_array()).unwrap_or_default());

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
        let eos_id = eos_id(h);
        let pad_id = meta_u32(h, "tokenizer.ggml.padding_token_id");
        let unk_id = meta_u32(h, "tokenizer.ggml.unknown_token_id").or(spm_id(0));
        let add_bos = meta_bool(h, "tokenizer.ggml.add_bos_token")
            .unwrap_or(spm.is_some() || pre.default_add_bos());
        let add_eos = meta_bool(h, "tokenizer.ggml.add_eos_token").unwrap_or(false);
        let chat_template = h.get_str("tokenizer.chat_template").map(|s| s.to_string());

        // llama.cpp marks every special RSTRIP (bar a few) for a model named Phi-3.
        let name = h.get_str("general.name").unwrap_or("").to_ascii_lowercase();
        let phi3 = name.contains("phi-3") || name.contains("phi3");
        let specials = types
            .iter()
            .enumerate()
            .filter(|(_, t)| SPECIAL_TOKEN_TYPES.contains(*t))
            .filter_map(|(i, _)| tokens.get(i).map(|t| (t.to_string(), i as u32)))
            .map(|(text, id)| {
                let rstrip = phi3 && !PHI3_KEEP_SPACE.contains(&text.as_str());
                Special { text, id, rstrip }
            })
            .collect();

        let turn_ends = ["tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id"].map(|key| meta_u32(h, key));
        let typed = h.get("tokenizer.ggml.token_type").map(|_| types.as_slice());
        let built = Self::build(tokens, merges);
        Ok(Self {
            ends: EndTokens::new(&built.token_to_id, typed, eos_id.into_iter().chain(turn_ends.into_iter().flatten())),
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
            specials: Specials::new(specials),
            embed_recipe: EmbedRecipe::of(h),
            embed_refusal: EmbedRefusal::of(h),
            ..built
        })
    }

    /// Test / synthetic constructor. `merges` are `"left right"` pairs in rank order.
    pub fn from_parts(tokens: Vec<String>, merges: Vec<String>) -> Self {
        Self::build(tokens.into_iter().map(Arc::<str>::from).collect(), Merges::new(&merges))
    }

    /// The vocab and merge tables, with no special ids, no BOS/EOS insertion, the Qwen
    /// pre-tokenizer and no chat template ([`Self::from_header`] overrides those).
    fn build(tokens: Vec<Arc<str>>, merges: Merges) -> Self {
        let mut token_to_id = HashMap::with_capacity(tokens.len());
        let mut byte_id = [None; 256];
        for (i, t) in tokens.iter().enumerate() {
            let id = i as u32;
            token_to_id.entry(Arc::clone(t)).or_insert(id);
            if let Some(b) = parse_byte_token(t) {
                byte_id[b as usize] = Some(id);
            } else if t.len() == 1 {
                let b = t.as_bytes()[0];
                if byte_id[b as usize].is_none() {
                    byte_id[b as usize] = Some(id);
                }
            }
        }

        Self {
            ends: EndTokens::new(&token_to_id, None, None),
            tokens,
            token_to_id,
            merges,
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
            specials: Specials::default(),
            embed_recipe: &EmbedRecipe::GENERAL,
            embed_refusal: None,
        }
    }

    /// The token ids of `text`; `add_special` adds the BOS / EOS the vocab asks for. A text it
    /// has no tokens for is a [`PromptError::Tokenize`].
    pub fn encode(&self, text: &str, add_special: bool) -> Result<Vec<u32>> {
        let mut ids = Vec::new();
        if add_special && self.add_bos {
            if let Some(bos) = self.bos_id {
                ids.push(bos);
            }
        }

        let fragments = self.specials.split(text);
        if let Some(spm) = &self.spm {
            self.spm_encode(spm, &fragments, &mut ids)?;
        } else {
            let mut merger = Merger::new();
            for (segment, special) in fragments {
                if let Some(id) = special {
                    ids.push(id);
                    continue;
                }
                // After the special tokens are out: a mark that follows one never joins it.
                for piece in self.pre.pieces(&self.normalised(segment)) {
                    self.bpe(piece, &mut merger, &mut ids)?;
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

    /// `segment` as the vocabulary was trained on it.
    fn normalised<'a>(&self, segment: &'a str) -> Cow<'a, str> {
        if !self.embed_recipe.nfc || segment.is_ascii() {
            return Cow::Borrowed(segment);
        }
        Cow::Owned(segment.nfc().map(|(c, _)| c).collect())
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

    /// Whether token `id` ends an answer: the one check of every decode loop. Such a token is
    /// never part of the answer and never fed back.
    pub fn is_end(&self, id: u32) -> bool {
        self.ends.contains(id)
    }

    /// The tokens [`Self::is_end`] is true for.
    pub(crate) fn ends(&self) -> &EndTokens {
        &self.ends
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

    /// llama.cpp `byte_to_token`: the `<0xXX>` token, else the one-byte token, else unk. A
    /// vocabulary with none of them cannot spell the text.
    fn byte_token_id(&self, b: u8) -> Result<u32> {
        if let Some(id) = self.byte_id[b as usize] {
            return Ok(id);
        }
        if let Some(unk) = self.unk_id {
            return Ok(unk);
        }
        Err(no_byte(b))
    }

    /// The id of a symbol BPE ended with, else unk.
    fn id_of(&self, s: &str) -> Result<u32> {
        if let Some(&id) = self.token_to_id.get(s) {
            return Ok(id);
        }
        if let Some(unk) = self.unk_id {
            return Ok(unk);
        }
        // Of the text, an error names the missing byte alone: it may end up in a log.
        let mut utf8 = [0; 4];
        let missing = |c: &char| !self.token_to_id.contains_key(&*c.encode_utf8(&mut utf8));
        let Some(stand_in) = s.chars().filter(|_| self.byte_level).find(missing) else {
            // Not a `PromptError`: the file's merges make a token its vocabulary lacks.
            bail!("no vocab entry for the result of a merge");
        };
        let mut bytes = Vec::new();
        byte_level::decode_into(stand_in.encode_utf8(&mut utf8), &mut bytes);
        Err(no_byte(bytes[0]))
    }
}

/// A text with the byte `b`, which the vocabulary has no token for.
fn no_byte(b: u8) -> anyhow::Error {
    PromptError::Tokenize(anyhow!("no vocab entry for byte 0x{b:02X}")).into()
}

#[cfg(test)]
mod differential_tests;
#[cfg(test)]
mod embed_tests;
#[cfg(test)]
mod embed_weights_tests;
#[cfg(test)]
pub(crate) mod ends_tests;
#[cfg(test)]
mod nfc_tests;
#[cfg(test)]
mod reference;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod pretok_linear_tests;
#[cfg(test)]
mod pretok_moe_tests;
#[cfg(test)]
mod pretok_tests;
#[cfg(test)]
pub(crate) mod spm_tests;
#[cfg(test)]
mod timing_tests;
#[cfg(test)]
mod work_tests;
