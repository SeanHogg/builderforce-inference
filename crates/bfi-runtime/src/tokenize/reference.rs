//! Test reference, whose token ids the encoder must equal, and the vocab description both
//! are built from. `bpe` and `split_specials` are the encoder as it was before the heap
//! merge and the indexed special split (rescan every pair for each merge, try every
//! special at every character). `spm` is not old code: it is a naive encoder written from
//! SentencePiece's definition. Pre-tokens come from the encoder's own splitter, which
//! `pretok_linear_tests` compares with the regexes it stands for.

use super::*;
use bfi_gguf::{writer::write_gguf, MetaValue};
use std::cell::Cell;
use std::collections::BTreeMap;

/// A tokenizer's GGUF metadata.
#[derive(Default)]
pub(super) struct Vocab {
    /// `tokenizer.ggml.model`; `None` is BPE over plain characters.
    pub(super) model: Option<&'static str>,
    pub(super) pre: &'static str,
    pub(super) name: &'static str,
    pub(super) tokens: Vec<String>,
    pub(super) types: Vec<i32>,
    pub(super) scores: Vec<f32>,
    pub(super) merges: Vec<String>,
    pub(super) unk: Option<u32>,
    /// `tokenizer.ggml.add_space_prefix = false` (Gemma); off, the key is absent (true).
    pub(super) no_space_prefix: bool,
}

impl Vocab {
    pub(super) fn push(&mut self, token: impl Into<String>, token_type: i32, score: f32) {
        self.tokens.push(token.into());
        self.types.push(token_type);
        self.scores.push(score);
    }

    pub(super) fn tokenizer(&self) -> Tokenizer {
        let strings = |v: &[String]| MetaValue::Array(v.iter().cloned().map(MetaValue::String).collect());
        let mut meta: BTreeMap<String, MetaValue> = BTreeMap::new();
        meta.insert("tokenizer.ggml.tokens".into(), strings(&self.tokens));
        meta.insert("tokenizer.ggml.merges".into(), strings(&self.merges));
        meta.insert(
            "tokenizer.ggml.token_type".into(),
            MetaValue::Array(self.types.iter().map(|t| MetaValue::I32(*t)).collect()),
        );
        meta.insert(
            "tokenizer.ggml.scores".into(),
            MetaValue::Array(self.scores.iter().map(|s| MetaValue::F32(*s)).collect()),
        );
        meta.insert("tokenizer.ggml.pre".into(), MetaValue::String(self.pre.into()));
        meta.insert("general.name".into(), MetaValue::String(self.name.into()));
        if let Some(model) = self.model {
            meta.insert("tokenizer.ggml.model".into(), MetaValue::String(model.into()));
        }
        if let Some(unk) = self.unk {
            meta.insert("tokenizer.ggml.unknown_token_id".into(), MetaValue::U32(unk));
        }
        if self.no_space_prefix {
            meta.insert("tokenizer.ggml.add_space_prefix".into(), MetaValue::Bool(false));
        }
        let bytes = write_gguf(&meta, &[]).unwrap();
        Tokenizer::from_header(&ModelHeader::from_bytes(&bytes).unwrap()).unwrap()
    }
}

/// The byte-level alphabet character of every byte that occurs in UTF-8 text, by byte.
pub(super) fn byte_alphabet() -> Vec<char> {
    // One character per lead byte, and U+0080..U+00C0 for every continuation byte.
    let two = (0x80..0x800).step_by(0x40).chain(0x80..0xC0);
    let more = (0x800..0x1_0000).step_by(0x800).chain([0x1_0000, 0x4_0000, 0x8_0000, 0xC_0000, 0x10_0000]);
    let chars: String = (0..0x80).chain(two).chain(more).filter_map(char::from_u32).collect();
    let mut bytes: Vec<(u8, char)> = chars.bytes().zip(byte_level::encode_bytes(&chars)).collect();
    bytes.sort_unstable();
    bytes.dedup();
    bytes.into_iter().map(|(_, c)| c).collect()
}

/// The reference encoder over `tok`'s vocab, counting its work.
pub(super) struct Reference<'a> {
    tok: &'a Tokenizer,
    no_space_prefix: bool,
    scores: &'a [f32],
    merges: HashMap<(String, String), u32>,
    specials: Vec<(String, u32, bool)>,
    /// Pairs looked up in the merge table.
    pub(super) probes: Cell<usize>,
    /// Specials compared with the text (at least one byte each).
    pub(super) tried: Cell<usize>,
}

impl<'a> Reference<'a> {
    pub(super) fn new(tok: &'a Tokenizer, vocab: &'a Vocab) -> Self {
        let mut merges = HashMap::new();
        for (rank, m) in vocab.merges.iter().enumerate() {
            if let Some((a, b)) = m.split_once(' ') {
                merges.entry((a.to_string(), b.to_string())).or_insert(rank as u32);
            }
        }
        let phi3 = vocab.name == "Phi3";
        let mut specials: Vec<(String, u32, bool)> = vocab
            .tokens
            .iter()
            .enumerate()
            .filter(|(i, t)| SPECIAL_TOKEN_TYPES.contains(&i64::from(vocab.types[*i])) && !t.is_empty())
            .map(|(i, t)| (t.clone(), i as u32, phi3 && !PHI3_KEEP_SPACE.contains(&t.as_str())))
            .collect();
        specials.sort_by_key(|s| std::cmp::Reverse(s.0.len()));
        Self {
            tok,
            no_space_prefix: vocab.no_space_prefix,
            scores: &vocab.scores,
            merges,
            specials,
            probes: Cell::new(0),
            tried: Cell::new(0),
        }
    }

    pub(super) fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let mut ids = Vec::new();
        let mut after_special = true;
        for (segment, special) in self.split_specials(text) {
            if let Some(id) = special {
                ids.push(id);
            } else if self.tok.spm.is_some() {
                ids.extend(self.spm(segment, after_special)?);
            } else {
                for piece in self.tok.pre.split(segment)? {
                    ids.extend(self.bpe(&piece)?);
                }
            }
            after_special = special.is_some();
        }
        Ok(ids)
    }

    pub(super) fn split_specials<'t>(&self, text: &'t str) -> Vec<(&'t str, Option<u32>)> {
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
            let found = self.specials.iter().find(|(s, _, _)| {
                self.tried.set(self.tried.get() + 1);
                rest.starts_with(s.as_str())
            });
            if let Some((s, id, rstrip)) = found {
                if start < i {
                    out.push((&text[start..i], None));
                }
                out.push((&text[i..i + s.len()], Some(*id)));
                i += s.len();
                if *rstrip {
                    let c_space = |b: &&u8| matches!(**b, b' ' | b'\t' | b'\n' | 0x0B | 0x0C | b'\r');
                    i += text.as_bytes()[i..].iter().take_while(c_space).count();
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

    pub(super) fn bpe(&self, piece: &str) -> Result<Vec<u32>> {
        let tok = self.tok;
        if tok.ignore_merges {
            let whole: String = if tok.byte_level {
                byte_level::encode_bytes(piece).collect()
            } else {
                piece.to_string()
            };
            if let Some(&id) = tok.token_to_id.get(whole.as_str()) {
                return Ok(vec![id]);
            }
        }
        let mut word: Vec<String> = Vec::new();
        if tok.byte_level {
            word.extend(byte_level::encode_bytes(piece).map(|c| c.to_string()));
        } else {
            for ch in piece.chars() {
                let s = ch.to_string();
                if tok.token_to_id.contains_key(s.as_str()) {
                    word.push(s);
                } else {
                    for b in s.into_bytes() {
                        word.push(tok.tokens[tok.byte_token_id(b)? as usize].to_string());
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
                self.probes.set(self.probes.get() + 1);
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
        word.into_iter().map(|s| tok.id_of(&s)).collect()
    }

    /// SentencePiece by its definition: merge the best-scoring pair, leftmost on a tie.
    fn spm(&self, segment: &str, after_special: bool) -> Result<Vec<u32>> {
        let prefix = if after_special && !self.no_space_prefix { " " } else { "" };
        let mut word: Vec<String> =
            format!("{prefix}{segment}").replace(' ', "\u{2581}").chars().map(String::from).collect();
        loop {
            let mut best: Option<(f32, usize, String)> = None;
            for i in 1..word.len() {
                let merged = format!("{}{}", word[i - 1], word[i]);
                if let Some(&id) = self.tok.token_to_id.get(merged.as_str()) {
                    let score = self.scores[id as usize];
                    if best.as_ref().is_none_or(|b| score > b.0) {
                        best = Some((score, i, merged));
                    }
                }
            }
            let Some((_, i, merged)) = best else { break };
            word[i - 1] = merged;
            word.remove(i);
        }
        let mut ids = Vec::new();
        for symbol in word {
            match self.tok.token_to_id.get(symbol.as_str()) {
                Some(&id) => ids.push(id),
                None => {
                    for b in symbol.into_bytes() {
                        ids.push(self.tok.byte_token_id(b)?);
                    }
                }
            }
        }
        Ok(ids)
    }
}
