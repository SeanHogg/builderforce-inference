//! Byte-pair encoding of one pre-token (`tokenizer.ggml.model = "gpt2"`).

use std::cmp::Reverse;
use std::collections::HashMap;

use anyhow::{anyhow, Result};

use super::merge::Merger;
use super::Tokenizer;
use crate::byte_level;

/// The merge table, keyed by the merged text so a lookup borrows one slice of the piece.
#[derive(Debug, Clone)]
pub(super) struct Merges {
    /// Merged text → (byte length of its left part, rank) of each merge that forms it.
    by_text: HashMap<String, Vec<(u32, u32)>>,
}

impl Merges {
    /// `merges` are `"left right"` pairs in rank order; a repeated pair keeps its first rank.
    pub(super) fn new(merges: &[String]) -> Self {
        let mut by_text: HashMap<String, Vec<(u32, u32)>> = HashMap::with_capacity(merges.len());
        for (rank, merge) in merges.iter().enumerate() {
            let Some((left, right)) = merge.split_once(' ') else { continue };
            let left_len = left.len() as u32;
            // Nearly every text is formed by one merge: room for one, not `Vec`'s first four.
            let splits = by_text.entry(format!("{left}{right}")).or_insert_with(|| Vec::with_capacity(1));
            if splits.iter().all(|&(len, _)| len != left_len) {
                splits.push((left_len, rank as u32));
            }
        }
        Self { by_text }
    }

    /// The rank of merging `pair[..left_len]` with `pair[left_len..]` (lower merges first).
    pub(super) fn rank(&self, pair: &str, left_len: usize) -> Option<u32> {
        let splits = self.by_text.get(pair)?;
        splits.iter().find(|&&(len, _)| len as usize == left_len).map(|&(_, rank)| rank)
    }
}

impl Tokenizer {
    /// Append the token ids of one pre-token (never empty: a match or the text between two).
    pub(super) fn bpe(&self, piece: &str, merger: &mut Merger<Reverse<u32>>, ids: &mut Vec<u32>) -> Result<()> {
        debug_assert!(!piece.is_empty());
        merger.clear();
        if self.byte_level {
            byte_level::encode_bytes(piece).for_each(|c| merger.push_char(c));
        }
        if self.ignore_merges {
            let whole = if self.byte_level { merger.text() } else { piece };
            if let Some(&id) = self.token_to_id.get(whole) {
                ids.push(id);
                return Ok(());
            }
        }
        if !self.byte_level {
            for ch in piece.chars() {
                let mut utf8 = [0; 4];
                let s: &str = ch.encode_utf8(&mut utf8);
                if self.token_to_id.contains_key(s) {
                    merger.push_str(s);
                } else {
                    for b in s.bytes() {
                        let id = self.byte_token_id(b)?;
                        // Not a `PromptError`: no text is to blame for this file.
                        let past = || anyhow!("the unknown token {id} is not in the vocabulary");
                        merger.push_str(self.tokens.get(id as usize).ok_or_else(past)?);
                    }
                }
            }
        }

        merger.check_size()?;
        merger.merge(|pair, left_len| self.merges.rank(pair, left_len).map(Reverse));
        for symbol in merger.symbols() {
            ids.push(self.id_of(symbol)?);
        }
        Ok(())
    }
}
