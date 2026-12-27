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
    by_text: HashMap<Box<str>, Splits>,
}

/// Nearly every merged text has a single split. Allocate a list only for distinct alternatives.
#[derive(Debug, Clone)]
enum Splits {
    One(u32, u32),
    Many(Vec<(u32, u32)>),
}

impl Splits {
    fn insert(&mut self, len: u32, rank: u32) {
        match self {
            Self::One(first, old_rank) if *first != len => {
                *self = Self::Many(vec![(*first, *old_rank), (len, rank)]);
            }
            Self::Many(pairs) if pairs.iter().all(|&(n, _)| n != len) => pairs.push((len, rank)),
            _ => {}
        }
    }
}

impl Merges {
    /// `merges` are `"left right"` pairs in rank order; a repeated pair keeps its first rank.
    pub(super) fn new(merges: &[impl AsRef<str>]) -> Self {
        let mut by_text: HashMap<Box<str>, Splits> = HashMap::with_capacity(merges.len());
        for (rank, merge) in merges.iter().enumerate() {
            let Some((left, right)) = merge.as_ref().split_once(' ') else { continue };
            let len = left.len() as u32;
            let rank = rank as u32;
            let mut text = String::with_capacity(left.len() + right.len());
            text.push_str(left);
            text.push_str(right);
            by_text
                .entry(text.into_boxed_str())
                .and_modify(|splits| splits.insert(len, rank))
                .or_insert(Splits::One(len, rank));
        }
        Self { by_text }
    }

    /// The rank of merging `pair[..left_len]` with `pair[left_len..]` (lower merges first).
    pub(super) fn rank(&self, pair: &str, left_len: usize) -> Option<u32> {
        match self.by_text.get(pair)? {
            Splits::One(len, rank) => (*len as usize == left_len).then_some(*rank),
            Splits::Many(pairs) => pairs.iter().find(|&&(len, _)| len as usize == left_len).map(|&(_, rank)| rank),
        }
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

#[cfg(test)]
mod tests {
    use super::{Merges, Splits};

    #[test]
    fn only_distinct_alternate_splits_need_a_list_and_keep_their_first_rank() {
        let merges = Merges::new(&["a b", "a b", "invalid", "猫 abc", "猫a bc", "猫 abc", "猫ab c", "猫a bc"]);
        assert!(matches!(merges.by_text.get("ab"), Some(Splits::One(1, 0))));
        assert_eq!(merges.rank("ab", 1), Some(0));
        assert_eq!(merges.rank("ab", 0), None);
        assert_eq!(merges.rank("猫abc", "猫".len()), Some(3));
        assert_eq!(merges.rank("猫abc", "猫a".len()), Some(4));
        assert_eq!(merges.rank("猫abc", "猫ab".len()), Some(6));
        assert_eq!(merges.rank("猫abc", 1), None);
        assert_eq!(merges.rank("invalid", 1), None);
    }
}
