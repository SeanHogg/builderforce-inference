//! Greedy pair merging, shared by BPE and SentencePiece: of all adjacent symbol pairs
//! that may merge, always the best-ranked, then the leftmost, until none is left.
//!
//! Symbols are a linked list of slices of one text, and candidate pairs wait in a heap,
//! so `n` symbols cost at most `3(n - 1)` rank lookups and `O(n log n)` in all. Both hold
//! `u32` indices, which halve the memory of a long piece; [`Merger::check_size`] refuses
//! a piece they cannot index.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use anyhow::{anyhow, Result};

use crate::prompt_error::PromptError;

/// No symbol: the neighbour of the first and the last one.
const NONE: u32 = u32::MAX;

/// `n` as a stored index. One past the limit reads as [`NONE`]; [`Merger::check_size`]
/// refuses the piece before any index is followed.
fn index(n: usize) -> u32 {
    u32::try_from(n).unwrap_or(NONE)
}

/// Whether `u32` indices reach every one of `symbols` symbols in `bytes` bytes of text.
fn fits(symbols: usize, bytes: usize) -> bool {
    index(symbols) != NONE && index(bytes) != NONE
}

#[derive(Clone, Copy)]
struct Symbol {
    start: u32,
    /// Byte length (a symbol may be empty: a vocab's unknown token can be `""`).
    len: u32,
    /// The neighbours, or [`NONE`].
    prev: u32,
    next: u32,
    /// Merged into its left neighbour.
    gone: bool,
}

/// A candidate merge. The heap's top is the greatest key, then the leftmost.
struct Candidate<K> {
    key: K,
    left: u32,
    right: u32,
    /// Byte length of the pair when queued.
    len: u32,
}

impl<K: Ord> Ord for Candidate<K> {
    fn cmp(&self, o: &Self) -> Ordering {
        self.key.cmp(&o.key).then_with(|| o.left.cmp(&self.left))
    }
}

impl<K: Ord> PartialOrd for Candidate<K> {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}

impl<K: Ord> PartialEq for Candidate<K> {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == Ordering::Equal
    }
}

impl<K: Ord> Eq for Candidate<K> {}

/// The symbols of one piece of text. Reused from piece to piece ([`Self::clear`]), so a
/// text of many short pieces does not allocate for each.
pub(super) struct Merger<K> {
    /// Every symbol's text, in order: a merged pair is one slice of it.
    text: String,
    symbols: Vec<Symbol>,
    queue: BinaryHeap<Candidate<K>>,
}

impl<K: Ord> Merger<K> {
    pub(super) fn new() -> Self {
        Self { text: String::new(), symbols: Vec::new(), queue: BinaryHeap::new() }
    }

    pub(super) fn clear(&mut self) {
        self.text.clear();
        self.symbols.clear();
        self.queue.clear();
    }

    pub(super) fn push_char(&mut self, symbol: char) {
        self.push_str(symbol.encode_utf8(&mut [0; 4]));
    }

    pub(super) fn push_str(&mut self, symbol: &str) {
        let i = index(self.symbols.len());
        let prev = match self.symbols.last_mut() {
            Some(last) => {
                last.next = i;
                i - 1
            }
            None => NONE,
        };
        self.symbols.push(Symbol { start: index(self.text.len()), len: index(symbol.len()), prev, next: NONE, gone: false });
        self.text.push_str(symbol);
    }

    /// The text of all symbols together.
    pub(super) fn text(&self) -> &str {
        &self.text
    }

    /// Refuse a piece too long to index: ask once its symbols are pushed, before
    /// [`Self::merge`].
    pub(super) fn check_size(&self) -> Result<()> {
        let (symbols, bytes) = (self.symbols.len(), self.text.len());
        if fits(symbols, bytes) {
            return Ok(());
        }
        Err(PromptError::Tokenize(anyhow!("a run of {symbols} symbols ({bytes} bytes) is too long to tokenize")).into())
    }

    /// Merge greedily. `key(pair, left_len)` is the merge key (greatest first) of the two
    /// adjacent symbols whose texts are `pair[..left_len]` and `pair[left_len..]`, `None`
    /// if they do not merge.
    pub(super) fn merge(&mut self, key: impl Fn(&str, usize) -> Option<K>) {
        debug_assert!(self.check_size().is_ok());
        for right in 1..index(self.symbols.len()) {
            self.queue_pair(&key, right - 1, right);
        }
        while let Some(c) = self.queue.pop() {
            let (l, r) = (self.symbols[c.left as usize], self.symbols[c.right as usize]);
            // Stale: since it was queued a side was merged away, or grew. Two sides that
            // are both still there are still adjacent.
            if l.gone || r.gone || l.len + r.len != c.len {
                continue;
            }
            self.symbols[c.right as usize].gone = true;
            let merged = &mut self.symbols[c.left as usize];
            merged.len = c.len;
            merged.next = r.next;
            if r.next != NONE {
                self.symbols[r.next as usize].prev = c.left;
            }
            self.queue_pair(&key, l.prev, c.left);
            self.queue_pair(&key, c.left, r.next);
        }
    }

    /// Queue the pair of neighbours `left` and `right`, unless one is [`NONE`].
    fn queue_pair(&mut self, key: &impl Fn(&str, usize) -> Option<K>, left: u32, right: u32) {
        if left == NONE || right == NONE {
            return;
        }
        let (l, r) = (self.symbols[left as usize], self.symbols[right as usize]);
        let (start, len) = (l.start as usize, l.len + r.len);
        if let Some(key) = key(&self.text[start..start + len as usize], l.len as usize) {
            self.queue.push(Candidate { key, left, right, len });
        }
    }

    /// The texts of the symbols that are left, in order.
    pub(super) fn symbols(&self) -> impl Iterator<Item = &str> {
        self.symbols.iter().filter(|s| !s.gone).map(|s| &self.text[s.start as usize..][..s.len as usize])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_piece_past_the_index_limit_is_refused() {
        let limit = u32::MAX as usize;
        assert!(fits(limit - 1, limit - 1));
        assert!(!fits(limit, 0), "the last index would read as no symbol");
        assert!(!fits(1, limit));
        #[cfg(target_pointer_width = "64")]
        assert!(!fits(1, limit + 1), "refused, not wrapped to 0");
        assert!(Merger::<u32>::new().check_size().is_ok());
    }

    #[test]
    fn indices_stay_small() {
        assert_eq!(std::mem::size_of::<Symbol>(), 20);
        assert_eq!(std::mem::size_of::<Candidate<std::cmp::Reverse<u32>>>(), 16);
    }
}
