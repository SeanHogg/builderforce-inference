//! Greedy pair merging, shared by BPE and SentencePiece: of all adjacent symbol pairs
//! that may merge, always the best-ranked, then the leftmost, until none is left.
//!
//! Symbols are a linked list of slices of one text, and candidate pairs wait in a heap,
//! so `n` symbols cost at most `3(n - 1)` rank lookups and `O(n log n)` in all.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

#[derive(Clone, Copy)]
struct Symbol {
    start: usize,
    /// Byte length (a symbol may be empty: a vocab's unknown token can be `""`).
    len: usize,
    prev: Option<usize>,
    next: Option<usize>,
    /// Merged into its left neighbour.
    gone: bool,
}

/// A candidate merge. The heap's top is the greatest key, then the leftmost.
struct Candidate<K> {
    key: K,
    left: usize,
    right: usize,
    /// Byte length of the pair when queued.
    len: usize,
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
        let i = self.symbols.len();
        let prev = i.checked_sub(1);
        if let Some(prev) = prev {
            self.symbols[prev].next = Some(i);
        }
        self.symbols.push(Symbol { start: self.text.len(), len: symbol.len(), prev, next: None, gone: false });
        self.text.push_str(symbol);
    }

    /// The text of all symbols together.
    pub(super) fn text(&self) -> &str {
        &self.text
    }

    /// Merge greedily. `key(pair, left_len)` is the merge key (greatest first) of the two
    /// adjacent symbols whose texts are `pair[..left_len]` and `pair[left_len..]`, `None`
    /// if they do not merge.
    pub(super) fn merge(&mut self, key: impl Fn(&str, usize) -> Option<K>) {
        for right in 1..self.symbols.len() {
            self.queue_pair(&key, Some(right - 1), Some(right));
        }
        while let Some(c) = self.queue.pop() {
            let (l, r) = (self.symbols[c.left], self.symbols[c.right]);
            // Stale: since it was queued a side was merged away, or grew. Two sides that
            // are both still there are still adjacent.
            if l.gone || r.gone || l.len + r.len != c.len {
                continue;
            }
            self.symbols[c.right].gone = true;
            self.symbols[c.left].len = c.len;
            self.symbols[c.left].next = r.next;
            if let Some(next) = r.next {
                self.symbols[next].prev = Some(c.left);
            }
            self.queue_pair(&key, l.prev, Some(c.left));
            self.queue_pair(&key, Some(c.left), r.next);
        }
    }

    fn queue_pair(&mut self, key: &impl Fn(&str, usize) -> Option<K>, left: Option<usize>, right: Option<usize>) {
        let (Some(left), Some(right)) = (left, right) else { return };
        let (l, r) = (self.symbols[left], self.symbols[right]);
        let len = l.len + r.len;
        if let Some(key) = key(&self.text[l.start..l.start + len], l.len) {
            self.queue.push(Candidate { key, left, right, len });
        }
    }

    /// The texts of the symbols that are left, in order.
    pub(super) fn symbols(&self) -> impl Iterator<Item = &str> {
        self.symbols.iter().filter(|s| !s.gone).map(|s| &self.text[s.start..s.start + s.len])
    }
}
