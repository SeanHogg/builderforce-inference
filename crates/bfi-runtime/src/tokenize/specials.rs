//! Special tokens matched verbatim in text (llama.cpp's special cache), before BPE / SPM.

use std::ops::Range;

/// The bytes a RSTRIP special drops after it: C `isspace` (ASCII whitespace plus `\v`).
fn is_c_space(b: u8) -> bool {
    b.is_ascii_whitespace() || b == 0x0B
}

#[derive(Debug, Clone)]
pub(super) struct Special {
    pub(super) text: String,
    pub(super) id: u32,
    /// Whether the whitespace after it is dropped (llama.cpp `RSTRIP`).
    pub(super) rstrip: bool,
}

/// The special tokens, sorted by text: those that share a prefix are one run of the list,
/// so a match narrows that run byte by byte and stops at the first byte none of them has.
#[derive(Debug, Clone, Default)]
pub(super) struct Specials {
    sorted: Vec<Special>,
    /// The run of `sorted` starting with each byte (empty when there are no specials).
    by_first_byte: Vec<Range<usize>>,
}

impl Specials {
    /// `specials` in id order: of two with the same text the first is kept.
    pub(super) fn new(mut specials: Vec<Special>) -> Self {
        specials.retain(|s| !s.text.is_empty());
        if specials.is_empty() {
            return Self::default();
        }
        specials.sort_by(|a, b| a.text.cmp(&b.text));
        specials.dedup_by(|later, first| later.text == first.text);
        let by_first_byte = (0..=u8::MAX).map(|b| narrow(&specials, 0..specials.len(), 0, b)).collect();
        Self { sorted: specials, by_first_byte }
    }

    /// The longest special `text` starts with.
    fn longest_prefix(&self, text: &[u8]) -> Option<&Special> {
        let mut run = self.by_first_byte[usize::from(*text.first()?)].clone();
        let mut longest = None;
        let mut depth = 1;
        while !run.is_empty() {
            // Every special in `run` starts with `text[..depth]`; one that ends there sorts first.
            let first = &self.sorted[run.start];
            if first.text.len() == depth {
                longest = Some(first);
                run.start += 1;
            }
            let Some(&byte) = text.get(depth) else { break };
            run = narrow(&self.sorted, run, depth, byte);
            depth += 1;
        }
        longest
    }

    /// Split `text` around special tokens: `(segment, None)` for ordinary text,
    /// `(token_text, Some(id))` for a verbatim special token.
    pub(super) fn split<'a>(&self, text: &'a str) -> Vec<(&'a str, Option<u32>)> {
        if self.sorted.is_empty() {
            return vec![(text, None)];
        }
        let bytes = text.as_bytes();
        let mut out = Vec::new();
        let mut start = 0;
        let mut i = 0;
        while i < bytes.len() {
            // A special starts with a character's first byte, so it matches only at one.
            let Some(special) = self.longest_prefix(&bytes[i..]) else {
                i += 1;
                continue;
            };
            if start < i {
                out.push((&text[start..i], None));
            }
            let end = i + special.text.len();
            out.push((&text[i..end], Some(special.id)));
            i = end;
            if special.rstrip {
                i += bytes[i..].iter().take_while(|b| is_c_space(**b)).count();
            }
            start = i;
        }
        if start < text.len() {
            out.push((&text[start..], None));
        }
        out
    }
}

/// The part of `run` whose byte at `depth` is `byte`. Every special in `run` is longer
/// than `depth` and agrees with the others before it.
fn narrow(sorted: &[Special], run: Range<usize>, depth: usize, byte: u8) -> Range<usize> {
    let at = |s: &Special| {
        #[cfg(test)]
        BYTES_COMPARED.with(|n| n.set(n.get() + 1));
        s.text.as_bytes()[depth]
    };
    let specials = &sorted[run.clone()];
    let from = specials.partition_point(|s| at(s) < byte);
    let len = specials[from..].partition_point(|s| at(s) == byte);
    run.start + from..run.start + from + len
}

#[cfg(test)]
thread_local! {
    /// Special-token bytes compared on this thread, for the work-count tests.
    pub(super) static BYTES_COMPARED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}
