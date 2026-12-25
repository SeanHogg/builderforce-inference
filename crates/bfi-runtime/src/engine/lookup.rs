//! [`LookupIndex`]: prompt-lookup drafting without rescanning the context at every step.

use std::collections::HashMap;

/// Where every n-gram of one sequence last started. Grows with the sequence: the memory is
/// one map entry per distinct n-gram and 4 bytes per token, for each n in use, so it is
/// bounded by the context length.
#[derive(Debug, Default)]
pub(super) struct LookupIndex {
    grams: Vec<Grams>,
}

impl LookupIndex {
    /// Up to `k` tokens that followed the most recent earlier occurrence of `ctx`'s last
    /// n-gram, trying `n = ngram_max` down to `ngram_min`. Empty when nothing matches.
    ///
    /// `ctx` is the same sequence at every call, only ever longer: a rejected draft is
    /// never part of it, so a speculative rollback leaves the index right.
    pub(super) fn draft(&mut self, ctx: &[u32], k: usize, ngram_max: usize, ngram_min: usize) -> Vec<u32> {
        if k == 0 {
            return Vec::new();
        }
        for n in (ngram_min.max(1)..=ngram_max).rev() {
            if ctx.len() < n + 1 {
                continue;
            }
            if let Some(start) = self.of_len(n).last_before_tail(ctx) {
                let from = start + n;
                return ctx[from..(from + k).min(ctx.len())].to_vec();
            }
        }
        Vec::new()
    }

    fn of_len(&mut self, n: usize) -> &mut Grams {
        let at = self.grams.iter().position(|g| g.n == n).unwrap_or_else(|| {
            self.grams.push(Grams::new(n, gram_key));
            self.grams.len() - 1
        });
        &mut self.grams[at]
    }
}

/// No earlier start.
const NONE: u32 = u32::MAX;

/// The n-grams of one length, as chains of starts that share a key, newest first.
#[derive(Debug)]
struct Grams {
    n: usize,
    key: fn(&[u32]) -> u64,
    newest: HashMap<u64, u32>,
    /// `older[start]`: the previous start with the same key. Its length is how many starts
    /// are indexed.
    older: Vec<u32>,
}

impl Grams {
    fn new(n: usize, key: fn(&[u32]) -> u64) -> Self {
        Self { n, key, newest: HashMap::new(), older: Vec::new() }
    }

    /// The most recent start, before the tail's own, of the n-gram `ctx` ends with
    /// (`ctx.len() > n`).
    fn last_before_tail(&mut self, ctx: &[u32]) -> Option<usize> {
        let tail_at = ctx.len() - self.n;
        #[cfg(test)]
        crate::test_work::add(crate::test_work::Work::Looked, tail_at.saturating_sub(self.older.len()));
        for start in self.older.len()..tail_at {
            let key = (self.key)(&ctx[start..start + self.n]);
            self.older.push(self.newest.insert(key, start as u32).unwrap_or(NONE));
        }
        let tail = &ctx[tail_at..];
        // Two n-grams may share a key, so every candidate is compared.
        let mut at = self.newest.get(&(self.key)(tail)).copied().unwrap_or(NONE);
        while at != NONE {
            #[cfg(test)]
            crate::test_work::add(crate::test_work::Work::Looked, 1);
            let start = at as usize;
            if &ctx[start..start + self.n] == tail {
                return Some(start);
            }
            at = self.older[start];
        }
        None
    }
}

fn gram_key(gram: &[u32]) -> u64 {
    gram.iter().fold(0, |h: u64, &t| (h.rotate_left(23) ^ u64::from(t)).wrapping_mul(0x9e37_79b9_7f4a_7c15))
}

#[cfg(test)]
#[path = "lookup_tests.rs"]
mod tests;
