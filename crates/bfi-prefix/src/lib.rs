//! Longest-prefix KV reuse across in-process generate calls — the ONE prefix-KV cache,
//! shared by native `bfi` / `bfi-server` (through `bfi-runtime`) and the browser / node
//! engine (`bfi-engine`).
//!
//! An LRU bounded by BYTES (not entry count). Each entry is a token sequence plus the
//! model state after it. Lookup is O(prompt length): one rolling hash over the prompt,
//! probed against marks at every [`BLOCK`]-token boundary and at every entry's end, then
//! an exact token comparison of the deepest hit (hash collisions can never restore the
//! wrong state). A share shorter than one block is found by comparing the first block of
//! each entry, O(entries × BLOCK).
//!
//! KV-only models (qwen3) are REWINDABLE: an entry for `prompt + generated` also serves
//! any shorter prefix of it, by restoring with a smaller `n` (rows past `n` are simply
//! overwritten). Models with recurrent state (qwen35) cannot rewind, so their entries
//! only restore at exactly their own length.
//!
//! Copy costs that remain, by design:
//! - Insert from a borrowed state (the prompt state at prefill, while decode keeps
//!   going) copies the USED K/V rows (`n × n_kv × head_dim` per layer, not the full
//!   `n_ctx` capacity) plus the recurrent tensors.
//! - Insert from an owned state (on completion) moves the buffers and only truncates
//!   them to the used rows — no copy of the data.
//! - Restore allocates K/V for the used rows and a few ahead ([`bfi_models::kv_rows`]) and
//!   copies the used rows in, plus clones the recurrent tensors: the entry stays cached for the
//!   next caller.
//!
//! PAGED mode (`kvPageTokens` > 0, see [`PrefixCache::with_page_tokens`]): KV-only
//! sequences are stored as fixed-size pages chained by prefix hash instead — shared pages
//! are held once, lookup returns the longest run of whole pages, eviction is per leaf
//! page ([`paged`]). Recurrent-state sequences stay whole snapshots ([`snapshot`]).
//!
//! The cache never looks inside a state: rows are cut, counted and laid back by the state's
//! own store ([`bfi_models::StateRows`]).

mod lru;
mod paged;
mod refusal;
mod snapshot;

#[cfg(test)]
mod eviction_tests;
#[cfg(test)]
mod store_tests;

#[cfg(test)]
use bfi_core::Tensor;

use paged::PageStore;
use snapshot::{Entry, SnapshotStore};

/// Default prefix-cache budget: 1 GiB of cached K/V + recurrent state + logits.
pub const DEFAULT_PREFIX_CACHE_BYTES: usize = 1 << 30;

/// Prefix-hash probe granularity for rewindable entries.
pub const BLOCK: usize = 64;

/// Where a cached prefix can resume a prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Hit {
    pub id: u64,
    /// Tokens of the prompt the entry agrees with.
    pub matched: usize,
    /// Tokens to restore. Equals `matched` except when the match ends inside a
    /// rewindable entry at the prompt's end: the logits are only known at the entry's end,
    /// so one prompt token is left to forward. In paged mode it is a whole number of pages.
    pub restore: usize,
    /// The hit is a run of pages (no logits), not a whole snapshot.
    pub paged: bool,
}

pub struct PrefixCache {
    snap: SnapshotStore,
    pages: PageStore,
    budget_bytes: usize,
    tick: u64,
    forwarded: u64,
    refused: Vec<String>,
}

impl Default for PrefixCache {
    fn default() -> Self {
        Self::new(DEFAULT_PREFIX_CACHE_BYTES)
    }
}

impl PrefixCache {
    /// Whole-snapshot mode.
    pub fn new(budget_bytes: usize) -> Self {
        Self::with_page_tokens(budget_bytes, 0)
    }

    /// `page_tokens` > 0 stores KV-only sequences as pages of that many tokens; 0 is
    /// [`Self::new`].
    pub fn with_page_tokens(budget_bytes: usize, page_tokens: usize) -> Self {
        Self {
            snap: SnapshotStore::default(),
            pages: PageStore::new(page_tokens),
            budget_bytes,
            tick: 0,
            forwarded: 0,
            refused: Vec::new(),
        }
    }

    pub fn page_tokens(&self) -> usize {
        self.pages.page_tokens
    }

    pub fn forwarded(&self) -> u64 {
        self.forwarded
    }

    pub fn note_forward(&mut self, n: usize) {
        self.forwarded += n as u64;
    }

    /// Cached entries (whole snapshots plus pages).
    pub fn len(&self) -> usize {
        self.snap.len() + self.pages.len()
    }

    /// Cached pages (paged mode).
    pub fn page_count(&self) -> usize {
        self.pages.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Whether an entry of about `bytes` could be cached at all (0 budget = disabled), so a
    /// caller can skip an expensive state readback the cache would only discard. Paged
    /// mode caches whatever whole pages fit, so only the budget gates it.
    pub fn fits(&self, bytes: usize) -> bool {
        self.budget_bytes > 0 && (self.pages.enabled() || bytes <= self.budget_bytes)
    }

    /// A speculative checkpoint should leave room for the actual prompt and
    /// reply. Reserve one more entry for growth, never evict to admit this copy.
    pub fn spare_checkpoint(&self, state: &bfi_models::SeqState, vocab: usize) -> bool {
        let bytes = snapshot::borrowed_entry_bytes(state.n, state, state.n, vocab);
        bytes <= self.budget_bytes.saturating_sub(self.used_bytes()) / 4
    }

    pub fn used_bytes(&self) -> usize {
        self.snap.used_bytes + self.pages.used_bytes
    }

    pub fn clear(&mut self) {
        self.snap.clear();
        self.pages.clear();
    }

    /// The best cached resume point for `ids`, or `None`.
    pub fn lookup(&self, ids: &[u32]) -> Option<Hit> {
        match (self.snap.lookup(ids), self.pages.lookup(ids)) {
            (Some(a), Some(b)) => Some(if b.restore > a.restore { b } else { a }),
            (a, b) => a.or(b),
        }
    }

    /// Identity of the last whole snapshot inserted. Never reused, even after clear.
    pub fn last_snapshot_id(&self) -> Option<u64> {
        self.snap.last_id()
    }

    /// Touch a whole snapshot whose rows the caller already holds. The inner value
    /// supplies logits only for an exact prompt. Pages always require ordinary restore.
    pub fn resume_live(&mut self, hit: Hit, held: usize, prompt: usize) -> Option<Option<Vec<f32>>> {
        if hit.paged {
            return None;
        }
        self.tick += 1;
        self.snap.live(hit, self.tick, held, prompt)
    }

    /// Rebuild the state of `hit` (and its logits when it resumes at a whole entry's end).
    /// `None` is a miss; the caller reports [`Self::take_refusal`] then.
    pub fn restore(&mut self, hit: Hit) -> Option<(bfi_models::SeqState, Option<bfi_models::Logits>)> {
        self.tick += 1;
        let restored = match hit.paged {
            true => self.pages.restore(hit, self.tick).map(|s| s.map(|s| (s, None))),
            false => self.snap.restore(hit, self.tick),
        };
        restored.unwrap_or_else(|e| {
            self.note_refusal(format!("{} cached tokens could not be restored: {e:#}", hit.restore));
            None
        })
    }

    /// Cache a state the caller keeps using (copies its used rows).
    pub fn insert_copy(&mut self, tokens: &[u32], state: &bfi_models::SeqState, logits: &bfi_models::Logits) {
        if tokens.is_empty() || state.n != tokens.len() || self.insert_paged(tokens, state) {
            return;
        }
        let n = state.n;
        if snapshot::borrowed_entry_bytes(tokens.len(), state, n, logits.values.len()) > self.budget_bytes {
            return; // would be refused by insert_whole: skip the copy
        }
        match state.snapshot() {
            Some(rows) => self.insert_whole(Entry::new(tokens.to_vec(), rows, logits.values.clone())),
            None => self.refuse_copy(state, n, n),
        }
    }

    /// Cache a finished sequence's state, taking ownership (no data copy in whole mode;
    /// paged mode copies only the pages it does not already hold).
    pub fn insert_owned(&mut self, tokens: Vec<u32>, state: bfi_models::SeqState, logits: bfi_models::Logits) {
        if tokens.is_empty() || state.n != tokens.len() || self.insert_paged(&tokens, &state) {
            return;
        }
        if let Some(rows) = state.into_snapshot() {
            self.insert_whole(Entry::new(tokens, rows, logits.values));
        }
    }

    fn insert_whole(&mut self, e: Entry) {
        if e.bytes > self.budget_bytes {
            return;
        }
        self.snap.drop_superseded(&e.tokens, e.rewindable);
        while self.used_bytes() + e.bytes > self.budget_bytes && self.evict_one(None) {}
        self.tick += 1;
        self.snap.insert(e, self.tick);
    }

    /// Evict the least recently used whole entry or LEAF page (never `protect`).
    fn evict_one(&mut self, protect: Option<u64>) -> bool {
        match (self.snap.oldest(), self.pages.oldest_leaf(protect)) {
            (None, None) => false,
            (Some((_, id)), None) => {
                self.snap.remove(id);
                true
            }
            (None, Some((_, h))) => {
                self.pages.remove(h);
                true
            }
            (Some((st, id)), Some((pt, h))) => {
                if st <= pt {
                    self.snap.remove(id);
                } else {
                    self.pages.remove(h);
                }
                true
            }
        }
    }
}

const HASH_SEED: u64 = 0xcbf2_9ce4_8422_2325;

/// Rolling prefix hash: `h(ids[..n+1]) = mix(h(ids[..n]), ids[n])`. The ONE hash both
/// stores key on.
fn mix(h: u64, t: u32) -> u64 {
    (h.rotate_left(5) ^ t as u64).wrapping_mul(0x5851_f42d_4c95_7f2d) ^ 0x9e37_79b9
}

fn common_prefix(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A KV-only (rewindable) state of `n` tokens: 1 layer, 2 floats per row, capacity 512.
    fn kv_state(n: usize) -> bfi_models::SeqState {
        let mut data = vec![0.0f32; 512 * 2];
        for (i, x) in data.iter_mut().enumerate().take(n * 2) {
            *x = i as f32 + 1.0;
        }
        let rows = |data| vec![Tensor::f32(vec![512, 1, 2], data)];
        bfi_models::SeqState::from_host(n, rows(data.clone()), rows(data), vec![None])
    }

    fn recurrent_state(n: usize) -> bfi_models::SeqState {
        let mut s = kv_state(n);
        s.host_mut().unwrap().recurrent = vec![Some(Tensor::f32(vec![1, 2, 2], vec![0.5; 4]))];
        s
    }

    fn logits() -> bfi_models::Logits {
        bfi_models::Logits { values: vec![0.1, 0.2] }
    }

    fn seq(n: usize, salt: u32) -> Vec<u32> {
        (0..n as u32).map(|i| i * 7 + salt).collect()
    }

    #[test]
    fn exact_hit_restores_logits_and_compact_rows() {
        let mut c = PrefixCache::new(1 << 20);
        let ids = seq(5, 0);
        c.insert_owned(ids.clone(), kv_state(5), logits());
        let hit = c.lookup(&ids).unwrap();
        assert_eq!((hit.matched, hit.restore), (5, 5));
        let (state, l) = c.restore(hit).unwrap();
        assert_eq!(state.n, 5);
        assert_eq!(l.unwrap().values, vec![0.1, 0.2]);
        let k = state.host().unwrap().k[0].as_f32().unwrap();
        assert_eq!(k.len(), 2 * bfi_models::kv_rows(5, 512), "room for its tokens and a few more");
        assert_eq!(&k[..10], &[1., 2., 3., 4., 5., 6., 7., 8., 9., 10.]);
        assert!(k[10..].iter().all(|&x| x == 0.0));
        // Only the used rows are held: 5 rows × 2 floats × (k + v), not 512 rows.
        assert!(c.used_bytes() < 200, "{}", c.used_bytes());
    }

    #[test]
    fn longest_match_rewinds_inside_a_generated_entry() {
        let mut c = PrefixCache::new(1 << 20);
        // prompt + generated, longer than one block.
        let cached = seq(150, 0);
        c.insert_owned(cached.clone(), kv_state(150), logits());

        // A new prompt shares 130 tokens, then diverges.
        let mut prompt = cached[..130].to_vec();
        prompt.extend([9999, 9998]);
        let hit = c.lookup(&prompt).unwrap();
        assert_eq!(hit.matched, 130);
        assert_eq!(hit.restore, 130);
        let (state, l) = c.restore(hit).unwrap();
        assert_eq!(state.n, 130);
        assert!(l.is_none(), "logits are only known at the entry's end");

        // The whole prompt is inside the entry: leave one token to forward for logits.
        let inside = cached[..100].to_vec();
        let hit = c.lookup(&inside).unwrap();
        assert_eq!((hit.matched, hit.restore), (100, 99));

        // Nothing shared → no hit.
        assert!(c.lookup(&[4242, 4243]).is_none());
    }

    #[test]
    fn recurrent_entries_only_resume_at_their_end() {
        let mut c = PrefixCache::new(1 << 20);
        let cached = seq(80, 1);
        c.insert_owned(cached.clone(), recurrent_state(80), logits());
        // Shares 70 tokens: cannot rewind a recurrent state to 70.
        let mut p = cached[..70].to_vec();
        p.push(1_000_000);
        assert!(c.lookup(&p).is_none());
        // Extends the entry: resumes at 80.
        let mut longer = cached.clone();
        longer.extend([5, 6]);
        let hit = c.lookup(&longer).unwrap();
        assert_eq!((hit.matched, hit.restore), (80, 80));
        let (state, l) = c.restore(hit).unwrap();
        assert!(state.host().unwrap().recurrent[0].is_some());
        assert!(l.is_some());
    }

    #[test]
    fn evicts_least_recently_used_by_bytes() {
        // Each 4-token entry: 16 B tokens + 8 B logits + 2 × 32 B rows = 88 B.
        let mut c = PrefixCache::new(200);
        let (a, b, d) = (seq(4, 100), seq(4, 200), seq(4, 300));
        c.insert_owned(a.clone(), kv_state(4), logits());
        c.insert_owned(b.clone(), kv_state(4), logits());
        assert_eq!(c.len(), 2);
        // Touch `a`: `b` becomes the least recently used.
        let hit = c.lookup(&a).unwrap();
        c.restore(hit);
        c.insert_owned(d.clone(), kv_state(4), logits());
        assert_eq!(c.len(), 2);
        assert!(c.used_bytes() <= 200);
        assert!(c.lookup(&a).is_some(), "recently used survives");
        assert!(c.lookup(&b).is_none(), "LRU evicted");
        assert!(c.lookup(&d).is_some());

        // An entry larger than the whole budget is not cached (and evicts nothing).
        c.insert_owned(seq(100, 7), kv_state(100), logits());
        assert_eq!(c.len(), 2);
    }

    #[test]
    fn extending_entry_supersedes_its_prefix() {
        let mut c = PrefixCache::new(1 << 20);
        let prompt = seq(10, 3);
        let s = kv_state(10);
        c.insert_copy(&prompt, &s, &logits());
        let mut done = prompt.clone();
        done.extend([1, 2, 3]);
        c.insert_owned(done.clone(), kv_state(13), logits());
        assert_eq!(c.len(), 1, "the prompt entry is a rewind of the completion entry");
        let hit = c.lookup(&prompt).unwrap();
        assert_eq!((hit.matched, hit.restore), (10, 9));
    }

    #[test]
    fn borrowed_entry_bytes_match_what_an_entry_counts() {
        for (state, n) in [(kv_state(7), 7), (recurrent_state(5), 5)] {
            let estimate = snapshot::borrowed_entry_bytes(n, &state, n, 2);
            let mut c = PrefixCache::new(1 << 20);
            c.insert_copy(&seq(n, 9), &state, &logits());
            assert_eq!(c.used_bytes(), estimate);
        }
    }

    #[test]
    fn regression_a_borrowed_state_that_cannot_fit_is_not_cached() {
        // Disabled cache, and an entry larger than the budget: nothing cached either way.
        let mut off = PrefixCache::new(0);
        off.insert_copy(&seq(4, 0), &kv_state(4), &logits());
        assert!(off.is_empty());
        let mut tiny = PrefixCache::new(64);
        tiny.insert_copy(&seq(100, 0), &kv_state(100), &logits());
        assert!(tiny.is_empty());
    }

    #[test]
    fn forwarded_counter() {
        let mut c = PrefixCache::default();
        c.note_forward(3);
        c.note_forward(1);
        assert_eq!(c.forwarded(), 4);
    }
}
