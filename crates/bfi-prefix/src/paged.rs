//! Paged (block) KV: fixed-size token pages chained by prefix hash.
//!
//! A page is keyed by the hash of the WHOLE token prefix up to its end, so two
//! conversations that share their first N pages hold those pages once (bytes are counted
//! per unique page). Lookup returns the longest run of cached whole pages; restore lays
//! the pages' K/V rows back end to end. Eviction is LRU per page, but only a LEAF page (no
//! cached page extends it) is a candidate, so a shared parent outlives its dependants.
//!
//! Only KV-only (rewindable) models are paged: a recurrent state cannot be sliced, so
//! those stay whole snapshots ([`crate::snapshot`]).

use std::collections::HashMap;

use bfi_models::StateRows;

use crate::lru::Lru;
use crate::{mix, Hit, PrefixCache, HASH_SEED};

struct Page {
    parent: Option<u64>,
    tokens: Vec<u32>,
    rows: Box<dyn StateRows>,
    /// Cached pages whose parent is this one.
    children: u32,
    bytes: usize,
    last_used: u64,
}

#[derive(Default)]
pub(crate) struct PageStore {
    pub(crate) page_tokens: usize,
    pages: HashMap<u64, Page>,
    /// The LEAF pages (`children == 0`), in eviction order.
    leaves: Lru,
    pub(crate) used_bytes: usize,
}

impl PageStore {
    pub(crate) fn new(page_tokens: usize) -> Self {
        Self { page_tokens, ..Self::default() }
    }

    pub(crate) fn enabled(&self) -> bool {
        self.page_tokens > 0
    }

    pub(crate) fn len(&self) -> usize {
        self.pages.len()
    }

    pub(crate) fn clear(&mut self) {
        self.pages.clear();
        self.leaves.clear();
        self.used_bytes = 0;
    }

    /// The longest run of cached whole pages that `ids` starts with, always leaving at
    /// least one token to forward (a page carries no logits).
    pub(crate) fn lookup(&self, ids: &[u32]) -> Option<Hit> {
        let p = self.page_tokens;
        if p == 0 {
            return None;
        }
        let (mut h, mut parent) = (HASH_SEED, None);
        let mut chain: Vec<u64> = Vec::new();
        for chunk in ids.chunks_exact(p) {
            for &t in chunk {
                h = mix(h, t);
            }
            match self.pages.get(&h) {
                Some(pg) if pg.parent == parent && pg.tokens == chunk => {
                    chain.push(h);
                    parent = Some(h);
                }
                _ => break,
            }
        }
        chain.truncate(ids.len().saturating_sub(1) / p);
        let n = chain.len() * p;
        (n > 0).then(|| Hit { id: *chain.last().unwrap(), matched: n, restore: n, paged: true })
    }

    /// The pages from the root to `tip`.
    fn chain(&self, tip: u64) -> Option<Vec<u64>> {
        let mut out = vec![tip];
        let mut at = self.pages.get(&tip)?.parent;
        while let Some(h) = at {
            out.push(h);
            at = self.pages.get(&h)?.parent;
        }
        out.reverse();
        Some(out)
    }

    pub(crate) fn restore(&mut self, hit: Hit, tick: u64) -> anyhow::Result<Option<bfi_models::SeqState>> {
        let whole = |chain: &Vec<u64>| chain.len() * self.page_tokens == hit.restore;
        let Some(chain) = self.chain(hit.id).filter(whole) else { return Ok(None) };
        for h in &chain {
            self.touch(*h, tick);
        }
        let rows: Vec<&dyn StateRows> = chain.iter().map(|h| &*self.pages[h].rows).collect();
        rows.last().map(|tip| tip.join(&rows, hit.restore)).transpose()
    }

    /// The least recently used LEAF page except `protect`: (last_used, hash).
    pub(crate) fn oldest_leaf(&self, protect: Option<u64>) -> Option<(u64, u64)> {
        self.leaves.oldest(protect)
    }

    /// [`Self::oldest_leaf`] by the former scan of every page.
    #[cfg(test)]
    pub(crate) fn scan_oldest_leaf(&self, protect: Option<u64>) -> Option<(u64, u64)> {
        self.pages
            .iter()
            .filter(|(&h, pg)| pg.children == 0 && Some(h) != protect)
            .map(|(&h, pg)| (pg.last_used, h))
            .min()
    }

    /// Page `hash` was used at `tick`.
    fn touch(&mut self, hash: u64, tick: u64) {
        let Some(pg) = self.pages.get_mut(&hash) else { return };
        if pg.children == 0 {
            self.leaves.remove(pg.last_used, hash);
            self.leaves.insert(tick, hash);
        }
        pg.last_used = tick;
    }

    /// Add `page` (a leaf); its parent stops being one.
    fn insert(&mut self, hash: u64, page: Page) {
        if let Some((h, parent)) = page.parent.and_then(|h| Some((h, self.pages.get_mut(&h)?))) {
            parent.children += 1;
            self.leaves.remove(parent.last_used, h);
        }
        self.used_bytes += page.bytes;
        self.leaves.insert(page.last_used, hash);
        self.pages.insert(hash, page);
    }

    pub(crate) fn remove(&mut self, hash: u64) {
        let Some(pg) = self.pages.remove(&hash) else { return };
        self.used_bytes -= pg.bytes;
        self.leaves.remove(pg.last_used, hash);
        if let Some((h, parent)) = pg.parent.and_then(|h| Some((h, self.pages.get_mut(&h)?))) {
            parent.children -= 1;
            if parent.children == 0 {
                self.leaves.insert(parent.last_used, h);
            }
        }
    }
}

impl PrefixCache {
    /// Cache `state` as pages. `false` = not pageable (recurrent state, non-f32 KV, paging
    /// off): the caller stores a whole snapshot instead. The tail shorter than one page
    /// is not cached.
    pub(crate) fn insert_paged(&mut self, tokens: &[u32], state: &bfi_models::SeqState) -> bool {
        let p = self.pages.page_tokens;
        if p == 0 || !state.can_page() {
            return false;
        }
        self.tick += 1;
        let tick = self.tick;
        let (mut h, mut parent) = (HASH_SEED, None::<u64>);
        for (i, chunk) in tokens.chunks_exact(p).enumerate() {
            for &t in chunk {
                h = mix(h, t);
            }
            match self.pages.pages.get(&h) {
                Some(pg) if pg.parent == parent && pg.tokens == chunk => {
                    self.pages.touch(h, tick); // shared page: stored once, just kept warm
                    parent = Some(h);
                    continue;
                }
                Some(_) => break, // hash collision with a different prefix
                None => {}
            }
            let Some(rows) = state.page(i * p..(i + 1) * p) else {
                // Nor are the pages after it: a page is found through the one before.
                self.refuse_copy(state, (tokens.len() / p - i) * p, p);
                break;
            };
            let bytes = p * 4 + rows.bytes();
            if bytes > self.budget_bytes {
                break;
            }
            // The chain's tip is protected: it is a leaf until this page links to it.
            while self.used_bytes() + bytes > self.budget_bytes && self.evict_one(parent) {}
            if self.used_bytes() + bytes > self.budget_bytes {
                break;
            }
            let page = Page { parent, tokens: chunk.to_vec(), rows, children: 0, bytes, last_used: tick };
            self.pages.insert(h, page);
            parent = Some(h);
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bfi_core::Tensor;

    const P: usize = 4;

    /// A KV-only state of `ids.len()` tokens: 1 layer, 2 floats per row, capacity 512; the
    /// row of token `t` is `[t, t + 0.5]` so a mis-laid page shows in the data.
    fn kv_state(ids: &[u32]) -> bfi_models::SeqState {
        let mut data = vec![0.0f32; 512 * 2];
        for (i, &t) in ids.iter().enumerate() {
            data[i * 2] = t as f32;
            data[i * 2 + 1] = t as f32 + 0.5;
        }
        let rows = |data| vec![Tensor::f32(vec![512, 1, 2], data)];
        bfi_models::SeqState::from_host(ids.len(), rows(data.clone()), rows(data), vec![None])
    }

    fn logits() -> bfi_models::Logits {
        bfi_models::Logits { values: vec![0.1] }
    }

    /// One page = 4 tokens × 4 B + (4 rows × 2 floats × 4 B) × (k + v).
    const PAGE_BYTES: usize = P * 4 + 2 * P * 2 * 4;

    fn put(c: &mut PrefixCache, ids: &[u32]) {
        c.insert_copy(ids, &kv_state(ids), &logits());
    }

    fn ids(range: std::ops::Range<u32>) -> Vec<u32> {
        range.collect()
    }

    #[test]
    fn regression_a_shared_page_is_stored_once() {
        let mut c = PrefixCache::with_page_tokens(1 << 20, P);
        let shared = ids(0..8); // two pages
        let mut a = shared.clone();
        a.extend(100..104);
        let mut b = shared.clone();
        b.extend(200..204);
        put(&mut c, &a);
        assert_eq!((c.page_count(), c.used_bytes()), (3, 3 * PAGE_BYTES));
        put(&mut c, &b);
        assert_eq!(c.page_count(), 4, "only B's own leaf page is new");
        assert_eq!(c.used_bytes(), 4 * PAGE_BYTES, "bytes are counted per unique page");
    }

    #[test]
    fn restore_lays_pages_end_to_end_and_leaves_a_token_to_forward() {
        let mut c = PrefixCache::with_page_tokens(1 << 20, P);
        let a = ids(1..13); // three pages
        put(&mut c, &a);
        let hit = c.lookup(&a).unwrap();
        // The prompt is exactly three pages: reuse two, forward the last page.
        assert_eq!((hit.matched, hit.restore, hit.paged), (8, 8, true));
        let (state, logits) = c.restore(hit).unwrap();
        assert!(logits.is_none(), "pages carry no logits");
        assert_eq!(state.n, 8);
        let k = state.host().unwrap().k[0].as_f32().unwrap();
        assert_eq!(k.len(), 2 * bfi_models::kv_rows(8, 512), "room for its tokens and a few more");
        assert_eq!(&k[..4], &[1.0, 1.5, 2.0, 2.5]);
        assert_eq!(&k[14..18], &[8.0, 8.5, 0.0, 0.0], "page 2 ends at row 8, nothing after");
        let longer: Vec<u32> = a.iter().copied().chain([77]).collect();
        assert_eq!(c.lookup(&longer).unwrap().restore, 12);
    }

    #[test]
    fn two_conversations_diverging_mid_page_reuse_only_whole_shared_pages() {
        let mut c = PrefixCache::with_page_tokens(1 << 20, P);
        let a = ids(0..12);
        put(&mut c, &a);
        // Shares 6 tokens (one whole page + half of the next), then diverges.
        let mut b = a[..6].to_vec();
        b.extend([900, 901, 902, 903, 904]);
        let hit = c.lookup(&b).unwrap();
        assert_eq!((hit.matched, hit.restore), (4, 4));
        // Sharing less than one page reuses nothing.
        let mut d = a[..3].to_vec();
        d.extend([900, 901, 902, 903, 904]);
        assert!(c.lookup(&d).is_none());
    }

    #[test]
    fn page_lru_evicts_leaf_pages_before_shared_parents() {
        // Room for exactly 4 pages.
        let mut c = PrefixCache::with_page_tokens(4 * PAGE_BYTES, P);
        let shared = ids(0..8);
        let ext = |r: std::ops::Range<u32>| shared.iter().copied().chain(r).collect::<Vec<u32>>();
        let (a, b, d) = (ext(100..104), ext(200..204), ext(300..304));
        put(&mut c, &a); // pages: s1 s2 a
        put(&mut c, &b); // + b  = 4 pages, full
        put(&mut c, &d); // needs one: the oldest LEAF (a) goes, never s1/s2
        assert_eq!(c.page_count(), 4);
        assert!(c.used_bytes() <= 4 * PAGE_BYTES);
        let probe = |x: &[u32]| c.lookup(&x.iter().copied().chain([5]).collect::<Vec<u32>>()).map(|h| h.restore);
        assert_eq!(probe(&d), Some(12));
        assert_eq!(probe(&b), Some(12));
        assert_eq!(probe(&a), Some(8), "A's leaf was evicted; the shared parents stayed");
    }

    #[test]
    fn a_page_zero_budget_or_short_prompt_stores_nothing() {
        let mut c = PrefixCache::with_page_tokens(0, P);
        put(&mut c, &ids(0..8));
        assert_eq!(c.page_count(), 0);
        let mut c = PrefixCache::with_page_tokens(1 << 20, P);
        put(&mut c, &ids(0..3));
        assert_eq!((c.page_count(), c.len()), (0, 0));
    }

    #[test]
    fn recurrent_states_stay_whole_snapshots_in_page_mode() {
        let mut c = PrefixCache::with_page_tokens(1 << 20, P);
        let a = ids(0..10);
        let mut s = kv_state(&a);
        s.host_mut().unwrap().recurrent = vec![Some(Tensor::f32(vec![1, 2, 2], vec![0.5; 4]))];
        c.insert_owned(a.clone(), s, logits());
        assert_eq!((c.page_count(), c.len()), (0, 1));
        let hit = c.lookup(&a).unwrap();
        assert!(!hit.paged);
        assert_eq!(hit.restore, 10);
    }

    #[test]
    fn page_tokens_zero_is_the_whole_snapshot_mode() {
        let mut c = PrefixCache::with_page_tokens(1 << 20, 0);
        let a = ids(0..10);
        put(&mut c, &a);
        assert_eq!((c.page_count(), c.len()), (0, 1));
        assert_eq!(c.page_tokens(), 0);
        assert_eq!(c.lookup(&a).unwrap().restore, 10);
    }
}
