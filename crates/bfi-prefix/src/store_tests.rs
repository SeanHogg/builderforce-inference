//! The cache asks a state's store for rows, and caches nothing when it has none to give.

use std::ops::Range;

use bfi_models::{Logits, Rewind, Saved, SeqState, SeqStore, Snapshot, StateCaps, StateRows};

use crate::PrefixCache;

/// Memory that rewinds and cannot be copied out.
struct Uncopyable;

impl SeqStore for Uncopyable {
    fn caps(&self) -> StateCaps {
        StateCaps { rewind: Rewind::InPlace, snapshot: Snapshot::No }
    }
    fn snapshot(&self, _: usize) -> Option<Box<dyn StateRows>> {
        None
    }
    fn into_snapshot(self: Box<Self>, _: usize) -> Option<Box<dyn StateRows>> {
        None
    }
    fn snapshot_bytes(&self, _: usize) -> usize {
        0
    }
    fn can_page(&self, _: usize) -> bool {
        false
    }
    fn page(&self, _: usize, _: Range<usize>) -> Option<Box<dyn StateRows>> {
        None
    }
    fn checkpoint(&self) -> Option<Saved> {
        None
    }
    fn roll_back(&mut self, _: Saved) -> bool {
        false
    }
    fn clear(&mut self) {}
}

#[test]
fn a_state_that_cannot_be_copied_out_is_not_cached() {
    let ids = [1, 2, 3, 4, 5];
    let state = || SeqState::new(ids.len(), Box::new(Uncopyable));
    let logits = || Logits { values: vec![0.5] };
    for page_tokens in [0, 2] {
        let mut c = PrefixCache::with_page_tokens(1 << 20, page_tokens);
        c.insert_copy(&ids, &state(), &logits());
        c.insert_owned(ids.to_vec(), state(), logits());
        assert!(c.is_empty() && c.used_bytes() == 0);
        assert!(c.lookup(&ids).is_none());
    }
}
