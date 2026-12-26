//! The cache asks a state's store for rows, and caches nothing when it has none to give.

use std::ops::Range;

use bfi_core::{DType, Storage, Tensor};
use bfi_models::{Logits, Rewind, Saved, SeqState, SeqStore, Snapshot, StateCaps, StateRows};

use crate::refusal::MOST_REASONS;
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
    fn checkpoint(&self) -> anyhow::Result<Option<Saved>> {
        Ok(None)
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
        assert!(c.take_refusal().is_none(), "no memory was refused");
    }
}

#[test]
#[cfg(target_pointer_width = "64")]
fn regression_a_prefix_that_no_memory_can_hold_is_a_miss_that_says_why() {
    // regression: allocating the restored context ended the process.
    let ids = [1, 2, 3, 4, 5];
    let rows = || Tensor { shape: vec![1 << 50, 1, 2], dtype: DType::F32, storage: Storage::F32(vec![1.0; 2 * ids.len()]) };
    for (page_tokens, restore) in [(0, 5), (2, 4)] {
        let mut c = PrefixCache::with_page_tokens(1 << 20, page_tokens);
        let state = SeqState::from_host(ids.len(), vec![rows()], vec![rows()], vec![None]);
        c.insert_owned(ids.to_vec(), state, Logits { values: vec![0.5] });
        let hit = c.lookup(&ids).expect("cached");
        assert_eq!(hit.restore, restore);
        assert!(c.restore(hit).is_none());
        let why = c.take_refusal().expect("reported");
        assert!(why.starts_with(&format!("{restore} cached tokens could not be restored: ")), "{why}");
        assert!(c.take_refusal().is_none(), "once");
        assert_eq!(c.lookup(&ids), Some(hit), "still cached, for when there is memory");
    }
}

#[test]
fn regression_reasons_that_nobody_takes_do_not_pile_up() {
    // regression: every aborted turn added its own, for as long as turns were aborted.
    let mut c = PrefixCache::new(1 << 20);
    for _ in 0..3 {
        c.note_refusal("the same".into());
        c.note_refusal("another".into());
    }
    assert_eq!(c.take_refusal().unwrap(), "the same; another", "each once");
    // regression: a reason that came again kept its old place, and went first.
    c.note_refusal("again".into());
    for turn in 1..MOST_REASONS {
        c.note_refusal(format!("turn {turn}"));
    }
    c.note_refusal("again".into());
    c.note_refusal("last".into());
    let kept = c.take_refusal().unwrap();
    assert!(kept.ends_with("again; last") && !kept.contains("turn 1"), "{kept}");
    for turn in 0..100 {
        c.note_refusal(format!("turn {turn}"));
    }
    let kept = c.take_refusal().unwrap();
    assert_eq!(kept.split("; ").count(), MOST_REASONS);
    assert!(kept.ends_with("turn 99"), "the newest: {kept}");
    assert!(c.take_refusal().is_none());
}
