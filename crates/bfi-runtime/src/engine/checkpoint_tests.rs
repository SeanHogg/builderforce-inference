//! Prompt lookup on a recurrent state whose checkpoint has no memory.

use std::ops::Range;

use anyhow::{bail, ensure, Result};
use bfi_models::{Logits, Model, Rewind, Saved, SeqState, SeqStore, Snapshot, StateCaps, StateLayout, StateRows};

use super::decode_tests::{engine, greedy, CTX, PROMPT, V};
use super::*;

/// A recurrent memory that cannot be copied, for a checkpoint or for the cache.
struct NoCopies;

impl SeqStore for NoCopies {
    fn caps(&self) -> StateCaps {
        StateCaps { rewind: Rewind::No, snapshot: Snapshot::No }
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
    fn checkpoint(&self) -> Result<Option<Saved>> {
        bail!("no memory for it")
    }
    fn roll_back(&mut self, _: Saved) -> bool {
        false
    }
    fn clear(&mut self) {}
}

/// Says 1 2 3 4 1 …, which prompt lookup drafts, and refuses a token out of its place and
/// those past `breaks_at`.
struct Counts {
    breaks_at: usize,
}

impl Model for Counts {
    fn architecture(&self) -> &'static str {
        "counts"
    }
    fn n_layer(&self) -> usize {
        1
    }
    fn n_embd(&self) -> usize {
        1
    }
    fn n_vocab(&self) -> usize {
        V
    }
    fn n_ctx(&self) -> usize {
        CTX
    }
    fn n_head(&self) -> usize {
        1
    }
    fn n_head_kv(&self) -> usize {
        1
    }
    fn head_dim(&self) -> usize {
        1
    }
    fn forward(&self, tokens: &[u32], pos: &[i32], state: &mut SeqState) -> Result<Logits> {
        ensure!(pos[0] as usize == state.n, "token {} fed at {}", state.n, pos[0]);
        state.n += tokens.len();
        ensure!(state.n <= self.breaks_at, "broken at {}", state.n);
        let mut values = vec![0.0; V];
        values[tokens[tokens.len() - 1] as usize % 4 + 1] = 10.0;
        Ok(Logits { values })
    }
    fn state_layout(&self) -> StateLayout {
        engine(true, None).model.state_layout()
    }
    fn new_state(&self, _: usize) -> Result<SeqState> {
        Ok(SeqState::new(0, Box::new(NoCopies)))
    }
}

fn counting(spec: Option<SpecLookup>, breaks_at: usize) -> Engine {
    Engine { model: Box::new(Counts { breaks_at }), ..engine(true, spec) }
}

/// The reply, how the lookup went, and what is left to report before `finish`.
fn decoded(spec: Option<SpecLookup>) -> (Vec<u32>, SpecStats, Option<String>) {
    let mut e = counting(spec, CTX);
    let params = greedy(20);
    let mut slot = e.prefill_ids(PROMPT.to_vec(), &params, false).unwrap();
    while !slot.done {
        e.step(&mut slot, &params).unwrap();
    }
    let refused = e.prefix_cache.take_refusal();
    (e.finish(slot), e.spec_stats, refused)
}

#[test]
fn regression_a_draft_without_memory_for_its_checkpoint_is_decoded_plainly() {
    // regression: the whole request failed.
    let (plain, _, nothing) = decoded(None);
    let (fast, stats, refused) = decoded(Some(SpecLookup::default()));
    assert_eq!(plain.len(), 20);
    assert_eq!(fast, plain, "the same tokens");
    assert_eq!((stats.verify_passes, stats.drafted), (0, 0), "{stats:?}");
    // regression: it drafted on, and threw a draft away at every token.
    assert_eq!(stats.proposals, 1, "no draft after the refusal");
    assert_eq!((nothing, refused.as_deref()), (None, Some("no memory for it; decoding without drafts")), "said once");
}

#[test]
fn regression_a_batch_that_fails_reports_its_refusal_and_leaves_none_behind() {
    // regression: the next request reported it.
    let mut e = counting(Some(SpecLookup::default()), PROMPT.len() + 3);
    let text = e.tokenizer.decode(&PROMPT).unwrap();
    let failed = e.generate_batch(&[&text], greedy(20)).unwrap_err().to_string();
    assert!(failed.starts_with("broken at "), "{failed}");
    assert_eq!((e.spec_stats.proposals, e.spec_stats.verify_passes), (1, 0), "a checkpoint was refused");
    assert!(e.prefix_cache.take_refusal().is_none(), "already reported");
}
