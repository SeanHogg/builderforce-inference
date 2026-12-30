//! Which experts are in memory, inside a number of bytes. No thread and no file here: its caller
//! holds a lock around it and does the reading.
//!
//! An expert is counted from the moment its read is ordered, at what the plan says it takes
//! (`ExpertSizes`), and once it is placed at what its tensors say, which is the same. The one
//! that goes first is the one used least, where a use counts half after a while, and of those the
//! one used longest ago.

use std::cmp::Reverse;
use std::collections::{BTreeSet, BinaryHeap, HashMap};
use std::sync::{Arc, OnceLock};

use bfi_core::Tensor;

use crate::moe::store::Expert;

/// A layer, and an expert of it.
pub(super) type Key = (usize, u32);

/// Set once, when the expert is placed or its read has failed.
pub(super) type Arriving = OnceLock<Result<Arc<Expert>, String>>;

/// Uses above this count as this many, so that no expert stays for its past alone.
const MAX_USES: u32 = 64;

/// What a caller gets for an expert it asked for.
pub(super) enum Held {
    Ready(Arc<Expert>),
    Arriving(Arc<Arriving>),
}

pub(super) struct Cache {
    budget: u64,
    /// Of all entries, those being read included.
    used: u64,
    entries: HashMap<Key, Entry>,
    /// Calls of [`Self::admit`] that were granted.
    clock: u64,
    /// After this many of them a use counts half.
    half_life: u64,
    /// The weights of the experts dropped since [`Self::take_evicted`].
    evicted: Vec<Tensor>,
    /// Bytes that are no entry's and are not free yet: see [`Self::take_leaving`].
    leaving: u64,
    /// Those of them that came since [`Self::take_leaving`].
    leaving_now: u64,
}

struct Entry {
    slot: Slot,
    bytes: u64,
    /// As of `last`.
    uses: u32,
    last: u64,
}

enum Slot {
    Ready(Arc<Expert>),
    Loading(Box<Loading>),
}

/// An expert whose projections come one by one.
struct Loading {
    arriving: Arc<Arriving>,
    parts: [Option<Tensor>; 3],
    left: usize,
    /// Why the first of them that failed did.
    failed: Option<String>,
}

impl Expert {
    fn stored_bytes(&self) -> u64 {
        [&self.gate, &self.up, &self.down].map(|t| t.stored_bytes() as u64).iter().sum()
    }
}

impl Entry {
    fn uses_at(&self, clock: u64, half_life: u64) -> u32 {
        let halvings = u32::try_from((clock - self.last) / half_life).unwrap_or(u32::MAX);
        self.uses.checked_shr(halvings).unwrap_or(0)
    }

    /// Nobody but the cache holds it.
    fn is_idle(&self) -> bool {
        matches!(&self.slot, Slot::Ready(expert) if Arc::strong_count(expert) == 1)
    }
}

impl Cache {
    pub(super) fn new(budget: u64, half_life: u64) -> Self {
        let half_life = half_life.max(1);
        Self { budget, used: 0, entries: HashMap::new(), clock: 0, half_life, evicted: Vec::new(), leaving: 0, leaving_now: 0 }
    }

    /// What the entries take.
    pub(super) fn used(&self) -> u64 {
        self.used
    }

    /// What of the budget is taken: [`Self::used`], and what is not free yet.
    pub(super) fn taken(&self) -> u64 {
        self.used + self.leaving
    }

    /// Another budget from the next [`Self::admit`] on, which drops what is over it.
    pub(super) fn set_budget(&mut self, budget: u64) {
        self.budget = budget;
    }

    /// Take `experts` of `layer`, each of which takes `bytes`: a handle for each, in that
    /// order, and those the caller has to read. `None`, with nothing changed, when experts in use
    /// leave no room: ask again once some are dropped.
    pub(super) fn admit(&mut self, layer: usize, experts: &[u32], bytes: u64) -> Option<(Vec<Held>, Vec<Key>)> {
        // Held from here, so that room is not made with them.
        let kept: Vec<Arc<Expert>> = experts.iter().filter_map(|&e| self.ready((layer, e))).collect();
        let missing: BTreeSet<Key> = experts.iter().map(|&e| (layer, e)).filter(|key| !self.entries.contains_key(key)).collect();
        let before = self.used;
        if !self.make_room(bytes.saturating_mul(missing.len() as u64)) {
            return None;
        }
        self.clock += 1;
        for key in &missing {
            let loading = Loading { arriving: Arc::default(), parts: Default::default(), left: 3, failed: None };
            self.entries.insert(*key, Entry { slot: Slot::Loading(Box::new(loading)), bytes, uses: 0, last: self.clock });
            self.used += bytes;
        }
        let leaving = before.saturating_sub(self.used);
        self.leaving += leaving;
        self.leaving_now += leaving;
        let held = experts.iter().map(|&e| self.use_now((layer, e))).collect();
        drop(kept);
        Some((held, missing.into_iter().collect()))
    }

    fn ready(&self, key: Key) -> Option<Arc<Expert>> {
        match &self.entries.get(&key)?.slot {
            Slot::Ready(expert) => Some(Arc::clone(expert)),
            Slot::Loading(_) => None,
        }
    }

    /// Count a use of `key`, which has an entry.
    fn use_now(&mut self, key: Key) -> Held {
        let entry = self.entries.get_mut(&key).expect("in memory, or just added");
        entry.uses = entry.uses_at(self.clock, self.half_life).saturating_add(1).min(MAX_USES);
        entry.last = self.clock;
        match &entry.slot {
            Slot::Ready(expert) => Held::Ready(Arc::clone(expert)),
            Slot::Loading(loading) => Held::Arriving(Arc::clone(&loading.arriving)),
        }
    }

    /// The weights of the experts that [`Self::admit`] or [`Self::drop_idle`] dropped, which nobody
    /// else has.
    ///
    /// After `admit`, each goes to one of the experts admitted, or is freed before anything is taken
    /// for those: until then they stand for the bytes counted for the experts admitted, and what
    /// they take beyond that is [`Self::take_leaving`]'s. So the lock need not be held meanwhile.
    /// After `drop_idle` they are counted no more, and are freed with the lock held.
    #[must_use]
    pub(super) fn take_evicted(&mut self) -> Vec<Tensor> {
        std::mem::take(&mut self.evicted)
    }

    /// The bytes by which the experts that [`Self::admit`] dropped take more than those it admitted.
    /// Nobody else gets them before [`Self::freed`] is told that they are free.
    #[must_use]
    pub(super) fn take_leaving(&mut self) -> u64 {
        std::mem::take(&mut self.leaving_now)
    }

    /// `bytes` that [`Self::take_leaving`] gave are free.
    pub(super) fn freed(&mut self, bytes: u64) {
        self.leaving -= bytes;
    }

    /// Drop idle experts until `bytes` more fit. False, with none dropped, when they never do.
    fn make_room(&mut self, bytes: u64) -> bool {
        let over = self.taken().saturating_add(bytes).saturating_sub(self.budget);
        let (victims, freed) = self.first_to_go(over);
        if freed < over {
            return false;
        }
        victims.into_iter().for_each(|key| self.evict(key));
        true
    }

    /// Drop idle experts of `bytes` or a little more, or all of them when they take less. What
    /// that gives back once [`Self::take_evicted`]'s are freed.
    pub(super) fn drop_idle(&mut self, bytes: u64) -> u64 {
        let (victims, freed) = self.first_to_go(bytes);
        victims.into_iter().for_each(|key| self.evict(key));
        freed
    }

    /// The idle experts that go first, until they take `bytes`, and what they take together.
    fn first_to_go(&self, bytes: u64) -> (Vec<Key>, u64) {
        let (mut victims, mut freed) = (Vec::new(), 0);
        if bytes == 0 {
            return (victims, freed);
        }
        let idle = self.entries.iter().filter(|(_, entry)| entry.is_idle());
        let ranked = idle.map(|(key, entry)| Reverse((entry.uses_at(self.clock, self.half_life), entry.last, *key, entry.bytes)));
        let mut ranked: BinaryHeap<_> = ranked.collect();
        while freed < bytes {
            let Some(Reverse((_, _, key, taken))) = ranked.pop() else { break };
            freed += taken;
            victims.push(key);
        }
        (victims, freed)
    }

    fn remove(&mut self, key: Key) -> Option<Entry> {
        let entry = self.entries.remove(&key)?;
        self.used -= entry.bytes;
        Some(entry)
    }

    /// Remove an idle expert and keep its weights for [`Self::take_evicted`].
    fn evict(&mut self, key: Key) {
        let Some(Entry { slot: Slot::Ready(expert), .. }) = self.remove(key) else { return };
        if let Some(Expert { gate, up, down }) = Arc::into_inner(expert) {
            self.evicted.extend([gate, up, down]);
        }
    }

    /// Projection `part` of `key`, which is being read, or why there is none. True when it was the
    /// last of the three: the expert is then in memory, or it is forgotten and may be asked for
    /// again.
    pub(super) fn put(&mut self, key: Key, part: usize, got: anyhow::Result<Tensor>) -> bool {
        let Some(entry) = self.entries.get_mut(&key) else { return false };
        let Slot::Loading(loading) = &mut entry.slot else { return false };
        match got {
            Ok(tensor) => loading.parts[part] = Some(tensor),
            Err(why) if loading.failed.is_none() => loading.failed = Some(format!("{why:#}")),
            Err(_) => {}
        }
        loading.left -= 1;
        if loading.left > 0 {
            return false;
        }
        let arriving = Arc::clone(&loading.arriving);
        let whole = match (loading.failed.take(), std::mem::take(&mut loading.parts)) {
            (None, [Some(gate), Some(up), Some(down)]) => Ok(Arc::new(Expert { gate, up, down })),
            (why, _) => Err(why.unwrap_or_else(|| format!("blk.{}: a part of expert {} did not come", key.0, key.1))),
        };
        if let Ok(expert) = &whole {
            let stored = expert.stored_bytes();
            self.used = self.used - entry.bytes + stored;
            entry.bytes = stored;
            entry.slot = Slot::Ready(Arc::clone(expert));
        } else {
            self.remove(key);
        }
        // Set once: this was the last part.
        let _ = arriving.set(whole);
        true
    }
}

#[cfg(test)]
#[path = "cache_tests.rs"]
mod tests;
